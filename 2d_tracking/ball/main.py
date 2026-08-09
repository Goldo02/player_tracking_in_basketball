import os
import cv2
import sys
import argparse
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from PIL import Image
import mobileclip
from ball_tracking import BallTracking, BallTrackingConfig, TrackedBall
from ball_kalman_tracker import BallKalmanTracker
from detection_memory import DetectionMemory
from gating import Gating
from semantic_filter import SemanticFilter
from evaluation_utils import BallResultExporter
from concurrent.futures import ThreadPoolExecutor
import threading

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../players')))

from detection import YoloDetector, RTDETRDetector
from trajectory_manager import TrajectoryManager
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from video_utils import VideoProcessor, VideoBuffer


class BallTrackingOrchestrator:
    def __init__(self, config: BallTrackingConfig, detector, device: str, output_txt_path: str, view_name: str = ""):
        self.config = config
        self.detector = detector
        self.device = device
        self.view_name = view_name
        self.ball_tracking = BallTracking(config, device=device)
        self.trajectory_manager = TrajectoryManager(max_trail_len=100)
        self.exporter = BallResultExporter(output_txt_path)

    def run(self, video_path: str, output_video_path: str, max_frames: Optional[int] = None) -> None:
        processor = VideoProcessor(
            video_path=video_path,
            window_name=f"2D Ball Tracking - {self.view_name}",
            show_window=self.config.show_debug
        )
        
        self.config.fps = processor.cap.get(cv2.CAP_PROP_FPS) or self.config.fps
        # All'interno di BallTrackingOrchestrator.run(...)
        safe_view_name = self.view_name if self.view_name else "view"
        thread_id = threading.get_ident()
        unique_buffer_dir = os.path.join("tmp_output", "frame_buffer", f"{safe_view_name}")
        buffer = VideoBuffer(output_video_path, fps=self.config.fps, buffer_dir=unique_buffer_dir)
        
        last_frame = None
        last_frame_idx = None
        last_tracked_ball = None
        last_detections = []
        
        frame_idx = 0
        history_tracked_balls = {}

        print(f"[{self.view_name.upper()}] Avvio orchestrazione tracking...")

        try:
            while max_frames is None or frame_idx < max_frames:
                ret, frame = processor.cap.read()
                if not ret:
                    break

                detections = self.detector.detect(frame)
                tracked_ball = self.ball_tracking.track(frame, detections, frame_idx)
                
                last_frame = frame.copy()
                last_frame_idx = frame_idx
                last_tracked_ball = tracked_ball
                last_detections = detections

                history_tracked_balls[frame_idx] = tracked_ball

                active_tracks = self.ball_tracking.get_active_track(tracked_ball)
                trails = self.trajectory_manager.update(active_tracks, frame_idx)

                # Rendering grafico live
                annotated = frame.copy()
                drawer = FrameDrawer(annotated)
                drawer.draw_ball(
                    tracked_ball,
                    detections,
                    trails=trails,
                    frame_idx=frame_idx,
                    min_detection_score=self.config.min_detection_score,
                )
                drawer.draw_semantic_filtered_detections(
                    detections=detections,
                    ball_tracking=self.ball_tracking,
                    min_detection_score=self.config.min_detection_score,
                    reverify_radius_threshold=self.config.reverify_radius_threshold,
                    frame=frame,
                )
                drawer.draw_static_detections(detections, self.ball_tracking)

                buffer.add_frame(annotated)

                status = f"Src: {tracked_ball.source if tracked_ball else 'none'} | Missed: {tracked_ball.missed_frames if tracked_ball else 'N/A'}"
                print(f"[{self.view_name.upper()}] Frame {frame_idx:04d} | Det: {len(detections)} | {status}")

                if self.config.show_debug:
                    cv2.imshow(processor.window_name, annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_idx += 1

        finally:
            # 1. Eseguiamo il post-processing offline nativo dal trajectory manager
            offline_trails = self.trajectory_manager.post_process_offline()

            # 2. Deleghiamo l'esportazione passando i dati grezzi e il gestore delle traiettorie
            self.exporter.export(history_tracked_balls, last_frame_idx)

            # 3. Salvataggio immagine finale della traiettoria completa
            if last_frame is not None and last_frame_idx is not None:
                full_trajectory_frame = last_frame.copy()
                full_trajectory_drawer = FrameDrawer(full_trajectory_frame)
                
                # Richiamiamo draw_ball passando esplicitamente il dizionario globale dei trails offline
                full_trajectory_drawer.draw_ball(
                    tracked_ball=None,
                    detections=[],
                    trajectory_manager=None,
                    frame_idx=last_frame_idx,
                    min_detection_score=self.config.min_detection_score,
                    trails=offline_trails[0], # O la lista completa estratta
                    trail_max_points=999999,  # <--- FORZIAMO IL DISEGNO COMPLETO SOLO QUI
                )
                
                full_trajectory_image_path = os.path.splitext(output_video_path)[0] + "_full_trajectory.jpg"
                cv2.imwrite(full_trajectory_image_path, full_trajectory_drawer.get_frame())
                print(f"[{self.view_name.upper()}] Ultimo frame con traiettoria completa salvato in: {full_trajectory_image_path}")

            processor.close()
            buffer.save()
            print(f"[{self.view_name.upper()}] Video di output salvato in: {output_video_path}")
    
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D ball tracking orchestration test")
    # Aggiunto l'argomento tracking per poterlo ricevere da terminale
    parser.add_argument("--tracking", type=str, default="tracking_02",
                        help="Tracking folder name to process (e.g., tracking_01, tracking_02)")
    # Impostato default=None per permettere l'esecuzione di tutte e 3 le viste se non specificato
    parser.add_argument("--view", choices=["frontal", "left", "right"], default=None,
                        help="Camera view to process (default: all views)")
    parser.add_argument("--detector", choices=["yolo", "rt-detr", "rtdetr"], default="yolo",
                        help="Object detector to use: 'yolo' or 'rtdetr' (default: yolo)")
    parser.add_argument("--no-display", action="store_true", help="Disable display windows")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to process")
    return parser.parse_args()

def process_single_view(view_name: str, clip_name: str, tracking_dir_name: str, args, device: str, _PROJECT_ROOT: str) -> None:
    """Funzione worker per processare una singola vista in parallelo."""
    try:
        print(f"\n--- [Avvio] Tracking: {tracking_dir_name} | Vista: {view_name} | Clip: {clip_name} ---")
        
        config = BallTrackingConfig.for_camera(view_name)
        config.show_debug = not args.no_display
        
        # Selezione del percorso del modello
        if args.detector in ["rtdetr", "rt-detr"]:
            model_path = os.path.join(_PROJECT_ROOT, "models", "rt-detr_detector.pt")
        else:
            model_path = os.path.join(_PROJECT_ROOT, "models", "yolo_ball_detector.pt")

        # Inizializzazione di un detector dedicato per questo thread per evitare conflitti di stato
        conf_thresh = config.min_detection_score if hasattr(config, "min_detection_score") else 0.25

        if args.detector in ["rtdetr", "rt-detr"]:
            detector = RTDETRDetector(
                model_path=model_path,
                conf_threshold=conf_thresh,
                imgsz=640,  
                class_id=0, 
                device=device
            )
        else:
            detector = YoloDetector(
                model_path=model_path,
                conf_threshold=conf_thresh,
                imgsz=1280,
                class_id=0,
                device=device
            )

        # Percorsi di input e output
        video_path = os.path.join(_PROJECT_ROOT, "dataset", tracking_dir_name, clip_name + ".mp4")
        
        tmp_video_dir = os.path.join("tmp_output", tracking_dir_name)
        os.makedirs(tmp_video_dir, exist_ok=True)
        output_video_path = os.path.join(tmp_video_dir, f"output_ball_tracking_{view_name}_{args.detector}.mp4")

        eval_folder_name = tracking_dir_name if tracking_dir_name.startswith("eval_data_") else f"eval_data_{tracking_dir_name}"
        output_predictions_dir = os.path.join("ball_evaluation_data", eval_folder_name, clip_name, "predictions")
        os.makedirs(output_predictions_dir, exist_ok=True)
        
        output_txt_path = os.path.join(output_predictions_dir, "predicted_tracking_data.txt")

        orchestrator = BallTrackingOrchestrator(
            config=config, 
            detector=detector, 
            device=device, 
            output_txt_path=output_txt_path,
            view_name=view_name
        )
        
        orchestrator.run(
            video_path=video_path,
            output_video_path=output_video_path,
            max_frames=args.max_frames
        )
        print(f"--- [Completato] Vista: {view_name} ---")
    except Exception as e:
        print(f"❌ Errore durante l'elaborazione della vista {view_name}: {e}")
        raise e


def main() -> None:
    args = parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../.."))

    # Nome del tracking preso correttamente dagli argomenti passati da terminale
    tracking_dir_name = args.tracking

    # Mappatura completa delle viste disponibili con le rispettive clip
    all_views = {
        "frontal": "out13",
        "left": "out4",
        "right": "out2"
    }

    # Se l'utente ha specificato una vista, filtriamo solo quella, altrimenti le usiamo tutte
    if args.view:
        if args.view not in all_views:
            raise ValueError(f"Vista '{args.view}' non valida. Scegli tra: {list(all_views.keys())}")
        views_to_process = {args.view: all_views[args.view]}
    else:
        views_to_process = all_views

    # CONDIZIONE: Se è richiesta la visualizzazione a schermo (--no-display NON impostato),
    # forziamo l'esecuzione sequenziale (un thread/vista alla volta) per evitare conflitti con le finestre OpenCV.
    run_sequentially = (len(views_to_process) == 1) or (not args.no_display)

    if run_sequentially:
        reason = "vista singola" if len(views_to_process) == 1 else "modalità display attiva (--no-display non impostato)"
        print(f"▶️ Esecuzione sequenziale ({reason}) per il tracking: {tracking_dir_name}")
        for view_name, clip_name in views_to_process.items():
            process_single_view(view_name, clip_name, tracking_dir_name, args, device, _PROJECT_ROOT)
    else:
        # Esecuzione parallela tramite ThreadPoolExecutor (solo se --no-display è attivo e ci sono più viste)
        print(f"🚀 Avvio elaborazione parallela di {len(views_to_process)} viste per il tracking: {tracking_dir_name}")
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(process_single_view, view_name, clip_name, tracking_dir_name, args, device, _PROJECT_ROOT)
                for view_name, clip_name in views_to_process.items()
            ]
            for future in futures:
                future.result()
        print(f"✨ Elaborazione parallela completata per tutte le viste del tracking {tracking_dir_name}.")


if __name__ == "__main__":
    main()