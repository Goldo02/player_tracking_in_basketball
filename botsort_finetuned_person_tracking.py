import argparse
import os
from collections import defaultdict
from typing import List
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torchreid
import yaml
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.trackers.bot_sort import BOTSORT

from person_detection import RoiFilter
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from video_utils import VideoProcessor, VideoBuffer
from re_id_wrapper import ReIDWrapper

class CustomEncoder:
    """Encoder fittizio per ritornare direttamente le feature pre-calcolate."""
    def __call__(self, img, bboxes=None):
        # In BOTSORT, when feats are provided, the second argument (img) passed to encoder
        # is actually the sliced feats numpy array. We just return it directly.
        return img

class YoloPersonTracker:
    def __init__(self, model_path: str, reid_weights: str, tracker_config: str = "custom_botsort.yaml", max_trail_len: int = 100, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.person_class_id = 1
        self.max_trail_len = max_trail_len
        self.tracking_trails = defaultdict(list)
        
        # Struttura per accumulare tutti i dati del video
        self.all_video_records = []
        
        # CONTATORE PROGRESSIVO VIRTUALE: per allinearsi al GT compresso
        self.gt_frame_counter = 1

        # Rilevatore YOLO
        self.detector = YOLO(model_path)

        # Modello Re-ID (usando ReIDWrapper implementato dal file re_id_wrapper.py)
        self.reid_wrapper = ReIDWrapper(weights_path=reid_weights, device=self.device)

        # Inizializzazione Tracker leggendo direttamente il file YAML
        print(f"[Tracker] Caricamento configurazione da file: {tracker_config}")
        with open(tracker_config, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Campi richiesti da Ultralytics se non presenti nel file YAML
        if "fuse_score" not in config_dict:
            config_dict["fuse_score"] = False
        if "gating_thres" not in config_dict:
            config_dict["gating_thres"] = 255
        if "frame_rate" not in config_dict:
            config_dict["frame_rate"] = 25
        if "model" not in config_dict or config_dict["model"] is None:
            config_dict["model"] = "yolo11n.pt"

        tracker_args = SimpleNamespace(**config_dict)
        self.tracker = BOTSORT(args=tracker_args)
        self.tracker.encoder = CustomEncoder()

    def track(self, frame: np.ndarray, frame_idx: int) -> List[BoundingBoxTracking]:
        frame_height, frame_width = frame.shape[:2]
        
        # 1. Rilevamento YOLO
        results = self.detector(frame, verbose=False)[0]
        det = results.boxes.cpu().numpy()
        
        # 2. Estrazione delle feature con il reid_wrapper
        if len(det) > 0:
            detection_boxes = []
            for i in range(len(det)):
                x1, y1, x2, y2 = det.xyxy[i]
                conf = float(det.conf[i])
                cls = int(det.cls[i])
                detection_boxes.append(BoundingBoxDetection(x1, y1, x2, y2, conf, cls))
                
            feats = self.reid_wrapper.extract_embeddings(frame, detection_boxes)
        else:
            feats = np.empty((0, 512), dtype=np.float32)
            
        # 3. Aggiornamento del tracker passando i rilevamenti, il frame e le feature personalizzate
        tracks = self.tracker.update(det, frame, feats=feats)
        
        tracked_boxes = []
        for t in tracks:
            cls_id = int(t[6])
            if cls_id == self.person_class_id:
                x1 = float(np.clip(t[0], 0, frame_width))
                y1 = float(np.clip(t[1], 0, frame_height))
                x2 = float(np.clip(t[2], 0, frame_width))
                y2 = float(np.clip(t[3], 0, frame_height))
                
                track_box = BoundingBoxTracking(
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    confidence=float(t[5]),
                    class_id=cls_id,
                    track_id=int(t[4])
                )
                tracked_boxes.append(track_box)
        return tracked_boxes

    def update_trails(self, valid_tracks: List[BoundingBoxTracking], frame_idx: int) -> dict:
        """Aggiorna le scie e accumula i record usando un ID frame progressivo fittizio (ogni 5 frame reali)."""
        current_frame_ids = set()
        
        # CONTROLLO PASSO 5: verifichiamo se il frame del video reale è quello da campionare
        # Usiamo frame_idx (che parte da 0): frame 0, frame 5, frame 10...
        should_save_to_mot = (frame_idx % 5 == 0)
        
        for track in valid_tracks:
            self.tracking_trails[track.track_id].append(track.feet)
            current_frame_ids.add(track.track_id)
            
            if len(self.tracking_trails[track.track_id]) > self.max_trail_len:
                self.tracking_trails[track.track_id].pop(0)
            
            if should_save_to_mot:
                w = track.x2 - track.x1
                h = track.y2 - track.y1
                # Scriviamo nel file l'ID progressivo fittizio (1, 2, 3...) anziché quello reale del video
                self.all_video_records.append([self.gt_frame_counter, track.track_id, track.x1, track.y1, w, h, track.confidence])
                
        for old_id in list(self.tracking_trails.keys()):
            if old_id not in current_frame_ids:
                del self.tracking_trails[old_id]
        
        # Se abbiamo campionato questo frame, al prossimo giro valido incrementiamo il contatore fittizio
        if should_save_to_mot:
            self.gt_frame_counter += 1
                
        return self.tracking_trails

    def save_results_to_mot(self, clip_name: str, sequence_name: str, tracker_name: str = "my_tracker"):
        output_txt_path = os.path.join(
            f"./person_evaluation_data/eval_data_{clip_name}", 
            "predictions", 
            tracker_name, 
            "data", 
            f"{sequence_name}.txt"
        )
        os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)
        with open(output_txt_path, 'w') as f:
            for record in self.all_video_records:
                f.write(f"{record[0]},{record[1]},{record[2]:.2f},{record[3]:.2f},"
                        f"{record[4]:.2f},{record[5]:.2f},{record[6]:.4f},-1,-1,-1\n")
        print(f"✅ Storico salvato con ID progressivi fittizi (allineato al GT compresso): {output_txt_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BOTSORT Video Tracking con custom Re-ID e filtro ROI")
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Esegue l'inferenza in background senza aprire finestre grafiche"
    )
    args = parser.parse_args()
    tracker_name = "botsort_finetuned"

    # Video di input
    video_path = "./dataset/tracking_02/out13.mp4"
    
    parts = video_path.split(os.sep)
    clip_name = parts[-2] if len(parts) > 1 else "tracking_default"
    video_filename = os.path.basename(video_path)
    sequence_name = os.path.splitext(video_filename)[0]
    
    processor = VideoProcessor(video_path, show_window=not args.no_display)
    buffer = VideoBuffer(f"./tmp_output/{clip_name}_{sequence_name}_{tracker_name}_result.mp4")
    
    total_frames = int(processor.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if hasattr(processor, 'cap') else None
    
    detector_tracker = YoloPersonTracker(
        model_path="./models/best_persons.pt",
        reid_weights="./models/re_id_special.pth.tar-30",
        tracker_config="custom_botsort.yaml"
    )
    roi_filter = RoiFilter(video_filename)
    
    print(f"🚀 Avvio elaborazione di {sequence_name} (Modalità Finestre: {'DISATTIVATA' if args.no_display else 'ATTIVATA'})")
    
    with tqdm(total=total_frames, desc="Elaborazione Frame", unit="fr") as pbar:
        for idx, frame in processor:
            frame_drawer = FrameDrawer(frame)

            # Chiamata di tracking
            tracks = detector_tracker.track(frame, idx)
            valid_tracks = roi_filter.filter(tracks)
            trails = detector_tracker.update_trails(valid_tracks, idx)
            
            frame_drawer.draw_boxes(valid_tracks, color=(0, 255, 0), thickness=2)
            frame_drawer.draw_tracking_trail(trails, color=(0, 255, 255), thickness=4, max_points=30)
            frame_drawer.draw_roi(roi_filter.get_mask(), color=(255, 0, 0), thickness=2)

            drawn_frame = frame_drawer.get_frame()
            buffer.add_frame(drawn_frame)
            
            if not processor.display(drawn_frame):
                break
            
            pbar.update(1)
            
    processor.close() 
    buffer.save()
    
    # Salvataggio finale dei risultati MOT
    detector_tracker.save_results_to_mot(clip_name=clip_name, sequence_name=sequence_name, tracker_name=tracker_name)