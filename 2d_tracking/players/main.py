import os
import cv2
import sys
import argparse
from tqdm import tqdm
import torch
import numpy as np
import threading
from track_point_smoother import TrackPointSmoother

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import moduli custom
from video_utils import VideoProcessor, VideoBuffer
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from trajectory_manager import TrajectoryManager
from evaluation_utils import MOTChallengeResultExporter
from detection import YoloDetector, RoiFilter
from re_id_wrapper import ReIDWrapper
from jersey_color_classifier import JerseyColorClassifier, JerseyColorClassifierWithMemory
from fixed_slot_manager import (DistanceSlotManager, DistanceOSNETSlotManager, 
                                DistanceTeamSlotManager, FullFeatureSlotManager)
from person_tracker_only import PersonTrackerOnly

# Import della classe per la gestione dell'omografia
from homography_map import HomographyMap


def setup_components(pipeline_name, video_path):
    """Inizializza i componenti specifici in base alla pipeline scelta."""
    detector_path = "../../models/yolo_persons_detector.pt"
    re_id_path = "../../models/osnet_finetuned.pth.tar"

    detector = YoloDetector(detector_path)
    
    # Inizializzazione predefinita dei componenti
    tracker = None
    re_id_wrapper = None
    jersey_classifier = None
    slot_manager = None
    roi_filter = RoiFilter(video_path)
    
    # 1. Baseline ByteTrack
    if pipeline_name == "baseline_bytetrack":
        tracker = PersonTrackerOnly(tracker_config="custom_bytetrack.yaml", pipeline_name=pipeline_name)
        
    # 1b. ByteTrack + Slot Manager (Distanza)
    elif pipeline_name == "bytetrack_slot_dist":
        tracker = PersonTrackerOnly(tracker_config="custom_bytetrack.yaml", pipeline_name=pipeline_name)
        slot_manager = DistanceSlotManager(num_slots=12)
        
    # 2. Baseline BoTSORT (Pre-trained)
    elif pipeline_name == "baseline_botsort":
        tracker = PersonTrackerOnly(tracker_config="custom_botsort.yaml", pipeline_name=pipeline_name)
        
    # 2b. Baseline DeepOCSORT (Pre-trained)
    elif pipeline_name == "baseline_deepocsort":
        tracker = PersonTrackerOnly(tracker_config="custom_deepocsort.yaml", pipeline_name=pipeline_name)
        
    # 3. BoTSORT / DeepOCSORT + MobileCLIP
    elif pipeline_name == "botsort_mobileclip":
        tracker = PersonTrackerOnly(tracker_config="custom_botsort.yaml", pipeline_name=pipeline_name)
        jersey_classifier = JerseyColorClassifier()
    elif pipeline_name == "deepocsort_mobileclip":
        tracker = PersonTrackerOnly(tracker_config="custom_deepocsort.yaml", pipeline_name=pipeline_name)
        jersey_classifier = JerseyColorClassifier()
        
    # 4. BoTSORT / DeepOCSORT + My Re-ID
    elif pipeline_name == "botsort_my_reid":
        tracker = PersonTrackerOnly(tracker_config="custom_botsort.yaml", pipeline_name=pipeline_name)
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
    elif pipeline_name == "deepocsort_my_reid":
        tracker = PersonTrackerOnly(tracker_config="custom_deepocsort.yaml", pipeline_name=pipeline_name)
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        
    # 5. BoTSORT / DeepOCSORT + My Re-ID + FixedSlot (Distanza)
    elif pipeline_name == "botsort_reid_slot_dist":
        tracker = PersonTrackerOnly(tracker_config="custom_botsort.yaml", pipeline_name=pipeline_name)
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        slot_manager = DistanceSlotManager(num_slots=12)
    elif pipeline_name == "deepocsort_reid_slot_dist":
        tracker = PersonTrackerOnly(tracker_config="custom_deepocsort.yaml", pipeline_name=pipeline_name)
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        slot_manager = DistanceSlotManager(num_slots=12)

    # 6. BoTSORT + My Re-ID + FixedSlot (Distanza + OSNET)
    elif pipeline_name == "botsort_reid_slot_dist_osnet":
        tracker = PersonTrackerOnly(tracker_config="custom_botsort.yaml", pipeline_name=pipeline_name)
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        slot_manager = DistanceOSNETSlotManager(num_slots=12)

    # 7. BoTSORT + My Re-ID + FixedSlot (Distanza + Team)
    elif pipeline_name == "botsort_reid_slot_dist_team":
        tracker = PersonTrackerOnly(tracker_config="custom_botsort.yaml", pipeline_name=pipeline_name)
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        slot_manager = DistanceTeamSlotManager(num_slots=12)

    # 8. BoTSORT + My Re-ID + FixedSlot (Full Features)
    elif pipeline_name == "botsort_reid_slot_full":
        tracker = PersonTrackerOnly(tracker_config="custom_botsort.yaml", pipeline_name=pipeline_name)
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        slot_manager = FullFeatureSlotManager(num_slots=12)
        
    else:
        # Fallback di sicurezza
        tracker = PersonTrackerOnly(tracker_config="custom_botsort.yaml", pipeline_name=pipeline_name)
        
    return detector, tracker, re_id_wrapper, jersey_classifier, slot_manager, roi_filter


class PlayerTrackingOrchestrator:
    def __init__(self, pipeline: str, view_name: str, show_team: bool, show_slot_raw: bool, warmup_steps: int, interval: int):
        self.pipeline = pipeline
        self.view_name = view_name
        self.show_team = show_team
        self.show_slot_raw = show_slot_raw
        self.warmup_steps = warmup_steps
        self.interval = interval

    def run(self, video_path: str, output_video_path: str, no_display: bool = False) -> None:
        clip_name = video_path.split(os.sep)[-2]
        sequence_name = os.path.splitext(os.path.basename(video_path))[0]
        
        # Inizializzazione Video e Componenti
        processor = VideoProcessor(video_path, show_window=not no_display)
        unique_buffer_dir = os.path.join("tmp_output", "frame_buffer", f"{self.view_name}")
        buffer = VideoBuffer(output_video_path, fps=25, buffer_dir=unique_buffer_dir)
        trajectory_manager = TrajectoryManager(max_trail_len=100)
        exporter = MOTChallengeResultExporter()
        cluster_colors = {0: (0, 0, 255), 1: (255, 255, 255), 2: (255, 0, 0)}
        
        # Inizializzazione dello Smoother per i punti proiettati sulla mappa omografica
        point_smoother = TrackPointSmoother(max_history=10, max_jump_distance=25.0, alpha=0.4)
        
        detector, tracker, re_id_wrapper, jersey_classifier, slot_manager, roi_filter = setup_components(self.pipeline, video_path)
        
        # Inizializzazione della classe HomographyMap e caricamento tramite metodo nativo
        h_mapper = HomographyMap()
        view_type = sequence_name.lower()
        
        try:
            h_mapper.load_homography_matrices("homography_matrices.json")
        except FileNotFoundError:
            print(f"[{self.view_name.upper()}] Attenzione: File delle matrici di omografia non trovato.")
            h_mapper.homographies = {}

        # Caricamento immagine pulita del campo dall'alto
        court_bg_path = "./court.jpg"
        court_template = cv2.imread(court_bg_path) if os.path.exists(court_bg_path) else None

        # Inizializzazione classificatore di maglia con memoria
        if jersey_classifier is None:
            base_jc = JerseyColorClassifier(device="cuda" if torch.cuda.is_available() else "cpu")
            memory_jc = JerseyColorClassifierWithMemory(base_jc, memory_len=5, interval=self.interval, warmup_steps=self.warmup_steps)
        else:
            memory_jc = JerseyColorClassifierWithMemory(jersey_classifier, memory_len=5, interval=self.interval, warmup_steps=self.warmup_steps)

        if slot_manager is not None:
            slot_manager.verbose_reassoc = self.show_slot_raw
        
        total_frames = int(processor.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[{self.view_name.upper()}] Avvio orchestrazione tracking giocatori ({self.pipeline})...")

        with tqdm(total=total_frames, desc=f"[{self.view_name.upper()}] Pipeline: {self.pipeline}", unit="fr") as pbar:
            for idx, frame in processor:
     
                detections = detector.detect(frame)
                valid_detections = roi_filter.filter(detections)
                
                # Estrazione feature condizionale (solo se i wrapper sono attivi)
                osnet_feats = re_id_wrapper.extract_embeddings(frame, valid_detections) if re_id_wrapper else None
                team_feats = jersey_classifier.extract_embeddings_and_crops(frame, valid_detections)[0] if jersey_classifier else None
                
                # Selezione delle feature da passare al tracker
                active_feats = osnet_feats if osnet_feats is not None else team_feats
                
                tracks = tracker.track(frame, valid_detections, active_feats)

                raw_current_track_ids = [t.track_id for t in tracks]
                
                # Estrazione unificata degli stati delegata interamente al tracker
                native_track_states = (
                    tracker.get_all_track_states(include_lost=True)
                    if hasattr(tracker, "get_all_track_states")
                    else tracker.get_track_native_states(include_lost=True) if hasattr(tracker, "get_track_native_states")
                    else {}
                )
                
                # --- FASE 2: Slot Management ---
                if slot_manager is not None:
                    preds = tracker.get_track_predictions(raw_current_track_ids) if hasattr(tracker, "get_track_predictions") else {}
                    
                    final_tracks = slot_manager.update(
                        tracks, preds, 
                        osnet_embeddings={t.track_id: osnet_feats[i] for i, t in enumerate(tracks)} if osnet_feats is not None else None,
                        team_embeddings={t.track_id: team_feats[i] for i, t in enumerate(tracks)} if team_feats is not None else None
                    )
                else:
                    final_tracks = tracks
                
                # --- FASE 3: Output & Mappatura Omografia ---
                trails = trajectory_manager.update(final_tracks, idx)

                exporter.add_tracks(idx, final_tracks, h_mapper=h_mapper, view_type=view_type)

                integrity_map = None
                if self.show_slot_raw and slot_manager is not None:
                    integrity_map = {s.slot_id: s.current_track_id for s in slot_manager.slots if s.is_active}

                team_ids = memory_jc.classify_tracks(frame, final_tracks, integrity_map=integrity_map) if self.show_team else None
                
                # Disegno sul frame principale
                drawer = FrameDrawer(frame)
                if self.show_team:
                    drawer.draw_clusters(final_tracks, team_ids, cluster_colors, alpha=0.4)
                
                show_reassoc_banner = False
                if self.show_slot_raw and slot_manager is not None and getattr(slot_manager, 'last_reassociation', False):
                    show_reassoc_banner = True

                drawer.draw_roi(roi_filter._get_mask_by_name(video_path), color=(255, 0, 0), thickness=2)
                drawer.draw_tracking_trail(trails)
                drawer.draw_boxes(final_tracks, slot_mapping=integrity_map if self.show_slot_raw else None,
                                  show_slot_raw=self.show_slot_raw, show_reassoc=show_reassoc_banner)
                
                # --- CREAZIONE VISTA AFFIANCATA (MAPPA HOMOGRAPHY) ---
                combined_frame = drawer.get_combined_view(
                    court_template, h_mapper, view_type, slot_manager, 
                    native_track_states, final_tracks, point_smoother
                )

                buffer.add_frame(combined_frame)
                
                if not processor.display(combined_frame): 
                    break
                pbar.update(1)
                
        processor.close() 
        buffer.save()
        exporter.save(clip_name, sequence_name, self.pipeline)
        print(f"[{self.view_name.upper()}] Elaborazione completata. Video salvato in: {output_video_path}")


def process_single_view(view_name: str, clip_name: str, tracking_dir_name: str, args) -> None:
    """Funzione worker per processare una singola vista in parallelo."""
    try:
        print(f"\n--- [Avvio] Player Tracking: {tracking_dir_name} | Vista: {view_name} | Clip: {clip_name} ---")
        
        _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
        _PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../.."))

        video_path = os.path.join(_PROJECT_ROOT, "dataset", tracking_dir_name, clip_name + ".mp4")
        
        tmp_video_dir = os.path.join("tmp_output", tracking_dir_name)
        os.makedirs(tmp_video_dir, exist_ok=True)
        output_video_path = os.path.join(tmp_video_dir, f"{clip_name}_{view_name}_{args.pipeline}_result.mp4")

        orchestrator = PlayerTrackingOrchestrator(
            pipeline=args.pipeline,
            view_name=view_name,
            show_team=args.show_team,
            show_slot_raw=args.show_slot_raw,
            warmup_steps=args.warmup_steps,
            interval=args.interval
        )
        
        orchestrator.run(
            video_path=video_path,
            output_video_path=output_video_path,
            no_display=args.no_display
        )
        print(f"--- [Completato] Vista: {view_name} ---")
    except Exception as e:
        print(f"❌ Errore durante l'elaborazione della vista {view_name}: {e}")
        raise e


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Player tracking orchestration test")
    parser.add_argument("--tracking", type=str, default="tracking_02",
                        help="Tracking folder name to process (e.g., tracking_01, tracking_02)")
    parser.add_argument("--view", choices=["frontal", "left", "right"], default=None,
                        help="Camera view to process (default: all views)")
    parser.add_argument("--pipeline", type=str, default="baseline_bytetrack", help="Nome della pipeline da eseguire")
    parser.add_argument("--show-team", action="store_true", help="Abilita visualizzazione team")
    parser.add_argument("--no-display", action="store_true", help="Disabilita visualizzazione grafica live")
    parser.add_argument("--show-slot-raw", action="store_true", help="Mostra ID raw insieme agli slot e annota le reassociazioni")
    parser.add_argument("--warmup-steps", type=int, default=3, help="Numero di step consecutivi di warmup per ogni ID")
    parser.add_argument("--interval", type=int, default=5, help="Intervallo di campionamento in steady-state")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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

    # Condizione per esecuzione sequenziale o parallela basata su display e numero di viste
    run_sequentially = (len(views_to_process) == 1) or (not args.no_display)

    if run_sequentially:
        reason = "vista singola" if len(views_to_process) == 1 else "modalità display attiva (--no-display non impostato)"
        print(f"▶️ Esecuzione sequenziale ({reason}) per il tracking: {tracking_dir_name}")
        for view_name, clip_name in views_to_process.items():
            process_single_view(view_name, clip_name, tracking_dir_name, args)
    else:
        print(f"🚀 Avvio elaborazione parallela di {len(views_to_process)} viste per il tracking: {tracking_dir_name}")
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(process_single_view, view_name, clip_name, tracking_dir_name, args)
                for view_name, clip_name in views_to_process.items()
            ]
            for future in futures:
                future.result()
        print(f"✨ Elaborazione parallela completata per tutte le viste del tracking {tracking_dir_name}.")


if __name__ == "__main__":
    main()