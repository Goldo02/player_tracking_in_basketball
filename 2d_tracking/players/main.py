import os
import cv2
import sys
import argparse
from tqdm import tqdm
import torch
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import moduli custom
from video_utils import VideoProcessor, VideoBuffer
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from trajectory_manager import TrajectoryManager
from baseline_tracker import YoloPersonTracker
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
    
    # Inizializzazione predefinita del tracker
    if "deepocsort" in pipeline_name:
        tracker = PersonTrackerOnly(tracker_config="custom_deepocsort.yaml")
    else:
        tracker = PersonTrackerOnly(tracker_config="custom_botsort.yaml")
        
    re_id_wrapper = None
    jersey_classifier = None
    slot_manager = None
    roi_filter = RoiFilter(video_path)
    
    # 1. Baseline ByteTrack
    if pipeline_name == "baseline_bytetrack":
        tracker = YoloPersonTracker(detector_path, tracker_type="bytetrack")
        
    # 2. Baseline BoTSORT (Pre-trained)
    elif pipeline_name == "baseline_botsort":
        tracker = YoloPersonTracker(detector_path, tracker_type="botsort")
        
    # 2b. Baseline DeepOCSORT (Pre-trained)
    elif pipeline_name == "baseline_deepocsort":
        tracker = YoloPersonTracker(detector_path, tracker_type="deepocsort")
        
    # 3. BoTSORT / DeepOCSORT + MobileCLIP
    elif pipeline_name in ["botsort_mobileclip", "deepocsort_mobileclip"]:
        jersey_classifier = JerseyColorClassifier()
        
    # 4. BoTSORT + My Re-ID
    elif pipeline_name in ["botsort_my_reid", "deepocsort_my_reid"]:
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        
    # 5. BoTSORT + My Re-ID + FixedSlot (Distanza)
    elif pipeline_name in ["botsort_reid_slot_dist", "deepocsort_reid_slot_dist"]:
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        slot_manager = DistanceSlotManager(num_slots=12)

    # 6. BoTSORT + My Re-ID + FixedSlot (Distanza + OSNET)
    elif pipeline_name == "botsort_reid_slot_dist_osnet":
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        slot_manager = DistanceOSNETSlotManager(num_slots=12)

    # 7. BoTSORT + My Re-ID + FixedSlot (Distanza + Team)
    elif pipeline_name == "botsort_reid_slot_dist_team":
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        slot_manager = DistanceTeamSlotManager(num_slots=12)

    # 8. BoTSORT + My Re-ID + FixedSlot (Full Features)
    elif pipeline_name == "botsort_reid_slot_full":
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        slot_manager = FullFeatureSlotManager(num_slots=12)
        
    return detector, tracker, re_id_wrapper, jersey_classifier, slot_manager, roi_filter

def main(pipeline="botsort_my_reid", no_display=False, show_team=False, show_slot_raw=False, video_path="../../dataset/tracking_02/out13.mp4", warmup_steps=3, interval=5):
    # Parsing percorsi
    clip_name = video_path.split(os.sep)[-2]
    sequence_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Inizializzazione Video e Componenti
    processor = VideoProcessor(video_path, show_window=not no_display)
    buffer = VideoBuffer(f"../../tmp_output/{clip_name}_{sequence_name}_{pipeline}_result.mp4")
    trajectory_manager = TrajectoryManager(max_trail_len=100)
    exporter = MOTChallengeResultExporter()
    cluster_colors = {0: (0, 0, 255), 1: (255, 255, 255), 2: (255, 0, 0)}
    
    detector, tracker, re_id_wrapper, jersey_classifier, slot_manager, roi_filter = setup_components(pipeline, video_path)
    
    # Inizializzazione della classe HomographyMap e caricamento tramite metodo nativo
    h_mapper = HomographyMap()
    view_type = sequence_name.lower()
    
    try:
        h_mapper.load_homography_matrices("homography_matrices.json")
    except FileNotFoundError:
        print("Attenzione: File delle matrici di omografia non trovato in tmp_output.")
        h_mapper.homographies = {}

    # Caricamento immagine pulita del campo dall'alto
    court_bg_path = "./court.jpg"
    court_template = cv2.imread(court_bg_path) if os.path.exists(court_bg_path) else None

    # Inizializzazione classificatore di maglia con memoria
    if jersey_classifier is None:
        base_jc = JerseyColorClassifier(device="cuda" if torch.cuda.is_available() else "cpu")
        memory_jc = JerseyColorClassifierWithMemory(base_jc, memory_len=5, interval=interval, warmup_steps=warmup_steps)
    else:
        memory_jc = JerseyColorClassifierWithMemory(jersey_classifier, memory_len=5, interval=interval, warmup_steps=warmup_steps)

    if slot_manager is not None:
        slot_manager.verbose_reassoc = show_slot_raw
    
    total_frames = int(processor.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    with tqdm(total=total_frames, desc=f"Pipeline: {pipeline}", unit="fr") as pbar:
        for idx, frame in processor:
 
            # --- FASE 1: Detection & Tracking ---
            if pipeline in ["baseline_bytetrack", "baseline_botsort", "baseline_deepocsort"]:
                tracks = tracker.track(frame)
                tracks = roi_filter.filter(tracks) 
            else:
                detections = detector.detect(frame)
                valid_detections = roi_filter.filter(detections)
                
                osnet_feats = re_id_wrapper.extract_embeddings(frame, valid_detections) if re_id_wrapper else None
                team_feats = jersey_classifier.extract_embeddings_and_crops(frame, valid_detections)[0] if jersey_classifier else None
                
                tracks = tracker.track(frame, valid_detections, osnet_feats if osnet_feats is not None else team_feats)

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
            if idx <= 1:
                exporter.add_tracks(idx, final_tracks)
                
            integrity_map = None
            if show_slot_raw and slot_manager is not None:
                integrity_map = {s.slot_id: s.current_track_id for s in slot_manager.slots if s.is_active}

            team_ids = memory_jc.classify_tracks(frame, final_tracks, integrity_map=integrity_map) if show_team else None
            
            # Disegno sul frame principale
            drawer = FrameDrawer(frame)
            if show_team:
                drawer.draw_clusters(final_tracks, team_ids, cluster_colors, alpha=0.4)
            
            show_reassoc_banner = False
            if show_slot_raw and slot_manager is not None and getattr(slot_manager, 'last_reassociation', False):
                show_reassoc_banner = True

            drawer.draw_roi(roi_filter._get_mask_by_name(video_path), color=(255, 0, 0), thickness=2)
            drawer.draw_tracking_trail(trails)
            drawer.draw_boxes(final_tracks, slot_mapping=integrity_map if show_slot_raw else None,
                              show_slot_raw=show_slot_raw, show_reassoc=show_reassoc_banner)
            
            drawn_frame = drawer.get_frame()

            # --- CREAZIONE VISTA AFFIANCATA (MAPPA HOMOGRAPHY) ---
            if court_template is not None and view_type in h_mapper.homographies:
                court_view = court_template.copy()

                raw_to_display_id = {}
                if slot_manager is not None:
                    raw_to_display_id = {
                        s.current_track_id: s.slot_id
                        for s in slot_manager.slots
                        if s.is_active and s.current_track_id is not None
                    }

                map_points_data = []
                if native_track_states:
                    for raw_track_id, state in native_track_states.items():
                        if slot_manager is not None and raw_track_id not in raw_to_display_id:
                            continue
                        foot_x, foot_y = state["feet"]
                        map_points_data.append({
                            "track_id": raw_to_display_id.get(raw_track_id, raw_track_id),
                            "feet": [float(foot_x), float(foot_y)],
                            "is_predicted": state["is_kalman_prediction"],
                        })
                else:
                    map_points_data = [
                        {
                            "track_id": t.track_id,
                            "feet": [float(t.feet[0]), float(t.feet[1])],
                            "is_predicted": False,
                        }
                        for t in final_tracks
                    ]

                if map_points_data:
                    coords_list = [p["feet"] for p in map_points_data]
                    try:
                        projected_coords = h_mapper.map_unrectified_points_into_2d_real_world_plane(view_type, coords_list)
                        
                        for point_info, proj_pt in zip(map_points_data, projected_coords):
                            cx, cy = int(proj_pt[0]), int(proj_pt[1])
                            
                            if point_info["is_predicted"]:
                                cv2.circle(court_view, (cx, cy), 6, (0, 0, 255), 1)
                                cv2.circle(court_view, (cx, cy), 2, (0, 0, 255), -1)
                                cv2.putText(court_view, f"{point_info['track_id']}*", (cx + 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                            else:
                                cv2.circle(court_view, (cx, cy), 6, (0, 0, 255), -1)
                                cv2.putText(court_view, str(point_info['track_id']), (cx + 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    except Exception as e:
                        print(f"Errore durante la proiezione dei punti sulla mappa: {e}")
                        
                h_f, w_f = drawn_frame.shape[:2]
                h_c, w_c = court_view.shape[:2]
                
                target_height = int(h_f * 0.55)
                scale_factor = target_height / h_c
                target_width = int(w_c * scale_factor)
                
                court_resized = cv2.resize(court_view, (target_width, target_height), interpolation=cv2.INTER_AREA)
                
                padded_court = np.zeros((h_f, target_width, 3), dtype=np.uint8)
                padded_court[0:target_height, 0:target_width] = court_resized
                
                combined_frame = np.hstack((drawn_frame, padded_court))
            else:
                combined_frame = drawn_frame

            buffer.add_frame(combined_frame)
            
            if not processor.display(combined_frame): 
                break
            pbar.update(1)
            
    processor.close() 
    buffer.save()
    exporter.save(clip_name, sequence_name, pipeline)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", type=str, default="baseline_bytetrack", help="Nome della pipeline da eseguire")
    parser.add_argument("--show-team", action="store_true", help="Abilita visualizzazione team")
    parser.add_argument("--no-display", action="store_true", help="Disabilita visualizzazione grafica live")
    parser.add_argument("--show-slot-raw", action="store_true", help="Mostra ID raw insieme agli slot e annota le reassociazioni")
    parser.add_argument("--warmup-steps", type=int, default=3, help="Numero di step consecutivi di warmup per ogni ID")
    parser.add_argument("--interval", type=int, default=5, help="Intervallo di campionamento in steady-state")
    parser.add_argument("--video-path", type=str, default="../../dataset/tracking_02/out13.mp4", help="Percorso del video da processare")
    args = parser.parse_args()
    
    main(
        pipeline=args.pipeline,
        no_display=args.no_display,
        show_team=args.show_team,
        show_slot_raw=args.show_slot_raw,
        video_path=args.video_path,
        warmup_steps=args.warmup_steps,
        interval=args.interval
    )