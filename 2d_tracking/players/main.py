import os
import cv2
import sys
import argparse
from tqdm import tqdm
import torch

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

def setup_components(pipeline_name, video_path):
    """Inizializza i componenti specifici in base alla pipeline scelta."""
    detector_path = "../../models/yolo_persons_detector.pt"
    re_id_path = "../../models/osnet_finetuned.pth.tar"

    detector = YoloDetector(detector_path)
    
    # Inizializza il tracker di default (BoTSORT o DeepOCSORT) in base al prefisso della pipeline scelta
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
    elif pipeline_name == "botsort_mobileclip" or pipeline_name == "deepocsort_mobileclip":
        jersey_classifier = JerseyColorClassifier()
        
    # 4. BoTSORT + My Re-ID
    elif pipeline_name == "botsort_my_reid" or pipeline_name == "deepocsort_my_reid":
        re_id_wrapper = ReIDWrapper(weights_path=re_id_path)
        
    # 5. BoTSORT + My Re-ID + FixedSlot (Distanza)
    elif pipeline_name == "botsort_reid_slot_dist" or pipeline_name == "deepocsort_reid_slot_dist":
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

def load_camera_calibration(video_path):
    """Carica i parametri di calibrazione corretti in base al video."""
    basename = os.path.basename(video_path)
    match = re.search(r'out(\d+)\.mp4', basename)
    if match:
        cam_index = match.group(1)
        calib_path = os.path.join("../../camera_data", f"cam_{cam_index}", "calib", "camera_calib_real.json")
        if not os.path.exists(calib_path):
            calib_path = os.path.join("../../camera_data", f"cam_{cam_index}", "calib", "camera_calib.json")
    else:
        return None, None, None
        
    if os.path.exists(calib_path):
        with open(calib_path, 'r') as f:
            calib = json.load(f)
        mtx = np.array(calib["mtx"], dtype=np.float32)
        dist = np.array(calib["dist"], dtype=np.float32)
        return mtx, dist, cam_index
    return None, None, None

def load_homography_matrix():
    """Carica la matrice di omografia salvata in precedenza."""
    h_path = "./tmp_output/homography_matrix.json"
    if os.path.exists(h_path):
        with open(h_path, 'r') as f:
            data = json.load(f)
        return np.array(data["homography_matrix"], dtype=np.float32)
    return None

def main(pipeline="botsort_my_reid", no_display=False, show_team=False, show_slot_raw=False, video_path="../../dataset/tracking_02/out13.mp4", warmup_steps=3, interval=5):
    # Parsing percorsi
    clip_name = video_path.split(os.sep)[-2]
    sequence_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Inizializzazione Video e Componenti
    processor = VideoProcessor(video_path, show_window=not no_display)
    buffer = VideoBuffer(f"./tmp_output/{clip_name}_{sequence_name}_{pipeline}_result.mp4")
    trajectory_manager = TrajectoryManager(max_trail_len=100)
    exporter = MOTChallengeResultExporter()
    cluster_colors = {0: (0, 0, 255), 1: (255, 255, 255), 2: (255, 0, 0)}
    
    detector, tracker, re_id_wrapper, jersey_classifier, slot_manager, roi_filter = setup_components(pipeline, video_path)
    
    # Caricamento calibrazione camera e mappa di undistortion
    mtx, dist, cam_index = load_camera_calibration(video_path)
    width = int(processor.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(processor.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    map_x, map_y = None, None
    if mtx is not None:
        map_x, map_y = cv2.initUndistortRectifyMap(mtx, dist, None, mtx, (width, height), cv2.CV_32FC1)

    # Caricamento Matrice di Omografia
    H_matrix = load_homography_matrix()
    
    # Caricamento immagine pulita del campo dall'alto per la visualizzazione della mappa
    court_bg_path = "court.jpg"  # Assicurati che l'immagine pulita/mappa sia in questa posizione
    court_template = cv2.imread(court_bg_path) if os.path.exists(court_bg_path) else None

    # Inizializziamo il classificatore di maglia con memoria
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
            
            # --- FASE 2: Slot Management ---
            if slot_manager is not None:
                valid_ids = [t.track_id for t in tracks]
                preds = tracker.get_track_predictions(valid_ids)
                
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
            if court_template is not None and H_matrix is not None:
                court_view = court_template.copy()
                
                for t in final_tracks:
                    # Prendi il punto di contatto a terra del player/palla (es. centro-basso della bbox)
                    bbox = t.tlbr  # [ymin, xmin, ymax, xmax] o formato simile del tracker
                    x_center = (bbox[0] + bbox[2]) / 2.0 # nota: adatta in base a come è strutturato t.tlbr o t.box
                    # Solitamente usiamo il bordo inferiore centrale della box per i piedi: [x_center, ymax]
                    foot_point = np.array([[[(bbox[1] + bbox[3])/2.0, bbox[2]]]], dtype=np.float32)
                    
                    # 1. Rettifica il punto se abbiamo la mappa di undistortion
                    if map_x is not None and map_y is not None:
                        # OpenCV remap lavora su immagini intere, per un singolo punto usiamo cv2.undistortPoints
                        pt_reshaped = np.array([[[(bbox[1] + bbox[3])/2.0, bbox[2]]]], dtype=np.float32)
                        rect_pt = cv2.undistortPoints(pt_reshaped, mtx, dist, None, mtx)
                        source_pt = rect_pt
                    else:
                        source_pt = foot_point

                    # 2. Applica Omografia per mappare sulla court map
                    projected_pt = cv2.perspectiveTransform(source_pt, H_matrix)
                    cx, cy = int(projected_pt[0][0][0]), int(projected_pt[0][0][1])
                    
                    # Disegna il puntino sulla mappa dall'alto
                    cv2.circle(court_view, (cx, cy), 6, (0, 0, 255), -1)
                    cv2.putText(court_view, str(t.track_id), (cx + 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                # Ridimensiona la mappa per affiancarla verticalmente o orizzontalmente al frame principale
                # Supponendo di volerla alta quanto il frame principale:
                h_f, w_f = drawn_frame.shape[:2]
                court_resized = cv2.resize(court_view, (int(w_f * (court_view.shape[1]/court_view.shape[0])), h_f))
                
                # Unisci fianco a fianco
                combined_frame = np.hstack((drawn_frame, court_resized))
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
    parser.add_argument("--show-team", action="store_true", help="Abilita visualizzazione team")
    parser.add_argument("--no-display", action="store_true", help="Disabilita visualizzazione grafica live")
    parser.add_argument("--show-slot-raw", action="store_true", help="Mostra ID raw insieme agli slot e annota le reassociazioni")
    parser.add_argument("--warmup-steps", type=int, default=3, help="Numero di step consecutivi di warmup per ogni ID")
    parser.add_argument("--interval", type=int, default=5, help="Intervallo di campionamento in steady-state")
    args = parser.parse_args()
    
    # Esempio di chiamata con i parametri di funzione predefiniti
    main(
        pipeline="baseline_bytetrack",
        no_display=args.no_display,
        show_team=args.show_team,
        show_slot_raw=args.show_slot_raw,
        warmup_steps=args.warmup_steps,
        interval=args.interval
    )