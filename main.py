import os
import cv2
from tqdm import tqdm

# Import moduli custom
from video_utils import VideoProcessor, VideoBuffer
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from trajectory_manager import TrajectoryManager
from baseline_tracker import YoloPersonTracker
from evaluation_utils import ResultExporter
from person_detection import YoloPersonDetector, RoiFilter
from re_id_wrapper import ReIDWrapper
from jersey_color_classifier import JerseyColorClassifier
from fixed_slot_manager import (DistanceSlotManager, DistanceOSNETSlotManager, 
                                DistanceTeamSlotManager, FullFeatureSlotManager)
from person_tracker_only import PersonTrackerOnly

def setup_components(pipeline_name, video_path):
    """Inizializza i componenti specifici in base alla pipeline scelta."""
    detector = YoloPersonDetector("./models/best_persons.pt")
    tracker = PersonTrackerOnly(tracker_config="custom_deepocsort.yaml")
    re_id_wrapper = None
    jersey_classifier = None
    slot_manager = None
    roi_filter = RoiFilter(video_path)
    
    # 1. Baseline ByteTrack
    if pipeline_name == "baseline_bytetrack":
        tracker = YoloPersonTracker("./models/best_persons.pt", tracker_type="bytetrack")
        
    # 2. Baseline BoTSORT (Pre-trained)
    elif pipeline_name == "baseline_botsort":
        tracker = YoloPersonTracker("./models/best_persons.pt", tracker_type="botsort")
        
    # 3. BoTSORT + MobileCLIP
    elif pipeline_name == "botsort_mobileclip":
        jersey_classifier = JerseyColorClassifier()
        
    # 4. BoTSORT + My Re-ID
    elif pipeline_name == "botsort_my_reid" or pipeline_name == "deepocsort_my_reid":
        re_id_wrapper = ReIDWrapper(weights_path="./models/osnet_finetuned.pth.tar")
        
    # 5. BoTSORT + My Re-ID + FixedSlot (Distanza)
    elif pipeline_name == "botsort_reid_slot_dist" or pipeline_name == "deepocsort_reid_slot_dist":
        re_id_wrapper = ReIDWrapper(weights_path="./models/osnet_finetuned.pth.tar")
        slot_manager = DistanceSlotManager(num_slots=12)

    # 6. BoTSORT + My Re-ID + FixedSlot (Distanza + OSNET)
    elif pipeline_name == "botsort_reid_slot_dist_osnet":
        re_id_wrapper = ReIDWrapper(weights_path="./models/osnet_finetuned.pth.tar")
        slot_manager = DistanceOSNETSlotManager(num_slots=12)

    # 7. BoTSORT + My Re-ID + FixedSlot (Distanza + Team)
    elif pipeline_name == "botsort_reid_slot_dist_team":
        re_id_wrapper = ReIDWrapper(weights_path="./models/osnet_finetuned.pth.tar")
        slot_manager = DistanceTeamSlotManager(num_slots=12)

    # 8. BoTSORT + My Re-ID + FixedSlot (Full Features)
    elif pipeline_name == "botsort_reid_slot_full":
        re_id_wrapper = ReIDWrapper(weights_path="./models/osnet_finetuned.pth.tar")
        slot_manager = FullFeatureSlotManager(num_slots=12)
        
    return detector, tracker, re_id_wrapper, jersey_classifier, slot_manager, roi_filter

def main(pipeline="botsort_my_reid", no_display=False, video_path="./dataset/tracking_02/out13.mp4"):
    # Parsing percorsi
    clip_name = video_path.split(os.sep)[-2]
    sequence_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Inizializzazione
    processor = VideoProcessor(video_path, show_window=not no_display)
    buffer = VideoBuffer(f"./tmp_output/{clip_name}_{sequence_name}_{pipeline}_result.mp4")
    trajectory_manager = TrajectoryManager(max_trail_len=100)
    exporter = ResultExporter()
    
    detector, tracker, re_id_wrapper, jersey_classifier, slot_manager, roi_filter = setup_components(pipeline, video_path)
    
    total_frames = int(processor.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    with tqdm(total=total_frames, desc=f"Pipeline: {pipeline}", unit="fr") as pbar:
        for idx, frame in processor:
            
            # --- FASE 1: Detection & Tracking ---
            if pipeline == "baseline_bytetrack" or pipeline == "baseline_botsort":
                tracks = tracker.track(frame)
            else:
                detections = detector.detect(frame)
                valid_detections = roi_filter.filter(detections)
                
                # Estrazione Feature Condizionale
                osnet_feats = re_id_wrapper.extract_embeddings(frame, valid_detections) if re_id_wrapper else None
                team_feats = jersey_classifier.extract_embeddings_and_crops(frame, valid_detections)[0] if jersey_classifier else None
                
                tracks = tracker.track(frame, valid_detections, osnet_feats if osnet_feats is not None else team_feats)
            
            # --- FASE 2: Slot Management (se attivo) ---
            if slot_manager is not None:
                valid_ids = [t.track_id for t in tracks]
                preds = tracker.get_track_predictions(valid_ids)
                
                # Aggiornamento Slot
                final_tracks = slot_manager.update(
                    tracks, preds, 
                    osnet_embeddings={t.track_id: osnet_feats[i] for i, t in enumerate(tracks)} if osnet_feats is not None else None,
                    team_embeddings={t.track_id: team_feats[i] for i, t in enumerate(tracks)} if team_feats is not None else None
                )
            else:
                final_tracks = roi_filter.filter(tracks) if pipeline != "baseline_bytetrack" and pipeline != "baseline_botsort" else tracks

            # --- FASE 3: Output ---
            trails = trajectory_manager.update(final_tracks, idx)
            exporter.add_tracks(idx, final_tracks)
            
            drawer = FrameDrawer(frame)
            drawer.draw_boxes(final_tracks)
            drawer.draw_tracking_trail(trails)
            
            drawn_frame = drawer.get_frame()
            buffer.add_frame(drawn_frame)
            
            if not processor.display(drawn_frame): break
            pbar.update(1)
            
    processor.close() 
    buffer.save()
    exporter.save(clip_name, sequence_name, pipeline)

if __name__ == "__main__":
    # main(pipeline="baseline_bytetrack", no_display=True)
    main(pipeline="deepocsort_reid_slot_dist", no_display=True)
    # main(pipeline="botsort_mobileclip", no_display=True)
    # main(pipeline="botsort_my_reid", no_display=True)
    # main(pipeline="botsort_reid_slot_dist", no_display=True)
    # main(pipeline="botsort_reid_slot_dist_osnet", no_display=True)
    # main(pipeline="botsort_reid_slot_dist_team", no_display=True)
    # main(pipeline="botsort_reid_slot_full", no_display=True)