import argparse
import os
from collections import defaultdict
from typing import List
from types import SimpleNamespace
from typing import List, Dict, Tuple

import cv2
import numpy as np
import torch
import torchreid
import yaml
from tqdm import tqdm
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.engine.results import Boxes

from trajectory_manager import TrajectoryManager
from evaluation_utils import ResultExporter
from person_detection import RoiFilter
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from video_utils import VideoProcessor, VideoBuffer
from re_id_wrapper import ReIDWrapper
from person_detection import YoloPersonDetector
from ultralytics.trackers import DeepOCSORT

class PersonTrackerOnly:
    class _CustomEncoder:
        """Encoder fittizio interno per ritornare direttamente le feature pre-calcolate."""
        def __call__(self, img, bboxes=None):
            # In BOTSORT, quando le feature sono fornite, il secondo argomento (img) 
            # passato all'encoder è in realtà l'array numpy delle feature tagliate.
            return img

    def __init__(
        self, 
        # tracker_config: str = "custom_botsort.yaml", 
        tracker_config: str = "custom_botsort.yaml",
        person_class_id: int = 1
    ):
        self.person_class_id = person_class_id

        # Inizializzazione Tracker (BOTSORT o DeepOCSORT) in base a tracker_type nel file yaml
        with open(tracker_config, 'r') as f:
            config_dict = yaml.safe_load(f)

        tracker_type = config_dict.get("tracker_type", "botsort")
        if tracker_type in ("deep_ocsort", "deepocsort"):
            self.tracker = DeepOCSORT(args=SimpleNamespace(**config_dict))
        else:
            self.tracker = BOTSORT(args=SimpleNamespace(**config_dict))
        # Istanziamo l'encoder usando la classe interna
        self.tracker.encoder = self._CustomEncoder()

    def track(
        self, 
        frame: np.ndarray, 
        detections: List['BoundingBoxDetection'], 
        feats: np.ndarray = None
    ) -> List['BoundingBoxTracking']:
        """
        Riceve le detection calcolate esternamente e aggiorna lo stato interno del tracker.
        
        Returns:
            List[BoundingBoxTracking]: La lista delle tracce attive nel frame corrente.
        """
        frame_height, frame_width = frame.shape[:2]
        
        if feats is None:
            feats = np.empty((0, 512), dtype=np.float32)
            
        if len(detections) == 0:
            combined_data = np.empty((0, 6), dtype=np.float32)
        else:
            boxes_xyxy = np.array([[d.x1, d.y1, d.x2, d.y2] for d in detections], dtype=np.float32)
            scores = np.array([d.confidence for d in detections], dtype=np.float32)
            classes = np.array([d.class_id for d in detections], dtype=np.float32)
            combined_data = np.hstack([boxes_xyxy, scores[:, None], classes[:, None]])
        
        fake_boxes = Boxes(boxes=combined_data, orig_shape=(frame_height, frame_width))
        
        # Aggiorna lo stato del tracker di base
        tracks = self.tracker.update(fake_boxes, frame, feats=feats)
        
        # Filtra e converte nel formato finale
        tracked_boxes = [
            BoundingBoxTracking.from_tracker(t, frame_width, frame_height)
            for t in tracks if int(t[6]) == self.person_class_id
        ]
                
        return tracked_boxes

    def get_track_predictions(self, allowed_ids: List[int]) -> Dict[int, Tuple[float, float]]:
        """
        Recupera esclusivamente le predizioni spaziali del filtro di Kalman per gli ID forniti.
        
        Returns:
            Dict[int, Tuple[float, float]]: Dizionario {track_id: (pred_x, pred_y)}
        """
        predictions = {}
        allowed_ids_set = set(allowed_ids)
        
        for strack in self.tracker.tracked_stracks:
            if strack.track_id in allowed_ids_set:
                predictions[strack.track_id] = (float(strack.mean[0]), float(strack.mean[1]))
                
        return predictions

    def get_track_last_embeddings(
        self, 
        allowed_ids: List[int], 
        detections: List['BoundingBoxDetection'], 
        feats: np.ndarray
    ) -> Dict[int, np.ndarray]:
        """
        Risolve il mapping interno del tracker e recupera gli embedding di questo frame per gli ID forniti.
        
        Returns:
            Dict[int, np.ndarray]: Dizionario {track_id: embedding_osnet}
        """
        current_osnet_embs = {}
        
        if feats is None or len(feats) == 0:
            return current_osnet_embs

        allowed_ids_set = set(allowed_ids)
        
        for strack in self.tracker.tracked_stracks:
            if strack.track_id in allowed_ids_set:
                
                # Strategia A: Indice diretto memorizzato da Ultralytics
                if hasattr(strack, 'det_idx') and strack.det_idx is not None:
                    det_idx = int(strack.det_idx)
                    if det_idx < len(feats):
                        current_osnet_embs[strack.track_id] = feats[det_idx]
                        continue
                        
                # Strategia B: Feature d'aspetto caricata nell'oggetto traccia
                if hasattr(strack, 'curr_feat') and strack.curr_feat is not None:
                    current_osnet_embs[strack.track_id] = strack.curr_feat
                    continue
                
                # Strategia C: Fallback geometrico basato su IoU
                best_iou = 0.0
                best_idx = None
                s_tlbr = strack.xyxy if hasattr(strack, "xyxy") else getattr(strack, "tlbr", None)
                if s_tlbr is None:
                    continue
                for idx_det, det in enumerate(detections):
                    xA = max(s_tlbr[0], det.x1)
                    yA = max(s_tlbr[1], det.y1)
                    xB = min(s_tlbr[2], det.x2)
                    yB = min(s_tlbr[3], det.y2)
                    inter = max(0, xB - xA) * max(0, yB - yA)
                    if inter > 0:
                        area_s = (s_tlbr[2] - s_tlbr[0]) * (s_tlbr[3] - s_tlbr[1])
                        area_d = (det.x2 - det.x1) * (det.y2 - det.y1)
                        iou = inter / float(area_s + area_d - inter)
                        if iou > best_iou:
                            best_iou = iou
                            best_idx = idx_det
                
                if best_idx is not None and best_iou > 0.6:
                    current_osnet_embs[strack.track_id] = feats[best_idx]
                    
        return current_osnet_embs
    