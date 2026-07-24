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
from ultralytics.trackers.basetrack import TrackState
from ultralytics.engine.results import Boxes

from trajectory_manager import TrajectoryManager
from evaluation_utils import MOTChallengeResultExporter
from detection import RoiFilter
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from video_utils import VideoProcessor, VideoBuffer
from re_id_wrapper import ReIDWrapper
from detection import YoloDetector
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

    def _track_state_name(self, strack) -> str:
        state = getattr(strack, "state", None)
        if state == TrackState.Tracked:
            return "Tracked"
        if state == TrackState.Lost:
            return "Lost"
        if state == TrackState.New:
            return "New"
        if state == TrackState.Removed:
            return "Removed"
        return str(state)

    def _safe_track_geometry(self, strack) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float, float, float]]:
        """
        Estrae centro, piedi e bbox dalla geometria nativa del tracker.
        Per le tracce Lost questa geometria e' la predizione corrente del Kalman.
        """
        xyxy = getattr(strack, "xyxy", None)
        if xyxy is not None:
            x1, y1, x2, y2 = [float(v) for v in xyxy[:4]]
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            feet = (center[0], y2)
            return center, feet, (x1, y1, x2, y2)

        mean = getattr(strack, "mean", None)
        if mean is not None and len(mean) >= 4:
            cx, cy, w, h = [float(v) for v in mean[:4]]
            x1, y1 = cx - w / 2.0, cy - h / 2.0
            x2, y2 = cx + w / 2.0, cy + h / 2.0
            return (cx, cy), (cx, y2), (x1, y1, x2, y2)

        raise ValueError(f"Track {getattr(strack, 'track_id', '?')} has no usable Kalman geometry")

    def get_track_predictions(
        self,
        allowed_ids: List[int],
        point: str = "center",
        include_lost: bool = False,
    ) -> Dict[int, Tuple[float, float]]:
        """
        Recupera le predizioni spaziali del filtro di Kalman per gli ID forniti.
        `point="center"` mantiene il comportamento storico usato dallo slot manager.
        `point="feet"` restituisce il punto basso centrale della bbox predetta.
        
        Returns:
            Dict[int, Tuple[float, float]]: Dizionario {track_id: (pred_x, pred_y)}
        """
        predictions = {}
        allowed_ids_set = set(allowed_ids)
        
        track_pools = [getattr(self.tracker, "tracked_stracks", [])]
        if include_lost:
            track_pools.append(getattr(self.tracker, "lost_stracks", []))

        for strack in [s for pool in track_pools for s in pool]:
            if strack.track_id in allowed_ids_set:
                try:
                    center, feet, _ = self._safe_track_geometry(strack)
                except (TypeError, ValueError, IndexError):
                    continue
                predictions[strack.track_id] = feet if point == "feet" else center
                
        return predictions

    def get_track_native_states(self, allowed_ids: List[int] = None, include_lost: bool = True) -> Dict[int, dict]:
        """
        Snapshot sicuro dello stato nativo Ultralytics.
        Include opzionalmente le tracce Lost, cioe' quelle mantenute vive dalla sola predizione Kalman.
        """
        allowed_ids_set = set(allowed_ids) if allowed_ids is not None else None
        states = {}
        frame_id = getattr(self.tracker, "frame_id", None)
        track_pools = [getattr(self.tracker, "tracked_stracks", [])]
        if include_lost:
            track_pools.append(getattr(self.tracker, "lost_stracks", []))

        for strack in [s for pool in track_pools for s in pool]:
            track_id = int(getattr(strack, "track_id", -1))
            if track_id < 0 or (allowed_ids_set is not None and track_id not in allowed_ids_set):
                continue
            try:
                center, feet, bbox = self._safe_track_geometry(strack)
            except (TypeError, ValueError, IndexError):
                continue

            state = getattr(strack, "state", None)
            last_frame_id = getattr(strack, "frame_id", None)
            is_lost = state == TrackState.Lost
            is_stale_tracked = (
                state == TrackState.Tracked
                and frame_id is not None
                and last_frame_id is not None
                and last_frame_id < frame_id
            )
            states[track_id] = {
                "track_id": track_id,
                "center": center,
                "feet": feet,
                "bbox": bbox,
                "state": self._track_state_name(strack),
                "is_kalman_prediction": bool(is_lost or is_stale_tracked),
                "last_frame_id": last_frame_id,
            }

        return states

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
    
