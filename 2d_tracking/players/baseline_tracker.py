import numpy as np
from typing import Dict, List, Tuple
from ultralytics import YOLO  # Assicurati di aver installato: pip install ultralytics
from ultralytics.trackers.basetrack import TrackState
from utils import BoundingBoxTracking  # Assicurati che il path sia corretto

class YoloPersonTracker:
    def __init__(self, model_path: str, tracker_type: str = "bytetrack", conf_threshold: float = 0.15, iou_threshold: float = 0.7, imgsz: int = 1280):
        self.model = YOLO(model_path)
        self.person_class_id = 1
        if tracker_type.lower() == "bytetrack":
            self.tracker_config = "./custom_bytetrack.yaml"
        elif tracker_type.lower() == "deepocsort":
            self.tracker_config = "./custom_deepocsort.yaml"
        else:
            self.tracker_config = "./custom_botsort.yaml"

        self.conf = conf_threshold
        self.iou = iou_threshold
        self.imgsz = imgsz
        
        # MEMORIA INTERNA: Mantiene lo storico degli ID tracciati
        self.map_allowed_track_ids = set()

    def track(self, frame: np.ndarray) -> List[BoundingBoxTracking]:
        frame_height, frame_width = frame.shape[:2]
        
        results = self.model.track(
            frame, 
            persist=True, 
            tracker=self.tracker_config,
            conf=self.conf,          
            iou=self.iou,            
            imgsz=self.imgsz,        
            device='cpu',
            verbose=False
        )
        
        tracked_boxes = []
        current_frame_ids = []
        
        for r in results:
            if r.boxes is not None and r.boxes.id is not None:
                data = zip(r.boxes.xyxy.cpu().numpy(), 
                           r.boxes.conf.cpu().numpy(), 
                           r.boxes.cls.cpu().numpy(), 
                           r.boxes.id.cpu().numpy().astype(int))
                
                for box, conf, cls, tid in data:
                    if int(cls) == self.person_class_id:
                        t = [box[0], box[1], box[2], box[3], tid, conf, cls]
                        tracked_boxes.append(BoundingBoxTracking.from_tracker(t, frame_width, frame_height))
                        current_frame_ids.append(tid)
                    
        # AGGIORNAMENTO AUTOMATICO DELLO STORICO INTERNO
        self.map_allowed_track_ids.update(current_frame_ids)
        
        return tracked_boxes

    def get_all_track_states(self, include_lost: bool = True) -> Dict[int, dict]:
        """Metodo di alto livello che incapsula la logica degli stati nativi sfruttando la memoria interna."""
        if hasattr(self, "get_track_native_states"):
            return self.get_track_native_states(allowed_ids=list(self.map_allowed_track_ids), include_lost=include_lost)
        return {}

    def _iter_native_stracks(self, include_lost: bool = True):
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", []) if predictor is not None else []

        for native_tracker in trackers:
            for strack in getattr(native_tracker, "tracked_stracks", []):
                yield native_tracker, strack
            if include_lost:
                for strack in getattr(native_tracker, "lost_stracks", []):
                    yield native_tracker, strack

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
        Estrae centro, piedi e bbox dalla geometria nativa Ultralytics.
        Per le tracce Lost la bbox deriva dalla predizione corrente del Kalman.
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
        predictions = {}
        allowed_ids_set = set(allowed_ids)

        for _, strack in self._iter_native_stracks(include_lost=include_lost):
            track_id = int(getattr(strack, "track_id", -1))
            if track_id not in allowed_ids_set:
                continue
            if int(getattr(strack, "cls", self.person_class_id)) != self.person_class_id:
                continue
            try:
                center, feet, _ = self._safe_track_geometry(strack)
            except (TypeError, ValueError, IndexError):
                continue
            predictions[track_id] = feet if point == "feet" else center

        return predictions

    def get_track_native_states(self, allowed_ids: List[int] = None, include_lost: bool = True) -> Dict[int, dict]:
        allowed_ids_set = set(allowed_ids) if allowed_ids is not None else None
        states = {}

        for native_tracker, strack in self._iter_native_stracks(include_lost=include_lost):
            track_id = int(getattr(strack, "track_id", -1))
            if track_id < 0 or (allowed_ids_set is not None and track_id not in allowed_ids_set):
                continue
            if int(getattr(strack, "cls", self.person_class_id)) != self.person_class_id:
                continue

            try:
                center, feet, bbox = self._safe_track_geometry(strack)
            except (TypeError, ValueError, IndexError):
                continue

            frame_id = getattr(native_tracker, "frame_id", None)
            last_frame_id = getattr(strack, "frame_id", None)
            state = getattr(strack, "state", None)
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
