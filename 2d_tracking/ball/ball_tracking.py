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
from ball_kalman_tracker import BallKalmanTracker
from detection_memory import DetectionMemory
from gating import Gating
from semantic_filter import SemanticFilter
from ball_color_filter import BallColorFilter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../players')))

from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer

@dataclass
class TrackedBall:
    source: str
    missed_frames: int
    predicted_center: Optional[Tuple[float, float]]
    search_radius: float = 0.0
    detection: Optional[BoundingBoxDetection] = None
    candidate_distances: List[Tuple[BoundingBoxDetection, float]] = field(default_factory=list)

    @property
    def center(self) -> Tuple[float, float]:
        return self.detection.center if self.detection is not None else self.predicted_center

    def to_box(self, default_size: float = 20.0) -> Tuple[float, float, float, float]:
        """Estrae (x, y, w, h) dalla detection o stima una box attorno al centro."""
        if self.detection is not None:
            w = self.detection.x2 - self.detection.x1
            h = self.detection.y2 - self.detection.y1
            return self.detection.x1, self.detection.y1, w, h
        elif self.predicted_center is not None:
            cx, cy = self.predicted_center
            return cx - (default_size / 2), cy - (default_size / 2), default_size, default_size
        return 0.0, 0.0, 0.0, 0.0

@dataclass
class BallTrackingConfig:
    camera_name: str = "frontal"
    fps: float = 25.0
    min_detection_score: float = 0.10
    match_distance: float = 50.0
    match_distance_growth: float = 65.0
    max_search_radius: float = 400.0
    bootstrap_max_distance: float = 30.0
    max_missed_frames: int = 5
    process_noise_scale: float = 2.0
    measurement_noise_scale: float = 0.2
    error_covariance_scale: float = 100.0
    show_debug: bool = True
    
    # Parametri per il filtraggio dinamico e semantico
    use_semantic_filter: bool = True
    reverify_radius_threshold: float = 150.0
    forbidden_confidence_threshold: float = 0.75
    crop_padding: float = 0.50
    clip_model_name: str = "mobileclip_s2"
    clip_checkpoint_path: str = "../../models/mobileclip_s2.pt"
    forbidden_labels: List[str] = field(default_factory=lambda: ["a shoe", "empty court", "a referee head", "an eblow", "a knee", "a hand"])

    # Parametri per il filtro colore HSV
    use_color_filter: bool = True
    color_prototype_path: str = "ball_hsv_prototype.pkl"
    color_similarity_threshold: float = 0.15

    min_static_frames: int = 2

    @classmethod
    def for_camera(cls, camera_name: str) -> "BallTrackingConfig":
        left_right_presets = {
            "min_detection_score": 0.28,
            "match_distance": 100.0,
            "match_distance_growth": 150.0,
            "max_search_radius": 950.0,
            "bootstrap_max_distance": 88.0,
            "max_missed_frames": 10,
            "process_noise_scale": 2.5,
            "measurement_noise_scale": 0.25,
            "error_covariance_scale": 120.0,
        }

        camera_presets: Dict[str, Dict] = {
            "frontal": {
                "camera_name": "frontal",
                "min_detection_score": 0.30,
                "match_distance": 50.0,
                "match_distance_growth": 65.0,
                "max_search_radius": 400.0,
                "bootstrap_max_distance": 35.0,
                "max_missed_frames": 8,
                "process_noise_scale": 2.0,
                "measurement_noise_scale": 0.2,
                "error_covariance_scale": 100.0,
            },
            "left":  {"camera_name": "left",  **left_right_presets},
            "right": {"camera_name": "right", **left_right_presets},
        }

        if camera_name not in camera_presets:
            supported = ", ".join(sorted(camera_presets))
            raise ValueError(f"Telecamera non supportata: {camera_name}. Usa una tra: {supported}")

        return cls(**camera_presets[camera_name])

class BallTracking:
    def __init__(self, config: BallTrackingConfig, device: str = "cuda"):
        self.config = config
        
        self.tracker = BallKalmanTracker(
            fps=config.fps,
            max_missed_frames=config.max_missed_frames,
            process_noise_scale=config.process_noise_scale,
            measurement_noise_scale=config.measurement_noise_scale,
            error_covariance_scale=config.error_covariance_scale,
        )
        
        self.gating = Gating(
            match_distance=config.match_distance,
            match_distance_growth=config.match_distance_growth,
            max_search_radius=config.max_search_radius,
        )
        self.memory = DetectionMemory(min_static_frames=config.min_static_frames)
        self.last_statuses: Dict[int, Tuple[float, bool]] = {}
        self.bootstrap_detection: Optional[BoundingBoxDetection] = None
        
        self.semantic_filter = None
        if config.use_semantic_filter:
            print(f"🚀 Inizializzazione SemanticFilter su {device}...")
            self.semantic_filter = SemanticFilter(
                device=device,
                forbidden_labels=config.forbidden_labels,
                crop_padding=config.crop_padding,
                clip_model_name=config.clip_model_name,
                clip_checkpoint_path=config.clip_checkpoint_path,
                forbidden_confidence_threshold=config.forbidden_confidence_threshold,
            )

        self.color_filter = None
        if config.use_color_filter:
            proto_path = config.color_prototype_path
            base_dir = os.path.dirname(os.path.abspath(__file__))
            candidates_paths = [
                proto_path,
                os.path.join(base_dir, proto_path),
                os.path.join(base_dir, "tmp_output", os.path.basename(proto_path))
            ]
            found_path = next((p for p in candidates_paths if os.path.exists(p)), None)
            
            if found_path is not None:
                try:
                    self.color_filter = BallColorFilter()
                    self.color_filter.load_prototype(found_path)
                    print(f"🎨 BallColorFilter caricato con successo da: {found_path}")
                except Exception as e:
                    print(f"⚠️ Errore durante il caricamento di BallColorFilter: {e}")
                    self.color_filter = None
            else:
                print(f"⚠️ File prototipo HSV non trovato in {candidates_paths}. BallColorFilter disattivato.")

    def track(self, frame: np.ndarray, detections: List[BoundingBoxDetection], frame_idx: int) -> Optional[TrackedBall]:
        # 1. Filtro base confidenza
        filtered = [d for d in detections if d.confidence >= self.config.min_detection_score]
        
        # 2. Filtro colore HSV (similarità > 0.15 col prototipo)
        if self.color_filter is not None and self.color_filter.prototype_hist is not None:
            filtered = [
                d for d in filtered
                if self.color_filter.validate_detection(
                    frame,
                    [d.x1, d.y1, d.x2, d.y2],
                    threshold=self.config.color_similarity_threshold
                )
            ]

        # 3. Aggiorna memoria (Associa detection per vicinanza e calcola staticità)
        # La mappa last_statuses contiene {id(det): is_static}
        self.last_statuses = self.memory.update(filtered, frame_idx)
        
        # 4. Filtro candidati (escludiamo le statiche)
        # Qui usiamo id(det) in modo sicuro perché le detection in 'filtered' 
        # sono le stesse oggetto Python inviate alla memoria un attimo fa.
        candidates = [
            d for d in filtered 
            if not self.last_statuses.get(id(d), False)
        ]

        # 5. Ordina per confidenza
        candidates.sort(key=lambda d: d.confidence, reverse=True)

        # 6. Esegui Tracking
        result = self._bootstrap(frame, candidates) if not self.tracker.is_active else self._update(frame, candidates)

        # 7. Reset dinamico (Immunità)
        # Se il tracker ha scelto una palla, diciamo alla memoria che è in movimento
        if result and result.detection:
            self.memory.mark_as_tracked(id(result.detection))
            
        return result

    def _bootstrap(self, frame: np.ndarray, detections: List[BoundingBoxDetection]) -> Optional[TrackedBall]:
        candidate = detections[0] if detections else None
        
        if candidate is None:
            self.bootstrap_detection = None
            return None

        if self.semantic_filter is not None:
            if not self.semantic_filter.is_valid(frame, candidate):
                return None 

        if self.bootstrap_detection is None:
            self.bootstrap_detection = candidate
            return TrackedBall(
                source="yolo_bootstrap", missed_frames=0,
                predicted_center=candidate.center, search_radius=self.config.match_distance,
                detection=candidate,
            )

        if self.gating.euclidean_distance(self.bootstrap_detection.center, candidate.center) > self.config.bootstrap_max_distance:
            self.bootstrap_detection = candidate
            return TrackedBall(
                source="yolo_bootstrap", missed_frames=0,
                predicted_center=candidate.center, search_radius=self.config.match_distance,
                detection=candidate,
            )

        velocity = self._estimate_velocity(self.bootstrap_detection, candidate)
        self.tracker.initialize(candidate, velocity=velocity)
        self.bootstrap_detection = None
        return TrackedBall(
            source="yolo_init", missed_frames=0,
            predicted_center=self.tracker.last_prediction,
            search_radius=self.gating.get_search_radius(0),
            detection=candidate,
        )

    def _update(self, frame: np.ndarray, detections: List[BoundingBoxDetection]) -> Optional[TrackedBall]:
        predicted_center = self.tracker.predict()
        search_radius = self.gating.get_search_radius(self.tracker.missed_frames)
        matched, candidates = self.gating.select_candidate(detections, predicted_center, search_radius)

        if self.semantic_filter and search_radius > self.config.reverify_radius_threshold and matched is not None:
            valid_candidates = [
                (det, dist) for det, dist in candidates 
                if self.semantic_filter.is_valid(frame, det)
            ]
            
            if not valid_candidates:
                matched = None
            else:
                matched = min(valid_candidates, key=lambda x: x[1])[0]

        if matched is not None:
            self.tracker.correct(matched)
            self.bootstrap_detection = None
            return TrackedBall(
                source="yolo_corrected", missed_frames=self.tracker.missed_frames,
                predicted_center=predicted_center, search_radius=search_radius,
                detection=matched, candidate_distances=candidates,
            )

        self.tracker.mark_missed()
        if not self.tracker.is_active or predicted_center is None:
            self.bootstrap_detection = None
            return None

        return TrackedBall(
            source="kalman_only", missed_frames=self.tracker.missed_frames,
            predicted_center=predicted_center, search_radius=search_radius,
            detection=None, candidate_distances=candidates,
        )

    def _estimate_velocity(self, prev: BoundingBoxDetection, curr: BoundingBoxDetection) -> Tuple[float, float]:
        dt = max(1.0 / self.config.fps, 1e-6)
        px, py = prev.center
        cx, cy = curr.center
        return ((cx - px) / dt, (cy - py) / dt)

    # In sostanza converte TrackedBall in BoundingBoxTracking e si assicura di prendere solo la track attiva 
    def get_active_track(self, tracked_ball: Optional[TrackedBall]) -> List[BoundingBoxTracking]:
        """Restituisce la lista di BoundingBoxTracking attive"""
        _TRAIL_SOURCES = {"yolo_corrected", "yolo_init"}
        if tracked_ball is not None and tracked_ball.source in _TRAIL_SOURCES:
            cx, cy = tracked_ball.center
            return [BoundingBoxTracking(
                x1=cx - 5, y1=cy - 5, x2=cx + 5, y2=cy,
                confidence=1.0, class_id=0, track_id=0
            )]
        return []