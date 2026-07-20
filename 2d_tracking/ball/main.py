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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../players')))

from detection import YoloDetector, RTDETRDetector
from trajectory_manager import TrajectoryManager
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from video_utils import VideoProcessor, VideoBuffer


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
    min_dynamic_score: float = 0.5  # <--- SOGLIA VELOCITÀ PER IL FILTRO HARD
    use_semantic_filter: bool = True
    reverify_radius_threshold: float = 150.0
    forbidden_confidence_threshold: float = 0.75
    crop_padding: float = 0.50
    clip_model_name: str = "mobileclip_s2"
    clip_checkpoint_path: str = "../../models/mobileclip_s2.pt"
    forbidden_labels: List[str] = field(default_factory=lambda: ["a shoe", "empty court", "a referee head"])

    min_static_frames: int = 2

    @classmethod
    def for_camera(cls, camera_name: str) -> "BallTrackingConfig":
        left_right_presets = {
            "min_detection_score": 0.28,
            "match_distance": 65.0,
            "match_distance_growth": 75.0,
            "max_search_radius": 450.0,
            "bootstrap_max_distance": 28.0,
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
                "bootstrap_max_distance": 20.0,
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


class DetectionMemory:
    def __init__(self, iou_threshold=0.3, min_static_frames=2, persistence=100):
        self.storage = {} 
        self.next_id = 0
        self.iou_threshold = iou_threshold # Soglia minima per considerare due box come lo stesso oggetto
        self.min_static_frames = min_static_frames
        self.persistence = persistence
        self.d_id_to_storage_id = {} 

    def _calculate_iou(self, boxA, boxB):
        """Calcola l'Intersection over Union tra due box (x1, y1, x2, y2)."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        unionArea = float(boxAArea + boxBArea - interArea)
        return interArea / unionArea if unionArea > 0 else 0

    def update(self, detections: List[BoundingBoxDetection], current_frame: int) -> Dict[int, bool]:
        # Reset mappa per questo frame specifico
        self.d_id_to_storage_id = {} 
        
        # 1. Cleanup: Rimuovi oggetti scaduti
        expired_ids = [obj_id for obj_id, data in self.storage.items() 
                       if current_frame - data['last_seen'] > self.persistence]
        for obj_id in expired_ids:
            del self.storage[obj_id]

        status_map = {}
        matched_ids = set()

        for det in detections:
            d_id = id(det)
            box_det = (det.x1, det.y1, det.x2, det.y2)
            best_id = -1
            max_iou = 0.0

            # 2. Match per IoU
            for obj_id, data in self.storage.items():
                if obj_id in matched_ids: continue
                
                iou = self._calculate_iou(box_det, data['box'])
                
                # Se l'overlap supera la soglia e abbiamo trovato l'overlap maggiore
                if iou > self.iou_threshold and iou > max_iou:
                    max_iou = iou
                    best_id = obj_id
            
            # 3. Gestione ID
            if best_id == -1:
                # Nuova Detection
                best_id = self.next_id
                self.next_id += 1
                self.storage[best_id] = {
                    'box': box_det, 
                    'static_count': 0, 
                    'last_seen': current_frame
                }
            else:
                # Detection Esistente: Update dello stato
                # Logica staticità: se l'IoU è molto alto (>0.7), l'oggetto è quasi fermo
                if max_iou > 0.7: 
                    self.storage[best_id]['static_count'] += 1
                else:
                    self.storage[best_id]['static_count'] = 0
                
                # Aggiorna posizione e timing
                self.storage[best_id]['box'] = box_det
                self.storage[best_id]['last_seen'] = current_frame

            matched_ids.add(best_id)
            self.d_id_to_storage_id[d_id] = best_id 
            
            # 4. Genera status
            status_map[d_id] = self.storage[best_id]['static_count'] >= self.min_static_frames
            
        return status_map

    def mark_as_tracked(self, d_id: int):
        """Metodo chiamato da BallTracking se il Kalman ha confermato questa detection."""
        storage_id = self.d_id_to_storage_id.get(d_id)
        if storage_id is not None and storage_id in self.storage:
            self.storage[storage_id]['static_count'] = 0


class BallKalmanTracker:
    def __init__(self, config: BallTrackingConfig):
        self.config = config
        self.dt = 1.0 / config.fps
        self.kalman = cv2.KalmanFilter(6, 2)
        self._setup_matrices()
        self.is_active = False
        self.missed_frames = 0
        self.last_prediction: Optional[Tuple[float, float]] = None

    def _setup_matrices(self) -> None:
        dt, dt2 = self.dt, 0.5 * self.dt * self.dt
        self.kalman.transitionMatrix = np.array([
            [1, 0, dt,  0, dt2,   0],
            [0, 1,  0, dt,   0, dt2],
            [0, 0,  1,  0,  dt,   0],
            [0, 0,  0,  1,   0,  dt],
            [0, 0,  0,  0,   1,   0],
            [0, 0,  0,  0,   0,   1],
        ], dtype=np.float32)
        self.kalman.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
        ], dtype=np.float32)
        self.kalman.processNoiseCov = (
            np.diag([1.0, 1.0, 8.0, 8.0, 25.0, 25.0]).astype(np.float32)
            * self.config.process_noise_scale
        )
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * self.config.measurement_noise_scale
        self.kalman.errorCovPost = np.eye(6, dtype=np.float32) * self.config.error_covariance_scale

    def initialize(self, detection: BoundingBoxDetection, velocity: Optional[Tuple[float, float]] = None) -> None:
        cx, cy = detection.center
        vx, vy = velocity if velocity is not None else (0.0, 0.0)
        self.kalman.statePost = np.array([[cx], [cy], [vx], [vy], [0.0], [0.0]], dtype=np.float32)
        self.kalman.statePre = self.kalman.statePost.copy()
        self.is_active = True
        self.missed_frames = 0
        self.last_prediction = (cx, cy)

    def predict(self) -> Optional[Tuple[float, float]]:
        if not self.is_active:
            return None
        p = self.kalman.predict()
        self.last_prediction = (float(p[0, 0]), float(p[1, 0]))
        return self.last_prediction

    def correct(self, detection: BoundingBoxDetection) -> Tuple[float, float]:
        cx, cy = detection.center
        corrected = self.kalman.correct(np.array([[cx], [cy]], dtype=np.float32))
        self.missed_frames = 0
        self.last_prediction = (float(corrected[0, 0]), float(corrected[1, 0]))
        return self.last_prediction

    def mark_missed(self) -> None:
        if not self.is_active:
            return
        self.missed_frames += 1
        if self.missed_frames >= self.config.max_missed_frames:
            self.reset()

    def reset(self) -> None:
        self.is_active = False
        self.missed_frames = 0
        self.last_prediction = None
        self.kalman = cv2.KalmanFilter(6, 2)
        self._setup_matrices()


class Gating:
    def __init__(self, config: BallTrackingConfig):
        self.config = config

    @staticmethod
    def euclidean_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return float(np.linalg.norm(np.array(a) - np.array(b)))

    def get_search_radius(self, missed_frames: int) -> float:
        radius = self.config.match_distance + missed_frames * self.config.match_distance_growth
        return min(radius, self.config.max_search_radius)

    def select_candidate(
        self,
        detections: List[BoundingBoxDetection],
        predicted_center: Optional[Tuple[float, float]],
        search_radius: float,
    ) -> Tuple[Optional[BoundingBoxDetection], List[Tuple[BoundingBoxDetection, float]]]:
        if predicted_center is None or not detections:
            return None, []

        gated = [
            (self.euclidean_distance(predicted_center, d.center), d)
            for d in detections
            if self.euclidean_distance(predicted_center, d.center) <= search_radius
        ]

        if not gated:
            return None, []

        candidate_distances = [(d, dist) for dist, d in gated]
        best_dist, best_detection = min(gated, key=lambda x: x[0])
        return best_detection, candidate_distances

    @staticmethod
    def select_best_detection(detections: List[BoundingBoxDetection]) -> Optional[BoundingBoxDetection]:
        return max(detections, key=lambda d: d.confidence) if detections else None


class SemanticFilter:
    def __init__(self, config: BallTrackingConfig, device: str):
        self.config = config
        self.device = device
        self.forbidden_labels = config.forbidden_labels
        self.crop_padding = config.crop_padding
        
        self.model, _, self.preprocess = mobileclip.create_model_and_transforms(
            config.clip_model_name, pretrained=config.clip_checkpoint_path
        )
        self.model = self.model.to(device).eval()
        
        self.all_labels = ["a basketball"] + self.forbidden_labels
        self.text_features = self._encode_text(self.all_labels)

    def _encode_text(self, prompts):
        tokenizer = mobileclip.get_tokenizer("mobileclip_s2")
        tokens = tokenizer(prompts).to(self.device)
        with torch.no_grad():
            features = self.model.encode_text(tokens, normalize=True)
            features = features / (features.norm(dim=-1, keepdim=True) + 1e-6)
        return features

    def is_valid(self, frame: np.ndarray, det: BoundingBoxDetection) -> bool:
        h_img, w_img = frame.shape[:2]
        pad = self.crop_padding
        bw, bh = det.x2 - det.x1, det.y2 - det.y1
        
        x1c = max(0, int(det.x1 - bw * pad))
        y1c = max(0, int(det.y1 - bh * pad))
        x2c = min(w_img, int(det.x2 + bw * pad))
        y2c = min(h_img, int(det.y2 + bh * pad))
        
        crop = frame[y1c:y2c, x1c:x2c]
        if crop.size == 0: return False

        img_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        input_tensor = self.preprocess(img_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(input_tensor, normalize=True)
            image_features = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-6)
            
            logit_scale = 100.0
            if hasattr(self.model, "logit_scale"):
                logit_scale = torch.clamp(self.model.logit_scale.detach(), max=np.log(100.0)).exp()
            
            probs = (logit_scale * image_features @ self.text_features.T).softmax(dim=-1).cpu().numpy()[0]

        for i, label in enumerate(self.all_labels):
            if label in self.forbidden_labels:
                if probs[i] > self.config.forbidden_confidence_threshold:
                    return False 
        return True


class BallTracking:
    def __init__(self, config: BallTrackingConfig, device: str = "cuda"):
        self.config = config
        self.tracker = BallKalmanTracker(config)
        self.gating = Gating(config)
        self.memory = DetectionMemory(min_static_frames=config.min_static_frames)
        self.last_statuses: Dict[int, Tuple[float, bool]] = {}
        self.bootstrap_detection: Optional[BoundingBoxDetection] = None
        
        self.semantic_filter = None
        if config.use_semantic_filter:
            print(f"🚀 Inizializzazione SemanticFilter su {device}...")
            self.semantic_filter = SemanticFilter(config, device)

    def track(self, frame: np.ndarray, detections: List[BoundingBoxDetection], frame_idx: int) -> Optional[TrackedBall]:
        # 1. Filtro base confidenza
        filtered = [d for d in detections if d.confidence >= self.config.min_detection_score]
        
        # 2. Aggiorna memoria (Associa detection per vicinanza e calcola staticità)
        # La mappa last_statuses contiene {id(det): is_static}
        self.last_statuses = self.memory.update(filtered, frame_idx)
        
        # 3. Filtro candidati (escludiamo le statiche)
        # Qui usiamo id(det) in modo sicuro perché le detection in 'filtered' 
        # sono le stesse oggetto Python inviate alla memoria un attimo fa.
        candidates = [
            d for d in filtered 
            if not self.last_statuses.get(id(d), False)
        ]

        # 4. Ordina per confidenza
        candidates.sort(key=lambda d: d.confidence, reverse=True)

        # 5. Esegui Tracking
        result = self._bootstrap(frame, candidates) if not self.tracker.is_active else self._update(frame, candidates)

        # 6. Reset dinamico (Immunità)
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D ball tracking with YOLO/RT-DETR and Kalman")
    parser.add_argument("--view", choices=["frontal", "left", "right"], default="frontal",
                        help="Camera view to process (default: frontal)")
    parser.add_argument("--detector", choices=["yolo", "rt-detr"], default="yolo",
                        help="Object detector to use: 'yolo' or 'rtdetr' (default: yolo)")
    parser.add_argument("--no-display", action="store_true", help="Disable display windows")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to process")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BallTrackingConfig.for_camera(args.view)
    config.show_debug = not args.no_display
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../.."))

    video_path  = os.path.join(_PROJECT_ROOT, "dataset", "tracking_02", "out13.mp4")
    output_path = os.path.join(_PROJECT_ROOT, "tmp_output", f"output_ball_tracking_{args.view}_{args.detector}.mp4")
    
    # Selezione dinamica del percorso del modello in base al detector scelto
    if args.detector == "rtdetr":
        model_path = os.path.join(_PROJECT_ROOT, "models", "rtdetr_ball_detector.pt")
    else:
        model_path = os.path.join(_PROJECT_ROOT, "models", "yolo_ball_detector.pt")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    processor = VideoProcessor(
        video_path=video_path,
        window_name=f"2D Ball Tracking ({args.detector.upper()}) - {args.view}",
        show_window=config.show_debug
    )
    config.fps = processor.cap.get(cv2.CAP_PROP_FPS) or config.fps
    buffer = VideoBuffer(output_path, fps=config.fps)

    # Inizializzazione condizionale del rivelatore
    if args.detector == "rtdetr":
        detector = RTDETRDetector(
            model_path=model_path,
            conf_threshold=config.min_detection_score,
            imgsz=640,  
            class_id=0, 
            device=device
        )
    else:
        detector = YoloDetector(
            model_path=model_path,
            conf_threshold=config.min_detection_score,
            imgsz=1280,
            class_id=0,
            device=device
        )

    ball_tracking = BallTracking(config, device=device)
    trajectory_manager = TrajectoryManager(max_trail_len=100)

    print(f"Avvio tracking per vista: {args.view}")
    
    try:
        frame_idx = 1
        while args.max_frames is None or frame_idx <= args.max_frames:
            ret, frame = processor.cap.read()
            if not ret:
                break

            detections = detector.detect(frame)
            tracked_ball = ball_tracking.track(frame, detections, frame_idx)

            annotated = frame.copy()
            drawer = FrameDrawer(annotated)
            drawer.draw_ball(tracked_ball, detections, trajectory_manager, frame_idx, config.min_detection_score)

            # Visualizzazione X su detection scartate (Semantic Filter)
            if config.use_semantic_filter and ball_tracking.semantic_filter:
                search_radius = ball_tracking.gating.get_search_radius(ball_tracking.tracker.missed_frames)
                filter_is_active = (not ball_tracking.tracker.is_active) or (search_radius > config.reverify_radius_threshold)

                if filter_is_active:
                    for det in detections:
                        if det.confidence >= config.min_detection_score:
                            if not ball_tracking.semantic_filter.is_valid(frame, det):
                                x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
                                cv2.line(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                                cv2.line(annotated, (x2, y1), (x1, y2), (0, 0, 255), 2)
            
            for det in detections:
                # Recupera lo stato calcolato dalla memoria
                is_static = ball_tracking.last_statuses.get(id(det), False)
                
                if is_static:
                    x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
                    # Disegna Box Rossa
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    # Disegna X Rossa
                    cv2.line(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.line(annotated, (x2, y1), (x1, y2), (0, 0, 255), 2)
                    cv2.putText(annotated, "STATIC", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            buffer.add_frame(annotated)

            status = (
                f"Src: {tracked_ball.source} | Missed: {tracked_ball.missed_frames}"
                if tracked_ball else "Tracker inactive"
            )
            print(f"[{args.view}] Frame {frame_idx:04d} | Det: {len(detections)} | {status}")

            if config.show_debug:
                cv2.imshow(processor.window_name, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1

    finally:
        processor.close()
        buffer.save()
        print(f"[{args.view}] Output salvato in: {output_path}")

if __name__ == "__main__":
    main()