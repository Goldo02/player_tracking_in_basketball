from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse

import cv2
import numpy as np

from evaluation_utils import BallTrackingEvaluator
from yolo_ball_detection import BallDetection, BallDetectionConfig, YoloBallDetectionPipeline


@dataclass
class TrackedBall:
    center: Tuple[float, float]
    source: str
    missed_frames: int
    detection: Optional[BallDetection] = None
    predicted_center: Optional[Tuple[float, float]] = None
    search_radius: float = 0.0
    candidate_distances: List[Tuple[BallDetection, float]] = field(default_factory=list)


@dataclass
class BallTrackingConfig:
    camera_name: str = "frontal"
    video_path: str = "./dataset/videos/frontal_out13.mp4"
    output_path: str = "./tmp_output/output_ball_tracking.mp4"
    fps: float = 25.0
    min_detection_score: float = 0.30 # threshold on YOLO confidence score for considering detections in tracking
    match_distance: float = 50.0
    match_distance_growth: float = 65.0
    max_search_radius: float = 400.0
    bootstrap_max_distance: float = 20.0
    max_missed_frames: int = 8
    process_noise_scale: float = 2.0
    measurement_noise_scale: float = 0.2
    error_covariance_scale: float = 100.0
    show_debug: bool = True
    window_name: str = "2D Ball Tracking"
    window_size: Tuple[int, int] = (800, 450)
    detection_config: BallDetectionConfig = field(
        default_factory=lambda: BallDetectionConfig(show_debug=False)
    )

    @classmethod
    def for_camera(cls, camera_name: str) -> "BallTrackingConfig":
        camera_presets: Dict[str, Dict[str, object]] = {
            "frontal": {
                "camera_name": "frontal",
                "video_path": "./dataset/videos/frontal_out13.mp4",
                "output_path": "./tmp_output/output_ball_tracking_frontal.mp4",
                "show_debug": True,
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
            "left": {
                "camera_name": "left",
                "video_path": "./dataset/videos/left_out4.mp4",
                "output_path": "./tmp_output/output_ball_tracking_left.mp4",
                "show_debug": True,
                "min_detection_score": 0.28,
                "match_distance": 65.0,
                "match_distance_growth": 75.0,
                "max_search_radius": 450.0,
                "bootstrap_max_distance": 28.0,
                "max_missed_frames": 10,
                "process_noise_scale": 2.5,
                "measurement_noise_scale": 0.25,
                "error_covariance_scale": 120.0,
            },
            "right": {
                "camera_name": "right",
                "video_path": "./dataset/videos/right_out2.mp4",
                "output_path": "./tmp_output/output_ball_tracking_right.mp4",
                "show_debug": True,
                "min_detection_score": 0.28,
                "match_distance": 65.0,
                "match_distance_growth": 75.0,
                "max_search_radius": 450.0,
                "bootstrap_max_distance": 28.0,
                "max_missed_frames": 10,
                "process_noise_scale": 2.5,
                "measurement_noise_scale": 0.25,
                "error_covariance_scale": 120.0,
            },
        }
        if camera_name not in camera_presets:
            supported = ", ".join(sorted(camera_presets))
            raise ValueError(f"Telecamera non supportata: {camera_name}. Usa una tra: {supported}")

        config = cls(**camera_presets[camera_name])
        config.detection_config.video_path = config.video_path
        return config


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
        dt = self.dt
        dt2 = 0.5 * dt * dt

        self.kalman.transitionMatrix = np.array(
            [
                [1, 0, dt, 0, dt2, 0],
                [0, 1, 0, dt, 0, dt2],
                [0, 0, 1, 0, dt, 0],
                [0, 0, 0, 1, 0, dt],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.kalman.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        self.kalman.processNoiseCov = np.diag(
            [1.0, 1.0, 8.0, 8.0, 25.0, 25.0]
        ).astype(np.float32) * self.config.process_noise_scale
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * self.config.measurement_noise_scale
        self.kalman.errorCovPost = np.eye(6, dtype=np.float32) * self.config.error_covariance_scale

    def initialize(
        self,
        detection: BallDetection,
        velocity: Optional[Tuple[float, float]] = None,
    ) -> None:
        center_x, center_y = self._detection_center(detection)
        velocity_x, velocity_y = velocity if velocity is not None else (0.0, 0.0) 
        self.kalman.statePost = np.array( # Stato iniziale del Kalman con posizione centrata sulla detection e velocità stimata (o zero se non disponibile)
            [[center_x], [center_y], [velocity_x], [velocity_y], [0.0], [0.0]],
            dtype=np.float32,
        )
        self.kalman.statePre = self.kalman.statePost.copy() # Copia dello stato post-inizializzazione per evitare che la prima predizione parta da uno stato predefinito errato
        self.is_active = True
        self.missed_frames = 0
        self.last_prediction = (center_x, center_y)

    def predict(self) -> Optional[Tuple[float, float]]:
        if not self.is_active:
            return None

        prediction = self.kalman.predict()
        center = (float(prediction[0, 0]), float(prediction[1, 0]))
        self.last_prediction = center
        return center

    def correct(self, detection: BallDetection) -> Tuple[float, float]:
        center_x, center_y = self._detection_center(detection)
        measurement = np.array([[center_x], [center_y]], dtype=np.float32)
        corrected = self.kalman.correct(measurement)
        self.missed_frames = 0
        self.last_prediction = (float(corrected[0, 0]), float(corrected[1, 0]))
        return self.last_prediction

    def current_velocity(self) -> Optional[np.ndarray]:
        if not self.is_active:
            return None
        state = self.kalman.statePre
        return np.array([float(state[2, 0]), float(state[3, 0])], dtype=np.float32)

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

    @staticmethod
    def _detection_center(detection: BallDetection) -> Tuple[float, float]:
        center_x = (detection.x1 + detection.x2) / 2.0
        center_y = (detection.y1 + detection.y2) / 2.0
        return center_x, center_y


class BallTrackingPipeline:
    def __init__(self, config: BallTrackingConfig):
        self.config = config
        self.detector = YoloBallDetectionPipeline(config.detection_config)
        self.tracker = BallKalmanTracker(config)
        self.bootstrap_detection: Optional[BallDetection] = None

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[BallDetection], Optional[TrackedBall]]:
        detections = self._filter_by_score(self.detector.detect_bboxes(frame)) # Ottieni tutte le detections e filtra in base alla soglia di confidenza configurata per YOLO
        tracked_ball = self.track_ball(frame, detections)
        annotated_frame = frame.copy()

        self._draw_detections(annotated_frame, detections, tracked_ball)
        self._draw_tracker_state(annotated_frame, tracked_ball)

        return annotated_frame, detections, tracked_ball

    def _filter_by_score(self, detections: List[BallDetection]) -> List[BallDetection]:
        return [
            detection
            for detection in detections
            if detection.score >= self.config.min_detection_score
        ]

    def track_ball(self, frame: np.ndarray, detections: List[BallDetection]) -> Optional[TrackedBall]:
        if not self.tracker.is_active:
            bootstrap_detection = self._select_bootstrap_detection(frame, detections) # Prende la migliore detection del frame corrente per inizializzare il tracker, se non c'è una detection valida torna None e aspetta il prossimo frame
            if bootstrap_detection is None: # Non c'è nessuna detection valida per inizializzare il tracker, resetto eventuale detection di bootstrap precedente e aspetto il prossimo frame
                self.bootstrap_detection = None
                return None

            if self.bootstrap_detection is None: # Non c'è una detection di bootstrap precedente, prendo questa come nuova detection di bootstrap e aspetto il prossimo frame per valutare se è stabile o meno
                self.bootstrap_detection = bootstrap_detection
                return TrackedBall(
                    center=self._detection_center(bootstrap_detection),
                    source="yolo_bootstrap",
                    missed_frames=0,
                    detection=bootstrap_detection,
                    predicted_center=self._detection_center(bootstrap_detection), # Inizialmente la posizione predetta è la stessa della detection di bootstrap, poi se rimane stabile e viene usata per inizializzare il tracker questa posizione predetta verrà aggiornata con la stima del Kalman
                    search_radius=self.config.match_distance,
                )

            bootstrap_distance = self._euclidean_distance( # Calcola la distanza tra i centri delle due detection di bootstrap (quella precedente e quella corrente) per valutare se la detection è stabile o se è un falso positivo che appare in posizioni molto diverse nei frame consecutivi
                self._detection_center(self.bootstrap_detection),
                self._detection_center(bootstrap_detection),
            )
            if bootstrap_distance > self.config.bootstrap_max_distance:
                self.bootstrap_detection = bootstrap_detection # La nuova detection di bootstrap è troppo distante da quella precedente, potrebbe essere un falso positivo o un cambiamento improvviso, quindi aggiorno la detection di bootstrap con questa nuova e aspetto il prossimo frame per valutare di nuovo la stabilità
                return TrackedBall(
                    center=self._detection_center(bootstrap_detection),
                    source="yolo_bootstrap",
                    missed_frames=0,
                    detection=bootstrap_detection,
                    predicted_center=self._detection_center(bootstrap_detection),
                    search_radius=self.config.match_distance,
                )

            velocity = self._estimate_velocity(self.bootstrap_detection, bootstrap_detection)
            self.tracker.initialize(bootstrap_detection, velocity=velocity)
            self.bootstrap_detection = None
            center = self.tracker.last_prediction
            return TrackedBall(
                center=center,
                source="yolo_init", 
                missed_frames=0,
                detection=bootstrap_detection, # La detection usata per inizializzare il tracker, utile per debug e valutazione, poi nei frame successivi questa detection sarà None perché il tracker funzionerà in modo indipendente dalle detections di YOLO finché non perde il tracciamento
                predicted_center=center, # Dopo l'inizializzazione del tracker, la posizione predetta è la stessa della detection usata per l'inizializzazione, poi nei frame successivi questa posizione predetta verrà aggiornata con la stima del Kalman che tiene conto anche della velocità stimata
                search_radius=self._current_search_radius(), 
            )

        # Tracker attivo, cerca di associare le detections correnti alla posizione predetta del tracker usando una distanza dinamica che cresce con i frame mancati, se trova una detection valida la usa per correggere il Kalman e aggiornare la posizione del tracker, altrimenti segna un frame mancato e se supera la soglia di frame mancati disattiva il tracker
        predicted_center = self.tracker.predict()
        search_radius = self._current_search_radius()
        matched_detection, candidate_distances = self._find_closest_detection( # Cerca la detection più vicina alla posizione predetta del tracker entro il raggio di ricerca dinamico
            detections,
            predicted_center,
            search_radius,
        )

        if matched_detection is not None: # Se c'è una detection che rispetta il gating, correggo il Kalman con quella detection e aggiorno la posizione del tracker, resetto la detection di bootstrap perché ora il tracker è stabilizzato e non ha più bisogno di una detection di bootstrap per inizializzarsi
            corrected_center = self.tracker.correct(matched_detection)
            self.bootstrap_detection = None
            return TrackedBall(
                center=corrected_center,
                source="yolo_corrected",
                missed_frames=self.tracker.missed_frames,
                detection=matched_detection,
                predicted_center=predicted_center,
                search_radius=search_radius,
                candidate_distances=candidate_distances,
            )

        # Nessuna detection valida trovata, segna un frame mancato e valuta se il tracker è ancora attivo, se sì ritorna la posizione predetta del Kalman come fallback, altrimenti resetta il tracker e aspetta una nuova detection di bootstrap
        fallback_center = predicted_center
        self.tracker.mark_missed()
        if not self.tracker.is_active or fallback_center is None:
            self.bootstrap_detection = None
            return None

        return TrackedBall(
            center=fallback_center,
            source="kalman_only",
            missed_frames=self.tracker.missed_frames,
            detection=None,
            predicted_center=predicted_center,
            search_radius=search_radius,
            candidate_distances=candidate_distances,
        )

    def _current_search_radius(self) -> float:
        radius = (
            self.config.match_distance
            + self.tracker.missed_frames * self.config.match_distance_growth
        )
        return min(radius, self.config.max_search_radius)

    def _select_bootstrap_detection(
        self,
        frame: np.ndarray,
        detections: List[BallDetection],
    ) -> Optional[BallDetection]:
        return self._get_best_detection(detections)

    def _estimate_velocity(
        self,
        previous_detection: BallDetection,
        current_detection: BallDetection,
    ) -> Tuple[float, float]:
        previous_x, previous_y = self._detection_center(previous_detection)
        current_x, current_y = self._detection_center(current_detection)
        dt = max(1.0 / self.config.fps, 1e-6) # Tempo che passa tra un frame all'altro considerando che il video ha 25 fps
        return ( # Formule per il calcolo della velocità
            (current_x - previous_x) / dt,
            (current_y - previous_y) / dt,
        )

    def _find_closest_detection(
        self,
        detections: List[BallDetection],
        predicted_center: Optional[Tuple[float, float]],
        dynamic_match_distance: float,
    ) -> Tuple[Optional[BallDetection], List[Tuple[BallDetection, float]]]:
        if predicted_center is None or not detections:
            return None, []

        gated_detections: List[Tuple[float, BallDetection]] = []
        for detection in detections:
            detection_center = self._detection_center(detection)
            distance = self._euclidean_distance(predicted_center, detection_center)
            if distance <= dynamic_match_distance: 
                gated_detections.append((distance, detection))

        if not gated_detections:
            return None, []

        candidate_distances = [
            (detection, distance)
            for distance, detection in gated_detections
        ]
        best_distance, best_detection = min(gated_detections, key=lambda item: item[0])

        if best_distance > dynamic_match_distance:
            return None, candidate_distances

        return best_detection, candidate_distances

    @staticmethod
    def _get_best_detection(detections: List[BallDetection]) -> Optional[BallDetection]:
        if not detections:
            return None
        return max(detections, key=lambda detection: detection.score)

    @staticmethod
    def _detection_center(detection: BallDetection) -> Tuple[float, float]:
        center_x = (detection.x1 + detection.x2) / 2.0 
        center_y = (detection.y1 + detection.y2) / 2.0
        return center_x, center_y

    @staticmethod
    def _euclidean_distance(point_a: Tuple[float, float], point_b: Tuple[float, float]) -> float:
        return float(np.linalg.norm(np.array(point_a) - np.array(point_b)))

    @staticmethod
    def _draw_detections(
        frame: np.ndarray,
        detections: List[BallDetection],
        tracked_ball: Optional[TrackedBall],
    ) -> None:
        tracked_detection = tracked_ball.detection if tracked_ball is not None else None
        candidate_distance_map = {}
        if tracked_ball is not None:
            candidate_distance_map = {
                id(detection): distance for detection, distance in tracked_ball.candidate_distances
            }

        for detection in detections:
            color = (0, 255, 0) if detection is tracked_detection else (0, 0, 255)
            label_prefix = "Ball used" if detection is tracked_detection else "Ball"
            cv2.rectangle(frame, (detection.x1, detection.y1), (detection.x2, detection.y2), color, 2)
            cv2.putText(
                frame,
                f"{label_prefix} {detection.score:.2f}",
                (detection.x1, max(20, detection.y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
            candidate_distance = candidate_distance_map.get(id(detection))
            if candidate_distance is not None:
                cv2.putText(
                    frame,
                    f"dist {candidate_distance:.1f}",
                    (detection.x1, detection.y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )

    @staticmethod
    def _draw_tracker_state(frame: np.ndarray, tracked_ball: Optional[TrackedBall]) -> None:
        if tracked_ball is None:
            cv2.putText(
                frame,
                "Tracker inactive",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )
            return

        center_x, center_y = tracked_ball.center
        color = (255, 255, 0) if tracked_ball.source == "kalman_only" else (0, 255, 255)
        if tracked_ball.predicted_center is not None and tracked_ball.search_radius > 0.0:
            predicted_x, predicted_y = tracked_ball.predicted_center
            cv2.circle(
                frame,
                (int(predicted_x), int(predicted_y)),
                int(tracked_ball.search_radius),
                (0, 255, 255),
                1,
            )
        cv2.circle(frame, (int(center_x), int(center_y)), 8, color, -1)
        cv2.putText(
            frame,
            f"{tracked_ball.source} | missed:{tracked_ball.missed_frames}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )
        cv2.putText(
            frame,
            f"Search Radius: {tracked_ball.search_radius:.1f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )


def ensure_output_dir(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def setup_window(window_name: str, window_size: Tuple[int, int]) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, *window_size)


def build_camera_runtime(camera_name: str, show_windows: bool = True) -> Dict[str, object]:
    config = BallTrackingConfig.for_camera(camera_name)
    config.window_name = f"2D Ball Tracking - {camera_name}"
    config.show_debug = show_windows

    cap = cv2.VideoCapture(config.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Errore apertura video: {config.video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or config.fps
    config.fps = fps
    pipeline = BallTrackingPipeline(config)

    label_prefix = {
        "frontal": "out13",
        "left": "out4",
        "right": "out2",
    }.get(camera_name, "")

    evaluator = BallTrackingEvaluator(
        labels_dir="./dataset/labels/",
        label_prefix=label_prefix,
        class_ids=[0],
        subsample_rate=5,
    )

    ensure_output_dir(config.output_path)
    writer = cv2.VideoWriter(
        config.output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if config.show_debug:
        setup_window(config.window_name, config.window_size)

    return {
        "camera_name": camera_name,
        "config": config,
        "cap": cap,
        "pipeline": pipeline,
        "writer": writer,
        "evaluator": evaluator,
        "frame_idx": 1,
        "frame_width": width,
        "frame_height": height,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D ball tracking with YOLO and Kalman")
    parser.add_argument(
        "--view",
        choices=["frontal", "left", "right"],
        default=None,
        help="Process only this camera view (default: all three)",
    )
    parser.add_argument(
        "--no-windows",
        action="store_true",
        help="Disable display windows during tracking",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process per camera",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    views = [args.view] if args.view else ["frontal", "left", "right"]
    camera_runtimes = [
        build_camera_runtime(camera_name, show_windows=not args.no_windows)
        for camera_name in views
    ]

    max_frames = args.max_frames
    # Track which camera runtimes are exhausted (no more frames or hit max_frames)
    done: set[int] = set()

    try:
        while True:
            all_done = True

            for i, runtime in enumerate(camera_runtimes):
                if i in done:
                    continue

                # Respect --max-frames limit
                if max_frames is not None and runtime["frame_idx"] > max_frames:
                    done.add(i)
                    continue

                camera_name = runtime["camera_name"]
                config = runtime["config"]
                cap = runtime["cap"]
                pipeline = runtime["pipeline"]
                writer = runtime["writer"]

                ret, frame = cap.read()
                if not ret:
                    done.add(i)
                    continue

                all_done = False
                annotated_frame, detections, tracked_ball = pipeline.process_frame(frame)
                writer.write(annotated_frame)

                evaluator = runtime["evaluator"]
                evaluator.update_position_error(
                    runtime["frame_idx"],
                    runtime["frame_width"],
                    runtime["frame_height"],
                    tracked_ball,
                )

                frame_num = runtime["frame_idx"]
                runtime["frame_idx"] += 1

                if tracked_ball is not None:
                    print(
                        f"[{camera_name}] Frame {frame_num:04d} | "
                        f"Det: {len(detections)} | "
                        f"Src: {tracked_ball.source} | "
                        f"Missed: {tracked_ball.missed_frames}"
                    )
                else:
                    print(f"[{camera_name}] Frame {frame_num:04d} | Det: {len(detections)} | Tracker inactive")

                if config.show_debug:
                    cv2.imshow(config.window_name, annotated_frame)

            if all_done or len(done) == len(camera_runtimes):
                break

            if any(runtime["config"].show_debug for runtime in camera_runtimes):
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        for runtime in camera_runtimes:
            runtime["cap"].release()
            runtime["writer"].release()
            print(f"\n[{runtime['camera_name']}] Output salvato in: {runtime['config'].output_path}")
            runtime["evaluator"].compute_summary()
        cv2.destroyAllWindows()

    print("\nProcessing completato.")


if __name__ == "__main__":
    main()
