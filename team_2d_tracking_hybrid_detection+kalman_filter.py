from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from evaluation_utils import TrackerEvaluator
from team_detection_hybrid import (
    BBox,
    ColorFilter,
    ColorFilterConfig,
    TeamDetectionConfig,
    TeamDetectionPipeline,
    build_config,
    parse_args,
)


Point = Tuple[float, float]


@dataclass
class TrackingConfig:
    gating_threshold: float = 300.0
    max_time_since_update: int = 8
    process_noise_diag: Tuple[float, float, float, float] = (1e-2, 1e-2, 1e-1, 1e-1)
    measurement_noise_diag: Tuple[float, float] = (1e-1, 1e-1)
    error_covariance_scale: float = 1.0
    show_prediction_correction: bool = True
    show_gating_circle: bool = False
    show_trajectory: bool = False
    show_track_id: bool = True
    show_tentative_debug: bool = False
    show_roi: bool = True
    show_detection_count: bool = True
    show_debug: bool = True
    window_name: str = "Hybrid Detection + Kalman Tracking"
    window_size: Tuple[int, int] = (800, 450)


@dataclass
class Track:
    track_id: int
    initial_centroid: Point
    initial_bbox: BBox
    color_team: str = "unknown"
    state: str = "Tentative"
    age: int = 1
    time_since_update: int = 0
    history: List[Point] = field(default_factory=list)
    kalman: cv2.KalmanFilter = field(init=False, repr=False)
    predicted_centroid: Point = field(init=False)
    corrected_centroid: Optional[Point] = None
    current_bbox: Optional[BBox] = None

    def __post_init__(self) -> None:
        self.history.append(self.initial_centroid)
        self.predicted_centroid = self.initial_centroid
        self.corrected_centroid = None
        self.current_bbox = self.initial_bbox
        self.kalman = cv2.KalmanFilter(4, 2)

    def configure_kalman(self, config: TrackingConfig) -> None:
        self.kalman.transitionMatrix = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        self.kalman.measurementMatrix = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=np.float32,
        )
        self.kalman.processNoiseCov = np.diag(config.process_noise_diag).astype(np.float32)
        self.kalman.measurementNoiseCov = np.diag(config.measurement_noise_diag).astype(np.float32)
        self.kalman.errorCovPost = np.eye(4, dtype=np.float32) * config.error_covariance_scale

        center_x, center_y = self.initial_centroid
        self.kalman.statePost = np.array(
            [[center_x], [center_y], [0.0], [0.0]],
            dtype=np.float32,
        )
        self.kalman.statePre = self.kalman.statePost.copy()

    def predict(self) -> Point:
        prediction = self.kalman.predict()
        self.predicted_centroid = (float(prediction[0, 0]), float(prediction[1, 0]))
        return self.predicted_centroid

    def update(self, bbox: BBox, centroid: Point) -> None:
        if self.state == "Tentative" and self.history:
            previous_x, previous_y = self.history[-1]
            current_x, current_y = centroid
            elapsed_frames = max(1, self.time_since_update + 1)
            velocity_x = (current_x - previous_x) / elapsed_frames
            velocity_y = (current_y - previous_y) / elapsed_frames
            self.kalman.statePost = np.array(
                [[current_x], [current_y], [velocity_x], [velocity_y]],
                dtype=np.float32,
            )
            self.kalman.statePre = self.kalman.statePost.copy()
            self.corrected_centroid = centroid
            self.state = "Confirmed"
        else:
            measurement = np.array([[centroid[0]], [centroid[1]]], dtype=np.float32)
            corrected = self.kalman.correct(measurement)
            self.corrected_centroid = (float(corrected[0, 0]), float(corrected[1, 0]))
            if self.state == "Lost":
                self.state = "Confirmed"

        self.time_since_update = 0
        self.age += 1
        self.color_team = bbox.color_label
        self.current_bbox = bbox
        self.history.append(centroid)

    def mark_missed(self) -> None:
        self.time_since_update += 1
        self.age += 1
        self.corrected_centroid = None
        if self.state == "Confirmed":
            self.state = "Lost"


class HybridTracker:
    def __init__(self, config: TrackingConfig):
        self.config = config
        self.tracks: List[Track] = []
        self.next_track_id = 1

    def update(self, detections: List[BBox]) -> List[Track]:
        for track in self.tracks:
            track.predict()

        detection_centroids = [self._bbox_centroid(bbox) for bbox in detections]
        matches = self._greedy_association(detection_centroids)
        matched_track_indices = set(matches.keys())
        matched_detection_indices = set(matches.values())

        for track_index, detection_index in matches.items():
            self.tracks[track_index].update(
                detections[detection_index],
                detection_centroids[detection_index],
            )

        for track_index, track in enumerate(self.tracks):
            if track_index not in matched_track_indices:
                track.mark_missed()

        for detection_index, bbox in enumerate(detections):
            if detection_index not in matched_detection_indices:
                self._create_track(bbox, detection_centroids[detection_index])

        self.tracks = [
            track
            for track in self.tracks
            if track.time_since_update <= self.config.max_time_since_update
        ]
        return self.tracks

    def draw(self, frame: np.ndarray, roi_points: Optional[np.ndarray] = None) -> np.ndarray:
        output = frame.copy()

        if self.config.show_roi and roi_points is not None:
            cv2.polylines(output, [roi_points], True, (0, 255, 0), 2)

        for track in self.tracks:
            if track.state == "Tentative" and not self.config.show_tentative_debug:
                continue

            predicted_point = self._int_point(track.predicted_centroid)

            if self.config.show_gating_circle:
                cv2.circle(
                    output,
                    predicted_point,
                    int(self.config.gating_threshold),
                    (255, 0, 0),
                    1,
                    lineType=cv2.LINE_AA,
                )

            if self.config.show_prediction_correction:
                cv2.circle(output, predicted_point, 6, (0, 0, 255), -1, lineType=cv2.LINE_AA)
                if track.corrected_centroid is not None:
                    cv2.circle(
                        output,
                        self._int_point(track.corrected_centroid),
                        6,
                        (0, 255, 255),
                        -1,
                        lineType=cv2.LINE_AA,
                    )

            if self.config.show_trajectory:
                self._draw_trajectory(output, track)

            if self.config.show_track_id and track.state == "Confirmed" and track.current_bbox is not None:
                self._draw_confirmed_track(output, track)

        if self.config.show_detection_count:
            confirmed_count = sum(1 for track in self.tracks if track.state == "Confirmed")
            cv2.putText(
                output,
                f"Confirmed tracks: {confirmed_count}",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 0),
                3,
                lineType=cv2.LINE_AA,
            )

        return output

    def _greedy_association(self, detection_centroids: List[Point]) -> Dict[int, int]:
        if not self.tracks or not detection_centroids:
            return {}

        predicted = np.array([track.predicted_centroid for track in self.tracks], dtype=np.float32)
        observed = np.array(detection_centroids, dtype=np.float32)
        distance_matrix = np.linalg.norm(predicted[:, None, :] - observed[None, :, :], axis=2)

        matches: Dict[int, int] = {}
        available_tracks = set(range(len(self.tracks)))
        available_detections = set(range(len(detection_centroids)))

        while available_tracks and available_detections:
            best_pair: Optional[Tuple[int, int, float]] = None
            for track_index in available_tracks:
                for detection_index in available_detections:
                    distance = float(distance_matrix[track_index, detection_index])
                    if best_pair is None or distance < best_pair[2]:
                        best_pair = (track_index, detection_index, distance)

            if best_pair is None or best_pair[2] > self.config.gating_threshold:
                break

            track_index, detection_index, _ = best_pair
            matches[track_index] = detection_index
            available_tracks.remove(track_index)
            available_detections.remove(detection_index)

        return matches

    def _create_track(self, bbox: BBox, centroid: Point) -> None:
        track = Track(
            track_id=self.next_track_id,
            initial_centroid=centroid,
            initial_bbox=bbox,
            color_team=bbox.color_label,
        )
        track.configure_kalman(self.config)
        self.tracks.append(track)
        self.next_track_id += 1

    @staticmethod
    def _bbox_centroid(bbox: BBox) -> Point:
        return (bbox.x + bbox.w / 2.0, bbox.y + bbox.h / 2.0)

    @staticmethod
    def _int_point(point: Point) -> Tuple[int, int]:
        return (int(round(point[0])), int(round(point[1])))

    @staticmethod
    def _draw_trajectory(frame: np.ndarray, track: Track) -> None:
        if len(track.history) < 2:
            return

        line_color = (0, 165, 255) if track.color_team != "unknown" else (0, 255, 0)
        points = [HybridTracker._int_point(point) for point in track.history]
        for previous_point, current_point in zip(points[:-1], points[1:]):
            cv2.line(frame, previous_point, current_point, line_color, 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, current_point, 3, line_color, -1, lineType=cv2.LINE_AA)

    @staticmethod
    def _draw_confirmed_track(frame: np.ndarray, track: Track) -> None:
        bbox = track.current_bbox
        if bbox is None:
            return

        x1, y1 = bbox.x, bbox.y
        x2, y2 = bbox.x + bbox.w, bbox.y + bbox.h
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"ID: {track.track_id}"
        if track.color_team != "unknown":
            label = f"{label} {track.color_team}"

        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        text_x = x1
        text_y = max(text_h + 8, y1 - 8)
        cv2.rectangle(
            frame,
            (text_x, text_y - text_h - 6),
            (text_x + text_w + 8, text_y + 4),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            frame,
            label,
            (text_x + 4, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            lineType=cv2.LINE_AA,
        )


def ensure_output_dir(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def setup_window(config: TrackingConfig) -> None:
    cv2.namedWindow(config.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(config.window_name, *config.window_size)


def build_tracking_output_path(detection_config: TeamDetectionConfig) -> str:
    output_path = Path(detection_config.output_path)
    return str(output_path.with_name(f"{output_path.stem}_kalman_tracking{output_path.suffix}"))


def main() -> None:
    args = parse_args()
    detection_config = build_config(args.view)
    tracking_config = TrackingConfig(show_debug=not getattr(args, "no_windows", False))
    detection_config.show_debug = tracking_config.show_debug
    detection_config.show_color_debug = False
    detection_config.output_path = build_tracking_output_path(detection_config)

    detector = TeamDetectionPipeline(detection_config, ColorFilter(ColorFilterConfig()))
    tracker = HybridTracker(tracking_config)
    try:
        evaluator = TrackerEvaluator(label_prefix=detector.gt_prefix)
    except ImportError as exc:
        evaluator = None
        print(f"[WARN] Valutazione tracking disabilitata: {exc}")

    cap = cv2.VideoCapture(detection_config.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Errore apertura video: {detection_config.video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    ensure_output_dir(detection_config.output_path)
    writer = cv2.VideoWriter(
        detection_config.output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
        True,
    )

    if tracking_config.show_debug:
        setup_window(tracking_config)

    frame_count = 0
    frame_idx = 1
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            detections = detector.process_frame(frame)
            tracker.update(detections)
            if evaluator is not None:
                confirmed_tracks = [
                    track
                    for track in tracker.tracks
                    if track.state == "Confirmed"
                ]
                evaluator.update_evaluation(frame_idx, width, height, confirmed_tracks)

            annotated_frame = tracker.draw(frame, detector.roi_points)
            writer.write(annotated_frame)

            if tracking_config.show_debug:
                cv2.imshow(tracking_config.window_name, annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # TRUCCO DI INTERRUZIONE RAPIDA (Opzionale)
            # Rimuovi o commenta queste due righe se vuoi processare tutto il video
            # if frame_idx >= 100:
            #     break

            frame_count += 1
            frame_idx += 1
            if frame_count % 100 == 0:
                confirmed = sum(1 for track in tracker.tracks if track.state == "Confirmed")
                print(
                    f"[INFO] Frame {frame_count} | "
                    f"Detections: {len(detections)} | "
                    f"Tracks: {len(tracker.tracks)} | "
                    f"Confirmed: {confirmed}"
                )
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    if evaluator is not None:
        evaluator.compute_summary()

    print(f"[DONE] {frame_count} frame elaborati. Video salvato in: {detection_config.output_path}")


if __name__ == "__main__":
    main()
