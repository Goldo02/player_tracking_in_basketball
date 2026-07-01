from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import argparse
import cv2
import numpy as np
from ultralytics import YOLO
from evaluation_utils_ import load_ground_truth_boxes, match_detections_to_ground_truth, print_detection_report


@dataclass
class BallDetection:
    x1: int
    y1: int # Coordinate del punto in alto a sinistra del bounding box
    x2: int
    y2: int # Coordinate del punto in basso a destra del bounding box
    score: float

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass
class CameraView:
    """Configuration for a single camera view."""
    name: str
    video_path: str
    output_path: str


@dataclass
class BallDetectionConfig:
    model_path: str = "./models/best_ball.pt"
    show_debug: bool = True
    window_name: str = "YOLOv8 Inference"
    window_size: Tuple[int, int] = (800, 450)

    def get_views(self) -> List[CameraView]:
        return [
            CameraView(
                name="Left",
                video_path="./dataset/videos/left_out4.mp4",
                output_path="./tmp_output/output_mask_ball_left.mp4",
            ),
            CameraView(
                name="Frontal",
                video_path="./dataset/videos/frontal_out13.mp4",
                output_path="./tmp_output/output_mask_ball_frontal.mp4",
            ),
            CameraView(
                name="Right",
                video_path="./dataset/videos/right_out2.mp4",
                output_path="./tmp_output/output_mask_ball_right.mp4",
            ),
        ]


class YoloBallDetectionPipeline:
    BALL_CLASS_ID = 0

    def __init__(self, config: BallDetectionConfig):
        self.config = config
        self.model = YOLO(config.model_path)

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[BallDetection], Optional[BallDetection]]:
        detections = self.detect_bboxes(frame)
        best_detection = self._get_best_detection(detections)
        annotated_frame = frame.copy()

        self._draw_detections(annotated_frame, detections, best_detection)

        return annotated_frame, detections, best_detection

    def detect_bboxes(self, frame: np.ndarray) -> List[BallDetection]:
        results = self.model(frame, verbose=False)
        result = results[0]

        if len(result.boxes) == 0:
            return []

        classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes.cls is not None else np.zeros(len(result.boxes), dtype=int)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        detections: List[BallDetection] = []

        for cls_id, box, confidence in zip(classes, boxes, confidences):
            if cls_id != self.BALL_CLASS_ID:
                continue
            x1, y1, x2, y2 = box.tolist()
            detections.append(
                BallDetection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=float(confidence),
                )
            )

        return detections

    @staticmethod
    def _get_best_detection(detections: List[BallDetection]) -> Optional[BallDetection]:
        if not detections:
            return None
        return max(detections, key=lambda detection: detection.score)

    @staticmethod
    def _draw_detections(
        frame: np.ndarray,
        detections: List[BallDetection],
        best_detection: Optional[BallDetection],
    ) -> None:
        for detection in detections:
            x1, y1, x2, y2 = detection.xyxy
            is_best = best_detection is detection
            color = (0, 255, 0) if is_best else (0, 0, 255)
            label_prefix = "Ball best" if is_best else "Ball"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{label_prefix} {detection.score:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )


def _draw_view_label(frame: np.ndarray, label: str) -> None:
    """Draw the camera view name as a label in the top-left corner."""
    cv2.putText(
        frame,
        label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def ensure_output_dir(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def setup_window(window_name: str, window_size: Tuple[int, int]) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, *window_size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8 ball detection pipeline")
    parser.add_argument(
        "--no-windows",
        action="store_true",
        help="Disable all OpenCV display windows (headless mode)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BallDetectionConfig()
    pipeline = YoloBallDetectionPipeline(config)
    views = config.get_views()

    gt_dir = str(Path(__file__).resolve().parent / "dataset" / "labels")
    view_prefixes = [
        "out4" if view.name == "Left" else
        "out13" if view.name == "Frontal" else
        "out2"
        for view in views
    ]
    metrics = [{"tp": 0, "fp": 0, "fn": 0} for _ in views]
    frame_indices = [0 for _ in views]

    # Open all video captures
    caps: List[cv2.VideoCapture] = []
    for view in views:
        cap = cv2.VideoCapture(view.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Errore apertura video: {view.video_path}")
        caps.append(cap)

    # Create writers for each view
    writers: List[cv2.VideoWriter] = []
    for cap, view in zip(caps, views):
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        ensure_output_dir(view.output_path)
        writer = cv2.VideoWriter(
            view.output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )
        writers.append(writer)

    if args.no_windows:
        config.show_debug = False

    if config.show_debug:
        for view in views:
            setup_window(view.name, config.window_size)

    try:
        while True:
            all_done = True

            for idx, (cap, view, writer) in enumerate(zip(caps, views, writers)):
                ret, frame = cap.read()
                if not ret:
                    continue

                all_done = False
                annotated_frame, detections, best_detection = pipeline.process_frame(frame)
                _draw_view_label(annotated_frame, view.name)
                writer.write(annotated_frame) # Salva il frame annotato (con bb) nel video di output sostituendo il frame originale

                if frame_indices[idx] % 5 == 0:
                    rf_index = (frame_indices[idx] // 5) + 1
                    gt_boxes = load_ground_truth_boxes(
                        gt_dir,
                        view_prefixes[idx],
                        rf_index,
                        frame.shape[:2],
                        class_ids=[0],
                    )
                    det_boxes = [d.xyxy for d in detections]
                    tp, fp, fn = match_detections_to_ground_truth(det_boxes, gt_boxes)
                    metrics[idx]["tp"] += tp
                    metrics[idx]["fp"] += fp
                    metrics[idx]["fn"] += fn

                frame_indices[idx] += 1

                if config.show_debug:
                    cv2.imshow(view.name, annotated_frame)

            if all_done:
                break

            if config.show_debug:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        for cap in caps:
            cap.release()
        for writer in writers:
            writer.release()
        cv2.destroyAllWindows()

    for idx, view in enumerate(views):
        print(f"Output salvato in: {view.output_path}")
        print(f"[METRICHE {view.name}] TP={metrics[idx]['tp']} FP={metrics[idx]['fp']} FN={metrics[idx]['fn']}")
        print_detection_report(metrics[idx]['tp'], metrics[idx]['fp'], metrics[idx]['fn'])


if __name__ == "__main__":
    main()
