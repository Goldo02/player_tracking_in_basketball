from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class BallDetection:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass
class BallDetectionConfig:
    model_path: str = "./best.pt"
    video_path: str = "./dataset/videos/frontal_out13.mp4"
    output_path: str = "./tmp_output/output_mask_ball.mp4"
    show_debug: bool = True
    window_name: str = "YOLOv8 Inference"
    window_size: Tuple[int, int] = (800, 450)


class YoloBallDetectionPipeline:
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

        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        detections: List[BallDetection] = []

        for box, confidence in zip(boxes, confidences):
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


def ensure_output_dir(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def setup_window(window_name: str, window_size: Tuple[int, int]) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, *window_size)


def main() -> None:
    config = BallDetectionConfig()
    pipeline = YoloBallDetectionPipeline(config)

    cap = cv2.VideoCapture(config.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Errore apertura video: {config.video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    ensure_output_dir(config.output_path)
    writer = cv2.VideoWriter(
        config.output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if config.show_debug:
        setup_window(config.window_name, config.window_size)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated_frame, detections, best_detection = pipeline.process_frame(frame)
            writer.write(annotated_frame)

            # if best_detection is not None:
            #     print(
            #         f"Detections: {len(detections)} | "
            #         f"Best confidence: {best_detection.score:.2f}"
            #     )

            if config.show_debug:
                cv2.imshow(config.window_name, annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Output salvato in: {config.output_path}")


if __name__ == "__main__":
    main()
