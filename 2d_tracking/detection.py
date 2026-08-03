import abc
import argparse
import os
from typing import List

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import RTDETR, YOLO

from utils import BoundingBoxDetection, FrameDrawer
from video_utils import VideoBuffer, VideoProcessor


class RoiFilter:
    def __init__(self, video_name: str):
        """
        Inizializza il filtro selezionando la maschera in base al nome del video.
        """
        self.roi_polygon = self._get_mask_by_name(video_name)

    def _get_mask_by_name(self, name: str) -> np.ndarray:
        """Contiene la logica di mappatura delle ROI."""
        if "out13" in name:
            # ROI Frontale (mantenuta originale)
            return np.array([(0, 1295), (0, 1678), (3840, 1678), (3840, 1415), (3115, 1000), (600, 960)], dtype=np.int32)
        elif "out4" in name:
            # Nuova ROI per out4
            return np.array([(2500, 2160), (3840, 1500), (3840, 950), (550, 0), (0, 0), (0, 2160)], dtype=np.int32)
        elif "out2" in name:
            # Nuova ROI per out2
            return np.array([(1000, 2160), (0, 1650), (0, 540), (2780, 0), (3840, 0), (3840, 2160)], dtype=np.int32)
        else:
            print(f"Attenzione: Nessuna ROI definita per {name}. Il filtro sarà disabilitato.")
            return np.array([], dtype=np.int32)

    def filter(self, boxes: List[BoundingBoxDetection]) -> List[BoundingBoxDetection]:
        """Scarta le box la cui base (piedi) non cade all'interno della maschera ROI."""
        if self.roi_polygon.size == 0:
            return boxes

        filtered_boxes = []
        for box in boxes:
            feet_x, feet_y = box.feet
            point = (float(feet_x), float(feet_y))

            if cv2.pointPolygonTest(self.roi_polygon, point, False) >= 0:
                filtered_boxes.append(box)
        return filtered_boxes

    def get_mask(self) -> np.ndarray:
        return self.roi_polygon


class Detector(abc.ABC):
    """Abstract base class for detectors. Concrete detectors must implement `predict` and `detect`."""

    def __init__(self, model_path: str, conf_threshold: float, class_id: int):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.class_id = class_id

    @abc.abstractmethod
    def predict(self, frame: np.ndarray):
        raise NotImplementedError

    @abc.abstractmethod
    def detect(self, frame: np.ndarray) -> List[BoundingBoxDetection]:
        raise NotImplementedError


class YoloDetector(Detector):
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.10,
        iou_threshold: float = 0.7,
        imgsz: int = 640,
        class_id: int = 1,
        device: str = "cpu",
    ):
        super().__init__(model_path=model_path, conf_threshold=conf_threshold, class_id=class_id)
        self.model = YOLO(model_path)
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device

    def predict(self, frame: np.ndarray):
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        return results[0]

    def detect(self, frame: np.ndarray) -> List[BoundingBoxDetection]:
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        boxes = []
        for result in results:
            for box in result.boxes:
                if int(box.cls) == self.class_id:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    boxes.append(BoundingBoxDetection(x1, y1, x2, y2, conf, class_id=self.class_id))
        return boxes


class RTDETRDetector(Detector):
    """RT-DETR detector built on the RTDETR backend from Ultralytics."""

    def __init__(
        self,
        model_path: str = "rtdetr-l.pt",
        conf_threshold: float = 0.30,
        imgsz: int = 640,
        class_id: int = 1,
        device: str = "cpu",
    ):
        super().__init__(model_path=model_path, conf_threshold=conf_threshold, class_id=class_id)

        if not model_path:
            model_path = "rtdetr-l.pt"

        if os.path.exists(model_path):
            self.model_path = model_path
        else:
            self.model_path = model_path
            print(f"⚠️ RT-DETR model not found at {model_path}; falling back to the Ultralytics pretrained model 'rtdetr-l.pt'.")
            model_path = "rtdetr-l.pt"

        self.model = RTDETR(model_path)
        self.imgsz = imgsz
        self.device = device

    def predict(self, frame: np.ndarray):
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            device=self.device,
            stream=False,
            verbose=False,
        )
        return results[0]

    def detect(self, frame: np.ndarray) -> List[BoundingBoxDetection]:
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            device=self.device,
            stream=False,
            verbose=False,
        )

        boxes = []
        for result in results:
            for box in result.boxes:
                if int(box.cls) == self.class_id:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    boxes.append(BoundingBoxDetection(x1, y1, x2, y2, conf, class_id=self.class_id))
        return boxes


if __name__ == "__main__":
    video_path = "../dataset/tracking_02/out13.mp4"
    video_filename = os.path.basename(video_path)

    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", choices=["yolo", "rt-detr"], default="yolo", help="Determinare quale detector usare")
    parser.add_argument("--type", choices=["person", "ball"], default="person", help="Scegli se eseguire il detector delle persone o della palla")
    parser.add_argument("--imgsz", type=int, default=None, help="Dimensione dell'input per il detector (override del default)")
    parser.add_argument("--no-display", action="store_true", help="Disabilita visualizzazione live")
    args = parser.parse_args()

    object_type = args.type
    if object_type == "ball":
        class_id = 0
        model_path = "../models/yolo_ball_detector.pt" if args.detector == "yolo" else "../models/rt-detr_detector.pt"
    else:
        class_id = 1
        model_path = "../models/yolo_persons_detector.pt" if args.detector == "yolo" else "../models/rt-detr_detector.pt"

    processor = VideoProcessor(video_path, "Detection", not args.no_display)
    buffer = VideoBuffer(f"./tmp_output/{object_type}_detection_result_{args.detector}.mp4")

    imgsz = args.imgsz
    if args.detector == "yolo":
        detector = YoloDetector(model_path, class_id=class_id, imgsz=imgsz if imgsz is not None else 1280)
    else:
        detector = RTDETRDetector(model_path, class_id=class_id, imgsz=imgsz if imgsz is not None else 640)

    roi_filter = RoiFilter(video_filename) if object_type == "person" else None

    total_frames = int(processor.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if hasattr(processor, 'cap') else None
    with tqdm(total=total_frames, desc="Elaborazione Frame", unit="fr") as pbar:
        for _, frame in processor:
            frame_drawer = FrameDrawer(frame)

            detections = detector.detect(frame)
            detections_to_draw = roi_filter.filter(detections) if roi_filter is not None else detections

            frame_drawer.draw_boxes(detections_to_draw, color=(0, 255, 0), thickness=2, show_confidence=True)
            if roi_filter is not None:
                frame_drawer.draw_roi(roi_filter.get_mask(), color=(255, 0, 0), thickness=2)

            drawn_frame = frame_drawer.get_frame()
            buffer.add_frame(drawn_frame)
            processor.display(drawn_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            pbar.update(1)

    processor.close()
    buffer.save()