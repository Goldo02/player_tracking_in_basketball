import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from ultralytics import YOLO
from video_utils import VideoProcessor, VideoBuffer
from utils import BoundingBoxDetection, FrameDrawer
import os

class RoiFilter:
    def __init__(self, video_name: str):
        """
        Inizializza il filtro selezionando la maschera in base al nome del video.
        """
        self.roi_polygon = self._get_mask_by_name(video_name)

    def _get_mask_by_name(self, name: str) -> np.ndarray:
        """Contiene la logica di mappatura delle ROI."""
        if "out13" in name or "out4" in name:
            # ROI Frontale / Sinistra
            return np.array([(0, 1295), (0, 1678), (3840, 1678), (3840, 1415), (3115, 1000), (600, 960)], dtype=np.int32)
        elif "out2" in name:
            # ROI Destra
            return np.array([(0, 1000), (3840, 1000), (3840, 1678), (0, 1678)], dtype=np.int32)
        else:
            print(f"Attenzione: Nessuna ROI definita per {name}. Il filtro sarà disabilitato.")
            return np.array([], dtype=np.int32)

    def filter(self, boxes: List[BoundingBoxDetection]) -> List[BoundingBoxDetection]:
        """Scarta le box la cui base (piedi) non cade all'interno della maschera ROI."""
        if self.roi_polygon.size == 0:
            return boxes
            
        filtered_boxes = []
        for box in boxes:
            # Utilizziamo la property feet definita nella dataclass
            feet_x, feet_y = box.feet
            point = (float(feet_x), float(feet_y))
            
            # cv2.pointPolygonTest: restituisce +1 se dentro, -1 se fuori, 0 se sul bordo
            if cv2.pointPolygonTest(self.roi_polygon, point, False) >= 0:
                filtered_boxes.append(box)
        return filtered_boxes

    def get_mask(self) -> np.ndarray:
        return self.roi_polygon

class YoloPersonDetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        self.person_class_id = 1 # ID della classe "person" nel modello YOLO

    def detect(self, frame: np.ndarray) -> List[BoundingBoxDetection]:
        results = self.model(frame)
        boxes = []
        for result in results:
            for box in result.boxes:
                if box.cls == self.person_class_id:
                    boxes.append(BoundingBoxDetection(*box.xyxy[0], box.conf))
        return boxes

if __name__ == "__main__":
    video_path = "./dataset/tracking_02/out13.mp4"
    video_filename = os.path.basename(video_path)
    
    processor = VideoProcessor(video_path)
    buffer = VideoBuffer("./tmp_output/yolo_detection_result.mp4")
    detector = YoloPersonDetector("./best_persons.pt")
    roi_filter = RoiFilter(video_filename)
    
    for idx, frame in processor:
        frame_drawer = FrameDrawer(frame)

        detections = detector.detect(frame)
        
        valid_boxes = roi_filter.filter(detections)
        
        frame_drawer.draw_boxes(valid_boxes, color=(0, 255, 0), thickness=2)
        frame_drawer.draw_roi(roi_filter.get_mask(), color=(255, 0, 0), thickness=2)

        drawn_frame = frame_drawer.get_frame()
            
        buffer.add_frame(drawn_frame)
        processor.display(drawn_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    processor.close()
    buffer.save()