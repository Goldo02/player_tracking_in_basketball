import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from ultralytics import YOLO
from video_utils import VideoProcessor, VideoBuffer
from utils import BoundingBoxDetection, FrameDrawer
import os
from tqdm import tqdm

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
    def __init__(self, model_path: str, conf_threshold: float = 0.10, iou_threshold: float = 0.7, imgsz: int = 1280):
        """
        Inizializza il detector YOLO con parametri ottimizzati per la precisione.
        
        :param model_path: Percorso del file .pt
        :param conf_threshold: Soglia di confidenza (abbassata per rilevare soggetti distanti)
        :param iou_threshold: Soglia per la NMS (Non-Maximum Suppression)
        :param imgsz: Dimensione dell'input (aumentata a 1280 per catturare piccoli dettagli)
        """
        self.model = YOLO(model_path)
        self.person_class_id = 1  
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
    
    def predict(self, frame: np.ndarray):
        """Esegue l'inferenza sul frame e ritorna le box rilevate."""
        results = self.model.predict(
            frame, 
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device='cpu',          
            verbose=False       # Riduce il log inutile nella console
        )
        return results[0] # Ritorna il primo risultato, poiché stiamo processando un singolo frame

    def detect(self, frame: np.ndarray) -> List[BoundingBoxDetection]:
        # Esegue l'inferenza con i parametri ottimizzati
        results = self.model.predict(
            frame, 
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device='cpu',          
            verbose=False       # Riduce il log inutile nella console
        )
        
        boxes = []
        for result in results:
            for box in result.boxes:
                # Verifica se la classe predetta corrisponde alla persona
                if int(box.cls) == self.person_class_id:
                    # Estrae coordinate e confidenza
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    boxes.append(BoundingBoxDetection(x1, y1, x2, y2, conf))
        return boxes

if __name__ == "__main__":
    video_path = "./dataset/tracking_02/out13.mp4"
    video_filename = os.path.basename(video_path)
    
    processor = VideoProcessor(video_path, "Detection", True)
    buffer = VideoBuffer("./tmp_output/yolo_detection_result.mp4")
    detector = YoloPersonDetector("./models/best_persons.pt")
    roi_filter = RoiFilter(video_filename)
    
    total_frames = int(processor.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if hasattr(processor, 'cap') else None
    with tqdm(total=total_frames, desc="Elaborazione Frame", unit="fr") as pbar:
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
            pbar.update(1)
            
    processor.close()
    buffer.save()