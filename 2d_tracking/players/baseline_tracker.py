import numpy as np
from typing import List
from ultralytics import YOLO  # Assicurati di aver installato: pip install ultralytics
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
        
        # Estrazione delle bounding box tracciate e conversione in BoundingBoxTracking
        tracked_boxes = []
        for r in results:
            if r.boxes is not None and r.boxes.id is not None:
                # Creiamo un iteratore compatto sui dati
                data = zip(r.boxes.xyxy.cpu().numpy(), 
                        r.boxes.conf.cpu().numpy(), 
                        r.boxes.cls.cpu().numpy(), 
                        r.boxes.id.cpu().numpy().astype(int))
                
                for box, conf, cls, tid in data:
                    if int(cls) == self.person_class_id:
                        # Costruiamo l'array t come se fosse l'output standard di un tracker
                        # t = [x1, y1, x2, y2, track_id, conf, class_id]
                        t = [box[0], box[1], box[2], box[3], tid, conf, cls]
                        tracked_boxes.append(BoundingBoxTracking.from_tracker(t, frame_width, frame_height))
                    
        return tracked_boxes