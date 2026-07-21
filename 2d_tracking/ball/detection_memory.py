from typing import Dict, List
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../players')))

from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer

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