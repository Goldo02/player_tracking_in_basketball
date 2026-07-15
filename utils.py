import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Dict

@dataclass
class BoundingBoxDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 1

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def feet(self):
        """Restituisce il punto centrale inferiore della bounding box (i piedi)."""
        return (int((self.x1 + self.x2) / 2), int(self.y2))

# Estensione richiesta per il tracking
@dataclass
class BoundingBoxTracking(BoundingBoxDetection):
    track_id: int = -1
    
    @classmethod
    def from_tracker(cls, t, frame_width, frame_height):
        """Metodo statico per creare l'oggetto dagli array del tracker."""
        return cls(
            x1=float(np.clip(t[0], 0, frame_width)),
            y1=float(np.clip(t[1], 0, frame_height)),
            x2=float(np.clip(t[2], 0, frame_width)),
            y2=float(np.clip(t[3], 0, frame_height)),
            confidence=float(t[5]),
            class_id=int(t[6]),
            track_id=int(t[4])
        )

class FrameDrawer:
    def __init__(self, frame: np.ndarray):
        self.frame = frame

    
    def draw_boxes(self, boxes: List[BoundingBoxDetection], color=(0, 255, 0), thickness=2,
                   slot_mapping: Optional[Dict[int, int]] = None, show_slot_raw: bool = False,
                   show_reassoc: bool = False):
        """Disegna le box e opzionalmente mostra l'ID dello slot e l'ID raw precedente.

        Args:
            boxes: liste di BoundingBoxDetection / BoundingBoxTracking
            slot_mapping: mapping slot_id -> raw_track_id
            show_slot_raw: se True e slot_mapping fornito, mostra "slot_id (raw raw_id)"
            show_reassoc: se True mostra in alto a destra una notifica di reassociazione
        """
        for box in boxes:
            cv2.rectangle(
                self.frame,
                (int(box.x1), int(box.y1)),
                (int(box.x2), int(box.y2)),
                color,
                thickness,
            )
            if isinstance(box, BoundingBoxTracking):
                if show_slot_raw and slot_mapping and box.track_id in slot_mapping:
                    raw = slot_mapping[box.track_id]
                    label = f"ID: {box.track_id} (raw {raw})"
                else:
                    label = f"ID: {box.track_id}"
                cv2.putText(
                    self.frame, label, (int(box.x1), int(box.y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness
                )

        # Se richiesto, mostra un banner in alto a destra
        if show_reassoc:
            h, w = self.frame.shape[:2]
            text = "reassociation by slot manager"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.7
            thickness_txt = 2
            (txt_w, txt_h), _ = cv2.getTextSize(text, font, scale, thickness_txt)
            margin = 10
            # Rettangolo di sfondo semi-trasparente
            overlay = self.frame.copy()
            x1, y1 = w - txt_w - margin * 2, margin
            x2, y2 = w - margin, margin + txt_h + 8
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, self.frame, 0.4, 0, self.frame)
            cv2.putText(self.frame, text, (x1 + margin, y1 + txt_h), font, scale, (0, 255, 255), thickness_txt)
    def draw_clusters(self, boxes: List[np.ndarray], cluster_ids: List[int], cluster_colors: dict, alpha=0.4):
        """
        Disegna le bounding box con un colore di riempimento trasparente basato sul cluster.
        
        Args:
            boxes: Lista di coordinate [x1, y1, x2, y2]
            cluster_ids: Lista di ID cluster corrispondenti alle box
            cluster_colors: Dizionario {cluster_id: (B, G, R)}
            alpha: Trasparenza dell'overlay (0.0 = invisibile, 1.0 = opaco)
        """
        overlay = self.frame.copy()
        
        for box, cluster_id in zip(boxes, cluster_ids):
            if hasattr(box, 'x1'):
                x1, y1, x2, y2 = map(int, [box.x1, box.y1, box.x2, box.y2])
            else:
                x1, y1, x2, y2 = map(int, box)
            color = cluster_colors.get(cluster_id, (0, 255, 0)) # Default verde
            
            # Disegna il rettangolo pieno sull'overlay
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            
        # Applica la fusione alfa per la trasparenza
        cv2.addWeighted(overlay, alpha, self.frame, 1 - alpha, 0, self.frame)
    
    def draw_roi(self, roi_polygon: np.ndarray, color=(255, 0, 0), thickness=2):
        if roi_polygon is None or roi_polygon.size == 0:
            return
        pts = roi_polygon.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(self.frame, [pts], isClosed=True, color=color, thickness=thickness)

    def draw_tracking_trail(self, trails: dict, color=(0, 255, 255), thickness=2, max_points=20):
        for track_id, points in trails.items():
            if len(points) < 2:
                continue
            
            recent_points = points[-max_points:]
            pts = np.array(recent_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(self.frame, [pts], isClosed=False, color=color, thickness=thickness)

    def get_frame(self) -> np.ndarray:
        return self.frame
    
