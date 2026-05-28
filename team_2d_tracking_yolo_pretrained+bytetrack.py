"""
Tracking multi-oggetto 2D dei giocatori di basket tramite YOLOv8 (yolov8n-seg) e ByteTrack.

Estende la logica di detection di team_detection_yolo_pretrained.py integrando il tracking,
la visualizzazione degli ID dei giocatori e le loro traiettorie (foot-point tracking).
"""

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Riuso obbligatorio dei componenti dal file base
from team_detection_yolo_pretrained import (
    ViewConfig,
    FrontalViewConfig,
    LeftViewConfig,
    RightViewConfig,
    YoloPlayerDetector,
    draw_overlay as base_draw_overlay,
    build_config,
    parse_args
)


class YoloPlayerTracker(YoloPlayerDetector):
    """Estende YoloPlayerDetector per aggiungere il tracking multi-oggetto (ByteTrack)
       e la gestione delle traiettorie dei giocatori."""

    def __init__(self, model_path: str, conf_threshold: float = 0.35,
                 imgsz: int = 1920, iou_threshold: float = 0.9):
        super().__init__(model_path, conf_threshold, imgsz, iou_threshold)
        # Struttura per tracciare le traiettorie
        self.track_history: Dict[int, deque] = {}

    def detect(
        self,
        frame: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
        """Rileva e traccia i giocatori (classe 'person') con YOLOv8-seg e ByteTrack.

        Ritorna (boxes_xyxy, masks, track_ids).
        """
        # Eseguiamo il tracking integrato usando ByteTrack
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            iou=self.iou_threshold,
        )
        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            # Pulisce la history se non ci sono elementi tracciati
            self.track_history.clear()
            return [], [], []

        classes = result.boxes.cls.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        
        # Estrazione tracking ID
        if result.boxes.id is not None:
            track_ids = result.boxes.id.cpu().numpy().astype(int)
        else:
            track_ids = np.array([-1] * len(boxes))

        has_masks = result.masks is not None and len(result.masks) > 0
        if has_masks:
            raw_masks = result.masks.data.cpu().numpy()  # (N, mask_h, mask_w)

        fh, fw = frame.shape[:2]
        out_boxes: List[np.ndarray] = []
        out_masks: List[np.ndarray] = []
        out_ids: List[int] = []

        # Riuso logica ROI e filtri di classe dal file base
        for idx, (cls_id, box, track_id) in enumerate(zip(classes, boxes, track_ids)):
            if cls_id != self.PERSON_CLASS_ID:
                continue

            x1, y1, x2, y2 = box
            # Controlla che il piede o il centro cadano all'interno della ROI
            if roi_mask is not None:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                foot_y = y2
                foot_x = cx
                if foot_y < 0 or foot_y >= fh or foot_x < 0 or foot_x >= fw:
                    continue
                if roi_mask[foot_y, foot_x] == 0:
                    # Fallback: controlla anche il centro
                    if cy < 0 or cy >= fh or cx < 0 or cx >= fw:
                        continue
                    if roi_mask[cy, cx] == 0:
                        continue

            # Costruisci la maschera a dimensione frame
            if has_masks and idx < len(raw_masks):
                resized = cv2.resize(
                    raw_masks[idx],
                    (fw, fh),
                    interpolation=cv2.INTER_LINEAR,
                )
                mask = (resized > 0.5).astype(np.uint8) * 255
            else:
                # Fallback: rettangolo pieno come maschera
                mask = np.zeros((fh, fw), dtype=np.uint8)
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

            out_boxes.append(box)
            out_masks.append(mask)
            out_ids.append(int(track_id))

        # Gestione trajectories & Cleanup: rimuovere track_history di ID non più presenti
        active_ids = set(out_ids)
        self.track_history = {tid: hist for tid, hist in self.track_history.items() if tid in active_ids}

        # Aggiungi nuovi punti di foot-point tracking
        for box, track_id in zip(out_boxes, out_ids):
            if track_id < 0:
                continue
            x1, y1, x2, y2 = box
            cx = int((x1 + x2) // 2)
            cy = int(y2)
            if track_id not in self.track_history:
                self.track_history[track_id] = deque(maxlen=30)
            self.track_history[track_id].append((cx, cy))

        return out_boxes, out_masks, out_ids


def draw_overlay(
    frame: np.ndarray,
    boxes: List[np.ndarray],
    masks: List[np.ndarray],
    track_ids: List[int],
    track_history: Dict[int, deque],
    roi_points: np.ndarray,
    mask_color: Tuple[int, int, int] = (255, 200, 0),   # BGR azzurro trasparente
    mask_alpha: float = 0.45,
    bbox_color: Tuple[int, int, int] = (0, 255, 0),
    bbox_thickness: int = 2,
) -> np.ndarray:
    """Disegna bounding box, maschere azzurre e ROI riusando il disegno base,
       e lo estende con l'overlay degli ID dei tracker e le traiettorie storiche (gialle)."""
    # 1. Riuso del disegno overlay base per mascheramento, ROI e conteggio
    output = base_draw_overlay(
        frame,
        boxes,
        masks,
        roi_points,
        mask_color=mask_color,
        mask_alpha=mask_alpha,
        bbox_color=bbox_color,
        bbox_thickness=bbox_thickness
    )

    # 2. Disegna ID sopra ciascun bounding box
    for box, track_id in zip(boxes, track_ids):
        if track_id < 0:
            continue
        x1, y1, x2, y2 = box
        label = f"ID: {track_id}"
        
        # Calcola le dimensioni del testo per lo sfondo nero
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        txt_y = max(y1 - 8, h + 8)
        txt_x = int(x1)
        
        # Sfondo nero per migliorare la leggibilità dell'ID
        cv2.rectangle(output, (txt_x, txt_y - h - 4), (txt_x + w + 4, txt_y + 4), (0, 0, 0), -1)
        # Testo bianco
        cv2.putText(
            output,
            label,
            (txt_x + 2, txt_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            lineType=cv2.LINE_AA
        )

    # 3. Disegna trajectories (linee gialle)
    for track_id, points in track_history.items():
        if len(points) < 2:
            continue
        # Disegna segmenti consecutivi per la traiettoria
        for i in range(1, len(points)):
            pt1 = points[i - 1]
            pt2 = points[i]
            # Linea gialla (BGR: 0, 255, 255)
            cv2.line(output, pt1, pt2, (0, 255, 255), thickness=3, lineType=cv2.LINE_AA)
            # Cerchietto arancione sui nodi per estetica premium
            cv2.circle(output, pt2, 4, (0, 165, 255), -1)

    return output


def main() -> None:
    args = parse_args()
    config = build_config(args.view)

    if args.conf is not None:
        config.yolo_conf_threshold = args.conf
    if args.no_windows:
        config.show_debug = False

    # Personalizziamo il percorso dell'output per evidenziare il tracking
    config.output_path = config.output_path.replace("yolo_seg_", "yolo_track_")

    # Inizializziamo il tracker esteso
    tracker = YoloPlayerTracker(
        model_path=config.yolo_model_path,
        conf_threshold=config.yolo_conf_threshold,
        imgsz=config.yolo_imgsz,
        iou_threshold=config.yolo_iou_threshold,
    )

    # Maschera ROI
    roi_np = np.array(config.roi_points, dtype=np.int32)

    # Riuso pipeline video
    cap = cv2.VideoCapture(config.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {config.video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # Costruisci la ROI mask una sola volta
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [roi_np], 255)

    # Scrittore video
    Path(config.output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(config.output_path, fourcc, fps, (width, height), True)

    window_name = "YOLOv8-seg Player Tracking + ByteTrack"
    if config.show_debug:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 450)

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Eseguiamo il tracking & estrazione
            boxes, masks, track_ids = tracker.detect(frame, roi_mask=roi_mask)
            
            # Estensione e composizione dell'overlay sul frame
            overlay = draw_overlay(
                frame=frame,
                boxes=boxes,
                masks=masks,
                track_ids=track_ids,
                track_history=tracker.track_history,
                roi_points=roi_np
            )

            # Scrittura su file
            writer.write(overlay)

            # Visualizzazione debug a schermo
            if config.show_debug:
                cv2.imshow(window_name, overlay)
                if cv2.waitKey(1) == 27:  # ESC per uscire
                    break

            frame_count += 1
            if frame_count % 100 == 0:
                print(f"[INFO] Frame {frame_count} – Giocatori tracciati attivi: {len(boxes)}")
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"[DONE] {frame_count} frame elaborati correttamente. Video salvato in: {config.output_path}")


if __name__ == "__main__":
    main()
