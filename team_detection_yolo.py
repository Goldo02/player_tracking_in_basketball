"""
Rilevamento giocatori di basket tramite YOLOv8n-seg.

Utilizza il modello di segmentazione per individuare le persone
all'interno del campo da gioco (escludendo gli spalti) e ne disegna:
  - bounding box (verde)
  - maschera di segmentazione in azzurro trasparente
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import argparse
import cv2
import numpy as np
from ultralytics import YOLO
from evaluation_utils import load_ground_truth_boxes, match_detections_to_ground_truth, print_detection_report


# ---------------------------------------------------------------------------
#  Configurazioni per ciascuna vista (stessi ROI di team_detection.py)
# ---------------------------------------------------------------------------

@dataclass
class ViewConfig:
    video_path: str
    output_path: str
    roi_points: Tuple[Tuple[int, int], ...]
    yolo_model_path: str = "best_persons.pt"
    show_masks: bool = False
    person_class_id: int = 1
    yolo_conf_threshold: float = 0.35
    yolo_imgsz: int = 1920           # risoluzione di inferenza (default YOLO: 640)
    yolo_iou_threshold: float = 0.7  # soglia NMS (default YOLO)
    show_debug: bool = True
    show_assignment_cost_debug: bool = False
    show_color_name_debug: bool = False
    show_cut_silhouette_debug: bool = False


@dataclass
class FrontalViewConfig(ViewConfig):
    video_path: str = "./dataset/videos/frontal_out13.mp4"
    output_path: str = "./tmp_output/yolo_seg_frontal.mp4"
    roi_points: Tuple[Tuple[int, int], ...] = (
        (0, 1295),
        (0, 1678),
        (3840, 1678),
        (3840, 1415),
        (3115, 1000),
        (600, 960),
    )


@dataclass
class RightViewConfig(ViewConfig):
    video_path: str = "./dataset/videos/right_out2.mp4"
    output_path: str = "./tmp_output/yolo_seg_right.mp4"
    roi_points: Tuple[Tuple[int, int], ...] = (
        (0, 1000),
        (3840, 1000),
        (3840, 1678),
        (0, 1678),
    )


@dataclass
class LeftViewConfig(ViewConfig):
    video_path: str = "./dataset/videos/left_out4.mp4"
    output_path: str = "./tmp_output/yolo_seg_left.mp4"
    roi_points: Tuple[Tuple[int, int], ...] = (
        (0, 1295),
        (0, 1678),
        (3840, 1678),
        (3840, 1415),
        (3115, 1000),
        (600, 960),
    )


# ---------------------------------------------------------------------------
#  Detector
# ---------------------------------------------------------------------------

class YoloPlayerDetector:
    """Rileva i giocatori con YOLO e restituisce bounding box + maschere opzionali."""

    def __init__(self, model_path: str, conf_threshold: float = 0.35,
                 imgsz: int = 1920, iou_threshold: float = 0.9,
                 show_masks: bool = True, person_class_id: int = 0):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.iou_threshold = iou_threshold
        self.show_masks = show_masks
        self.person_class_id = person_class_id

    def detect(
        self,
        frame: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Ritorna (boxes_xyxy, masks).

        boxes_xyxy : list di array [x1, y1, x2, y2]
        masks      : list di maschere binarie (H, W) uint8 (0/255)
        """
        results = self.model(
            frame,
            verbose=False, # disabilita log dettagliati per ogni frame
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            iou=self.iou_threshold, 
        )
        result = results[0] # 0 perché stiamo processando un singolo frame

        if result.boxes is None or len(result.boxes) == 0:
            return [], []

        classes = result.boxes.cls.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)

        has_masks = self.show_masks and result.masks is not None and len(result.masks) > 0
        if has_masks:
            raw_masks = result.masks.data.cpu().numpy()  # (N, mask_h, mask_w)

        fh, fw = frame.shape[:2]
        out_boxes: List[np.ndarray] = []
        out_masks: List[np.ndarray] = []

        for idx, (cls_id, box) in enumerate(zip(classes, boxes)):
            if cls_id != self.person_class_id:  # Ignora classi diverse da "person"
                continue
            
            x1, y1, x2, y2 = box
            # Controlla che il centro del bbox cada dentro la ROI del campo
            if roi_mask is not None:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                # Anche il punto al piede (bottom-center) deve stare nella ROI
                foot_y = y2
                foot_x = cx
                # Consideriamo il piede come punto di riferimento principale
                if foot_y < 0 or foot_y >= fh or foot_x < 0 or foot_x >= fw:
                    continue
                if roi_mask[foot_y, foot_x] == 0:
                    # Fallback: controlla anche il centro
                    if cy < 0 or cy >= fh or cx < 0 or cx >= fw:
                        continue
                    if roi_mask[cy, cx] == 0:
                        continue
            
            # Costruisci la maschera a dimensione frame, solo se richiesto
            if has_masks and idx < len(raw_masks):
                resized = cv2.resize(
                    raw_masks[idx],
                    (fw, fh),
                    interpolation=cv2.INTER_LINEAR,
                )
                mask = (resized > 0.5).astype(np.uint8) * 255
                out_masks.append(mask)
            elif self.show_masks:
                # Se il modello non fornisce maschere ma sono richieste, usiamo un rettangolo pieno come fallback
                mask = np.zeros((fh, fw), dtype=np.uint8)
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
                out_masks.append(mask)

            out_boxes.append(box)

        return out_boxes, out_masks

def draw_overlay(
    frame: np.ndarray,
    boxes: List[np.ndarray],
    masks: List[np.ndarray],
    roi_points: np.ndarray,
    mask_color: Tuple[int, int, int] = (255, 200, 0),   # BGR azzurro
    mask_alpha: float = 0.45,
    bbox_color: Tuple[int, int, int] = (0, 255, 0),
    bbox_thickness: int = 2,
) -> np.ndarray:
    """Disegna bounding box e maschere azzurre trasparenti sul frame."""
    output = frame.copy()

    # 1. ROI del campo (bordo verde sottile)
    cv2.polylines(output, [roi_points], isClosed=True, color=(0, 255, 0), thickness=2)

    # 2. Maschere azzurre trasparenti
    if masks:
        color_layer = np.zeros_like(output)
        color_layer[:] = mask_color
        combined = np.zeros(output.shape[:2], dtype=np.uint8)
        for m in masks:
            combined = cv2.bitwise_or(combined, m)
        mask_bool = combined > 0
        blended = cv2.addWeighted(output, 1 - mask_alpha, color_layer, mask_alpha, 0)
        output[mask_bool] = blended[mask_bool]

    # 3. Bounding box
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(output, (x1, y1), (x2, y2), bbox_color, bbox_thickness)

    # Info conteggio
    cv2.putText(
        output,
        f"Players: {len(boxes)}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.8,
        (255, 255, 255),
        4,
    )

    return output


# ---------------------------------------------------------------------------
#  CLI / Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8-seg player detection on basketball court"
    )
    parser.add_argument(
        "view",
        choices=["frontal", "left", "right"],
        help="Vista da utilizzare (frontal | left | right)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Soglia di confidenza YOLO (default: 0.35)",
    )
    parser.add_argument(
        "--pre-trained",
        action="store_true",
        help="Usa il modello YOLOv8n-seg pre-addestrato e mostra le maschere",
    )
    parser.add_argument(
        "--no-windows",
        action="store_true",
        help="Disattiva la visualizzazione a schermo",
    )
    return parser.parse_args()


def build_config(view: str) -> ViewConfig:
    configs = {
        "frontal": FrontalViewConfig,
        "left": LeftViewConfig,
        "right": RightViewConfig,
    }
    if view not in configs:
        raise ValueError(f"Vista non valida: {view}")
    return configs[view]()


def main() -> None:
    args = parse_args()
    config = build_config(args.view)

    if args.pre_trained:
        config.yolo_model_path = "yolov8n-seg.pt"
        config.show_masks = True
        config.person_class_id = 0
    else:
        config.yolo_model_path = "best_persons.pt"
        config.show_masks = False
        config.person_class_id = 1

    if args.conf is not None:
        config.yolo_conf_threshold = args.conf
    if args.no_windows:
        config.show_debug = False

    detector = YoloPlayerDetector(
        model_path=config.yolo_model_path,
        conf_threshold=config.yolo_conf_threshold,
        imgsz=config.yolo_imgsz,
        iou_threshold=config.yolo_iou_threshold,
        show_masks=config.show_masks,
        person_class_id=config.person_class_id,
    )

    gt_dir = str(Path(__file__).resolve().parent / "dataset" / "labels")
    if isinstance(config, FrontalViewConfig):
        gt_prefix = "out13"
    elif isinstance(config, LeftViewConfig):
        gt_prefix = "out4"
    elif isinstance(config, RightViewConfig):
        gt_prefix = "out2"
    else:
        gt_prefix = ""

    total_tp = 0
    total_fp = 0
    total_fn = 0

    # Maschera ROI
    roi_np = np.array(config.roi_points, dtype=np.int32)

    cap = cv2.VideoCapture(config.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {config.video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    # Costruisci la ROI mask una sola volta
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [roi_np], 255)

    # Writer
    output_dir = Path(config.output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(config.output_path, fourcc, fps, (width, height), True)

    if config.show_debug:
        cv2.namedWindow("YOLOv8-seg Player Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("YOLOv8-seg Player Detection", 800, 450)

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            boxes, masks = detector.detect(frame, roi_mask=roi_mask)
            overlay = draw_overlay(frame, boxes, masks, roi_np)

            writer.write(overlay)

            if config.show_debug:
                cv2.imshow("YOLOv8-seg Player Detection", overlay)
                if cv2.waitKey(1) == 27:  # ESC per uscire
                    break

            if frame_count % 5 == 0:
                rf_index = (frame_count // 5) + 1
                gt_boxes = load_ground_truth_boxes(
                    gt_dir,
                    gt_prefix,
                    rf_index,
                    frame.shape[:2],
                )
                det_boxes = [tuple(box.tolist()) for box in boxes]
                tp, fp, fn = match_detections_to_ground_truth(det_boxes, gt_boxes)
                total_tp += tp
                total_fp += fp
                total_fn += fn

            frame_count += 1
            if frame_count % 100 == 0:
                print(f"[INFO] Frame {frame_count} – Giocatori rilevati: {len(boxes)}")
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print_detection_report(total_tp, total_fp, total_fn)
    print(f"[DONE] {frame_count} frame elaborati. Output: {config.output_path}")


if __name__ == "__main__":
    main()
