import glob
import os
from typing import Iterable, List, Optional, Tuple


def yolo_to_absolute(yolo_box: Iterable[float], img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    cls_id, xc, yc, w, h = yolo_box
    abs_w = w * img_w
    abs_h = h * img_h
    x1 = int((xc - w / 2) * img_w)
    y1 = int((yc - h / 2) * img_h)
    x2 = int(x1 + abs_w)
    y2 = int(y1 + abs_h)
    return x1, y1, x2, y2


def iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def load_ground_truth_boxes(
    gt_dir: str,
    gt_prefix: str,
    rf_index: int,
    frame_shape: Tuple[int, int],
    class_ids: Optional[Iterable[int]] = None,
) -> List[Tuple[int, int, int, int]]:
    height, width = frame_shape
    frame_id_str = str(rf_index).zfill(4)
    pattern = os.path.join(gt_dir, f"{gt_prefix}_frame_{frame_id_str}_*.txt")
    files = glob.glob(pattern)
    if not files:
        return []

    gt_boxes: List[Tuple[int, int, int, int]] = []
    for file_path in files:
        with open(file_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    values = list(map(float, parts[:5]))
                except ValueError:
                    continue
                class_id = int(values[0])
                if class_ids is not None and class_id not in class_ids:
                    continue
                gt_boxes.append(yolo_to_absolute(values, width, height))
    return gt_boxes


def match_detections_to_ground_truth(
    det_boxes: List[Tuple[int, int, int, int]],
    gt_boxes: List[Tuple[int, int, int, int]],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int]:
    if not gt_boxes:
        return 0, len(det_boxes), 0
    if not det_boxes:
        return 0, 0, len(gt_boxes)

    matched_gt = set()
    tp = 0
    fp = 0
    for dbox in det_boxes:
        best_iou = 0.0
        best_gt_idx = -1
        for gi, gbox in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            current_iou = iou(dbox, gbox)
            if current_iou > best_iou:
                best_iou = current_iou
                best_gt_idx = gi
        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def print_detection_report(tp: int, fp: int, fn: int) -> None:
    precision = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
    print("--- REPORT METRICHE DETECTION ---")
    print(f"Veri Positivi Totali (VP): {tp}")
    print(f"Falsi Positivi Totali (FP): {fp}")
    print(f"Falsi Negativi Totali (FN): {fn}")
    print("---------------------------------")
    print(f"PRECISION: {precision:.2f}%")
    print(f"RECALL:    {recall:.2f}%")
