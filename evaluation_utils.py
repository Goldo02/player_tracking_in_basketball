import glob
import contextlib
import io
import os
from typing import Iterable, List, Optional, Tuple

import numpy as np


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


def _get_gt_label_files(
    labels_dir: str,
    label_prefix: str,
    frame_idx: int,
) -> list[str]:
    """Look up ground-truth label files for *frame_idx* (1-based video frame number).

    Priority:
    1. Prefixed Roboflow files: ``{prefix}_frame_{frame_idx:04d}_*.txt``
    2. Plain ``frame_{frame_idx:06d}.txt`` or ``frame_{frame_idx:04d}.txt``
    """
    # 1. Prefixed Roboflow-style files (most common in this project)
    if label_prefix:
        frame_id_4 = f"{frame_idx:04d}"
        pattern = os.path.join(labels_dir, f"{label_prefix}_frame_{frame_id_4}_*.txt")
        matches = glob.glob(pattern)
        if matches:
            return matches

    # 2. Plain frame files (no prefix)
    frame_id_6 = f"{frame_idx:06d}"
    exact_path_6 = os.path.join(labels_dir, f"frame_{frame_id_6}.txt")
    if os.path.exists(exact_path_6):
        return [exact_path_6]

    frame_id_4 = f"{frame_idx:04d}"
    exact_path_4 = os.path.join(labels_dir, f"frame_{frame_id_4}.txt")
    if os.path.exists(exact_path_4):
        return [exact_path_4]

    return []


def _load_ground_truth_centroids(
    gt_dir: str,
    label_prefix: str,
    frame_idx: int,
    frame_shape: Tuple[int, int],
    class_ids: Optional[Iterable[int]] = None,
) -> List[Tuple[float, float]]:
    height, width = frame_shape
    label_files = _get_gt_label_files(gt_dir, label_prefix, frame_idx)
    if not label_files:
        return []

    class_ids_set = set(class_ids) if class_ids is not None else {0}
    centroids: List[Tuple[float, float]] = []
    for file_path in label_files:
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
                if class_ids is not None and class_id not in class_ids_set:
                    continue

                x_center_rel, y_center_rel = values[1], values[2]
                x_center = x_center_rel * width
                y_center = y_center_rel * height
                centroids.append((x_center, y_center))

    return centroids


class BallTrackingEvaluator:
    def __init__(
        self,
        labels_dir: str = "./dataset/labels/",
        label_prefix: str = "",
        class_ids: Optional[Iterable[int]] = None,
        subsample_rate: int = 5,
    ):
        self.labels_dir = labels_dir
        self.label_prefix = label_prefix
        self.class_ids = list(class_ids) if class_ids is not None else [0]
        self.subsample_rate = subsample_rate

        self.total_squared_error: float = 0.0
        self.total_samples: int = 0
        self.source_errors: dict[str, list[float]] = {}
        self.gt_sampled_frames: int = 0
        self.gt_covered_frames: int = 0

    def update_position_error(self, frame_idx: int, img_w: int, img_h: int, tracked_ball) -> None:
        """Evaluate tracking error for *frame_idx* if a GT file exists for that frame."""
        
        # MODIFICA 1: Applica il filtro rigido a 5 fps. 
        # Esegue la valutazione SOLO sui frame del video 1, 6, 11, 16, 21...
        if (frame_idx - 1) % self.subsample_rate != 0:
            return

        # MODIFICA 2: Calcola l'indice reale del file sequenziale di Ground Truth.
        # Video Frame 1  -> File GT 1
        # Video Frame 6  -> File GT 2
        # Video Frame 11 -> File GT 3
        gt_file_idx = ((frame_idx - 1) // self.subsample_rate) + 1

        # Passa gt_file_idx invece di frame_idx alla funzione di caricamento
        gt_centroids = _load_ground_truth_centroids(
            self.labels_dir,
            self.label_prefix,
            gt_file_idx, 
            (img_h, img_w),
            class_ids=self.class_ids,
        )
        if not gt_centroids:
            return

        self.gt_sampled_frames += 1

        if tracked_ball is None:
            return

        if not hasattr(tracked_ball, "center") or not hasattr(tracked_ball, "source"):
            return

        track_center = getattr(tracked_ball, "center")
        track_source = getattr(tracked_ball, "source")
        if track_center is None:
            return

        try:
            track_x, track_y = float(track_center[0]), float(track_center[1])
        except (TypeError, ValueError, IndexError):
            return

        if track_source is None or not isinstance(track_source, str):
            return

        self.gt_covered_frames += 1

        # Per un solo tracker della palla scegliamo il GT più vicino al centro stimato.
        distances = [np.hypot(track_x - gx, track_y - gy) for gx, gy in gt_centroids]
        error = float(min(distances))

        self.total_squared_error += error ** 2
        self.total_samples += 1

        if track_source not in self.source_errors:
            self.source_errors[track_source] = []
        self.source_errors[track_source].append(error ** 2)

    def compute_summary(self) -> None:
        def _rmse_from_squared(errors: list[float]) -> Optional[float]:
            if not errors:
                return None
            return float(np.sqrt(sum(errors) / len(errors)))

        rmse_global = None
        if self.total_samples > 0:
            rmse_global = float(np.sqrt(self.total_squared_error / self.total_samples))

        coverage = (
            float(self.gt_covered_frames) / self.gt_sampled_frames * 100.0
            if self.gt_sampled_frames > 0
            else 0.0
        )

        print("\n" + "=" * 40 + "\nREPORT RMSE BALL TRACKING\n" + "=" * 40)
        print(f"GT sampled frames: {self.gt_sampled_frames}")
        print(f"GT-covered frames: {self.gt_covered_frames}")
        print(f"Tracking Coverage Rate: {coverage:.2f}%")
        print("---------------------------------")
        if rmse_global is not None:
            print(f"RMSE Globale: {rmse_global:.2f} px")
        else:
            print("RMSE Globale: N/A (nessun frame di tracking valido)")

        for source_name, errors in sorted(self.source_errors.items()):
            rmse_val = _rmse_from_squared(errors)
            if rmse_val is not None:
                print(f"RMSE {source_name}: {rmse_val:.2f} px")
            else:
                print(f"RMSE {source_name}: N/A")


class TrackerEvaluator:
    def __init__(
        self,
        labels_dir: str = "./dataset/labels/",
        label_prefix: str = "",
        iou_threshold: float = 0.5,
    ):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                import motmetrics as motmetrics_module
        except Exception as exc:
            raise ImportError(
                "La libreria 'motmetrics' non e' disponibile o ha dipendenze "
                "incompatibili con l'ambiente corrente. Installa/aggiorna con: "
                "pip install --upgrade --force-reinstall motmetrics pandas pyarrow"
            ) from exc

        self.labels_dir = labels_dir
        self.label_prefix = label_prefix
        self.iou_threshold = iou_threshold
        self.motmetrics = motmetrics_module
        # Use auto_id=False so that external IDs (gt and tracker) are used directly
        self.acc = self.motmetrics.MOTAccumulator(auto_id=False)
        self._has_updates = False
        # contatore cumulativo di id switches rilevati usando motmetrics
        self.num_switches: int = 0
        # nome usato per le metriche correnti in motmetrics
        self._motmetrics_summary_name = "current"
        # valori temporanei per disegno/debug; motmetrics fornisce solo counter aggregato
        self.last_switch_tracker_ids: set[int] = set()
        self.last_switch_frame_idx: Optional[int] = None

    def _load_gt_frame(
        self,
        frame_idx: int,
        img_w: int,
        img_h: int,
    ) -> Optional[Tuple[List[int], List[Tuple[int, int, int, int]]]]:
        label_files = self._find_label_files(frame_idx)
        if not label_files:
            return None

        gt_ids: List[int] = []
        gt_boxes: List[Tuple[int, int, int, int]] = []

        for file_path in label_files:
            with open(file_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        values = list(map(float, parts[:5]))
                    except ValueError:
                        continue

                    gt_id = int(values[0])
                    if gt_id == 0:
                        continue

                    box = yolo_to_absolute(values, img_w, img_h)
                    gt_ids.append(gt_id)
                    gt_boxes.append(box)

        if not gt_ids:
            return None

        return gt_ids, gt_boxes

    def update_evaluation(
        self,
        frame_idx: int,
        img_w: int,
        img_h: int,
        confirmed_tracks,
    ) -> None:
        gt_frame = self._load_gt_frame(frame_idx, img_w, img_h)
        if gt_frame is None:
            return

        gt_ids, gt_boxes = gt_frame
        if not gt_boxes:
            return

        tracker_ids = []
        tracker_boxes = []
        for track in confirmed_tracks:
            track_box = self._track_box(track)
            if track_box is None:
                continue
            tracker_ids.append(track.track_id)
            tracker_boxes.append(track_box)

        dist_matrix = np.full((len(gt_boxes), len(tracker_boxes)), np.nan, dtype=float)
        for gt_idx, gt_box in enumerate(gt_boxes):
            for track_idx, track_box in enumerate(tracker_boxes):
                overlap = iou(gt_box, track_box)
                if overlap >= self.iou_threshold:
                    dist_matrix[gt_idx, track_idx] = 1.0 - overlap

        # aggiorna l'accumulatore motmetrics
        self.acc.update(gt_ids, tracker_ids, dist_matrix, frameid=frame_idx)
        self._has_updates = True
        self._recompute_switches()

    def compute_summary(self) -> None:
        if not self._has_updates:
            print("\n" + "=" * 40 + "\nREPORT METRICHE DI TRACKING\n" + "=" * 40)
            print("Nessuna valutazione valida disponibile. Verifica che il percorso delle etichette e il prefisso siano corretti.")
            return

        mh = self.motmetrics.metrics.create()
        summary = mh.compute(
            self.acc,
            metrics=["mota", "idf1", "num_switches", "idp", "idr"],
            name="Hybrid Tracker Baseline",
        )
        print("\n" + "=" * 40 + "\nREPORT METRICHE DI TRACKING\n" + "=" * 40)
        print(self.motmetrics.io.render_summary(summary, formatters=mh.formatters))

    def _recompute_switches(self) -> None:
        try:
            mh = self.motmetrics.metrics.create()
            summary = mh.compute(
                self.acc,
                metrics=["num_switches"],
                name=self._motmetrics_summary_name,
            )
            self.num_switches = int(summary.at["num_switches", self._motmetrics_summary_name])
        except Exception:
            self.num_switches = 0

    def _find_label_files(self, frame_idx: int) -> List[str]:
        frame_id_6 = f"{frame_idx:06d}"
        exact_path = os.path.join(self.labels_dir, f"frame_{frame_id_6}.txt")
        if os.path.exists(exact_path):
            return [exact_path]

        if self.label_prefix:
            # Prova a trovare il file più vicino se non esiste l'esatto
            # Cerca i file che matchano il pattern
            pattern = os.path.join(self.labels_dir, f"{self.label_prefix}_frame_*.txt")
            all_files = glob.glob(pattern)
            
            if all_files:
                # Estrai il numero del frame da ogni file
                frame_numbers = []
                for f in all_files:
                    try:
                        # Pattern: {prefix}_frame_{rf_index:04d}_*.txt
                        # Estrai il numero tra "frame_" e "_"
                        basename = os.path.basename(f)
                        parts = basename.split('_')
                        if len(parts) >= 3 and parts[0] == self.label_prefix and parts[1] == "frame":
                            rf_idx = int(parts[2])
                            # Converti rf_index back to video frame_idx
                            # rf_idx 1 -> frame_idx 1, rf_idx 2 -> frame_idx 6, etc.
                            video_frame = (rf_idx - 1) * 5 + 1
                            frame_numbers.append((video_frame, f))
                    except (ValueError, IndexError):
                        pass
                
                if frame_numbers:
                    # Ordina per frame number
                    frame_numbers.sort(key=lambda x: x[0])
                    
                    # Trova il file più vicino
                    closest_frame = min(frame_numbers, key=lambda x: abs(x[0] - frame_idx))
                    return [closest_frame[1]]
        
        return []

    @staticmethod
    def _track_box(track) -> Optional[Tuple[int, int, int, int]]:
        bbox = getattr(track, "current_bbox", None)
        if bbox is None:
            return None
        return (bbox.x, bbox.y, bbox.x + bbox.w, bbox.y + bbox.h)
