from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
import cv2
import numpy as np
import os
from ultralytics import YOLO
from evaluation_utils import load_ground_truth_boxes, match_detections_to_ground_truth, print_detection_report

@dataclass
class BBox:
    x: int
    y: int
    w: int
    h: int
    area: int
    aspect_ratio: float
    color_score: float = 0.0
    color_label: str = "unknown"
    color_breakdown: Dict[str, float] = field(default_factory=dict)
    # Debug fields for dynamic merged-blob detection
    w_expected: float = 0.0
    is_yolo_triggered: bool = False


@dataclass
class PipelineDebugData:
    roi_mask: Optional[np.ndarray] = None
    fg_mask_raw: Optional[np.ndarray] = None
    fg_mask_filtered: Optional[np.ndarray] = None
    fg_mask_final: Optional[np.ndarray] = None
    color_debug: Optional[np.ndarray] = None

@dataclass
class ColorFilterConfig:
    min_score: float = 0.12

    # Red isolation: avoid orange/brown parquet tones.
    red_lower_1: Tuple[int, int, int] = (0, 100, 70)
    red_upper_1: Tuple[int, int, int] = (7, 255, 255)
    red_lower_2: Tuple[int, int, int] = (173, 100, 70)
    red_upper_2: Tuple[int, int, int] = (180, 255, 255)

    # White: require some saturation to reject beige/yellow floor reflections.
    white_lower: Tuple[int, int, int] = (0, 45, 190)
    white_upper: Tuple[int, int, int] = (180, 120, 255)

    # Gray / black: require enough saturation to reject neutral shadows on parquet.
    gray_lower: Tuple[int, int, int] = (0, 50, 70)
    gray_upper: Tuple[int, int, int] = (180, 110, 170)
    black_lower: Tuple[int, int, int] = (0, 45, 10)
    black_upper: Tuple[int, int, int] = (180, 140, 75)

    # Parquet exclusion band: orange/yellow-brown wood tones.
    parquet_lower: Tuple[int, int, int] = (10, 50, 40)
    parquet_upper: Tuple[int, int, int] = (25, 150, 255)

    # Floor-blob rejection for detached dark components on parquet.
    floor_blob_labels: Tuple[str, ...] = ("black",)
    floor_blob_bottom_region_ratio: float = 0.62
    floor_blob_min_bottom_minus_top: float = 0.14
    floor_blob_min_mean_y_ratio: float = 0.54

@dataclass
class TeamDetectionConfig:
    video_path: str
    output_path: str

    min_area: int
    min_aspect_ratio: float

    mog2_history: int
    mog2_var_threshold: int

    warmup_frames: int
    steady_learning_rate: float

    binary_threshold: int

    open_kernel_size: Tuple[int, int]
    close_kernel_size: Tuple[int, int]

    roi_points: Tuple[Tuple[int, int], ...]

    show_debug: bool
    show_color_debug: bool
    output_mask_only: bool

    # YOLO refinement config
    yolo_model_path: str = "yolov8n-seg.pt"
    yolo_conf_threshold: float = 0.35
    enable_yolo_refinement: bool = True
    merged_blob_area_ratio: float = 1.8
    yolo_trigger_min_height: int = 325
    max_yolo_calls_per_frame: int = 3
    show_yolo_refinement_debug: bool = True


@dataclass
class FrontalTeamDetectionConfig(TeamDetectionConfig):
    video_path: str = "./dataset/videos/frontal_out13.mp4"
    output_path: str = "./tmp_output/output_mask_frontal.mp4"

    min_area: int = 925
    min_aspect_ratio: float = 1.2

    mog2_history: int = 400
    mog2_var_threshold: int = 64

    warmup_frames: int = 100
    steady_learning_rate: float = 0.001

    binary_threshold: int = 200

    open_kernel_size: Tuple[int, int] = (3, 3)
    close_kernel_size: Tuple[int, int] = (10, 30)

    roi_points: Tuple[Tuple[int, int], ...] = (
        (0, 1295),
        (0, 1678),
        (3840, 1678),
        (3840, 1415),
        (3115, 1000),
        (600, 960),
    )

    show_debug: bool = True
    show_color_debug: bool = False
    output_mask_only: bool = True

@dataclass
class RightTeamDetectionConfig(TeamDetectionConfig):
    video_path: str = "./dataset/videos/right_out2.mp4"
    output_path: str = "./tmp_output/output_mask_right.mp4"

    min_area: int = 1200
    min_aspect_ratio: float = 0.8

    mog2_history: int = 500
    mog2_var_threshold: int = 80

    warmup_frames: int = 150
    steady_learning_rate: float = 0.002

    binary_threshold: int = 180

    open_kernel_size: Tuple[int, int] = (5, 5)
    close_kernel_size: Tuple[int, int] = (5, 15)

    roi_points: Tuple[Tuple[int, int], ...] = (
        (0, 1000),
        (3840, 1000),
        (3840, 1678),
        (0, 1678),
    )

    show_debug: bool = True
    show_color_debug: bool = False
    output_mask_only: bool = True

@dataclass
class LeftTeamDetectionConfig(TeamDetectionConfig):
    video_path: str = "./dataset/videos/left_out4.mp4"
    output_path: str = "./tmp_output/output_mask_left.mp4"
    min_area: int = 800
    min_aspect_ratio: float = 1.0
    mog2_history: int = 400
    mog2_var_threshold: int = 64
    warmup_frames: int = 100
    steady_learning_rate: float = 0.001
    binary_threshold: int = 200
    open_kernel_size: Tuple[int, int] = (3, 3)
    close_kernel_size: Tuple[int, int] = (3, 12)
    roi_points: Tuple[Tuple[int, int], ...] = (
        (0, 1295),
        (0, 1678),
        (3840, 1678),
        (3840, 1415),
        (3115, 1000),
        (600, 960),
    )
    show_debug: bool = True
    show_color_debug: bool = False
    output_mask_only: bool = True


class ColorFilter:
    def __init__(self, config: ColorFilterConfig):
        self.config = config
        self.last_debug_frame: Optional[np.ndarray] = None

    def compute_score(self, frame: np.ndarray, bbox: BBox, foreground_mask: np.ndarray) -> float:
        _, combined_mask, _, _, foreground_area = self._analyze(frame, bbox, foreground_mask)
        return self._mask_score(combined_mask, foreground_area)

    def is_valid(self, frame: np.ndarray, bbox: BBox, foreground_mask: np.ndarray) -> bool:
        score, combined_mask, label, breakdown, _ = self._analyze(frame, bbox, foreground_mask)
        bbox.color_score = score
        bbox.color_label = label
        bbox.color_breakdown = breakdown
        is_valid = score >= self.config.min_score
        if is_valid and self._looks_like_floor_blob(frame, bbox, foreground_mask, combined_mask, label):
            print(
                f"[DEBUG] Rejected floor-like {label} bbox @ ({bbox.x},{bbox.y}) "
                f"- Score: {score:.3f}"
            )
            is_valid = False
        if is_valid:
            print(
                f"[DEBUG] BBox @ ({bbox.x},{bbox.y}) - "
                f"Winner: {label} - Score: {score:.3f}"
            )
        return is_valid

    def _analyze(
        self,
        frame: np.ndarray,
        bbox: BBox,
        foreground_mask: np.ndarray,
    ) -> Tuple[float, np.ndarray, str, Dict[str, float], int]:
        roi = self._extract_roi(frame, bbox)
        foreground_roi = self._extract_roi(foreground_mask, bbox)
        foreground_area = int(cv2.countNonZero(foreground_roi)) if foreground_roi.size > 0 else 0

        if roi.size == 0 or foreground_area == 0:
            self.last_debug_frame = None
            return 0.0, np.zeros((1, 1), dtype=np.uint8), "unknown", {}, foreground_area

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        masks = self._build_masks(hsv)
        combined_mask = np.zeros(roi.shape[:2], dtype=np.uint8)

        scores: Dict[str, float] = {}
        for label, mask in masks.items():
            masked_color = cv2.bitwise_and(mask, foreground_roi)
            combined_mask = cv2.bitwise_or(combined_mask, masked_color)
            scores[label] = self._mask_score(masked_color, foreground_area)

        total_score = self._mask_score(combined_mask, foreground_area)
        best_label = max(scores, key=scores.get) if scores else "unknown"
        self.last_debug_frame = self._compose_debug_frame(roi, masks, foreground_roi, combined_mask, scores, foreground_area)
        return total_score, combined_mask, best_label, scores, foreground_area

    def _extract_roi(self, frame: np.ndarray, bbox: BBox) -> np.ndarray:
        height, width = frame.shape[:2]
        x1 = max(0, bbox.x)
        y1 = max(0, bbox.y)
        x2 = min(width, bbox.x + bbox.w)
        y2 = min(height, bbox.y + bbox.h)
        return frame[y1:y2, x1:x2]

    def _build_masks(self, hsv: np.ndarray) -> Dict[str, np.ndarray]:
        parquet_mask = cv2.inRange(hsv, self.config.parquet_lower, self.config.parquet_upper)
        parquet_exclusion = cv2.bitwise_not(parquet_mask)

        red_1 = cv2.inRange(hsv, self.config.red_lower_1, self.config.red_upper_1)
        red_2 = cv2.inRange(hsv, self.config.red_lower_2, self.config.red_upper_2)
        red_mask = cv2.bitwise_or(red_1, red_2)
        white_mask = cv2.inRange(hsv, self.config.white_lower, self.config.white_upper)
        gray_mask = cv2.inRange(hsv, self.config.gray_lower, self.config.gray_upper)
        black_mask = cv2.inRange(hsv, self.config.black_lower, self.config.black_upper)

        masks = {
            "red": cv2.bitwise_and(red_mask, parquet_exclusion),
            "white": cv2.bitwise_and(white_mask, parquet_exclusion),
            "gray": cv2.bitwise_and(gray_mask, parquet_exclusion),
            "black": cv2.bitwise_and(black_mask, parquet_exclusion),
        }
        return masks

    @staticmethod
    def _mask_score(mask: np.ndarray, bbox_area: int) -> float:
        if bbox_area <= 0:
            return 0.0
        return float(cv2.countNonZero(mask)) / float(bbox_area)

    def _looks_like_floor_blob(
        self,
        frame: np.ndarray,
        bbox: BBox,
        foreground_mask: np.ndarray,
        combined_mask: np.ndarray,
        label: str,
    ) -> bool:
        if label not in self.config.floor_blob_labels:
            return False

        frame_height = frame.shape[0]
        bbox_bottom = bbox.y + bbox.h
        if bbox_bottom < frame_height * self.config.floor_blob_bottom_region_ratio:
            return False

        height = combined_mask.shape[0]
        if height < 3:
            return False

        split_1 = height // 3
        split_2 = (2 * height) // 3
        foreground_roi = self._extract_roi(foreground_mask, bbox)
        top_band = combined_mask[:split_1, :]
        bottom_band = combined_mask[split_2:, :]
        top_foreground = foreground_roi[:split_1, :]
        bottom_foreground = foreground_roi[split_2:, :]

        top_score = self._mask_score(top_band, cv2.countNonZero(top_foreground))
        bottom_score = self._mask_score(bottom_band, cv2.countNonZero(bottom_foreground))

        ys, _ = np.where(combined_mask > 0)
        if len(ys) == 0:
            return False

        mean_y_ratio = float(ys.mean()) / float(height)
        return (
            (bottom_score - top_score) >= self.config.floor_blob_min_bottom_minus_top
            and mean_y_ratio >= self.config.floor_blob_min_mean_y_ratio
        )

    def _compose_debug_frame(
        self,
        roi: np.ndarray,
        masks: Dict[str, np.ndarray],
        foreground_roi: np.ndarray,
        combined_mask: np.ndarray,
        scores: Dict[str, float],
        foreground_area: int,
    ) -> np.ndarray:
        roi_preview = self._resize_panel(roi, target_height=200)
        panels = [roi_preview]

        foreground_panel = self._resize_panel(cv2.cvtColor(foreground_roi, cv2.COLOR_GRAY2BGR), target_height=200)
        cv2.putText(
            foreground_panel,
            f"fg:{foreground_area}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
        )
        panels.append(foreground_panel)

        ordered_masks = [
            ("red", masks["red"]),
            ("white", masks["white"]),
            ("gray", masks["gray"]),
            ("black", masks["black"]),
            ("combined", combined_mask),
        ]

        for label, mask in ordered_masks:
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            panel = self._resize_panel(mask_bgr, target_height=200)
            text = f"{label}:{scores.get(label, self._mask_score(mask, foreground_area)):.3f}"
            cv2.putText(panel, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
            panels.append(panel)

        return cv2.hconcat(panels)

    @staticmethod
    def _resize_panel(image: np.ndarray, target_height: int) -> np.ndarray:
        if image.shape[0] == 0 or image.shape[1] == 0:
            return np.zeros((target_height, target_height, 3), dtype=np.uint8)
        scale = target_height / image.shape[0]
        new_width = max(1, int(image.shape[1] * scale))
        return cv2.resize(image, (new_width, target_height), interpolation=cv2.INTER_NEAREST)


class YoloBlobRefiner:
    """Runs YOLO segmentation on a cropped ROI to split merged blobs."""

    def __init__(self, model_path: str, conf_threshold: float):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def refine(
        self, frame: np.ndarray, bbox: BBox,
    ) -> Tuple[List[BBox], List[np.ndarray]]:
        """Return (sub_detections, global_masks) for persons found in bbox ROI."""
        x1, y1 = max(0, bbox.x), max(0, bbox.y)
        x2 = min(frame.shape[1], bbox.x + bbox.w)
        y2 = min(frame.shape[0], bbox.y + bbox.h)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return [], []

        results = self.model(roi, verbose=False, conf=self.conf_threshold)
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return [], []

        classes = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)

        # Try to get segmentation masks
        has_masks = result.masks is not None and len(result.masks) > 0
        if has_masks:
            raw_masks = result.masks.data.cpu().numpy()  # (N, mask_h, mask_w)

        fh, fw = frame.shape[:2]
        sub_detections: List[BBox] = []
        global_masks: List[np.ndarray] = []

        for idx, (cls_id, conf, box) in enumerate(zip(classes, confs, boxes)):
            if cls_id != 0:  # person only
                continue
            bx1, by1, bx2, by2 = box.tolist()
            w = bx2 - bx1
            h = by2 - by1
            area = w * h
            if area <= 0:
                continue
            sub_detections.append(BBox(
                x=x1 + bx1, y=y1 + by1,
                w=w, h=h, area=area,
                aspect_ratio=h / (w + 1e-5),
            ))

            # Build full-frame mask for this detection
            if has_masks and idx < len(raw_masks):
                roi_mask = cv2.resize(
                    raw_masks[idx], (x2 - x1, y2 - y1),
                    interpolation=cv2.INTER_LINEAR,
                )
                full_mask = np.zeros((fh, fw), dtype=np.uint8)
                full_mask[y1:y2, x1:x2] = (roi_mask > 0.5).astype(np.uint8) * 255
            else:
                # Fallback: filled bbox as mask
                full_mask = np.zeros((fh, fw), dtype=np.uint8)
                cv2.rectangle(full_mask, (x1 + bx1, y1 + by1),
                              (x1 + bx2, y1 + by2), 255, -1)
            global_masks.append(full_mask)

        return sub_detections, global_masks


class TeamDetectionPipeline:
    def __init__(self, config: TeamDetectionConfig, color_filter: ColorFilter):
        self.config = config
        self.color_filter = color_filter
        self.frame_id = 0
        self.yolo_triggers_in_frame = 0
        self._yolo_triggered_bboxes_debug: List[BBox] = []
        self.debug_data = PipelineDebugData()
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=config.mog2_history,
            varThreshold=config.mog2_var_threshold,
            detectShadows=True,
        )
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, config.open_kernel_size)
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, config.close_kernel_size)
        self._recent_areas: deque = deque(maxlen=100)
        self._yolo_refiner: Optional[YoloBlobRefiner] = None
        if config.enable_yolo_refinement:
            self._yolo_refiner = YoloBlobRefiner(config.yolo_model_path, config.yolo_conf_threshold)
        self.roi_points = np.array(config.roi_points, dtype=np.int32)

        # Metrics counters for offline evaluation
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
        # Ground truth directory (expects YOLO txt files)
        self.gt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "labels")
        # Determine prefix for GT files based on view configuration
        if isinstance(config, FrontalTeamDetectionConfig):
            self.gt_prefix = "out13"
        elif isinstance(config, LeftTeamDetectionConfig):
            self.gt_prefix = "out4"
        elif isinstance(config, RightTeamDetectionConfig):
            self.gt_prefix = "out2"
        else:
            self.gt_prefix = ""

    def process_frame(self, frame: np.ndarray) -> List[BBox]:
        self.yolo_triggers_in_frame = 0
        self._yolo_triggered_bboxes_debug = []
        roi_mask = self._build_roi_mask(frame.shape[:2])
        fg_mask_raw, fg_mask_filtered = self._compute_foreground(frame)
        detections, fg_mask_final = self._extract_detections(frame, fg_mask_filtered, roi_mask)

        self.debug_data = PipelineDebugData(
            roi_mask=roi_mask,
            fg_mask_raw=fg_mask_raw,
            fg_mask_filtered=fg_mask_filtered,
            fg_mask_final=fg_mask_final,
            color_debug=self.color_filter.last_debug_frame,
        )

        self.frame_id += 1
        return detections

    def _build_roi_mask(self, frame_shape: Tuple[int, int]) -> np.ndarray:
        roi_mask = np.zeros(frame_shape, dtype=np.uint8)
        cv2.fillPoly(roi_mask, [self.roi_points], 255)
        return roi_mask

    def _compute_foreground(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        learning_rate = -1 if self.frame_id < self.config.warmup_frames else self.config.steady_learning_rate
        fg_mask = self.bg_subtractor.apply(frame, learningRate=learning_rate)
        _, fg_mask = cv2.threshold(
            fg_mask,
            self.config.binary_threshold,
            255,
            cv2.THRESH_BINARY,
        )
        fg_mask_raw = fg_mask.copy()
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel_open)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel_close)
        return fg_mask_raw, fg_mask


    def _load_ground_truth(self, rf_index: int, frame_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
        return load_ground_truth_boxes(
            self.gt_dir,
            self.gt_prefix,
            rf_index,
            frame_shape,
        )

    def _update_metrics(self, detections: List[BBox], frame_shape: Tuple[int, int], rf_index: Optional[int] = None):
        if rf_index is None:
            rf_index = self.frame_id
        gt_boxes = self._load_ground_truth(rf_index, frame_shape)
        if not gt_boxes:
            return
        det_boxes = [(d.x, d.y, d.x + d.w, d.y + d.h) for d in detections]
        tp, fp, fn = match_detections_to_ground_truth(det_boxes, gt_boxes)
        self.total_tp += tp
        self.total_fp += fp
        self.total_fn += fn

    def _final_report(self):
        print_detection_report(self.total_tp, self.total_fp, self.total_fn)

    def _is_potential_merged_blob(self, bbox: BBox, frame_height: int) -> bool:
        """Determine if a bbox is a potential merged blob using dynamic width expectation.

        The expected width for a single player is linearly interpolated based on the
        bottom Y coordinate of the bbox (y_base = y + h). Closer to the camera (larger y_base)
        yields a larger expected width.
        """
        # Compute base Y coordinate (feet of the player)
        y_base = bbox.y + bbox.h
        # Anchor points for interpolation
        y_far = frame_height * 0.5
        w_far = 35.0
        y_near = frame_height * 0.95
        w_near = 110.0
        # Clamp ratio between 0 and 1
        if y_near == y_far:
            ratio = 0.0
        else:
            ratio = (y_base - y_far) / (y_near - y_far)
            ratio = max(0.0, min(1.0, ratio))
        # Expected width for a single player at this distance
        w_expected = w_far + ratio * (w_near - w_far)
        bbox.w_expected = w_expected
        # Apply merged blob detection threshold
        threshold = w_expected * self.config.merged_blob_area_ratio
        if bbox.h > self.config.yolo_trigger_min_height or bbox.w > threshold:
            bbox.is_yolo_triggered = True
            return True
        else:
            bbox.is_yolo_triggered = False
            return False

    def _yolo_candidate_priority(self, bbox: BBox) -> float:
        area_score = float(bbox.area)
        aspect_ratio_score = 1.0 / (1.0 + abs(bbox.aspect_ratio - 2.2))
        height_score = bbox.h / max(1.0, float(self.config.yolo_trigger_min_height))

        if bbox.w_expected > 0:
            width_heuristic_score = bbox.w / max(1.0, bbox.w_expected * self.config.merged_blob_area_ratio)
        else:
            width_heuristic_score = 1.0

        return area_score * (1.0 + aspect_ratio_score + width_heuristic_score + height_score)

    def _extract_detections(
        self,
        frame: np.ndarray,
        fg_mask: np.ndarray,
        roi_mask: np.ndarray,
    ) -> Tuple[List[BBox], np.ndarray]:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask)
        clean_mask = np.zeros_like(fg_mask)
        detections: List[BBox] = []
        temp_yolo_pairs: List[Tuple[BBox, np.ndarray]] = []
        components: List[Tuple[int, BBox, np.ndarray]] = []
        yolo_candidates: List[Tuple[float, BBox]] = []

        for component_id in range(1, num_labels):
            bbox = self._component_to_bbox(stats, component_id)
            if bbox is None:
                continue

            component_mask = (labels == component_id).astype(np.uint8) * 255
            overlap = cv2.bitwise_and(component_mask, roi_mask)
            if cv2.countNonZero(overlap) == 0:
                continue

            components.append((component_id, bbox, component_mask))
            if (self._yolo_refiner is not None
                    and self._is_potential_merged_blob(bbox, frame.shape[0])):
                yolo_candidates.append((self._yolo_candidate_priority(bbox), bbox))

        yolo_candidates.sort(key=lambda item: item[0], reverse=True)
        max_yolo_calls = max(0, self.config.max_yolo_calls_per_frame)
        selected_yolo_bboxes = {
            id(bbox)
            for _, bbox in yolo_candidates[:max_yolo_calls]
        }

        for component_id, bbox, component_mask in components:
            bbox.is_yolo_triggered = id(bbox) in selected_yolo_bboxes

            # Check for merged blob and attempt YOLO refinement
            if (self._yolo_refiner is not None
                    and bbox.is_yolo_triggered):
                self.yolo_triggers_in_frame += 1
                self._yolo_triggered_bboxes_debug.append(bbox)
                sub_dets, yolo_masks = self._yolo_refiner.refine(frame, bbox)
                if len(sub_dets) > 1:
                    # Store merged bbox for debug overlay
                    if not hasattr(self, '_merged_debug'):
                        self._merged_debug = []
                    self._merged_debug.append(bbox)

                    for sub, yolo_m in zip(sub_dets, yolo_masks):
                        if sub.area < self.config.min_area:
                            continue
                        if sub.aspect_ratio < self.config.min_aspect_ratio:
                            continue

                        # Discard sub-detections that are outside the RoI and do not touch the inside
                        sub_roi = roi_mask[sub.y:sub.y+sub.h, sub.x:sub.x+sub.w]
                        if sub_roi.size == 0 or cv2.countNonZero(sub_roi) == 0:
                            continue

                        sub_mask = np.zeros_like(fg_mask)
                        cv2.rectangle(sub_mask,
                                      (sub.x, sub.y),
                                      (sub.x + sub.w, sub.y + sub.h), 255, -1)
                        sub_fg = cv2.bitwise_and(sub_mask, fg_mask)
                        if not self.color_filter.is_valid(frame, sub, sub_fg):
                            continue

                        # Temporarily store validated sub-detection YOLO masks
                        temp_yolo_pairs.append((sub, yolo_m))

                        self._recent_areas.append(sub.area)
                        clean_mask[sub.y:sub.y+sub.h, sub.x:sub.x+sub.w] = \
                            fg_mask[sub.y:sub.y+sub.h, sub.x:sub.x+sub.w]
                        detections.append(sub)
                    continue

            # Normal path
            if not self.color_filter.is_valid(frame, bbox, component_mask):
                continue

            self._recent_areas.append(bbox.area)
            clean_mask[labels == component_id] = 255
            detections.append(bbox)

        # Cap detections to at most 12: sort by area ascending and discard the smallest
        # if len(detections) > 12:
        #     print(f"[DEBUG] Capping detections from {len(detections)} to 12. Sorting by area and discarding the smallest.")
        #     detections.sort(key=lambda x: x.area)
        #     detections = detections[-12:]
            
        #     # Recreate clean_mask using only the kept detections
        #     clean_mask = np.zeros_like(fg_mask)
        #     for det in detections:
        #         clean_mask[det.y:det.y+det.h, det.x:det.x+det.w] = \
        #             fg_mask[det.y:det.y+det.h, det.x:det.x+det.w]

        # Reconstruct _yolo_masks_debug with only the kept sub-detections' masks
        kept_coords = {(d.x, d.y, d.w, d.h) for d in detections}
        self._yolo_masks_debug = [
            m for sub_bbox, m in temp_yolo_pairs
            if (sub_bbox.x, sub_bbox.y, sub_bbox.w, sub_bbox.h) in kept_coords
        ]

        return detections, clean_mask

    def _component_to_bbox(self, stats: np.ndarray, component_id: int) -> Optional[BBox]:
        x = int(stats[component_id, cv2.CC_STAT_LEFT])
        y = int(stats[component_id, cv2.CC_STAT_TOP])
        w = int(stats[component_id, cv2.CC_STAT_WIDTH])
        h = int(stats[component_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        aspect_ratio = h / (w + 1e-5)

        if area < self.config.min_area:
            return None

        if aspect_ratio < self.config.min_aspect_ratio:
            return None

        return BBox(x=x, y=y, w=w, h=h, area=area, aspect_ratio=aspect_ratio)


def draw_top_right_text(
    frame: np.ndarray,
    text: str,
    y: int = 60,
    font_scale: float = 1.2,
    thickness: int = 3,
    color: Tuple[int, int, int] = (0, 255, 255),
) -> None:
    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x = max(30, frame.shape[1] - text_size[0] - 30)
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        lineType=cv2.LINE_AA,
    )


def draw_yolo_trigger_labels(frame: np.ndarray, triggered_bboxes: List[BBox]) -> None:
    for index, bbox in enumerate(triggered_bboxes, start=1):
        label = f"YOLO TRIGGER #{index}"
        text_x = min(frame.shape[1] - 260, bbox.x + bbox.w + 10)
        text_x = max(10, text_x)
        text_y = max(30, bbox.y + 30)
        cv2.putText(
            frame,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            lineType=cv2.LINE_AA,
        )


def draw_detections(
    frame: np.ndarray,
    detections: List[BBox],
    roi_points: np.ndarray,
    merged_blobs: Optional[List[BBox]] = None,
    yolo_triggered_bboxes: Optional[List[BBox]] = None,
    yolo_masks: Optional[List[np.ndarray]] = None,
    show_refinement_debug: bool = False,
    merged_blob_area_ratio: float = 1.8,
    yolo_trigger_count: int = 0,
) -> np.ndarray:
    overlay = frame.copy()
    cv2.polylines(overlay, [roi_points], True, (0, 255, 0), 3)
    output = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    # Debug: draw YOLO segmentation masks in light-blue transparent
    if show_refinement_debug and yolo_masks:
        orange = np.zeros_like(output)
        orange[:] = (255, 200, 0)  # BGR light blue / cyan
        combined_mask = np.zeros(output.shape[:2], dtype=np.uint8)
        for m in yolo_masks:
            combined_mask = cv2.bitwise_or(combined_mask, m)
        mask_bool = combined_mask > 0
        output[mask_bool] = cv2.addWeighted(
            output, 0.55, orange, 0.45, 0,
        )[mask_bool]

    # Debug: draw merged blob bboxes in red
    if show_refinement_debug and merged_blobs:
        for mb in merged_blobs:
            cv2.rectangle(output, (mb.x, mb.y),
                          (mb.x + mb.w, mb.y + mb.h), (0, 0, 255), 3)
            cv2.putText(output, "MERGED", (mb.x, max(20, mb.y - 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    if yolo_triggered_bboxes:
        draw_yolo_trigger_labels(output, yolo_triggered_bboxes)

    for bbox in detections:
        top_left = (bbox.x, bbox.y)
        bottom_right = (bbox.x + bbox.w, bbox.y + bbox.h)
        cv2.rectangle(output, top_left, bottom_right, (0, 255, 0), 2)
        # Debug overlay for expected width and trigger
        if getattr(bbox, "w_expected", 0) > 0:
            y_base = bbox.y + bbox.h
            # Yellow line: expected width
            exp_len = int(bbox.w_expected)
            start_x = int(bbox.x + (bbox.w - exp_len) / 2)
            cv2.line(output, (start_x, y_base + 5), (start_x + exp_len, y_base + 5), (0, 255, 255), 2)
            # Red line: critical threshold
            crit_len = int(bbox.w_expected * merged_blob_area_ratio)
            start_x_red = int(bbox.x + (bbox.w - crit_len) / 2)
            cv2.line(output, (start_x_red, y_base + 12), (start_x_red + crit_len, y_base + 12), (0, 0, 255), 2)
            # Debug text
            txt = f"W: {bbox.w:.1f} / MaxW: {crit_len:.1f}"
            txt_color = (0, 0, 255) if getattr(bbox, "is_yolo_triggered", False) else (0, 255, 0)
            cv2.putText(output, txt, (bbox.x, max(20, bbox.y - 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1)
        label = f"{bbox.color_label}:{bbox.color_score:.2f} A:{bbox.area}"
        cv2.putText(
            output,
            label,
            (bbox.x, max(20, bbox.y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

    # Draw simple detection count text in the top-left corner
    cv2.putText(
        output,
        f"Detections: {len(detections)}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),  # vibrant green matching detections
        3,
        lineType=cv2.LINE_AA
    )
    draw_top_right_text(output, f"YOLO triggers: {yolo_trigger_count}")

    return output


def draw_detections_for_video(
    frame: np.ndarray,
    detections: List[BBox],
    roi_points: np.ndarray,
    yolo_trigger_count: int = 0,
) -> np.ndarray:
    """Draw ONLY the final green BBox rectangles + detection count for the saved video.
    No MERGED boxes, no YOLO masks, no debug overlays."""
    output = frame.copy()
    cv2.polylines(output, [roi_points], True, (0, 255, 0), 2)

    for bbox in detections:
        cv2.rectangle(output, (bbox.x, bbox.y),
                      (bbox.x + bbox.w, bbox.y + bbox.h), (0, 255, 0), 2)
        label = f"{bbox.color_label}:{bbox.color_score:.2f}"
        cv2.putText(output, label, (bbox.x, max(20, bbox.y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Detection count in top-left
    cv2.putText(
        output,
        f"Detections: {len(detections)}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3,
        lineType=cv2.LINE_AA,
    )
    draw_top_right_text(output, f"YOLO triggers: {yolo_trigger_count}")
    return output


def ensure_output_dir(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def setup_windows(show_color_debug: bool) -> None:
    window_names = ["Original", "Detections", "Foreground RAW", "Foreground FINAL"]
    if show_color_debug:
        window_names.append("Color Debug")

    for name in window_names:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, 800, 450)

def parse_args():
    parser = argparse.ArgumentParser(description="Team Detection Pipeline")

    parser.add_argument(
        "view",
        choices=["frontal", "left", "right"],
        help="Tipo di configurazione da utilizzare",
    )

    parser.add_argument(
        "--no-windows",
        action="store_true",
        help="Disable all display windows (headless)",
    )

    return parser.parse_args()



def build_config(view: str):
    if view == "frontal":
        return FrontalTeamDetectionConfig()
    elif view == "left":
        return LeftTeamDetectionConfig()
    elif view == "right":
        return RightTeamDetectionConfig()

    raise ValueError(f"Configurazione non valida: {view}")

def main() -> None:
    args = parse_args()
    config = build_config(args.view)
    color_filter = ColorFilter(ColorFilterConfig()) 
    pipeline = TeamDetectionPipeline(config, color_filter)

    # Global display flag derived from CLI
    display_enabled = not getattr(args, "no_windows", False)

    cap = cv2.VideoCapture(config.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Errore apertura video: {config.video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    ensure_output_dir(config.output_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    # Always write color frames with detection overlays
    writer = cv2.VideoWriter(config.output_path, fourcc, fps, (width, height), True)

    if config.show_debug and display_enabled:
        setup_windows(config.show_color_debug)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            detections = pipeline.process_frame(frame)

            # Update metrics only on synchronized label frames.
            # The video is 25 FPS while GT labels were extracted at 5 FPS
            # (one label file every 5 video frames). Map the current
            # video frame index to the 1-based Roboflow index using:
            # rf_index = (video_frame_idx // 5) + 1
            video_frame_idx = pipeline.frame_id - 1
            if (video_frame_idx % 5) == 0:
                rf_index = (video_frame_idx // 5) + 1
                pipeline._update_metrics(detections, frame.shape[:2], rf_index=rf_index)

            # Grab merged-blob and YOLO masks debug info then reset
            merged_blobs = getattr(pipeline, '_merged_debug', [])
            yolo_triggered_bboxes = getattr(pipeline, '_yolo_triggered_bboxes_debug', [])
            yolo_masks = getattr(pipeline, '_yolo_masks_debug', [])
            pipeline._merged_debug = []
            pipeline._yolo_masks_debug = []

            if config.show_debug and display_enabled:
                detection_frame = draw_detections(
                    frame, detections, pipeline.roi_points,
                    merged_blobs=merged_blobs,
                    yolo_triggered_bboxes=yolo_triggered_bboxes,
                    yolo_masks=yolo_masks,
                    show_refinement_debug=config.show_yolo_refinement_debug,
                    yolo_trigger_count=pipeline.yolo_triggers_in_frame,
                )
                cv2.imshow("Original", frame)
                cv2.imshow("Detections", detection_frame)
                cv2.imshow("Foreground RAW", pipeline.debug_data.fg_mask_raw)
                cv2.imshow("Foreground FINAL", pipeline.debug_data.fg_mask_final)

                if config.show_color_debug and pipeline.debug_data.color_debug is not None:
                    cv2.imshow("Color Debug", pipeline.debug_data.color_debug)

                if cv2.waitKey(30) == 27:
                    break

            # Save clean frame: only green BBox + detection count (no MERGED / YOLO overlays)
            frame_to_save = draw_detections_for_video(
                frame,
                detections,
                pipeline.roi_points,
                yolo_trigger_count=pipeline.yolo_triggers_in_frame,
            )
            writer.write(frame_to_save)
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        # Print final metrics report
        pipeline._final_report()

    print(f"Output salvato in: {config.output_path}")


if __name__ == "__main__":
    main()
