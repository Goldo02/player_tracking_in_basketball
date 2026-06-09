"""
Tracking multi-oggetto 2D dei giocatori di basket tramite YOLOv8 (yolov8n-seg) e ByteTrack.

Estende la logica di detection di team_detection_yolo_pretrained.py integrando il tracking,
la visualizzazione degli ID dei giocatori e le loro traiettorie (foot-point tracking).
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import argparse
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

# Riuso obbligatorio dei componenti dal file base
from team_detection_yolo import (
    ViewConfig,
    FrontalViewConfig,
    LeftViewConfig,
    RightViewConfig,
    YoloPlayerDetector,
    draw_overlay as base_draw_overlay,
    build_config,
)


@dataclass(frozen=True)
class TrackerConfig:
    max_fixed_track_ids: int = 12
    inactive_recent_frames: int = 10
    spatial_weight: float = 0.5
    reid_weight: float = 0.5
    color_weight: float = 0.4
    historical_color_weight: float = 0.6
    use_color_identity_fix: bool = False
    max_assignment_cost: float = 1.25
    histogram_bins: int = 8
    default_color_name: str = "N/D"

@dataclass
class SlotState:
    """Stato persistente di uno slot reale 1-12."""

    slot_id: int
    native_track_id: Optional[int] = None
    last_seen_frame: int = -1
    last_center: Optional[Tuple[float, float]] = None
    last_bbox: Optional[np.ndarray] = None
    last_embedding: Optional[np.ndarray] = None
    last_color_histogram: Optional[np.ndarray] = None
    last_lower_color_histogram: Optional[np.ndarray] = None
    last_color_name: Optional[str] = None
    last_assignment_cost: Optional[float] = None
    color_history: deque = field(default_factory=lambda: deque(maxlen=30))
    lower_color_history: deque = field(default_factory=lambda: deque(maxlen=30))
    history: deque = field(default_factory=lambda: deque(maxlen=30))
    active_this_frame: bool = False

    def age(self, frame_idx: int) -> int:
        if self.last_seen_frame < 0:
            return 10**9
        return frame_idx - self.last_seen_frame

    def status(self, frame_idx: int, inactive_recent_frames: int) -> str:
        if self.native_track_id is None:
            return "free"
        age = self.age(frame_idx)
        if age == 0:
            return "active"
        if age < inactive_recent_frames:
            return "inactive_recent"
        return "inactive_expired"


@dataclass
class DetectionCandidate:
    """Rappresenta una traccia nativa del tracker nel frame corrente."""

    native_track_id: int
    box: np.ndarray
    center: Tuple[float, float]
    embedding: Optional[np.ndarray]
    color_histogram: Optional[np.ndarray] = None
    lower_color_histogram: Optional[np.ndarray] = None
    dominant_color_name: Optional[str] = None


def _prepare_silhouette_crop(
    frame: np.ndarray,
    box: np.ndarray,
    mask: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if frame is None or mask is None or box is None:
        return None

    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, fw - 1))
    y1 = max(0, min(y1, fh - 1))
    x2 = max(0, min(x2, fw))
    y2 = max(0, min(y2, fh))
    if x2 <= x1 or y2 <= y1:
        return None

    frame_crop = frame[y1:y2, x1:x2]
    mask_crop = mask[y1:y2, x1:x2]
    if frame_crop.size == 0 or mask_crop.size == 0:
        return None

    if mask_crop.ndim == 3:
        mask_crop = cv2.cvtColor(mask_crop, cv2.COLOR_BGR2GRAY)

    mask_crop = np.asarray(mask_crop, dtype=np.uint8)
    if mask_crop.max() > 1:
        mask_crop = (mask_crop > 0).astype(np.uint8) * 255

    silhouette_mask = mask_crop.copy()
    cut_row = int(round(silhouette_mask.shape[0] * 0.7))
    silhouette_mask[cut_row:, :] = 0

    if cv2.countNonZero(silhouette_mask) == 0:
        return None

    return frame_crop, silhouette_mask


def compute_silhouette_color_histogram(
    frame: np.ndarray,
    box: np.ndarray,
    mask: np.ndarray,
    bins: int = 16,
) -> Optional[np.ndarray]:
    """Calcola un istogramma HSV sulla sagoma visibile del giocatore."""
    prepared = _prepare_silhouette_crop(frame, box, mask)
    if prepared is None:
        return None

    frame_crop, silhouette_mask = prepared
    hsv_crop = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2HSV)
    hist_specs = ((0, 180), (1, 256), (2, 256))
    histograms: List[np.ndarray] = []
    for channel_index, channel_max in hist_specs:
        hist = cv2.calcHist(
            [hsv_crop],
            [channel_index],
            silhouette_mask,
            [bins],
            [0, channel_max],
        ).flatten().astype(np.float32)
        histograms.append(hist)

    color_histogram = np.concatenate(histograms, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(color_histogram))
    if norm <= 1e-12:
        return None
    return color_histogram / norm


def compute_lower_silhouette_color_histogram(
    frame: np.ndarray,
    box: np.ndarray,
    mask: np.ndarray,
    bins: int = 16,
) -> Optional[np.ndarray]:
    """Calcola un istogramma HSV sulla metà inferiore della sagoma."""
    prepared = _prepare_silhouette_crop(frame, box, mask)
    if prepared is None:
        return None

    frame_crop, silhouette_mask = prepared
    lower_mask = silhouette_mask.copy()
    lower_mask[: lower_mask.shape[0] // 2, :] = 0
    if cv2.countNonZero(lower_mask) == 0:
        return None

    hsv_crop = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2HSV)
    hist_specs = ((0, 180), (1, 256), (2, 256))
    histograms: List[np.ndarray] = []
    for channel_index, channel_max in hist_specs:
        hist = cv2.calcHist(
            [hsv_crop],
            [channel_index],
            lower_mask,
            [bins],
            [0, channel_max],
        ).flatten().astype(np.float32)
        histograms.append(hist)

    color_histogram = np.concatenate(histograms, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(color_histogram))
    if norm <= 1e-12:
        return None
    return color_histogram / norm


def compute_mean_histogram(history: deque) -> Optional[np.ndarray]:
    """Calcola l'istogramma medio normalizzato di una storia di istogrammi."""
    if not history:
        return None

    histograms = [
        np.asarray(hist, dtype=np.float32).reshape(-1)
        for hist in history
        if hist is not None
    ]
    if not histograms:
        return None

    stacked = np.stack(histograms, axis=0)
    mean_hist = np.mean(stacked, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(mean_hist))
    if norm <= 1e-12:
        return None
    return mean_hist / norm


def compute_closest_histogram_distance(candidate_hist: Optional[np.ndarray], history: deque) -> float:
    """Trova nell'history l'istogramma più simile a `candidate_hist` e ritorna la distanza.

    Se la history è vuota o non valida ritorna 0.0.
    """
    if candidate_hist is None:
        return 0.0

    candidate = np.asarray(candidate_hist, dtype=np.float32).reshape(-1)
    if candidate.size == 0:
        return 0.0

    best_dist: Optional[float] = None
    for hist in history:
        if hist is None:
            continue
        h = np.asarray(hist, dtype=np.float32).reshape(-1)
        if h.size == 0:
            continue
        try:
            d = float(
                cv2.compareHist(
                    candidate.reshape(-1, 1),
                    h.reshape(-1, 1),
                    cv2.HISTCMP_BHATTACHARYYA,
                )
            )
        except Exception:
            continue
        if best_dist is None or d < best_dist:
            best_dist = d

    return float(best_dist) if best_dist is not None else 0.0


def historical_color_distance(candidate_hist: np.ndarray, slot: SlotState) -> float:
    """Confronta l'istogramma corrente con la memoria cromatica dello slot."""
    if candidate_hist is None or slot is None:
        return 0.0

    candidate_hist = np.asarray(candidate_hist, dtype=np.float32).reshape(-1)
    if candidate_hist.size == 0:
        return 0.0

    history_source = slot.lower_color_history if len(slot.lower_color_history) > 0 else slot.color_history
    return compute_closest_histogram_distance(candidate_hist, history_source)


def historical_color_distance_from_history(
    candidate_hist: Optional[np.ndarray],
    history: deque,
) -> float:
    """Confronta l'istogramma corrente con una history esplicita."""
    if candidate_hist is None:
        return 0.0

    candidate_hist = np.asarray(candidate_hist, dtype=np.float32).reshape(-1)
    if candidate_hist.size == 0:
        return 0.0

    return compute_closest_histogram_distance(candidate_hist, history)


def classify_silhouette_dominant_color(
    frame: np.ndarray,
    box: np.ndarray,
    mask: np.ndarray,
) -> Optional[str]:
    """Classifica il colore dominante usando la metà inferiore della sagoma."""
    prepared = _prepare_silhouette_crop(frame, box, mask)
    if prepared is None:
        return None

    frame_crop, silhouette_mask = prepared
    lower_mask = silhouette_mask.copy()
    lower_mask[: lower_mask.shape[0] // 2, :] = 0
    if cv2.countNonZero(lower_mask) == 0:
        return None

    hsv_crop = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2HSV)
    pixels = hsv_crop[lower_mask > 0]
    if pixels.size == 0:
        return None

    saturation = pixels[:, 1].astype(np.float32)
    value = pixels[:, 2].astype(np.float32)
    mean_saturation = float(np.mean(saturation))
    mean_value = float(np.mean(value))

    if mean_value < 70.0:
        return "Arbitro"
    if mean_saturation < 35.0 and mean_value > 190.0:
        return "Bianco"

    hue_hist = cv2.calcHist([hsv_crop], [0], lower_mask, [180], [0, 180]).flatten()
    if hue_hist.size == 0 or float(np.sum(hue_hist)) <= 0.0:
        return "Bianco"

    dominant_hue = int(np.argmax(hue_hist))
    if dominant_hue <= 10 or dominant_hue >= 170:
        return "Rosso"
    return "Bianco"


def build_cut_silhouette_mask(
    frame_shape: Tuple[int, int],
    box: np.ndarray,
    mask: np.ndarray,
) -> Optional[np.ndarray]:
    """Costruisce la maschera completa della sola sagoma usata per l'HSV."""
    fh, fw = frame_shape[:2]
    prepared = _prepare_silhouette_crop(np.zeros((fh, fw, 3), dtype=np.uint8), box, mask)
    if prepared is None:
        return None

    _, silhouette_mask = prepared
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, min(x1, fw - 1))
    y1 = max(0, min(y1, fh - 1))
    x2 = max(0, min(x2, fw))
    y2 = max(0, min(y2, fh))
    full_mask = np.zeros((fh, fw), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = silhouette_mask
    return full_mask if cv2.countNonZero(full_mask) > 0 else None


class AppearanceEncoder:
    """Encoder leggero e sostituibile.

    Se nel tuo progetto hai già un vero encoder OSNet/Re-ID, passalo come
    `feature_extractor`. In caso contrario usiamo un descrittore visivo
    deterministico basato su istogrammi HSV.
    """

    def __init__(
        self,
        feature_extractor=None,
        tracker_config: Optional[TrackerConfig] = None,
        crop_size: Tuple[int, int] = (128, 256),
    ):
        self.feature_extractor = feature_extractor
        self.tracker_config = tracker_config or TrackerConfig()
        self.histogram_bins = self.tracker_config.histogram_bins
        self.crop_size = crop_size

    @staticmethod
    def _normalize(feature: np.ndarray) -> np.ndarray:
        feature = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feature))
        if norm <= 1e-12:
            return feature
        return feature / norm

    def _fallback_embedding(self, crop: np.ndarray) -> np.ndarray:
        resized = cv2.resize(crop, self.crop_size, interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

        features: List[np.ndarray] = []
        channel_specs = ((0, 180), (1, 256), (2, 256))
        for channel_index, max_value in channel_specs:
            hist = cv2.calcHist(
                [hsv],
                [channel_index],
                None,
                [self.histogram_bins],
                [0, max_value],
            ).flatten()
            features.append(hist.astype(np.float32))

        feature = np.concatenate(features, axis=0)
        return self._normalize(feature)

    def encode(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = [int(v) for v in box]
        fh, fw = frame.shape[:2]
        x1 = max(0, min(x1, fw - 1))
        y1 = max(0, min(y1, fh - 1))
        x2 = max(0, min(x2, fw))
        y2 = max(0, min(y2, fh))
        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        if self.feature_extractor is not None:
            try:
                embedding = self.feature_extractor(crop)
                if embedding is not None:
                    if hasattr(embedding, "detach"):
                        embedding = embedding.detach().cpu().numpy()
                    return self._normalize(np.asarray(embedding))
            except Exception:
                pass

        return self._fallback_embedding(crop)


class FixedSlotManager:
    """Gestisce l'assegnazione rigida dei 12 slot reali."""

    def __init__(
        self,
        tracker_config: Optional[TrackerConfig] = None,
        appearance_encoder: Optional[AppearanceEncoder] = None,
    ):
        self.config = tracker_config or TrackerConfig()
        self.max_slots = self.config.max_fixed_track_ids
        self.inactive_recent_frames = self.config.inactive_recent_frames
        self.w_spatial = self.config.spatial_weight
        self.w_reid = self.config.reid_weight
        self.w_color = self.config.color_weight
        self.max_assignment_cost = self.config.max_assignment_cost
        self.appearance_encoder = appearance_encoder or AppearanceEncoder(tracker_config=self.config)
        self.frame_idx = 0
        self.botsort_to_real_12_mapping: Dict[int, int] = {}
        self.real_12_to_botsort_mapping: Dict[int, int] = {}
        self.slots: Dict[int, SlotState] = {
            slot_id: SlotState(slot_id=slot_id) for slot_id in range(1, self.max_slots + 1)
        }

    def reset(self) -> None:
        """Resetta stati, history e mapping globale prima di un nuovo video."""
        self.frame_idx = 0
        self.botsort_to_real_12_mapping.clear()
        self.real_12_to_botsort_mapping.clear()
        for slot in self.slots.values():
            slot.native_track_id = None
            slot.last_seen_frame = -1
            slot.last_center = None
            slot.last_bbox = None
            slot.last_embedding = None
            slot.last_color_histogram = None
            slot.last_lower_color_histogram = None
            slot.color_history.clear()
            slot.lower_color_history.clear()
            slot.history.clear()
            slot.active_this_frame = False

    @staticmethod
    def _cosine_distance(first: Optional[np.ndarray], second: Optional[np.ndarray]) -> float:
        if first is None or second is None:
            return 1.0
        first = np.asarray(first, dtype=np.float32).reshape(-1)
        second = np.asarray(second, dtype=np.float32).reshape(-1)
        first_norm = float(np.linalg.norm(first))
        second_norm = float(np.linalg.norm(second))
        if first_norm <= 1e-12 or second_norm <= 1e-12:
            return 1.0
        similarity = float(np.dot(first, second) / (first_norm * second_norm))
        return float(1.0 - np.clip(similarity, -1.0, 1.0))

    @staticmethod
    def _spatial_distance(first_center: Optional[Tuple[float, float]], second_center: Optional[Tuple[float, float]], frame_diag: float) -> float:
        if first_center is None or second_center is None or frame_diag <= 1e-12:
            return 1.0
        dx = float(first_center[0] - second_center[0])
        dy = float(first_center[1] - second_center[1])
        return float(min(np.hypot(dx, dy) / frame_diag, 1.0))

    def _release_slot(self, slot_id: int) -> None:
        slot = self.slots[slot_id]
        if slot.native_track_id is not None:
            self.botsort_to_real_12_mapping.pop(slot.native_track_id, None)
            self.real_12_to_botsort_mapping.pop(slot.slot_id, None)
        slot.native_track_id = None

    def _assign_slot(
        self,
        slot: SlotState,
        candidate: DetectionCandidate,
        frame_idx: int,
        assignment_cost: Optional[float] = None,
    ) -> None:
        previous_native_id = slot.native_track_id
        if previous_native_id is not None and previous_native_id != candidate.native_track_id:
            slot.history.clear()

        slot.native_track_id = candidate.native_track_id
        slot.last_seen_frame = frame_idx
        slot.last_center = candidate.center
        slot.last_bbox = candidate.box.copy()
        slot.last_embedding = candidate.embedding
        slot.last_color_histogram = candidate.color_histogram if candidate.color_histogram is not None else None
        slot.last_lower_color_histogram = (
            candidate.lower_color_histogram if candidate.lower_color_histogram is not None else None
        )
        slot.last_color_name = candidate.dominant_color_name if candidate.dominant_color_name is not None else None
        slot.last_assignment_cost = assignment_cost
        if self.config.use_color_identity_fix and candidate.color_histogram is not None:
            slot.color_history.append(candidate.color_histogram.copy())
        if self.config.use_color_identity_fix and candidate.lower_color_histogram is not None:
            slot.lower_color_history.append(candidate.lower_color_histogram.copy())
        slot.active_this_frame = True
        slot.history.append(candidate.center)

        self.botsort_to_real_12_mapping[candidate.native_track_id] = slot.slot_id
        self.real_12_to_botsort_mapping[slot.slot_id] = candidate.native_track_id

    def _slot_cost(
        self,
        slot: SlotState,
        candidate: DetectionCandidate,
        frame_diag: float,
    ) -> float:
        spatial_distance = self._spatial_distance(candidate.center, slot.last_center, frame_diag)
        reid_distance = self._cosine_distance(candidate.embedding, slot.last_embedding)
        current_color_distance = 0.0
        if candidate.color_histogram is not None and slot.last_color_histogram is not None:
            candidate_hist = np.asarray(candidate.color_histogram, dtype=np.float32).reshape(-1, 1)
            slot_hist = np.asarray(slot.last_color_histogram, dtype=np.float32).reshape(-1, 1)
            if candidate_hist.size > 0 and slot_hist.size > 0:
                current_color_distance = float(
                    cv2.compareHist(
                        candidate_hist,
                        slot_hist,
                        cv2.HISTCMP_BHATTACHARYYA,
                    )
                )

        historical_color_cost = 0.0
        if self.config.use_color_identity_fix:
            upper_history_cost = historical_color_distance_from_history(
                candidate.color_histogram,
                slot.color_history,
            )
            lower_history_cost = historical_color_distance_from_history(
                candidate.lower_color_histogram,
                slot.lower_color_history,
            )
            if upper_history_cost > 0.0 and lower_history_cost > 0.0:
                historical_color_cost = (0.7 * upper_history_cost) + (0.3 * lower_history_cost)
            else:
                historical_color_cost = max(upper_history_cost, lower_history_cost)

        return (
            (self.w_spatial * spatial_distance)
            + (self.w_reid * reid_distance)
            + (self.w_color * current_color_distance)
            + (self.config.historical_color_weight * historical_color_cost)
        )

    def update(
        self,
        frame: np.ndarray,
        detections: List[DetectionCandidate],
    ) -> Dict[int, int]:
        """Aggiorna gli slot e ritorna la mappatura native_id -> slot_id del frame corrente."""
        self.frame_idx += 1
        current_frame_idx = self.frame_idx
        frame_h, frame_w = frame.shape[:2]
        frame_diag = float(np.hypot(frame_w, frame_h))
        history_snapshots = {
            slot.slot_id: (
                deque(slot.color_history, maxlen=slot.color_history.maxlen),
                deque(slot.lower_color_history, maxlen=slot.lower_color_history.maxlen),
            )
            for slot in self.slots.values()
        }

        assignments: Dict[int, int] = {}
        seen_native_ids = {candidate.native_track_id for candidate in detections}
        matched_native_ids: set[int] = set()

        for candidate in detections:
            slot_id = self.botsort_to_real_12_mapping.get(candidate.native_track_id)
            if slot_id is None:
                continue
            slot = self.slots[slot_id]
            if slot.native_track_id != candidate.native_track_id:
                continue
            if slot.age(current_frame_idx) >= self.inactive_recent_frames:
                self._release_slot(slot_id)
                continue

            assignment_cost = self._slot_cost(slot, candidate, frame_diag)
            self._assign_slot(
                slot,
                candidate,
                current_frame_idx,
                assignment_cost=assignment_cost,
            )
            assignments[candidate.native_track_id] = slot.slot_id
            matched_native_ids.add(candidate.native_track_id)

        for slot in self.slots.values():
            if slot.native_track_id is None:
                continue
            if slot.native_track_id in seen_native_ids:
                continue
            if slot.age(current_frame_idx) >= self.inactive_recent_frames:
                self._release_slot(slot.slot_id)
            else:
                slot.active_this_frame = False

        new_candidates = [
            candidate
            for candidate in detections
            if candidate.native_track_id not in matched_native_ids
        ]
        free_slots = [
            slot
            for slot in self.slots.values()
            if slot.native_track_id is None
        ]

        if new_candidates and free_slots:
            cost_matrix = np.array(
                [
                    [self._slot_cost(slot, candidate, frame_diag) for slot in free_slots]
                    for candidate in new_candidates
                ],
                dtype=np.float32,
            )

            row_indices, col_indices = linear_sum_assignment(cost_matrix)
            for row_index, col_index in zip(row_indices, col_indices):
                assignment_cost = float(cost_matrix[row_index, col_index])
                if assignment_cost > self.max_assignment_cost:
                    continue
                candidate = new_candidates[row_index]
                slot = free_slots[col_index]
                self._assign_slot(
                    slot,
                    candidate,
                    current_frame_idx,
                    assignment_cost=assignment_cost,
                )
                assignments[candidate.native_track_id] = slot.slot_id
                print(
                    f"[HUNGARIAN] frame={current_frame_idx} type=free_slot_assignment "
                    f"candidate_id={candidate.native_track_id} slot_id={slot.slot_id} "
                    f"cost={assignment_cost:.3f}"
                )

        for slot in self.slots.values():
            if slot.last_seen_frame != current_frame_idx:
                slot.active_this_frame = False

        return assignments

    def get_active_histories(self) -> Dict[int, deque]:
        """Ritorna le history solo degli slot visibili nel frame corrente."""
        return {
            slot.slot_id: slot.history
            for slot in self.slots.values()
            if slot.active_this_frame and len(slot.history) > 0
        }

    def get_slot_summary(self) -> Dict[int, SlotState]:
        return self.slots


_fixed_slot_manager: Optional[FixedSlotManager] = None
_fixed_slot_manager_config: Optional[TrackerConfig] = None


def get_fixed_slot_manager(tracker_config: Optional[TrackerConfig] = None) -> FixedSlotManager:
    global _fixed_slot_manager, _fixed_slot_manager_config
    requested_config = tracker_config or TrackerConfig()
    if _fixed_slot_manager is None or _fixed_slot_manager_config != requested_config:
        _fixed_slot_manager = FixedSlotManager(tracker_config=requested_config)
        _fixed_slot_manager_config = requested_config
    return _fixed_slot_manager


def reset_fixed_track_mapping() -> None:
    """Resetta la mappatura rigida prima di avviare un nuovo video."""
    get_fixed_slot_manager().reset()


def remap_tracker_id(native_track_id: int) -> Optional[int]:
    """Compatibilità con il vecchio flusso.

    La nuova logica passa dal `FixedSlotManager`, quindi questa funzione serve
    solo come wrapper leggero quando vuoi rimappare un singolo ID.
    """
    if native_track_id < 0:
        return None
    return get_fixed_slot_manager().botsort_to_real_12_mapping.get(native_track_id)


def _draw_text_block(
    output: np.ndarray,
    origin_x: int,
    origin_y: int,
    lines: List[str],
    line_color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.6,
    thickness: int = 2,
) -> None:
    if not lines:
        return

    padding_x = 4
    padding_y = 4
    line_gap = 3
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    max_width = max(size[0] for size in sizes)
    total_height = sum(size[1] for size in sizes) + line_gap * (len(lines) - 1)

    x = max(0, origin_x)
    baseline_y = max(padding_y + total_height, origin_y)
    bg_top = max(0, baseline_y - total_height - padding_y)
    bg_left = max(0, x - padding_x)
    bg_right = min(output.shape[1] - 1, x + max_width + padding_x)
    bg_bottom = min(output.shape[0] - 1, baseline_y + padding_y)

    cv2.rectangle(output, (bg_left, bg_top), (bg_right, bg_bottom), (0, 0, 0), -1)

    cursor_y = baseline_y - total_height + sizes[0][1]
    for line, size in zip(lines, sizes):
        cv2.putText(
            output,
            line,
            (x, cursor_y),
            font,
            font_scale,
            line_color,
            thickness,
            lineType=cv2.LINE_AA,
        )
        cursor_y += size[1] + line_gap


def _build_cut_silhouette_overlay(
    frame_shape: Tuple[int, int, int],
    boxes: List[np.ndarray],
    masks: List[np.ndarray],
) -> Optional[np.ndarray]:
    if not boxes or not masks:
        return None

    overlay_mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    for box, mask in zip(boxes, masks):
        cut_mask = build_cut_silhouette_mask(frame_shape[:2], box, mask)
        if cut_mask is not None:
            overlay_mask = cv2.bitwise_or(overlay_mask, cut_mask)

    if cv2.countNonZero(overlay_mask) == 0:
        return None
    return overlay_mask


class YoloPlayerTracker(YoloPlayerDetector):
    """Estende YoloPlayerDetector per aggiungere il tracking multi-oggetto (ByteTrack)
       e la gestione delle traiettorie dei giocatori."""

    def __init__(self, model_path: str, conf_threshold: float = 0.35,
                 imgsz: int = 1920, iou_threshold: float = 0.9,
                 show_masks: bool = True, person_class_id: int = 0,
                 tracker_type: str = "bytetrack",
                 tracker_config: Optional[TrackerConfig] = None,
                 appearance_encoder: Optional[AppearanceEncoder] = None):
        super().__init__(model_path, conf_threshold, imgsz, iou_threshold, show_masks=show_masks, person_class_id=person_class_id)
        self.tracker_type = tracker_type
        self.tracker_config = tracker_config or TrackerConfig()
        self.slot_manager = get_fixed_slot_manager(self.tracker_config)
        if appearance_encoder is not None:
            self.slot_manager.appearance_encoder = appearance_encoder
        else:
            self.slot_manager.appearance_encoder = AppearanceEncoder(tracker_config=self.tracker_config)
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
        tracker_file = "bytetrack.yaml" if self.tracker_type == "bytetrack" else "botsort.yaml"
        # Eseguiamo il tracking integrato usando il tracker selezionato
        results = self.model.track(
            frame,
            persist=True,
            tracker=tracker_file,
            verbose=False,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            iou=self.iou_threshold,
        )
        result = results[0]

        frame_candidates: List[DetectionCandidate] = []
        frame_data: List[Tuple[np.ndarray, np.ndarray, int]] = []

        if result.boxes is None or len(result.boxes) == 0:
            self.slot_manager.update(frame, [])
            self.track_history = self.slot_manager.get_active_histories()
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

        # Riuso logica ROI e filtri di classe dal file base
        for idx, (cls_id, box, track_id) in enumerate(zip(classes, boxes, track_ids)):
            if cls_id != self.person_class_id:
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

            native_track_id = int(track_id)
            if native_track_id < 0:
                continue

            center = (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0))
            embedding = self.slot_manager.appearance_encoder.encode(frame, box)
            color_histogram = None
            lower_color_histogram = None
            dominant_color_name = None
            if self.show_masks:
                color_histogram = compute_silhouette_color_histogram(frame, box, mask)
                lower_color_histogram = compute_lower_silhouette_color_histogram(frame, box, mask)
                dominant_color_name = classify_silhouette_dominant_color(frame, box, mask)
            frame_candidates.append(
                DetectionCandidate(
                    native_track_id=native_track_id,
                    box=box,
                    center=center,
                    embedding=embedding,
                    color_histogram=color_histogram,
                    lower_color_histogram=lower_color_histogram,
                    dominant_color_name=dominant_color_name,
                )
            )
            frame_data.append((box, mask, native_track_id))

        assignments = self.slot_manager.update(frame, frame_candidates)

        out_boxes: List[np.ndarray] = []
        out_masks: List[np.ndarray] = []
        out_ids: List[int] = []

        for box, mask, native_track_id in frame_data:
            slot_id = assignments.get(native_track_id)
            if slot_id is None:
                continue
            out_boxes.append(box)
            out_masks.append(mask)
            out_ids.append(slot_id)

        # Le traiettorie sono mantenute direttamente dallo slot manager.
        self.track_history = self.slot_manager.get_active_histories()
        return out_boxes, out_masks, out_ids


def draw_overlay(
    frame: np.ndarray,
    boxes: List[np.ndarray],
    masks: List[np.ndarray],
    track_ids: List[int],
    track_history: Dict[int, deque],
    roi_points: np.ndarray,
    view_config: ViewConfig,
    tracker_config: TrackerConfig = TrackerConfig(),
    slot_summary: Optional[Dict[int, SlotState]] = None,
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

    if view_config.show_cut_silhouette_debug:
        cut_mask = _build_cut_silhouette_overlay(frame.shape, boxes, masks)
        if cut_mask is not None:
            dark_blue_layer = np.zeros_like(output)
            dark_blue_layer[:] = (110, 55, 0)
            blended = cv2.addWeighted(output, 0.65, dark_blue_layer, 0.35, 0)
            output[cut_mask > 0] = blended[cut_mask > 0]

    if slot_summary is None:
        slot_summary = get_fixed_slot_manager().get_slot_summary()

    # 2. Disegna debug sopra ciascun bounding box
    for box, track_id in zip(boxes, track_ids):
        if track_id < 0:
            continue
        x1, y1, x2, y2 = box
        slot = slot_summary.get(int(track_id))

        debug_lines: List[str] = []
        if view_config.show_color_name_debug:
            color_name = tracker_config.default_color_name
            if slot is not None and slot.last_color_name:
                color_name = slot.last_color_name
            debug_lines.append(color_name)
        if view_config.show_assignment_cost_debug:
            if slot is not None and slot.last_assignment_cost is not None:
                debug_lines.append(f"Cost: {slot.last_assignment_cost:.3f}")
            else:
                debug_lines.append("Cost: N/D")
        debug_lines.append(f"ID: {track_id}")

        _draw_text_block(
            output,
            origin_x=int(x1),
            origin_y=max(int(y1) - 10, 24),
            lines=debug_lines,
        )

    # 3. Disegna trajectories (linee gialle)
    for track_id, points in track_history.items():
        if len(points) < 2:
            continue
        # Disegna segmenti consecutivi per la traiettoria
        for i in range(1, len(points)):
            pt1 = tuple(int(round(coord)) for coord in points[i - 1])
            pt2 = tuple(int(round(coord)) for coord in points[i])
            # Linea gialla (BGR: 0, 255, 255)
            cv2.line(output, pt1, pt2, (0, 255, 255), thickness=3, lineType=cv2.LINE_AA)
            # Cerchietto arancione sui nodi per estetica premium
            cv2.circle(output, pt2, 4, (0, 165, 255), -1)

    return output


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tracker 2D multi-oggetto con YOLOv8 e scelta di tracker"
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
        "--tracker",
        choices=["bytetrack", "botsort"],
        default="bytetrack",
        help="Scegli il backend di tracking: bytetrack o botsort",
    )
    parser.add_argument(
        "--no-windows",
        action="store_true",
        help="Disattiva la visualizzazione a schermo",
    )
    return parser.parse_args()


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

    tracker_config = TrackerConfig(use_color_identity_fix=config.show_masks)

    # Personalizziamo il percorso dell'output per evidenziare il tracking
    config.output_path = config.output_path.replace("yolo_seg_", "yolo_track_")

    # Inizializziamo il tracker esteso
    tracker = YoloPlayerTracker(
        model_path=config.yolo_model_path,
        conf_threshold=config.yolo_conf_threshold,
        imgsz=config.yolo_imgsz,
        iou_threshold=config.yolo_iou_threshold,
        show_masks=config.show_masks,
        person_class_id=config.person_class_id,
        tracker_type=args.tracker,
        tracker_config=tracker_config,
    )

    # Determina il prefisso delle etichette corretto in base alla vista
    if args.view == "frontal":
        gt_prefix = "out13"
    elif args.view == "left":
        gt_prefix = "out4"
    elif args.view == "right":
        gt_prefix = "out2"
    else:
        gt_prefix = ""

    # --- [INTEGRAZIONE EVALUATION: PASSO 1] ---
    # Proviamo a caricare TrackerEvaluator dal tuo file evaluation_utils.py
    try:
        from evaluation_utils import TrackerEvaluator
        evaluator = TrackerEvaluator(labels_dir="./dataset/labels/", label_prefix=gt_prefix)
        print("[INFO] Evaluator caricato con successo.")
    except (ImportError, Exception) as exc:
        evaluator = None
        print(f"[WARN] Valutazione tracking disabilitata o errore di caricamento: {exc}")
    # -------------------------------------------

    # Maschera ROI
    roi_np = np.array(config.roi_points, dtype=np.int32)
    reset_fixed_track_mapping()

    pbar = tqdm(desc="Processing frames", unit="frame")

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
    frame_idx = 1  # L'allineamento del dataset parte da 1
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Eseguiamo il tracking & estrazione
            boxes, masks, track_ids = tracker.detect(frame, roi_mask=roi_mask)
            
            # --- [INTEGRAZIONE EVALUATION: PASSO 2] ---
            # Se l'evaluator è attivo, formattiamo le tracce correnti di YOLO
            # per renderle compatibili con la struttura che si aspetta la tua classe.
            if evaluator is not None:
                confirmed_tracks = []
                for box, tid in zip(boxes, track_ids):
                    if tid < 0:
                        continue  # Salta i non tracciati
                    
                    # YOLO fornisce [x1, y1, x2, y2]
                    bx1, by1, bx2, by2 = box
                    bw = bx2 - bx1
                    bh = by2 - by1
                    
                    # Struttura Mock corretta per TrackerEvaluator._track_box()
                    class MockTrack:
                        def __init__(self, t_id, x, y, w, h):
                            self.track_id = t_id
                            self.state = "Confirmed"
                            self.predicted_centroid = (x + w / 2.0, y + h / 2.0)
                            
                            class MockBBox:
                                def __init__(self, mx, my, mw, mh):
                                    # L'evaluator farà: x + w e y + h. 
                                    # Passiamo bx1 e by1, NON bx2 e by2!
                                    self.x, self.y, self.w, self.h = mx, my, mw, mh
                            self.current_bbox = MockBBox(x, y, bw, bh) # <-- CORRETTO QUI
                    
                    confirmed_tracks.append(MockTrack(tid, bx1, by1, bw, bh))
                
                # Invia i dati corretti all'accumulatore
                evaluator.update_evaluation(frame_idx, width, height, confirmed_tracks)
            # -------------------------------------------

            # Estensione e composizione dell'overlay sul frame
            overlay = draw_overlay(
                frame=frame,
                boxes=boxes,
                masks=masks,
                track_ids=track_ids,
                track_history=tracker.track_history,
                roi_points=roi_np,
                view_config=config,
                tracker_config=tracker.tracker_config,
                slot_summary=tracker.slot_manager.get_slot_summary(),
            )

            # Scrittura su file
            writer.write(overlay)

            # Visualizzazione a schermo
            if config.show_debug:
                cv2.imshow(window_name, overlay)
                if cv2.waitKey(1) == 27:  # ESC per uscire
                    break

            # TRUCCO DI INTERRUZIONE RAPIDA (Opzionale)
            # Rimuovi o commenta queste due righe se vuoi processare tutto il video
            # if frame_idx >= 100:
            #     break

            frame_count += 1
            frame_idx += 1
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    # --- [INTEGRAZIONE EVALUATION: PASSO 3] ---
    # Alla fine dell'azione, stampa il report finale a schermo
    if evaluator is not None:
        evaluator.compute_summary()
    # -------------------------------------------

    print(f"[DONE] {frame_count} frame elaborati correttamente. Video salvato in: {config.output_path}")


if __name__ == "__main__":
    main()
