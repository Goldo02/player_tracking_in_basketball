from collections import Counter, deque
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment

import torch
from torchreid.utils import FeatureExtractor

try:
    import mobileclip
except Exception:  # pragma: no cover - optional dependency
    mobileclip = None

from PIL import Image

from team_detection_yolo import YoloPlayerDetector


# ---------------------------------------------------------------------------
#  Configuration & State Data Classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrackerConfig:
    max_fixed_track_ids: int = 12
    inactive_recent_frames: int = 5
    
    # Pesi per il costo totale
    reid_weight: float = 0.5
    motion_weight: float = 0.3
    color_weight: float = 0.2
    ema_alpha: float = 0.9  # coefficiente per memoria storica
    
    # Soglie di gating
    max_reid_distance: float = 0.45
    max_movement_distance: float = 200.0  # in pixel
    
    # Campi originali per retrocompatibilità
    spatial_weight: float = 0.5
    color_weight_orig: float = 0.4
    historical_color_weight: float = 0.6
    use_color_identity_fix: bool = True
    max_assignment_cost: float = 1.25
    histogram_bins: int = 16
    default_color_name: str = "N/D"
    team_models_dir: str = "./models"
    team_view: str = "frontal"
    mobileclip_model_name: str = "mobileclip_s2"
    team_vote_window: int = 9
    team_vote_min_count: int = 3


@dataclass
class SlotState:
    """Stato persistente di uno slot reale 1-12."""

    slot_id: int
    team_label: str  # "RED", "WHITE", "REFEREE"
    team_name: Optional[str] = None
    native_track_id: Optional[int] = None
    state: str = "INACTIVE"  # "ACTIVE", "LOST", "INACTIVE"
    last_seen_frame: int = -1
    last_center: Optional[Tuple[float, float]] = None
    last_bbox: Optional[np.ndarray] = None
    last_embedding: Optional[np.ndarray] = None
    last_color_embedding: Optional[np.ndarray] = None
    last_color_histogram: Optional[np.ndarray] = None
    last_lower_color_histogram: Optional[np.ndarray] = None
    last_color_name: Optional[str] = None
    last_assignment_cost: Optional[float] = None
    color_history: deque = field(default_factory=lambda: deque(maxlen=30))
    lower_color_history: deque = field(default_factory=lambda: deque(maxlen=30))
    team_history: deque = field(default_factory=lambda: deque(maxlen=9))
    history: deque = field(default_factory=lambda: deque(maxlen=30))
    
    # Nuovi campi Kalman e confidenza
    kalman_mean: Optional[np.ndarray] = None
    kalman_covariance: Optional[np.ndarray] = None
    confidence: float = 0.0

    @property
    def active_this_frame(self) -> bool:
        return self.state == "ACTIVE"



@dataclass
class DetectionCandidate:
    """Rappresenta una traccia nativa del tracker nel frame corrente."""

    native_track_id: int
    box: np.ndarray
    center: Tuple[float, float]
    embedding: Optional[np.ndarray]
    color_embedding: Optional[np.ndarray] = None
    color_histogram: Optional[np.ndarray] = None
    lower_color_histogram: Optional[np.ndarray] = None
    dominant_color_name: Optional[str] = None
    team_id: Optional[int] = None
    team_label: Optional[str] = None
    team_name: Optional[str] = None
    confidence: float = 1.0


# ---------------------------------------------------------------------------
#  OSNet / Re-ID Feature Extractor Wrapper
# ---------------------------------------------------------------------------

def load_torchreid_feature_extractor(model_path: Path, device: Optional[str] = None):
    if FeatureExtractor is None or torch is None:
        raise ImportError(
            "torchreid is required to use the OSNet Re-ID extractor. "
            "Installa torchreid e riprova."
        )
    
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    # -----------------------------------------------------------------------
    #  FIX DEFINITIVO PYTORCH >= 2.6: Wrapper temporaneo per torch.load
    # -----------------------------------------------------------------------
    # Salviamo il metodo originale di PyTorch
    original_torch_load = torch.load

    # Creiamo una funzione specchio che forza il vecchio comportamento sicuro per questo file
    def custom_torch_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return original_torch_load(*args, **kwargs)

    try:
        # Sostituiamo temporaneamente la funzione globale di PyTorch
        torch.load = custom_torch_load
        
        # Inizializziamo l'estrattore di TorchReID (che internamente userà il nostro custom_torch_load)
        extractor = FeatureExtractor(
            model_name="osnet_x1_0",
            model_path=str(model_path),
            device=device,
        )
    finally:
        # IMPORTANTE: Ripristiniamo immediatamente la funzione originale di PyTorch 
        # per non compromettere la sicurezza nel resto del programma
        torch.load = original_torch_load
    # -----------------------------------------------------------------------

    def _extract(crop: np.ndarray) -> Optional[np.ndarray]:
        if crop is None or crop.size == 0:
            return None
        
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        elif crop.shape[2] == 4:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)

        features = extractor(crop)
        if hasattr(features, "detach"):
            features = features.detach().cpu().numpy()
            
        embedding = np.asarray(features, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if norm > 1e-12:
            embedding = embedding / norm
        return embedding

    return _extract


class MobileClipTeamClassifier:
    """Embeddings MobileCLIP + mapping UMAP/KMeans verso team."""

    TEAM_ID_TO_INTERNAL_LABEL = {0: "RED", 1: "REFEREE", 2: "WHITE"}
    TEAM_ID_TO_DISPLAY_NAME = {0: "Rossi", 1: "Arbitri", 2: "Bianchi"}

    def __init__(
        self,
        tracker_config: Optional[TrackerConfig] = None,
        device: Optional[str] = None,
    ):
        self.config = tracker_config or TrackerConfig()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.reducer = None
        self.kmeans = None
        self.cluster_to_team = None
        self.model = None
        self.preprocess = None

        models_dir = Path(self.config.team_models_dir)
        view = self.config.team_view
        reducer_path = models_dir / f"umap_reducer_{view}.pkl"
        kmeans_path = models_dir / f"kmeans_umap_2d_{view}.pkl"
        mapping_path = models_dir / f"cluster_mapping_umap_2d_{view}.pkl"

        if not reducer_path.exists() or not kmeans_path.exists() or not mapping_path.exists():
            raise FileNotFoundError(
                f"Modelli team non trovati per view '{view}' in {models_dir}"
            )

        os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
        self.reducer = joblib.load(reducer_path)
        self.kmeans = joblib.load(kmeans_path)
        self.cluster_to_team = joblib.load(mapping_path)

        if mobileclip is None:
            raise ImportError("mobileclip non e disponibile nell'ambiente corrente")

        self.model, _, self.preprocess = mobileclip.create_model_and_transforms(
            self.config.mobileclip_model_name
        )
        self.model = self.model.to(self.device).eval()

    @staticmethod
    def _normalize(embedding: np.ndarray) -> np.ndarray:
        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(embedding))
        if norm <= 1e-12:
            return embedding
        return embedding / norm

    def encode_crop(self, crop: np.ndarray) -> Optional[np.ndarray]:
        if crop is None or crop.size == 0:
            return None

        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        elif crop.shape[2] == 4:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(crop_rgb)
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embedding = self.model.encode_image(tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)

        return self._normalize(embedding.cpu().numpy().reshape(-1))

    def predict_from_embedding(self, embedding: np.ndarray) -> Tuple[int, str, str, int]:
        feat_high_dim = np.atleast_2d(embedding)
        feat_2d = self.reducer.transform(feat_high_dim)
        predicted_cluster = int(self.kmeans.predict(feat_2d)[0])
        team_id = int(self.cluster_to_team[predicted_cluster])
        internal_label = self.TEAM_ID_TO_INTERNAL_LABEL.get(team_id, "REFEREE")
        display_name = self.TEAM_ID_TO_DISPLAY_NAME.get(team_id, "Arbitri")
        return team_id, internal_label, display_name, predicted_cluster

    def predict_crop(self, crop: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[int], Optional[str], Optional[str]]:
        embedding = self.encode_crop(crop)
        if embedding is None:
            return None, None, None, None
        team_id, internal_label, display_name, _ = self.predict_from_embedding(embedding)
        return embedding, team_id, internal_label, display_name


# ---------------------------------------------------------------------------
#  Geometry & Mask Utilities
# ---------------------------------------------------------------------------

def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def get_torso_region(
    frame: np.ndarray,
    box: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
    x1, y1, x2, y2 = [int(v) for v in box]
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None
    
    # Torso: vertical [0.15 * h, 0.45 * h], horizontal [0.25 * w, 0.75 * w]
    ty1 = int(y1 + 0.15 * h)
    ty2 = int(y1 + 0.45 * h)
    tx1 = int(x1 + 0.25 * w)
    tx2 = int(x1 + 0.75 * w)
    
    fh, fw = frame.shape[:2]
    ty1 = max(0, min(ty1, fh - 1))
    ty2 = max(0, min(ty2, fh))
    tx1 = max(0, min(tx1, fw - 1))
    tx2 = max(0, min(tx2, fw))
    
    if ty2 <= ty1 or tx2 <= tx1:
        return None
        
    torso_frame = frame[ty1:ty2, tx1:tx2]
    torso_mask = None
    if mask is not None:
        torso_mask = mask[ty1:ty2, tx1:tx2]
        if torso_mask.size == 0 or cv2.countNonZero(torso_mask) == 0:
            torso_mask = None
            
    return torso_frame, torso_mask


def crop_center_for_team_embedding(
    frame: np.ndarray,
    box: np.ndarray,
    zoom_scale: float = 0.6,
) -> Optional[np.ndarray]:
    """Replica il crop usato nel training dei cluster MobileCLIP."""
    if frame is None or box is None:
        return None

    x1, y1, x2, y2 = map(float, box)
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        return None

    center_x = x1 + width / 2.0
    center_y = y1 + height / 2.0
    side_length = min(width, height) * zoom_scale
    if side_length <= 0:
        return None

    crop_x1 = center_x - side_length / 2.0
    crop_y1 = center_y - side_length / 2.0
    crop_x2 = center_x + side_length / 2.0
    crop_y2 = center_y + side_length / 2.0

    frame_h, frame_w = frame.shape[:2]
    final_x1 = max(0, int(np.floor(crop_x1)))
    final_y1 = max(0, int(np.floor(crop_y1)))
    final_x2 = min(frame_w, int(np.ceil(crop_x2)))
    final_y2 = min(frame_h, int(np.ceil(crop_y2)))
    if final_x2 <= final_x1 or final_y2 <= final_y1:
        return None

    crop = frame[final_y1:final_y2, final_x1:final_x2]
    return crop if crop.size > 0 else None


def compute_torso_color_histogram(
    frame: np.ndarray,
    box: np.ndarray,
    mask: Optional[np.ndarray] = None,
    bins: int = 16,
) -> Optional[np.ndarray]:
    prepared = get_torso_region(frame, box, mask)
    if prepared is None:
        return None
    torso_frame, torso_mask = prepared
    hsv_crop = cv2.cvtColor(torso_frame, cv2.COLOR_BGR2HSV)
    
    mask_to_use = torso_mask if torso_mask is not None else np.ones(torso_frame.shape[:2], dtype=np.uint8) * 255
    
    hist_specs = ((0, 180), (1, 256), (2, 256))
    histograms: List[np.ndarray] = []
    for channel_index, channel_max in hist_specs:
        hist = cv2.calcHist(
            [hsv_crop],
            [channel_index],
            mask_to_use,
            [bins],
            [0, channel_max],
        ).flatten().astype(np.float32)
        histograms.append(hist)

    color_histogram = np.concatenate(histograms, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(color_histogram))
    if norm <= 1e-12:
        return None
    return color_histogram / norm


def classify_torso_team(
    frame: np.ndarray,
    box: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> str:
    prepared = get_torso_region(frame, box, mask)
    if prepared is None:
        return "WHITE"
    
    torso_frame, torso_mask = prepared
    hsv_crop = cv2.cvtColor(torso_frame, cv2.COLOR_BGR2HSV)
    
    if torso_mask is not None:
        pixels = hsv_crop[torso_mask > 0]
    else:
        pixels = hsv_crop.reshape(-1, 3)
        
    if pixels.size == 0:
        return "WHITE"
        
    saturation = pixels[:, 1].astype(np.float32)
    value = pixels[:, 2].astype(np.float32)
    mean_saturation = float(np.mean(saturation))
    mean_value = float(np.mean(value))
    
    # REFEREE -> low value or grayscale
    if mean_value < 85.0 or (mean_saturation < 25.0 and mean_value < 140.0):
        return "REFEREE"
        
    # WHITE -> low saturation, high value
    if mean_saturation < 45.0 and mean_value > 170.0:
        return "WHITE"
        
    # RED -> hue dominant red
    hue_mask = torso_mask if torso_mask is not None else np.ones(torso_frame.shape[:2], dtype=np.uint8) * 255
    hue_hist = cv2.calcHist([hsv_crop], [0], hue_mask, [180], [0, 180]).flatten()
    if hue_hist.size == 0 or float(np.sum(hue_hist)) <= 0.0:
        return "WHITE"
        
    dominant_hue = int(np.argmax(hue_hist))
    if dominant_hue <= 15 or dominant_hue >= 165:
        return "RED"
    if dominant_hue <= 30 or dominant_hue >= 150:
        return "RED"
        
    return "WHITE"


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


def _cosine_similarity(
    first: Optional[np.ndarray],
    second: Optional[np.ndarray],
) -> float:
    if first is None or second is None:
        return float("nan")

    first = np.asarray(first, dtype=np.float32).reshape(-1)
    second = np.asarray(second, dtype=np.float32).reshape(-1)
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm <= 1e-12 or second_norm <= 1e-12:
        return float("nan")

    return float(np.dot(first, second) / (first_norm * second_norm))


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


def _spatial_distance(
    first_center: Optional[Tuple[float, float]],
    second_center: Optional[Tuple[float, float]],
    frame_diag: float,
) -> float:
    if first_center is None or second_center is None or frame_diag <= 1e-12:
        return 1.0
    dx = float(first_center[0] - second_center[0])
    dy = float(first_center[1] - second_center[1])
    return float(min(np.hypot(dx, dy) / frame_diag, 1.0))


def _build_similarity_matrix(
    baseline_embeddings: Dict[int, Optional[np.ndarray]],
    current_embeddings: Dict[int, Optional[np.ndarray]],
    max_slots: int,
) -> np.ndarray:
    matrix = np.full((max_slots, max_slots), np.nan, dtype=np.float32)
    for row in range(1, max_slots + 1):
        for col in range(1, max_slots + 1):
            matrix[row - 1, col - 1] = _cosine_similarity(
                baseline_embeddings.get(row),
                current_embeddings.get(col),
            )
    return matrix


# ---------------------------------------------------------------------------
#  Appearance Encoder (OSNet & Fallback)
# ---------------------------------------------------------------------------

class AppearanceEncoder:
    """Encoder leggero e sostituibile."""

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

    def encode_crop(self, crop: np.ndarray) -> Optional[np.ndarray]:
        if crop is None or crop.size == 0:
            return None

        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        elif crop.shape[2] == 4:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)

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
        return self.encode_crop(crop)


# ---------------------------------------------------------------------------
#  Fixed Slot Manager
# ---------------------------------------------------------------------------

class FixedSlotManager:
    """Gestisce l'assegnazione rigida dei 12 slot reali."""

    def __init__(
        self,
        tracker_config: Optional[TrackerConfig] = None,
        appearance_encoder: Optional[AppearanceEncoder] = None,
    ):
        self.config = tracker_config or TrackerConfig()
        self.appearance_encoder = appearance_encoder or AppearanceEncoder(tracker_config=self.config)
        self.reset()

    def reset(self) -> None:
        """Resetta stati, history e mapping globale prima di un nuovo video."""
        self.frame_idx = 0
        self.botsort_to_real_12_mapping: Dict[int, int] = {}
        self.real_12_to_botsort_mapping: Dict[int, int] = {}
        
        self.slots: Dict[int, SlotState] = {}
        for slot_id in range(1, 13):
            if 1 <= slot_id <= 5:
                team_label = "RED"
            elif 6 <= slot_id <= 10:
                team_label = "WHITE"
            else:
                team_label = "REFEREE"
            slot = SlotState(slot_id=slot_id, team_label=team_label)
            slot.team_history = deque(maxlen=self.config.team_vote_window)
            self.slots[slot_id] = slot

    @property
    def max_slots(self) -> int:
        return self.config.max_fixed_track_ids

    def get_slot_summary(self) -> Dict[int, SlotState]:
        return self.slots

    def get_slot_embeddings(self) -> Dict[int, Optional[np.ndarray]]:
        """Ritorna l'embedding corrente di ciascuno slot, anche se non attivo."""
        return {slot.slot_id: slot.last_embedding for slot in self.slots.values()}

    def get_active_histories(self) -> Dict[int, deque]:
        """Ritorna le history solo degli slot visibili nel frame corrente."""
        return {
            slot.slot_id: slot.history
            for slot in self.slots.values()
            if slot.active_this_frame and len(slot.history) > 0
        }

    def _update_slot_team_vote(self, slot: SlotState, candidate: DetectionCandidate) -> None:
        if candidate.team_label is None:
            return

        slot.team_history.append((candidate.team_label, candidate.team_name))
        label_counts = Counter(label for label, _ in slot.team_history)
        best_label, best_count = label_counts.most_common(1)[0]

        if best_count < self.config.team_vote_min_count:
            slot.last_color_name = candidate.team_label
            return

        names = [name for label, name in slot.team_history if label == best_label and name is not None]
        slot.team_label = best_label
        slot.team_name = names[-1] if names else best_label
        slot.last_color_name = best_label

    def _compute_matching_cost(self, candidate: DetectionCandidate, slot: SlotState, frame_diag: float) -> float:
        # 5.3 Hard constraint on team label
        # if candidate.dominant_color_name != slot.team_label:
        #     return float("inf")
            
        # 5.1 ReID similarity cost
        if candidate.embedding is not None and slot.last_embedding is not None:
            # Cosine distance
            reid_dist = 1.0 - float(np.dot(candidate.embedding, slot.last_embedding))
            reid_dist = np.clip(reid_dist, 0.0, 1.0)
            
            # Gating ReID
            if reid_dist > self.config.max_reid_distance:
                return float("inf")
        else:
            reid_dist = 0.0
            
        # 5.2 Motion cost (distance to Kalman prediction)
        if slot.kalman_mean is not None:
            pred_center = (slot.kalman_mean[0], slot.kalman_mean[1])
            diff = np.array(candidate.center) - np.array(pred_center)
            euclidean_dist = float(np.linalg.norm(diff))
            
            # Gating motion
            if euclidean_dist > self.config.max_movement_distance:
                return float("inf")
        elif slot.last_center is not None:
            diff = np.array(candidate.center) - np.array(slot.last_center)
            euclidean_dist = float(np.linalg.norm(diff))
            
            # Gating motion
            if euclidean_dist > self.config.max_movement_distance:
                return float("inf")
        else:
            # First frame or uninitialized slot: no motion cost or gating
            euclidean_dist = 0.0

        # 5.4 Color memory cost (MobileCLIP embedding)
        if candidate.color_embedding is not None and slot.last_color_embedding is not None:
            color_dist = _cosine_distance(candidate.color_embedding, slot.last_color_embedding)
        else:
            color_dist = 0.0
            
        # Total cost combination
        motion_cost = min(euclidean_dist / frame_diag, 1.0) if frame_diag > 0 else 0.0
        
        total_cost = (
            self.config.reid_weight * reid_dist +
            self.config.motion_weight * motion_cost +
            self.config.color_weight * color_dist
        )
        return total_cost

    def _update_slot_with_candidate(
        self,
        slot: SlotState,
        candidate: DetectionCandidate,
        frame: np.ndarray,
        detections: List[DetectionCandidate]
    ) -> None:

        # ------------------------------------------------------------
        # 1. Compute IoU-based uncertainty (with other active slots)
        # ------------------------------------------------------------
        max_iou_conflict = 0.0

        for other_slot in self.slots.values():
            if other_slot.slot_id != slot.slot_id and other_slot.state == "ACTIVE" and other_slot.last_bbox is not None:
                iou = compute_iou(candidate.box, other_slot.last_bbox)
                max_iou_conflict = max(max_iou_conflict, iou)

        # also check other candidates
        for other_cand in detections:
            if other_cand.native_track_id != candidate.native_track_id:
                iou = compute_iou(candidate.box, other_cand.box)
                max_iou_conflict = max(max_iou_conflict, iou)

        # ------------------------------------------------------------
        # 2. Convert IoU conflict -> trust (NON LINEARE)
        # ------------------------------------------------------------
        # tau controlla quanto velocemente perdi fiducia
        tau = 0.3
        trust = float(np.exp(-max_iou_conflict / tau))

        # trust ∈ (0,1]
        # IoU 0   -> trust ~1
        # IoU 0.3 -> trust ~0.37
        # IoU 0.6 -> trust ~0.13

        # ------------------------------------------------------------
        # 3. Update slot metadata (sempre aggiornati)
        # ------------------------------------------------------------
        slot.native_track_id = candidate.native_track_id
        slot.last_seen_frame = self.frame_idx
        slot.last_center = candidate.center
        slot.last_bbox = candidate.box.copy()
        slot.confidence = candidate.confidence
        slot.history.append(candidate.center)
        slot.state = "ACTIVE"
        slot.last_color_name = slot.team_label
        self._update_slot_team_vote(slot, candidate)

        # ------------------------------------------------------------
        # 4. MEMORY UPDATE (soft, trust-weighted EMA)
        # ------------------------------------------------------------
        ema_alpha = self.config.ema_alpha

        # ReID memory
        if candidate.embedding is not None:
            emb = candidate.embedding

            if slot.last_embedding is None:
                slot.last_embedding = emb.copy()
            else:
                # mix candidate + memory depending on trust
                fused = trust * emb + (1.0 - trust) * slot.last_embedding

                slot.last_embedding = (
                    ema_alpha * slot.last_embedding +
                    (1.0 - ema_alpha) * fused
                )

                norm = float(np.linalg.norm(slot.last_embedding))
                if norm > 1e-12:
                    slot.last_embedding /= norm

        # MobileCLIP color memory
        if candidate.color_embedding is not None:
            col = candidate.color_embedding

            if slot.last_color_embedding is None:
                slot.last_color_embedding = col.copy()
            else:
                fused = trust * col + (1.0 - trust) * slot.last_color_embedding

                slot.last_color_embedding = (
                    ema_alpha * slot.last_color_embedding +
                    (1.0 - ema_alpha) * fused
                )

                norm = float(np.linalg.norm(slot.last_color_embedding))
                if norm > 1e-12:
                    slot.last_color_embedding /= norm

        # Legacy HSV color memory kept as fallback/debug
        if candidate.color_histogram is not None:
            col = candidate.color_histogram

            if slot.last_color_histogram is None:
                slot.last_color_histogram = col.copy()
            else:
                fused = trust * col + (1.0 - trust) * slot.last_color_histogram

                slot.last_color_histogram = (
                    ema_alpha * slot.last_color_histogram +
                    (1.0 - ema_alpha) * fused
                )

                norm = float(np.linalg.norm(slot.last_color_histogram))
                if norm > 1e-12:
                    slot.last_color_histogram /= norm

    def update(
        self,
        frame: np.ndarray,
        detections: List[DetectionCandidate],
        botsort_tracks: Optional[Dict[int, any]] = None,
    ) -> Dict[int, int]:
        """Aggiorna gli slot e ritorna la mappatura native_id -> slot_id del frame corrente."""
        self.frame_idx += 1
        current_frame_idx = self.frame_idx
        frame_h, frame_w = frame.shape[:2]
        frame_diag = float(np.hypot(frame_w, frame_h))
        
        # Step 1: Pre-initialize/Update Slot Kalman predictions from BoT-SORT
        if botsort_tracks is not None:
            for slot in self.slots.values():
                if slot.native_track_id is not None:
                    t = botsort_tracks.get(slot.native_track_id)
                    if t is not None:
                        # Extract Kalman mean and covariance
                        if hasattr(t, "mean") and t.mean is not None:
                            slot.kalman_mean = t.mean.copy()
                        if hasattr(t, "covariance") and t.covariance is not None:
                            slot.kalman_covariance = t.covariance.copy()
                            
                        # If track has predicted position, update last_center & last_bbox
                        if slot.kalman_mean is not None and len(slot.kalman_mean) >= 4:
                            cx, cy, w, h = slot.kalman_mean[:4]
                            slot.last_center = (float(cx), float(cy))
                            slot.last_bbox = np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])

        # Step 2: Determine slot states before assignment
        detection_map = {c.native_track_id: c for c in detections}
        for slot in self.slots.values():
            if slot.native_track_id is None:
                slot.state = "INACTIVE"
            else:
                if slot.native_track_id in detection_map:
                    slot.state = "ACTIVE"
                else:
                    age = current_frame_idx - slot.last_seen_frame
                    if age < self.config.inactive_recent_frames:
                        slot.state = "LOST"
                    else:
                        slot.state = "INACTIVE"
                        slot.native_track_id = None # release!

        # Step 3: Identify active mappings and new candidates
        assignments: Dict[int, int] = {}
        for slot in self.slots.values():
            if slot.state == "ACTIVE" and slot.native_track_id is not None:
                candidate = detection_map[slot.native_track_id]
                self._update_slot_with_candidate(slot, candidate, frame, detections)
                assignments[candidate.native_track_id] = slot.slot_id

        # Step 4: Perform assignment between new candidates and INACTIVE slots
        new_candidates = [
            candidate
            for candidate in detections
            if candidate.native_track_id not in assignments
        ]
        inactive_slots = [
            slot
            for slot in self.slots.values()
            if slot.state == "INACTIVE"
        ]

        if new_candidates and inactive_slots:
            cost_matrix = np.full(
                (len(new_candidates), len(inactive_slots)),
                float("inf"),
                dtype=np.float32,
            )
            for r, candidate in enumerate(new_candidates):
                for c, slot in enumerate(inactive_slots):
                    cost_matrix[r, c] = self._compute_matching_cost(candidate, slot, frame_diag)

            # Solve linear sum assignment (handling infinite costs appropriately)
            clean_cost_matrix = cost_matrix.copy()
            clean_cost_matrix[np.isinf(clean_cost_matrix)] = 99999.0
            
            row_indices, col_indices = linear_sum_assignment(clean_cost_matrix)
            for row_index, col_index in zip(row_indices, col_indices):
                assignment_cost = float(cost_matrix[row_index, col_index])
                if assignment_cost > self.config.max_assignment_cost:
                    continue
                candidate = new_candidates[row_index]
                slot = inactive_slots[col_index]
                
                # Assign slot to candidate
                prev_native_id = slot.native_track_id  # before update
                self._update_slot_with_candidate(slot, candidate, frame, detections)
                slot.last_assignment_cost = assignment_cost
                assignments[candidate.native_track_id] = slot.slot_id
                
                # Only log when this is a genuinely new assignment (not a re-confirm)
                if prev_native_id != candidate.native_track_id:
                    print(
                        f"[HUNGARIAN] frame={current_frame_idx} "
                        f"candidate_id={candidate.native_track_id} -> slot_id={slot.slot_id} "
                        f"[{slot.team_label}] color={candidate.dominant_color_name} cost={assignment_cost:.3f}"
                    )

        # Clear and repopulate mapping attributes for backwards compatibility
        self.botsort_to_real_12_mapping.clear()
        self.real_12_to_botsort_mapping.clear()
        for slot in self.slots.values():
            if slot.native_track_id is not None:
                self.botsort_to_real_12_mapping[slot.native_track_id] = slot.slot_id
                self.real_12_to_botsort_mapping[slot.slot_id] = slot.native_track_id

        return assignments


# Global manager factory state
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


# ---------------------------------------------------------------------------
#  YOLO Player Tracker
# ---------------------------------------------------------------------------

class YoloPlayerTracker(YoloPlayerDetector):
    """Estende YoloPlayerDetector per aggiungere il tracking multi-oggetto (ByteTrack/BoT-SORT)
       e la gestione delle traiettorie dei giocatori."""

    def __init__(self, model_path: str, conf_threshold: float = 0.35,
                 imgsz: int = 1920, iou_threshold: float = 0.9,
                 show_masks: bool = True, person_class_id: int = 0,
                 tracker_type: str = "botsort",
                 tracker_config: Optional[TrackerConfig] = None,
                 appearance_encoder: Optional[AppearanceEncoder] = None,
                 team_classifier: Optional[MobileClipTeamClassifier] = None):
        super().__init__(model_path, conf_threshold, imgsz, iou_threshold, show_masks=show_masks, person_class_id=person_class_id)
        self.tracker_type = tracker_type
        self.tracker_config = tracker_config or TrackerConfig()
        self.slot_manager = get_fixed_slot_manager(self.tracker_config)
        if appearance_encoder is not None:
            self.slot_manager.appearance_encoder = appearance_encoder
        else:
            self.slot_manager.appearance_encoder = AppearanceEncoder(tracker_config=self.tracker_config)
        self.team_classifier = team_classifier
        # Struttura per tracciare le traiettorie
        self.track_history: Dict[int, deque] = {}
        self.debug_similarity_baseline: Optional[Dict[int, Optional[np.ndarray]]] = None

    def detect(
        self,
        frame: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
        """Rileva e traccia i giocatori.

        Ritorna (boxes_xyxy, masks, track_ids).

        Gli embedding Re-ID vengono letti direttamente da ``track.smooth_feat``
        di BoT-SORT, evitando una seconda inferenza OSNet. Il fallback all'
        ``AppearanceEncoder`` scatta solo se il feature vector non è ancora
        disponibile (es. prima detection di una traccia).
        """
        tracker_file = "bytetrack.yaml" if self.tracker_type == "bytetrack" else "botsort.yaml"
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

        # ------------------------------------------------------------------
        # Estrai il dizionario id→track da BoT-SORT **prima** del loop sulle
        # detection, così possiamo leggere smooth_feat durante l'iterazione.
        # ------------------------------------------------------------------
        botsort_tracker = None
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            if getattr(self.model.predictor, "trackers", None):
                botsort_tracker = self.model.predictor.trackers[0]

        botsort_tracks: Dict[int, any] = {}
        if botsort_tracker is not None:
            for t in getattr(botsort_tracker, "tracked_stracks", []):
                botsort_tracks[t.track_id] = t
            for t in getattr(botsort_tracker, "lost_stracks", []):
                botsort_tracks[t.track_id] = t

        # ------------------------------------------------------------------

        frame_candidates: List[DetectionCandidate] = []
        frame_data: List[Tuple[np.ndarray, np.ndarray, int]] = []

        if result.boxes is None or len(result.boxes) == 0:
            self.slot_manager.update(frame, [], botsort_tracks)
            self.track_history = self.slot_manager.get_active_histories()
            return [], [], []

        classes = result.boxes.cls.cpu().numpy().astype(int)
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)

        if result.boxes.id is not None:
            track_ids = result.boxes.id.cpu().numpy().astype(int)
        else:
            track_ids = np.array([-1] * len(boxes))

        has_masks = result.masks is not None and len(result.masks) > 0
        if has_masks:
            raw_masks = result.masks.data.cpu().numpy()  # (N, mask_h, mask_w)

        if result.boxes.conf is not None:
            scores = result.boxes.conf.cpu().numpy().astype(float)
        else:
            scores = [1.0] * len(boxes)

        fh, fw = frame.shape[:2]

        for idx, (cls_id, box, track_id, score) in enumerate(zip(classes, boxes, track_ids, scores)):
            if cls_id != self.person_class_id:
                continue

            x1, y1, x2, y2 = box
            if roi_mask is not None:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                foot_y, foot_x = y2, cx
                if foot_y < 0 or foot_y >= fh or foot_x < 0 or foot_x >= fw:
                    continue
                if roi_mask[foot_y, foot_x] == 0:
                    if cy < 0 or cy >= fh or cx < 0 or cx >= fw:
                        continue
                    if roi_mask[cy, cx] == 0:
                        continue

            # Maschera a dimensione frame
            if has_masks and idx < len(raw_masks):
                resized = cv2.resize(raw_masks[idx], (fw, fh), interpolation=cv2.INTER_LINEAR)
                mask = (resized > 0.5).astype(np.uint8) * 255
            else:
                mask = np.zeros((fh, fw), dtype=np.uint8)
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

            native_track_id = int(track_id)
            if native_track_id < 0:
                continue

            center = (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0))

            crop = frame[max(0, y1):min(fh, y2), max(0, x1):min(fw, x2)]
            team_crop = crop_center_for_team_embedding(frame, box)

            # ------------------------------------------------------------------
            # Embedding Re-ID: legge smooth_feat da BoT-SORT (già calcolato
            # internamente), normalizza e usa come vettore di identità.
            # Fallback all'AppearanceEncoder solo se il vettore non è pronto.
            # ------------------------------------------------------------------
            embedding: Optional[np.ndarray] = None
            botsort_track = botsort_tracks.get(native_track_id)
            if botsort_track is not None:
                feat = getattr(botsort_track, "smooth_feat", None)
                if feat is not None:
                    feat = np.asarray(feat, dtype=np.float32).reshape(-1)
                    norm = float(np.linalg.norm(feat))
                    embedding = feat / norm if norm > 1e-12 else feat

            if embedding is None:
                # Prima rilevazione della traccia: smooth_feat non ancora pronto.
                embedding = self.slot_manager.appearance_encoder.encode_crop(crop)

            # Torso HSV per colore squadra
            color_histogram = compute_torso_color_histogram(frame, box, mask)
            hsv_team_label = classify_torso_team(frame, box, mask)
            dominant_color_name = hsv_team_label
            color_embedding: Optional[np.ndarray] = None
            team_id: Optional[int] = None
            team_label: Optional[str] = None
            team_name: Optional[str] = None

            if self.team_classifier is not None:
                try:
                    color_embedding, team_id, team_label, team_name = self.team_classifier.predict_crop(team_crop)
                    if team_label == "WHITE" and hsv_team_label in ("RED", "REFEREE"):
                        team_label = hsv_team_label
                        team_name = {"RED": "Rossi", "REFEREE": "Arbitri"}.get(hsv_team_label, team_name)
                    if team_label is not None:
                        dominant_color_name = team_label
                except Exception as exc:
                    print(f"[WARN] MobileCLIP team prediction failed for track {native_track_id}: {exc}")

            frame_candidates.append(
                DetectionCandidate(
                    native_track_id=native_track_id,
                    box=box,
                    center=center,
                    embedding=embedding,
                    color_embedding=color_embedding,
                    color_histogram=color_histogram,
                    lower_color_histogram=None,
                    dominant_color_name=dominant_color_name,
                    team_id=team_id,
                    team_label=team_label,
                    team_name=team_name,
                    confidence=score,
                )
            )
            frame_data.append((box, mask, native_track_id))

        assignments = self.slot_manager.update(frame, frame_candidates, botsort_tracks)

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

        self.track_history = self.slot_manager.get_active_histories()
        return out_boxes, out_masks, out_ids
