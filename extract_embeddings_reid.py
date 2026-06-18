import cv2
import torch
import numpy as np
import os
import argparse
import functools
from tqdm import tqdm
from dataclasses import dataclass
from typing import Tuple, List, Optional
from glob import glob

# =========================================================
# PATCH PER PYTORCH 2.6+ (Risolve l'errore di Unpickling)
# =========================================================
try:
    torch.serialization.add_safe_globals([np._core.multiarray.scalar])
except AttributeError:
    pass

# Forza torch.load a fidarsi dei checkpoint locali generati dall'utente
torch.load = functools.partial(torch.load, weights_only=False)

# Importiamo Torchreid dopo la patch di sicurezza
import torchreid

# =========================================================
# VIEW CONFIGURATIONS
# =========================================================

@dataclass
class ViewConfig:
    video_pattern: str
    roi_points: Tuple[Tuple[int, int], ...]
    name: str = "camera"


@dataclass
class FrontalViewConfig(ViewConfig):
    video_pattern: str = "*out13.mp4"
    roi_points: Tuple[Tuple[int, int], ...] = (
        (0, 1295), (0, 1678), (3840, 1678), (3840, 1415), (3115, 1000), (600, 960),
    )
    name: str = "frontal"


@dataclass
class LeftViewConfig(ViewConfig):
    video_pattern: str = "*out4.mp4"
    roi_points: Tuple[Tuple[int, int], ...] = (
        (0, 1295), (0, 1678), (3840, 1678), (3840, 1415), (3115, 1000), (600, 960),
    )
    name: str = "left"


@dataclass
class RightViewConfig(ViewConfig):
    video_pattern: str = "*out2.mp4"
    roi_points: Tuple[Tuple[int, int], ...] = (
        (0, 1000), (3840, 1000), (3840, 1678), (0, 1678),
    )
    name: str = "right"


def build_config(view: str) -> ViewConfig:
    configs = {"frontal": FrontalViewConfig, "left": LeftViewConfig, "right": RightViewConfig}
    if view not in configs:
        raise ValueError(f"Invalid view: {view}. Choose from: frontal, left, right")
    return configs[view]()


def find_video_files(base_dir: str, pattern: str) -> List[str]:
    search_path = os.path.join(base_dir, "**", pattern)
    return sorted(glob(search_path, recursive=True))


# =========================================================
# ARGUMENTS
# =========================================================

parser = argparse.ArgumentParser()
parser.add_argument(
    "--view", default="frontal", choices=["frontal", "left", "right"],
    help="Camera view to process"
)
parser.add_argument(
    "--weights", required=True, 
    help="Path al file dei pesi del tuo OSNet (es: ./models/re_id_special.pth.tar-30)"
)
parser.add_argument(
    "--save_crops", action="store_false", default=True,
    help="Passa questo flag solo se vuoi DISABILITARE il salvataggio dei crop"
)
parser.add_argument(
    "--max_iou", default=0.15, type=float,
    help="Soglia massima di IoU/sovrapposizione consentita tra box dello stesso frame. Imposta a 1.0 per DISABILITARE il filtro."
)

args = parser.parse_args()

CAMERA_VIEW = args.view
WEIGHTS_PATH = args.weights
SAVE_CROPS = args.save_crops
MAX_IOU = args.max_iou

CONFIG = build_config(CAMERA_VIEW)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE_OUTPUT_DIR = f"./tmp_output/embeddings/osnet_reid/{CAMERA_VIEW}"
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

# =========================================================
# RE-ID EMBEDDING MODEL (OSNet)
# =========================================================

print(f"Loading OSNet Re-ID model on {DEVICE}...")
print(f"Loading custom weights from: {WEIGHTS_PATH}")

extractor = torchreid.utils.FeatureExtractor(
    model_name='osnet_x1_0', 
    model_path=WEIGHTS_PATH,
    device=DEVICE
)

def get_embedding(crop):
    """Estrae l'embedding a 512 dimensioni da un crop BGR (OpenCV) usando OSNet."""
    with torch.no_grad():
        emb_tensor = extractor([crop])
        emb_tensor = emb_tensor / emb_tensor.norm(dim=-1, keepdim=True)
    return emb_tensor.cpu().numpy().flatten()

# =========================================================
# UTILS
# =========================================================

def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calcola l'Intersection over Union (IoU) tra due bounding box."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    # Coordinate dell'intersezione
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    if inter_area == 0:
        return 0.0

    # Aree delle singole box
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)

    # Calcolo dell'unione
    union_area = box1_area + box2_area - inter_area
    
    return float(inter_area / union_area) if union_area > 0 else 0.0


def create_roi_mask(height: int, width: int, roi_points: Tuple[Tuple[int, int], ...]) -> np.ndarray:
    roi_np = np.array(roi_points, dtype=np.int32)
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [roi_np], 255)
    return roi_mask


def is_detection_in_roi(box: np.ndarray, roi_mask: np.ndarray) -> bool:
    x1, y1, x2, y2 = map(int, box)
    foot_y = y2
    foot_x = (x1 + x2) // 2
    fh, fw = roi_mask.shape
    
    if foot_y < 0 or foot_y >= fh or foot_x < 0 or foot_x >= fw:
        return False
    if roi_mask[foot_y, foot_x] == 0:
        cy = (y1 + y2) // 2
        cx = (x1 + x2) // 2
        if cy < 0 or cy >= fh or cx < 0 or cx >= fw:
            return False
        if roi_mask[cy, cx] == 0:
            return False
    return True


def crop_player(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = map(int, box)
    img_h, img_w = frame.shape[:2]
    
    final_x1 = max(0, x1)
    final_y1 = max(0, y1)
    final_x2 = min(img_w, x2)
    final_y2 = min(img_h, y2)
    
    return frame[final_y1:final_y2, final_x1:final_x2]


def load_yolo_ground_truth(labels_dir: str, video_prefix: str, frame_idx: int, img_w: int, img_h: int) -> List[Tuple[int, np.ndarray]]:
    gt_file_idx = (frame_idx // 5) + 1
    search_pattern = os.path.join(labels_dir, f"{video_prefix}_frame_*")
    all_txts = glob(search_pattern)
    
    frame_token_1 = f"frame_{gt_file_idx:04d}_"
    frame_token_2 = f"frame_{gt_file_idx}_"
    
    target_txt = None
    for txt in all_txts:
        basename = os.path.basename(txt)
        if frame_token_1 in basename or frame_token_2 in basename:
            target_txt = txt
            break
            
    if not target_txt or not os.path.exists(target_txt):
        return []
        
    detections = []
    with open(target_txt, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                class_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:5])
            except ValueError:
                continue
            
            if class_id == 0:  # Salta la palla
                continue
                
            abs_w = w * img_w
            abs_h = h * img_h
            x1 = int((xc - w / 2) * img_w)
            y1 = int((yc - h / 2) * img_h)
            x2 = int(x1 + abs_w)
            y2 = int(y1 + abs_h)
            
            x1 = max(0, min(img_w - 1, x1))
            y1 = max(0, min(img_h - 1, y1))
            x2 = max(0, min(img_w - 1, x2))
            y2 = max(0, min(img_h - 1, y2))
            
            detections.append((class_id, np.array([x1, y1, x2, y2])))
            
    return detections

# =========================================================
# PROCESS VIDEOS
# =========================================================

print(f"\nProcessing {CAMERA_VIEW} camera view via Ground Truth labels")
if MAX_IOU < 1.0:
    print(f"Filtro Anti-Sovrapposizione ATTIVO: verranno scartate le box con IoU > {MAX_IOU}")
else:
    print("Filtro Anti-Sovrapposizione DISATTIVATO.")

video_files = find_video_files("./dataset", CONFIG.video_pattern)

if not video_files:
    print(f"No video files found matching pattern: {CONFIG.video_pattern}")
    exit(1)

print(f"Found {len(video_files)} video(s)")

for video_path in video_files:
    tracking_dir = os.path.dirname(video_path) 
    labels_dir = os.path.join(tracking_dir, "labels")
    
    parent_dir = os.path.basename(tracking_dir) 
    filename_clean = os.path.splitext(os.path.basename(video_path))[0] 
    output_name = f"{parent_dir}_{filename_clean}"

    if not os.path.exists(labels_dir):
        print(f"Warning: labels folder not found in {tracking_dir}, skipping video...")
        continue

    print(f"\n{'='*60}")
    print(f"Processing GT: {os.path.basename(video_path)} (from {parent_dir})")
    print(f"{'='*60}")

    output_dir = os.path.join(BASE_OUTPUT_DIR, output_name)
    crops_dir = os.path.join(output_dir, "crops")
    
    os.makedirs(output_dir, exist_ok=True)
    if SAVE_CROPS:
        os.makedirs(crops_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        continue

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi_mask = create_roi_mask(height, width, CONFIG.roi_points)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    video_embeddings = []
    video_meta = []
    crop_buffer = []
    frame_id = 0

    pbar = tqdm(total=total_frames, desc=output_name)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % 5 != 0:
            frame_id += 1
            pbar.update(1)
            continue

        gt_detections = load_yolo_ground_truth(labels_dir, filename_clean, frame_id, width, height)

        # Filtriamo le box in base alla sovrapposizione reciproca nel frame corrente
        valid_detections = []
        for i, (class_id_i, box_i) in enumerate(gt_detections):
            is_overlapping = False
            
            # Confrontiamo la box corrente con tutte le altre dello stesso frame
            for j, (class_id_j, box_j) in enumerate(gt_detections):
                if i == j:
                    continue
                
                iou = compute_iou(box_i, box_j)
                if iou > MAX_IOU:
                    is_overlapping = True
                    break # Inutile controllare le altre, questa box è già da scartare
            
            if not is_overlapping:
                valid_detections.append((class_id_i, box_i))

        # Ciclo di estrazione eseguito solo sulle box che hanno superato il controllo IoU
        for det_id, (class_id, box) in enumerate(valid_detections):
            if not is_detection_in_roi(box, roi_mask):
                continue

            crop = crop_player(frame, box)
            if crop.size == 0:
                continue

            emb = get_embedding(crop)
            video_embeddings.append(emb)

            video_meta.append({
                "camera": CAMERA_VIEW,
                "video": output_name,
                "frame": frame_id,
                "det_id": det_id,
                "gt_class_id": class_id  
            })

            if SAVE_CROPS:
                crop_buffer.append((frame_id, det_id, crop.copy()))

        frame_id += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    if len(video_embeddings) == 0:
        print(f"No valid GT detections found in {output_name}")
        continue

    video_embeddings_np = np.array(video_embeddings)
    
    np.save(os.path.join(output_dir, "all_embeddings.npy"), video_embeddings_np)
    np.save(os.path.join(output_dir, "meta.npy"), np.array(video_meta, dtype=object))

    if SAVE_CROPS:
        print("Saving crops...")
        for f_id, d_id, cp in tqdm(crop_buffer, desc="Writing to disk"):
            path = os.path.join(crops_dir, f"f{f_id}_d{d_id}.jpg")
            cv2.imwrite(path, cp)

    print(f"Saved {len(video_embeddings_np)} OSNet Re-ID embeddings and crops to {output_dir}")