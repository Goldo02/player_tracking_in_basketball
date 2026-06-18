# extract_embeddings.py

import cv2
import torch
import numpy as np
from PIL import Image
import os
import argparse
import functools
from tqdm import tqdm
from dataclasses import dataclass
from typing import Tuple, List, Optional
from glob import glob

import mobileclip
from transformers import AutoProcessor, AutoModel

# =========================================================
# PATCH PER PYTORCH 2.6+ (Risolve l'errore di Unpickling)
# =========================================================
try:
    torch.serialization.add_safe_globals([np._core.multiarray.scalar])
except AttributeError:
    pass

# Forza torch.load a fidarsi dei checkpoint locali generati dall'utente
torch.load = functools.partial(torch.load, weights_only=False)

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
    """Build ViewConfig for the specified camera view."""
    configs = {
        "frontal": FrontalViewConfig,
        "left": LeftViewConfig,
        "right": RightViewConfig,
    }
    if view not in configs:
        raise ValueError(f"Invalid view: {view}. Choose from: frontal, left, right")
    return configs[view]()


def find_video_files(base_dir: str, pattern: str) -> List[str]:
    """Find all video files matching the pattern."""
    search_path = os.path.join(base_dir, "**", pattern)
    videos = sorted(glob(search_path, recursive=True))
    return videos


# =========================================================
# ARGUMENTS
# =========================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--view",
    default="frontal",
    choices=["frontal", "left", "right"],
    help="Camera view to process (frontal | left | right)"
)

parser.add_argument(
    "--model",
    default="mobileclip",
    choices=["mobileclip", "siglip"]
)

parser.add_argument(
    "--save_crops",
    action="store_false",
    default=True,
    help="Passa questo flag solo se vuoi DISABILITARE il salvataggio dei crop"
)

parser.add_argument(
    "--max_iou",
    default=0.15,
    type=float,
    help="Soglia massima di IoU/sovrapposizione consentita tra box dello stesso frame. Imposta a 1.0 per DISABILITARE il filtro."
)

# --- IL NUOVO FLAG SELETTORE ESCLUSIVO ---
parser.add_argument(
    "--only_unlabeled", 
    action="store_true", 
    help="Se attivo, lo script ignora i video con GT e processa SOLO i video senza label usando YOLO."
)

args = parser.parse_args()

CAMERA_VIEW = args.view
MODEL_TYPE = args.model
SAVE_CROPS = args.save_crops
MAX_IOU = args.max_iou
ONLY_UNLABELED = args.only_unlabeled

CONFIG = build_config(CAMERA_VIEW)

# Riconoscimento automatico di CUDA per accelerare il processo
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE_OUTPUT_DIR = f"./tmp_output/embeddings/{MODEL_TYPE}/{CAMERA_VIEW}"
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

# Inizializziamo il detector nativo Ultralytics solo se dobbiamo estrarre dai video unlabeled
yolo_detector = None
if ONLY_UNLABELED:
    try:
        from ultralytics import YOLO
        # Carica direttamente il tuo modello allenato
        yolo_detector = YOLO("./best_persons.pt")
        print("[YOLO MODE] Modello Ultralytics YOLO caricato con successo.")
    except Exception as e:
        print(f"[ERRORE] Impossibile caricare Ultralytics YOLO: {e}")
        exit(1)

# =========================================================
# EMBEDDING MODEL
# =========================================================

print(f"Loading {MODEL_TYPE} on {DEVICE}...")

if MODEL_TYPE == "mobileclip":
    model, _, preprocess = mobileclip.create_model_and_transforms("mobileclip_s2")
    model = model.to(DEVICE).eval()

    def get_embedding(crop):
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(crop_rgb)
        img = preprocess(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            emb = model.encode_image(img)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().flatten()
else:
    model = AutoModel.from_pretrained("google/siglip-base-patch16-224").to(DEVICE).eval()
    processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")

    def get_embedding(crop):
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(crop_rgb)
        inputs = processor(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            emb = model.get_image_features(**inputs)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().flatten()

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


def crop_center(frame: np.ndarray, box: np.ndarray, zoom_scale: float = 0.6) -> np.ndarray:
    """
    Estrae un quadrato perfetto centrato sul baricentro del giocatore, 
    garantendo matematicamente di non superare MAI né la larghezza né l'altezza
    della bounding box originale (il quadrato rimane inscritto nella box).
    """
    x1, y1, x2, y2 = map(float, box)
    w = x2 - x1
    h = y2 - y1

    center_x = x1 + (w / 2.0)
    center_y = y1 + (h / 2.0)

    max_possible_side = min(w, h)
    side_length = max_possible_side * zoom_scale

    cx1 = center_x - (side_length / 2.0)
    cx2 = center_x + (side_length / 2.0)
    cy1 = center_y - (side_length / 2.0)
    cy2 = center_y + (side_length / 2.0)

    img_h, img_w = frame.shape[:2]
    final_cx1 = max(0, int(np.floor(cx1)))
    final_cy1 = max(0, int(np.floor(cy1)))
    final_cx2 = min(img_w, int(np.ceil(cx2)))
    final_cy2 = min(img_h, int(np.ceil(cy2)))

    return frame[final_cy1:final_cy2, final_cx1:final_cx2]


def load_yolo_ground_truth(labels_dir: str, video_prefix: str, frame_idx: int, img_w: int, img_h: int) -> List[Tuple[int, np.ndarray]]:
    """Cerca e decodifica il file .txt corrispondente mappato a 5fps usando coordinate assolute."""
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
            
            # Escludiamo la palla (ID 0)
            if class_id == 0:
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

print(f"\nProcessing {CAMERA_VIEW} camera view")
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

    has_labels = os.path.exists(labels_dir)
    
    # --------------------------------------------------------
    # LOGICA DI SELEZIONE ESCLUSIVA DEI VIDEO IN BASE AL FLAG
    # --------------------------------------------------------
    if ONLY_UNLABELED:
        # Salta i video che HANNO le label se voglio estrarre solo dagli unlabeled
        if has_labels:
            print(f"Skipping {output_name}: ha le label (modalità --only_unlabeled attiva).")
            continue
    else:
        # Salta i video che NON HANNO le label se sono in modalità standard
        if not has_labels:
            print(f"Skipping {output_name}: non ha le label (usa --only_unlabeled per processarlo).")
            continue

    print(f"\n{'='*60}")
    if ONLY_UNLABELED:
        print(f"Processing VIDEO: {os.path.basename(video_path)} (AUTOMATIC YOLO Mode)")
    else:
        print(f"Processing GT: {os.path.basename(video_path)} (Labeled Ground Truth Mode)")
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

        # Caricamento delle bounding box in base alla modalità attiva
        if ONLY_UNLABELED:
            # Predizione diretta ed estrazione coordinate tramite Ultralytics YOLO
            results = yolo_detector(frame, verbose=False)
            raw_detections = []
            for result in results:
                boxes = result.boxes.cpu().numpy()
                for box in boxes:
                    xyxy = box.xyxy[0].astype(int)
                    class_id = int(box.cls[0])
                    # Mappa a -1 se preferisci l'identificatore fittizio unlabeled globale o conserva class_id
                    raw_detections.append((-1, xyxy))
        else:
            # Carica le rilevazioni manuali/Ground Truth
            raw_detections = load_yolo_ground_truth(labels_dir, filename_clean, frame_id, width, height)

        # Filtriamo le box in base alla sovrapposizione reciproca nel frame corrente
        valid_detections = []
        for i, (class_id_i, box_i) in enumerate(raw_detections):
            is_overlapping = False
            
            for j, (class_id_j, box_j) in enumerate(raw_detections):
                if i == j:
                    continue
                
                iou = compute_iou(box_i, box_j)
                if iou > MAX_IOU:
                    is_overlapping = True
                    break
            
            if not is_overlapping:
                valid_detections.append((class_id_i, box_i))

        # Ciclo di estrazione eseguito solo sulle box filtrate
        for det_id, (class_id, box) in enumerate(valid_detections):
            if not is_detection_in_roi(box, roi_mask):
                continue

            crop = crop_center(frame, box)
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
        print(f"No valid detections found in {output_name}")
        continue

    video_embeddings_np = np.array(video_embeddings)
    
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "all_embeddings.npy"), video_embeddings_np)
    np.save(os.path.join(output_dir, "meta.npy"), np.array(video_meta, dtype=object))

    if SAVE_CROPS:
        print("Saving crops...")
        for f_id, d_id, cp in tqdm(crop_buffer, desc="Writing to disk"):
            path = os.path.join(crops_dir, f"f{f_id}_d{d_id}.jpg")
            cv2.imwrite(path, cp)

    print(f"Saved {len(video_embeddings_np)} embeddings and crops to {output_dir}")