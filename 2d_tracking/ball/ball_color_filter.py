import os
import glob
import pickle
import argparse
from typing import List, Optional, Tuple
import cv2
import numpy as np


class BallColorFilter:
    def __init__(self, h_bins=30, s_bins=32):
        self.h_bins = h_bins
        self.s_bins = s_bins
        self.prototype_hist = None

    def create_prototype_from_gt(self, image: np.ndarray, bbox: list, margin_ratio: float = 0.25) -> Optional[np.ndarray]:
        """Estrae un crop interno dalla GT e calcola l'istogramma prototipo."""
        x1, y1, x2, y2 = map(int, bbox)
        h_box, w_box = y2 - y1, x2 - x1
        
        # Restringiamo la box (default 25%) verso il centro per evitare lo sfondo
        margin_x = int(w_box * margin_ratio)
        margin_y = int(h_box * margin_ratio)
        
        crop = image[y1 + margin_y : y2 - margin_y, x1 + margin_x : x2 - margin_x]
        if crop.size == 0:
            return None
        
        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        
        # Calcoliamo l'istogramma su H e S
        hist = cv2.calcHist([hsv_crop], [0, 1], None, [self.h_bins, self.s_bins], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        
        if self.prototype_hist is None:
            self.prototype_hist = hist
        else:
            # Media mobile ponderata degli istogrammi
            self.prototype_hist = cv2.addWeighted(self.prototype_hist, 0.8, hist, 0.2, 0)
            cv2.normalize(self.prototype_hist, self.prototype_hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

        return crop

    def validate_detection(self, image: np.ndarray, bbox: list, threshold: float = 0.65) -> bool:
        """Confronta una detection di YOLO con il prototipo della palla."""
        if self.prototype_hist is None:
            return True # Se non c'è prototipo, per sicurezza la lasciamo passare
            
        x1, y1, x2, y2 = map(int, bbox)
        # Assicurati che le coordinate siano nei limiti dell'immagine
        h_img, w_img = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return False
            
        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_crop], [0, 1], None, [self.h_bins, self.s_bins], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        
        # Confronto con correlazione (1.0 = identici, 0.0 = totalmente diversi)
        score = cv2.compareHist(self.prototype_hist, hist, cv2.HISTCMP_CORREL)
        
        return score >= threshold

    def save_prototype(self, filepath: str):
        """Salva l'istogramma prototipo su disco."""
        if self.prototype_hist is None:
            raise ValueError("Nessun prototipo disponibile da salvare!")
            
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            "prototype_hist": self.prototype_hist,
            "h_bins": self.h_bins,
            "s_bins": self.s_bins
        }
        if filepath.endswith(".pkl") or filepath.endswith(".pickle"):
            with open(filepath, "wb") as f:
                pickle.dump(data, f)
        else:
            np.savez(filepath, prototype_hist=self.prototype_hist, h_bins=self.h_bins, s_bins=self.s_bins)

    def load_prototype(self, filepath: str):
        """Carica l'istogramma prototipo da disco."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File prototipo non trovato: {filepath}")
            
        if filepath.endswith(".pkl") or filepath.endswith(".pickle"):
            with open(filepath, "rb") as f:
                data = pickle.load(f)
            self.prototype_hist = data["prototype_hist"]
            self.h_bins = data.get("h_bins", self.h_bins)
            self.s_bins = data.get("s_bins", self.s_bins)
        else:
            data = np.load(filepath)
            self.prototype_hist = data["prototype_hist"]
            self.h_bins = int(data["h_bins"])
            self.s_bins = int(data["s_bins"])


def parse_args():
    parser = argparse.ArgumentParser(description="Calcolo e salvataggio del prototipo HSV della palla da basket dai dati Ground Truth YOLO.")
    parser.add_argument("--images-dir", type=str, default="../../dataset/tracking_02/images/",
                        help="Percorso della cartella contenente le immagini delle clip GT.")
    parser.add_argument("--labels-dir", type=str, default="../../dataset/tracking_02/labels/",
                        help="Percorso della cartella contenente le etichette YOLO GT.")
    parser.add_argument("--output-crops-dir", type=str, default="./tmp_output/extracted_ball_gt_crops/",
                        help="Cartella dove salvare i crop ritagliati del pallone per ispezione.")
    parser.add_argument("--prototype-path", type=str, default="./tmp_output/ball_hsv_prototype.pkl",
                        help="Percorso di salvataggio del file prototipo (es. .pkl o .npz).")
    parser.add_argument("--ball-class-id", type=int, default=0,
                        help="ID di classe YOLO corrispondente al pallone (default: 0).")
    parser.add_argument("--margin-ratio", type=float, default=0.25,
                        help="Percentuale di margine per restringere la box al centro (default: 0.25).")
    return parser.parse_args()


def build_and_save_ball_prototype(
    images_dir: str = "../../dataset/tracking_02/images/",
    labels_dir: str = "../../dataset/tracking_02/labels/",
    output_crops_dir: str = "./tmp_output/extracted_ball_gt_crops/",
    prototype_path: str = "./tmp_output/ball_hsv_prototype.pkl",
    ball_class_id: int = 0,
    margin_ratio: float = 0.25
):
    """
    Scansiona i dati Ground Truth YOLO, estrae e salva i crop del pallone,
    calcola l'istogramma prototipo HSV e lo salva su disco.
    """
    os.makedirs(output_crops_dir, exist_ok=True)

    filter_builder = BallColorFilter()
    label_files = sorted(glob.glob(os.path.join(labels_dir, "*.txt")))
    
    if not label_files:
        print(f"⚠️ Nessun file di etichetta trovato in: {labels_dir}")
        return

    processed_images_count = 0
    saved_crops_count = 0

    print(f"🔍 Avvio scansione del dataset GT YOLO...")
    print(f"   📁 Immagini: {images_dir}")
    print(f"   📁 Labels: {labels_dir}")
    print(f"   🎯 Classe Pallone: {ball_class_id}")

    for label_path in label_files:
        base_name = os.path.splitext(os.path.basename(label_path))[0]
        
        # Cerca l'immagine corrispondente (supporta .jpg, .png, .jpeg)
        img_path = None
        for ext in [".jpg", ".png", ".jpeg"]:
            candidate = os.path.join(images_dir, base_name + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break
                
        if img_path is None:
            continue

        image = cv2.imread(img_path)
        if image is None:
            print(f"⚠️ Impossibile leggere l'immagine: {img_path}")
            continue

        img_h, img_w = image.shape[:2]
        processed_images_count += 1

        with open(label_path, "r") as f:
            lines = f.readlines()

        has_ball = False
        for line_idx, line in enumerate(lines):
            parts = line.strip().split()
            if not parts:
                continue
            
            cls_id = int(parts[0])
            if cls_id != ball_class_id:
                continue

            has_ball = True
            x_center, y_center, width, height = map(float, parts[1:5])
            
            # Conversione da coordinate relative YOLO a pixel assoluti [x1, y1, x2, y2]
            x1 = max(0, int((x_center - width / 2.0) * img_w))
            y1 = max(0, int((y_center - height / 2.0) * img_h))
            x2 = min(img_w, int((x_center + width / 2.0) * img_w))
            y2 = min(img_h, int((y_center + height / 2.0) * img_h))

            bbox = [x1, y1, x2, y2]

            # Estrazione e aggiornamento del prototipo
            crop_centered = filter_builder.create_prototype_from_gt(image, bbox, margin_ratio=margin_ratio)

            if crop_centered is not None and crop_centered.size > 0:
                saved_crops_count += 1
                crop_filename = f"crop_{saved_crops_count:04d}_{base_name}_obj{line_idx}.jpg"
                crop_save_path = os.path.join(output_crops_dir, crop_filename)
                cv2.imwrite(crop_save_path, crop_centered)

    print(f"\n📊 --- RESOCONTO ELABORAZIONE GT ---")
    print(f"   🖼️  Immagini elaborate con successo: {processed_images_count} / {len(label_files)}")
    print(f"   ⚽ Crop di pallone salvati per ispezione: {saved_crops_count} in '{output_crops_dir}'")

    if saved_crops_count > 0 and filter_builder.prototype_hist is not None:
        filter_builder.save_prototype(prototype_path)
        print(f"   💾 Prototipo HSV della palla salvato con successo in: '{prototype_path}'")
    else:
        print(f"   ⚠️ Nessun crop di palla trovato. Prototipo non salvato.")


if __name__ == "__main__":
    args = parse_args()
    build_and_save_ball_prototype(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        output_crops_dir=args.output_crops_dir,
        prototype_path=args.prototype_path,
        ball_class_id=args.ball_class_id,
        margin_ratio=args.margin_ratio
    )