import os
import argparse
import numpy as np
import cv2
import torch
import mobileclip
from tqdm import tqdm
from PIL import Image
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from video_utils import VideoProcessor, VideoBuffer
from utils import BoundingBoxDetection, BoundingBoxTracking, FrameDrawer
from detection import YoloDetector, RoiFilter

class SupervisedZeroShotJerseyColorClassifier:
    def __init__(self, model_name="mobileclip_s2", checkpoint_path=None, device="cuda"):
        self.device = device
        self.model_name = model_name
        
        # Gestione checkpoint automatico
        if checkpoint_path is None:
            checkpoint_path = os.path.join("../../models", f"{model_name}.pt")
            
        if not os.path.exists(checkpoint_path):
            print(f"🔄 Checkpoint non trovato in {checkpoint_path}. Download automatico da Hugging Face...")
            os.makedirs("../../models", exist_ok=True)
            parts = model_name.split("_")
            repo_suffix = "-".join([parts[0].replace("mobileclip", "MobileCLIP")] + [p.upper() for p in parts[1:]])
            repo_id = f"apple/{repo_suffix}"
            filename = f"{model_name}.pt"
            try:
                from huggingface_hub import hf_hub_download
                import shutil
                downloaded_path = hf_hub_download(repo_id=repo_id, filename=filename)
                shutil.copy(downloaded_path, checkpoint_path)
                print(f"✅ Checkpoint scaricato e salvato in {checkpoint_path}")
            except Exception as e:
                print(f"⚠️ Impossibile scaricare il checkpoint: {e}")
                print("Il modello verrà inizializzato con pesi casuali (non consigliato).")
                checkpoint_path = None
        else:
            print(f"✅ Checkpoint trovato in {checkpoint_path}")
            
        self.model, _, self.preprocess = mobileclip.create_model_and_transforms(
            self.model_name,
            pretrained=checkpoint_path if (checkpoint_path and os.path.exists(checkpoint_path)) else None
        )
        self.model = self.model.to(self.device).eval()
        
        self.labels = ["RED", "WHITE", "REF"]
        self.text_prompts = [
            "a basketball player wearing a red jersey",
            "a basketball player wearing a white jersey",
            "a basketball referee"
        ]
        self.text_features = self._encode_text(self.text_prompts)

    def _encode_text(self, prompts):
        tokenizer = mobileclip.get_tokenizer(self.model_name)
        text_tokens = tokenizer(prompts).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens, normalize=True)
            # Forza ulteriore normalizzazione L2 per stabilità
            text_features = text_features / (text_features.norm(dim=-1, keepdim=True) + 1e-6)
        return text_features

    def get_square_crop(self, frame, x1, y1, x2, y2):
        h_img, w_img = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        crop = frame[y1:y2, x1:x2]
        h, w = crop.shape[:2]
        if h == 0 or w == 0: return np.zeros((10, 10, 3), dtype=np.uint8)
        
        size = max(h, w)
        square = np.zeros((size, size, 3), dtype=np.uint8)
        pad_y = (size - h) // 2
        pad_x = (size - w) // 2
        square[pad_y:pad_y+h, pad_x:pad_x+w] = crop
        return square

    def classify_crops(self, frame, bboxes, debug=False):
        if len(bboxes) == 0: return [], []
        
        processed_crops = []
        for bbox in bboxes:
            square_crop = self.get_square_crop(frame, int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2))
            
            # --- DIAGNOSTICA CRITICA ---
            if debug:
                if np.mean(square_crop) < 5: 
                    print(f"DEBUG: Crop quasi vuoto/nero! Bbox: {bbox}")
            
            crop_rgb = cv2.cvtColor(square_crop, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(crop_rgb)
            processed_crops.append(self.preprocess(img_pil))

        img_batch = torch.stack(processed_crops).to(self.device).float()
        
        with torch.no_grad():
            # Estrazione feature con normalizzazione nativa
            image_features = self.model.encode_image(img_batch, normalize=True)
            
            # --- SANITY CHECK EMBEDDINGS ---
            # 1. Controllo NaN / Inf
            if torch.isnan(image_features).any() or torch.isinf(image_features).any():
                print("⚠️ [SANITY CHECK] Rilevati valori NaN o Inf negli embedding delle immagini!")
                image_features = torch.nan_to_num(image_features, nan=0.0, posinf=1.0, neginf=-1.0)
                
            # 2. Controllo norma delle feature
            norm = image_features.norm(dim=-1, keepdim=True)
            if (norm < 1e-4).any():
                print("⚠️ [SANITY CHECK] Rilevati embedding con norma quasi nulla!")
                
            # Forza normalizzazione L2 esplicita per prevenire saturazione dovuta a scale non corrette
            image_features = image_features / (norm + 1e-6)
            
            if debug:
                print(f"DEBUG: Norm media feature: {norm.mean().item():.4f}")
                
            # 3. Controllo piattezza similarità (allineamento / pesi casuali)
            raw_similarity = image_features @ self.text_features.T
            sim_variance = raw_similarity.var(dim=-1)
            if (sim_variance < 1e-4).any():
                print("⚠️ [SANITY CHECK] Vettori di similarità estremamente piatti rilevati! Verifica caricamento pesi pre-addestrati.")

            # --- CALIBRAZIONE LOGIT ---
            # Utilizziamo il logit_scale nativo del modello se presente, altrimenti fallback a 100.0 (valore tipico CLIP)
            if hasattr(self.model, 'logit_scale'):
                # logit_scale in CLIP è memorizzato come log(scale), quindi applichiamo exp().
                # Clampiamo a ln(100.0) per evitare overflow e saturazione instabile
                logit_scale_log = torch.clamp(self.model.logit_scale.detach(), max=np.log(100.0))
                logit_scale = logit_scale_log.exp()
            else:
                logit_scale = torch.tensor(100.0, device=self.device)
                
            if debug:
                print(f"DEBUG: Logit scale applicato: {logit_scale.item():.4f}")

            # Calcolo similarità scalata e probabilità
            similarity = (logit_scale * raw_similarity).softmax(dim=-1)
            predictions = similarity.argmax(dim=-1).cpu().numpy()
            
        return predictions.tolist(), similarity.cpu().numpy()

if __name__ == "__main__":
    video_path = "../../dataset/tracking_02/out13.mp4"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    classifier = SupervisedZeroShotJerseyColorClassifier(device=device)
    detector = YoloDetector("../../models/yolo_persons_detector.pt")
    roi_filter = RoiFilter(os.path.basename(video_path))
    
    processor = VideoProcessor(video_path, show_window=False)
    buffer = VideoBuffer("./tmp_output/zero_shot_result.mp4")
    
    label_names = {0: "RED", 1: "WHITE", 2: "REF"}
    color_map = {0: (0, 0, 255), 1: (0, 255, 255), 2: (0, 0, 0)}

    print("🚀 Avvio inferenza. Se vedi NAN nel terminale, copiali e incollali qui!")
    
    for idx, frame in processor:
        detections = detector.detect(frame)
        valid_boxes = roi_filter.filter(detections)
        
        # 1. Istanzia il drawer con il frame corrente
        frame_drawer = FrameDrawer(frame)
        
        if len(valid_boxes) > 0:
            # 2. Esegui la classificazione
            debug = (idx % 1 == 0)
            pred_ids, similarity_scores = classifier.classify_crops(frame, valid_boxes, debug=debug)
            
            if debug:
                for i, scores in enumerate(similarity_scores):
                    print(f"Frame {idx} | Obj {i} | Pred: {label_names[pred_ids[i]]} | R:{scores[0]:.4f} W:{scores[1]:.4f} REF:{scores[2]:.4f}")
            
            # 3. CORREZIONE: Passa sia valid_boxes che pred_ids al metodo
            frame_drawer.draw_clusters(valid_boxes, pred_ids, color_map, alpha=0.4)
            
            # (Opzionale) Se vuoi anche il testo sopra il box, aggiungi qui un ciclo 
            # che usa cv2.putText usando valid_boxes e label_names[pred_ids[i]]
            for i, box in enumerate(valid_boxes):
                cv2.putText(frame, label_names[pred_ids[i]], (int(box.x1), int(box.y1) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_map[pred_ids[i]], 2)
        
        buffer.add_frame(frame)
        if not processor.display(frame): break

    processor.close()
    buffer.save()
    print("✅ Processo completato!")