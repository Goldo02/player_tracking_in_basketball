import cv2
import numpy as np
import torch
import torchreid
import os
from typing import List
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Assicurati che i moduli necessari siano importati correttamente
from utils import BoundingBoxDetection
from video_utils import VideoProcessor
from detection import YoloDetector, RoiFilter

class ReIDWrapper:
    def __init__(self, weights_path, model_name='osnet_x1_0', device="cpu"):
        """
        Inizializza il modello torchreid caricando i pesi personalizzati,
        gestendo le incompatibilità di versione e le dimensioni del classificatore.
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ReIDWrapper] Caricamento modello '{model_name}' su dispositivo: {self.device}")
        
        # 1. Costruisci l'architettura del modello (senza classificatore personalizzato)
        self.model = torchreid.models.build_model(
            name=model_name,
            num_classes=1, 
            pretrained=False
        )
        
        # 2. Caricamento pesi robusto
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Checkpoint non trovato in: {weights_path}")
            
        print(f"[ReIDWrapper] Caricamento pesi da: {weights_path}")
        
        # Bypass del controllo weights_only=True per file generati da versioni precedenti
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=False)
        
        # Estrai il dizionario pesi
        state_dict = checkpoint.get('state_dict', checkpoint)
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        # 3. Rimozione dei layer del classificatore (causa di size mismatch)
        # Il layer 'classifier' è specifico per il numero di classi del tuo addestramento,
        # noi vogliamo solo le feature, quindi lo ignoriamo.
        keys_to_remove = [k for k in state_dict.keys() if 'classifier' in k]
        for k in keys_to_remove:
            del state_dict[k]
            
        # 4. Caricamento forzato (strict=False permette di non caricare i layer rimossi)
        incompatible = self.model.load_state_dict(state_dict, strict=False)
        
        print(f"[ReIDWrapper] Pesi caricati. Layer mancanti (atteso): {incompatible.missing_keys}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Parametri di normalizzazione standard
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(self.device)

    def extract_embeddings(self, frame: np.ndarray, boxes: List[BoundingBoxDetection]) -> np.ndarray:
        """Estrae embedding normalizzati L2 pronti per il tracking."""
        if len(boxes) == 0:
            return np.empty((0, 512))
            
        tensors_list = []
        valid_indices = []
        
        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, [box.x1, box.y1, box.x2, box.y2])
            crop = frame[y1:y2, x1:x2]
            
            if crop.size > 0:
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop_resized = cv2.resize(crop_rgb, (128, 256))
                
                crop_tensor = torch.from_numpy(crop_resized).float().permute(2, 0, 1) / 255.0
                tensors_list.append(crop_tensor)
                valid_indices.append(idx)
        
        if not tensors_list:
            return np.zeros((len(boxes), 512))
            
        # Inferenza batch
        batch_tensors = torch.stack(tensors_list).to(self.device)
        batch_tensors = (batch_tensors - self.mean) / self.std
        
        with torch.no_grad():
            features = self.model(batch_tensors)
            # Normalizzazione L2 per confrontabilità coseno
            features = features / features.norm(p=2, dim=1, keepdim=True)
            
        embeddings_numpy = features.cpu().numpy()
        final_embeddings = np.zeros((len(boxes), embeddings_numpy.shape[1]))
        
        for i, original_idx in enumerate(valid_indices):
            final_embeddings[original_idx] = embeddings_numpy[i]
            
        return final_embeddings

if __name__ == "__main__":
    video_path = "../../dataset/tracking_02/out13.mp4"
    video_filename = os.path.basename(video_path)
    
    processor = VideoProcessor(video_path, "Video Processing", False)
    detector = YoloDetector("../../models/yolo_persons_detector.pt")
    roi_filter = RoiFilter(video_filename)
    
    # Inizializzazione della classe wrapper del modello di Re-ID
    reid_wrapper = ReIDWrapper(weights_path="./models/re_id_special.pth.tar-30", model_name='osnet_x1_0')
    
    # Variabile di controllo per catturare solo il primo frame
    is_first_frame = True
    
    for idx, frame in processor:

        # 1. Rilevamento YOLO
        detections = detector.detect(frame)
        
        # 2. Filtraggio geometrico ROI
        valid_boxes = roi_filter.filter(detections)
        
        print(f"\n--- [PRIMO FRAME DETECTED] Estrazione Embedding in corso per {len(valid_boxes)} box ---")
        
        # Calcola gli embeddings passando il frame corrente e la lista di rilevazioni valide
        embeddings = reid_wrapper.extract_embeddings(frame, valid_boxes)
        
        print("Embeddings shape:", embeddings.shape)
        print("Esempio primo embedding (primi 5 valori):", embeddings[0][:5] if len(embeddings) > 0 else "Nessuno")
        print("----------------------------------------------------------------------\n")
        
        # Cambia lo stato per ignorare i frame successivi        
        break
            
    processor.close()
