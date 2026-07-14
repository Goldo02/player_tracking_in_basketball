import os
import torch
import mobileclip
import cv2
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
import shutil
import argparse
from typing import List
from collections import defaultdict, deque
from tqdm import tqdm

class JerseyColorClassifier:
    def __init__(self, model_name="mobileclip_s2", device="cpu"):
        self.device = device
        self.model_name = model_name
        self.models_dir = "./models"
        os.makedirs(self.models_dir, exist_ok=True)
        
        checkpoint_path = os.path.join(self.models_dir, f"{model_name}.pt")
        
        if not os.path.exists(checkpoint_path):
            print(f"🔄 Download del modello {model_name} in corso...")
            try:
                repo_id = f"apple/MobileCLIP-{model_name.split('_')[1].upper()}"
                filename = f"{model_name}.pt"
                downloaded_path = hf_hub_download(repo_id=repo_id, filename=filename)
                shutil.copy(downloaded_path, checkpoint_path)
                print(f"✅ Modello salvato in: {checkpoint_path}")
            except Exception as e:
                print(f"❌ Errore download: {e}")
        
        self.model, _, self.preprocess = mobileclip.create_model_and_transforms(
            model_name, pretrained=checkpoint_path
        )
        self.model = self.model.to(self.device).eval()
        
        self.n_clusters = 3
        self.clusterer = None
        self.reducer = None
        self.plot_reducer = None
        self.is_fitted = False

    def _get_embedding(self, crop):
        if crop.size == 0 or np.mean(crop) < 1.0:
            return np.zeros(512)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(crop_rgb)
        img_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model.encode_image(img_tensor)
            emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
        return emb.cpu().numpy().flatten()

    def extract_embeddings_and_crops(self, frame, bboxes, save_path=None, frame_idx=0):
        features = []
        crops = []
        
        # 1. Trasforma le tue bboxes in un array numpy di forma (N, 4)
        xyxy = np.array([[b.x1, b.y1, b.x2, b.y2] for b in bboxes])
        
        # 2. Scala le coordinate attorno al centro della box (factor=0.4 come in Roboflow)
        scaled_boxes = self._scale_boxes(xyxy=xyxy, factor=0.4)
        
        for i, box in enumerate(scaled_boxes):
            x1, y1, x2, y2 = map(int, box)
            
            # Supervision garantisce che le coordinate siano nel range corretto, 
            # ma un piccolo clipping non fa mai male
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            crop = frame[y1:y2, x1:x2]
            
            # Gestione caso crop vuoto
            if crop.size == 0: 
                crop = np.zeros((10, 10, 3), dtype=np.uint8)
            
            emb = self._get_embedding(crop)
            
            if save_path:
                cv2.imwrite(os.path.join(save_path, f"fr{frame_idx}_obj{i}.jpg"), crop)
            
            features.append(emb)
            crops.append(crop)
            
        return np.array(features), crops

    @staticmethod
    def _scale_boxes(xyxy, factor):
        centers = (xyxy[:, :2] + xyxy[:, 2:]) / 2.0
        sizes = (xyxy[:, 2:] - xyxy[:, :2]) * factor
        return np.concatenate([centers - sizes / 2.0, centers + sizes / 2.0], axis=1)

    def _ensure_cluster_tools(self):
        if self.clusterer is not None:
            return

        from sklearn.mixture import GaussianMixture
        import umap

        self.clusterer = GaussianMixture(n_components=self.n_clusters, covariance_type='full', random_state=42)
        self.reducer = umap.UMAP(n_components=5, random_state=42)
        self.plot_reducer = umap.UMAP(n_components=2, random_state=42)

    def build_cluster(self, all_features, save_path=None):
        self._ensure_cluster_tools()
        valid_feats = all_features[~np.all(all_features == 0, axis=1)]
        if len(valid_feats) > 0:
            # Clustering a 5D
            reduced_feats_5d = self.reducer.fit_transform(valid_feats)
            self.clusterer.fit(reduced_feats_5d)
            labels = self.clusterer.predict(reduced_feats_5d)
            
            # Proiezione 2D per il grafico
            plot_coords = self.plot_reducer.fit_transform(valid_feats)
            
            self.is_fitted = True
            
            if save_path:
                import matplotlib.pyplot as plt

                plt.figure(figsize=(10, 7))
                # Usiamo plot_coords per il grafico
                scatter = plt.scatter(plot_coords[:, 0], plot_coords[:, 1], c=labels, cmap='viridis', s=5, alpha=0.6)
                plt.colorbar(scatter, label='Cluster ID')
                plt.title('Visualizzazione Cluster 2D (UMAP dedicato)')
                os.makedirs(save_path, exist_ok=True)
                plt.savefig(os.path.join(save_path, "cluster_plot.png"))
                plt.close()
        else:
            print("⚠️ Nessun embedding valido.")

    def classify_person(self, frame, bboxes):
        if not self.is_fitted: return [0] * len(bboxes)
        self._ensure_cluster_tools()
        feats, _ = self.extract_embeddings_and_crops(frame, bboxes)
        reduced = self.reducer.transform(feats)
        return self.clusterer.predict(reduced)

class JerseyColorClassifierWithMemory:
    def __init__(self, classifier: JerseyColorClassifier, memory_len: int = 5, interval: int = 5):
        self.classifier = classifier
        self.memory_len = memory_len
        self.history = defaultdict(lambda: deque(maxlen=memory_len))
        self.last_predictions = {} 
        self.interval = interval
        
        # Inizializziamo i prompt testuali per la classificazione zero-shot
        self.labels = ["RED", "WHITE", "REF"]
        self.text_prompts = [
            "a basketball player wearing a red jersey",
            "a basketball player wearing a white jersey",
            "a basketball referee"
        ]
        self.text_features = self._encode_text(self.text_prompts)

    def _encode_text(self, prompts):
        tokenizer = mobileclip.get_tokenizer(self.classifier.model_name)
        text_tokens = tokenizer(prompts).to(self.classifier.device)
        with torch.no_grad():
            text_features = self.classifier.model.encode_text(text_tokens, normalize=True)
            text_features = text_features / (text_features.norm(dim=-1, keepdim=True) + 1e-6)
        return text_features

    def classify_tracks(self, idx, frame, tracks: List['BoundingBoxTracking']) -> List[int]:        
        if not tracks:
            return []
            
        # Se siamo nell'intervallo, eseguiamo l'inferenza
        if idx % self.interval == 0:
            predictions = []
            
            # Se il classificatore GMM è fitted
            if self.classifier.is_fitted:
                pred_ids = self.classifier.classify_person(frame, tracks)
                for track, pred_id in zip(tracks, pred_ids):
                    self.history[track.track_id].append(pred_id)
                    predictions.append(self._get_majority_vote(track.track_id))
            else:
                # Altrimenti inferenza zero-shot
                for track in tracks:
                    crop = self._get_crop(frame, track)
                    if crop is None:
                        pred_id = self.last_predictions.get(track.track_id, 0)
                    else:
                        pred_id = self._zero_shot_inference(crop)
                    
                    self.history[track.track_id].append(pred_id)
                    predictions.append(self._get_majority_vote(track.track_id))
            
            # Aggiorniamo la cache con le nuove predizioni
            self.last_predictions = {t.track_id: p for t, p in zip(tracks, predictions)}
            return predictions
            
        else:
            # Se NON siamo nell'intervallo, restituiamo le predizioni basate sulla cache/storia
            # Per mantenere coerenza con i track ID attuali
            return [self.last_predictions.get(t.track_id, 0) for t in tracks]

    def _get_majority_vote(self, track_id):
        from collections import Counter
        return Counter(self.history[track_id]).most_common(1)[0][0]

    def _get_crop(self, frame, track):
        x1, y1, x2, y2 = map(int, [track.x1, track.y1, track.x2, track.y2])
        h_img, w_img = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.shape[0] == 0 or crop.shape[1] == 0:
            return None
        return crop

    def _zero_shot_inference(self, crop):
        h, w = crop.shape[:2]
        size = max(h, w)
        square = np.zeros((size, size, 3), dtype=np.uint8)
        pad_y, pad_x = (size - h) // 2, (size - w) // 2
        square[pad_y:pad_y+h, pad_x:pad_x+w] = crop
        
        img_pil = Image.fromarray(cv2.cvtColor(square, cv2.COLOR_BGR2RGB))
        img_tensor = self.classifier.preprocess(img_pil).unsqueeze(0).to(self.classifier.device)
        
        with torch.no_grad():
            image_feature = self.classifier.model.encode_image(img_tensor, normalize=True)
            image_feature = image_feature / (image_feature.norm(dim=-1, keepdim=True) + 1e-6)
            similarity = image_feature @ self.text_features.T
            return int(similarity.argmax(dim=-1).cpu().item())
                
        return predictions


if __name__ == "__main__":
    from video_utils import VideoProcessor, VideoBuffer
    from person_detection import YoloPersonDetector, RoiFilter
    from utils import FrameDrawer

    parser = argparse.ArgumentParser()
    parser.add_argument("--save-data", action="store_true")
    args = parser.parse_args()

    video_path = "./dataset/tracking_01/out13.mp4"
    save_dir = "./tmp_output/extracted_data/"
    if args.save_data: os.makedirs(save_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    jersey_classifier = JerseyColorClassifier(device=device)
    detector = YoloPersonDetector("./models/best_persons.pt")
    roi_filter = RoiFilter(os.path.basename(video_path))
    
    cap_temp = cv2.VideoCapture(video_path)
    total_frames = int(cap_temp.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_temp.release()
    
    print("🚀 Fase 1: Estrazione embedding...")
    all_embeddings = []
    processor = VideoProcessor(video_path, show_window=False)
    
    with tqdm(total=total_frames, desc="Estrazione Embedding", unit="fr") as pbar:
        for idx, frame in processor:
            if idx % 25 == 0:
                detections = detector.detect(frame)
                valid_boxes = roi_filter.filter(detections)
                if len(valid_boxes) > 0:
                    s_path = save_dir if args.save_data else None
                    embs, _ = jersey_classifier.extract_embeddings_and_crops(
                        frame, valid_boxes, save_path=s_path, frame_idx=idx
                    )
                    if len(embs) > 0: all_embeddings.append(embs)
            pbar.update(1)
    processor.close()
    
    if len(all_embeddings) == 0: exit(1)
        
    all_embeddings = np.vstack(all_embeddings)
    
    # SALVATAGGIO EMBEDDINGS
    if args.save_data:
        np.save(os.path.join(save_dir, "all_embeddings.npy"), all_embeddings)
        print(f"💾 Embedding salvati in {save_dir}all_embeddings.npy")

    embeddings_file = os.path.join(save_dir, "all_embeddings.npy")
    if os.path.exists(embeddings_file):
        print(f"📂 Trovato file esistente: {embeddings_file}. Caricamento in corso...")
        all_embeddings = np.load(embeddings_file)
        
    jersey_classifier.build_cluster(all_embeddings, save_path=save_dir if args.save_data else None)
    
    # --- FASE 2 ---
    print("🚀 Fase 2: Inferenza...")
    processor = VideoProcessor(video_path, show_window=False)
    buffer = VideoBuffer(f"./tmp_output/clustered_result.mp4")
    cluster_colors = {0: (0, 0, 255), 1: (0, 255, 255), 2: (255, 0, 0)}
    
    with tqdm(total=total_frames, desc="Inferenza Video", unit="fr") as pbar:
        for idx, frame in processor:
            detections = detector.detect(frame)
            valid_boxes = roi_filter.filter(detections)
            cluster_ids = jersey_classifier.classify_person(frame, valid_boxes)
            frame_drawer = FrameDrawer(frame)
            frame_drawer.draw_clusters(valid_boxes, cluster_ids, cluster_colors, alpha=0.4)
            drawn_frame = frame_drawer.get_frame()
            buffer.add_frame(drawn_frame)
            pbar.update(1)
            # if idx >= 10:
            #     break
    processor.close()
    buffer.save()
    print("✅ Processo completato!")
