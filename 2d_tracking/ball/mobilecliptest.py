"""
mobilecliptest.py
-----------------
Pipeline YOLO + MobileCLIP per validare le detection della palla da basket.

Per ogni bounding box rilevata da YOLO (conf > 0.4) viene estratto un crop
con padding del 20% e classificato zero-shot da MobileCLIP usando i prompt:
    ["a basketball", "a referee head", "a shoe", "a player", "empty court"]

Scopo: valutare quanto bene MobileCLIP discrimina i falsi positivi più comuni.
"""

import os
import sys
import cv2
import torch
import numpy as np
import mobileclip
from PIL import Image
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from detection import YoloDetector
from utils import FrameDrawer
from video_utils import VideoProcessor, VideoBuffer


# ---------------------------------------------------------------------------
# Costanti
# ---------------------------------------------------------------------------

_SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../.."))

VIDEO_PATH    = os.path.join(_PROJECT_ROOT, "dataset", "tracking_02", "out13.mp4")
OUTPUT_PATH   = os.path.join(_PROJECT_ROOT, "tmp_output", "ball_clip_verification.mp4")
YOLO_MODEL    = os.path.join(_PROJECT_ROOT, "models", "yolo_ball_detector.pt")
CLIP_MODEL    = os.path.join(_PROJECT_ROOT, "models", "mobileclip_s2.pt")

CLIP_MODEL_NAME = "mobileclip_s2"
YOLO_CONF_THRESHOLD = 0.15
CROP_PADDING = 0.50

PROMPTS = [
    "a basketball",
    "a referee head",
    "a shoe",
    "a player",
    "empty court",
]

# Colori BGRper ciascun prompt (per visualizzazione)
PROMPT_COLORS = [
    (0, 165, 255),   # basketball  → arancione
    (0, 0, 255),     # referee head → rosso
    (128, 0, 128),   # shoe        → viola
    (255, 0, 0),     # player      → blu
    (180, 180, 180), # empty court → grigio
]


# ---------------------------------------------------------------------------
# BallVerifier — wrapper MobileCLIP (pattern da jersey color classifier)
# ---------------------------------------------------------------------------

class BallVerifier:
    """Classificatore zero-shot MobileCLIP per verificare le detection della palla."""

    def __init__(self, model_name: str = CLIP_MODEL_NAME, checkpoint_path: str = CLIP_MODEL, device: str = "cpu"):
        self.device = device
        self.model_name = model_name

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint MobileCLIP non trovato: {checkpoint_path}\n"
                "Scaricalo da https://huggingface.co/apple e posizionalo in models/"
            )

        print(f"✅ Caricamento MobileCLIP da: {checkpoint_path}")
        self.model, _, self.preprocess = mobileclip.create_model_and_transforms(
            model_name, pretrained=checkpoint_path
        )
        self.model = self.model.to(device).eval()

        self.labels  = PROMPTS
        self.colors  = PROMPT_COLORS
        self.text_features = self._encode_text(PROMPTS)

    def _encode_text(self, prompts: list) -> torch.Tensor:
        tokenizer = mobileclip.get_tokenizer(self.model_name)
        tokens = tokenizer(prompts).to(self.device)
        with torch.no_grad():
            features = self.model.encode_text(tokens, normalize=True)
            features = features / (features.norm(dim=-1, keepdim=True) + 1e-6)
        return features

    def _make_padded_crop(self, frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
        """Espande la bbox del CROP_PADDING% in tutte le direzioni e ritaglia in modo quadrato."""
        h_img, w_img = frame.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = bw * CROP_PADDING, bh * CROP_PADDING

        x1c = max(0,     int(x1 - pad_x))
        y1c = max(0,     int(y1 - pad_y))
        x2c = min(w_img, int(x2 + pad_x))
        y2c = min(h_img, int(y2 + pad_y))

        crop = frame[y1c:y2c, x1c:x2c]
        h, w = crop.shape[:2]
        if h == 0 or w == 0:
            return np.zeros((10, 10, 3), dtype=np.uint8)

        # Centra il crop in un quadrato
        size = max(h, w)
        square = np.zeros((size, size, 3), dtype=np.uint8)
        py, px = (size - h) // 2, (size - w) // 2
        square[py:py + h, px:px + w] = crop
        return square

    def classify(self, frame: np.ndarray, detections: list) -> tuple[list[int], list[np.ndarray]]:
        """
        Classifica un batch di detection.

        Returns:
            pred_ids:   lista di indici classe predetti (uno per detection)
            probs:      lista di array softmax [n_classes] (uno per detection)
        """
        if not detections:
            return [], []

        crops = []
        for det in detections:
            square = self._make_padded_crop(frame, det.x1, det.y1, det.x2, det.y2)
            img_pil = Image.fromarray(cv2.cvtColor(square, cv2.COLOR_BGR2RGB))
            crops.append(self.preprocess(img_pil))

        batch = torch.stack(crops).to(self.device).float()

        with torch.no_grad():
            image_features = self.model.encode_image(batch, normalize=True)
            image_features = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-6)

            # Logit scale nativo del modello (stesso pattern del reference)
            if hasattr(self.model, "logit_scale"):
                logit_scale = torch.clamp(self.model.logit_scale.detach(), max=np.log(100.0)).exp()
            else:
                logit_scale = torch.tensor(100.0, device=self.device)

            similarity = (logit_scale * image_features @ self.text_features.T).softmax(dim=-1)

        probs    = similarity.cpu().numpy()
        pred_ids = probs.argmax(axis=-1).tolist()
        return pred_ids, [probs[i] for i in range(len(pred_ids))]


# ---------------------------------------------------------------------------
# Annotazione frame
# ---------------------------------------------------------------------------

def annotate_frame(frame: np.ndarray, detections: list, pred_ids: list, probs: list, verifier: BallVerifier) -> None:
    """Disegna ogni bbox con la classe predetta e elenca tutte le probabilità sotto la box."""
    drawer = FrameDrawer(frame)

    for det, pred_id, prob in zip(detections, pred_ids, probs):
        label  = verifier.labels[pred_id]
        color  = verifier.colors[pred_id]
        conf   = prob[pred_id]

        # 1. Box colorata
        cv2.rectangle(frame, (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2)), color, 2)

        # 2. Etichetta superiore (Principale)
        text_top = f"{label} {conf:.2f} (yolo:{det.confidence:.2f})"
        cv2.putText(frame, text_top, (int(det.x1), int(det.y1) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # 3. Etichette inferiori (Tutti i punteggi)
        # Iniziamo a scrivere 15 pixel sotto il bordo inferiore della box
        y_curr = int(det.y2) + 15
        for lbl, p in zip(verifier.labels, prob):
            text_bottom = f"{lbl}: {p:.2f}"
            # Usiamo un font più piccolo (0.4) e colore bianco per distinguere meglio
            cv2.putText(frame, text_bottom, (int(det.x1), y_curr),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            y_curr += 15 # Spostiamo la riga successiva più in basso


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    verifier = BallVerifier(device=device)

    detector = YoloDetector(
        model_path=YOLO_MODEL,
        conf_threshold=YOLO_CONF_THRESHOLD,
        imgsz=1280,
        class_id=0,
        device=device,
    )

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    processor = VideoProcessor(VIDEO_PATH, window_name="YOLO + MobileCLIP", show_window=False)
    buffer    = VideoBuffer(OUTPUT_PATH, fps=processor.cap.get(cv2.CAP_PROP_FPS) or 25.0)

    total_frames = int(processor.cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {VIDEO_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Prompts: {PROMPTS}\n")

    with tqdm(total=total_frames, desc="Processing", unit="fr") as pbar:
        for frame_idx, frame in processor:
            detections = detector.detect(frame)

            annotated = frame.copy()
            if detections:
                pred_ids, probs = verifier.classify(frame, detections)
                annotate_frame(annotated, detections, pred_ids, probs, verifier)

                # Log console per ogni detection
                for i, (det, pid, prob) in enumerate(zip(detections, pred_ids, probs)):
                    scores_str = " | ".join(f"{lbl}:{p:.3f}" for lbl, p in zip(PROMPTS, prob))
                    print(f"  Frame {frame_idx:04d} | Det {i} | YOLO:{det.confidence:.2f} | CLIP→ {PROMPTS[pid]} ({prob[pid]:.3f}) || {scores_str}")

            buffer.add_frame(annotated)
            pbar.update(1)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    processor.close()
    buffer.save()
    print(f"\n✅ Output salvato in: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
