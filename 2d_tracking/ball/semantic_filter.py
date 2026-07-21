import cv2
import numpy as np
import torch
from PIL import Image
import mobileclip
import os
import sys
from typing import Dict, List, Optional, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../players')))

from utils import BoundingBoxDetection

class SemanticFilter:
    def __init__(
        self,
        device: str = "cuda",
        forbidden_labels: List[str] = None,
        crop_padding: float = 0.50,
        clip_model_name: str = "mobileclip_s2",
        clip_checkpoint_path: str = "../../models/mobileclip_s2.pt",
        forbidden_confidence_threshold: float = 0.75,
    ):
        self.device = device
        self.forbidden_labels = forbidden_labels if forbidden_labels is not None else ["a shoe", "empty court", "a referee head"]
        self.crop_padding = crop_padding
        self.forbidden_confidence_threshold = forbidden_confidence_threshold
        
        self.model, _, self.preprocess = mobileclip.create_model_and_transforms(
            clip_model_name, pretrained=clip_checkpoint_path
        )
        self.model = self.model.to(device).eval()
        
        self.all_labels = ["a basketball"] + self.forbidden_labels
        self.text_features = self._encode_text(self.all_labels)

    def _encode_text(self, prompts):
        tokenizer = mobileclip.get_tokenizer("mobileclip_s2")
        tokens = tokenizer(prompts).to(self.device)
        with torch.no_grad():
            features = self.model.encode_text(tokens, normalize=True)
            features = features / (features.norm(dim=-1, keepdim=True) + 1e-6)
        return features

    def is_valid(self, frame: np.ndarray, det: BoundingBoxDetection) -> bool:
        h_img, w_img = frame.shape[:2]
        pad = self.crop_padding
        bw, bh = det.x2 - det.x1, det.y2 - det.y1
        
        x1c = max(0, int(det.x1 - bw * pad))
        y1c = max(0, int(det.y1 - bh * pad))
        x2c = min(w_img, int(det.x2 + bw * pad))
        y2c = min(h_img, int(det.y2 + bh * pad))
        
        crop = frame[y1c:y2c, x1c:x2c]
        if crop.size == 0: return False

        img_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        input_tensor = self.preprocess(img_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(input_tensor, normalize=True)
            image_features = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-6)
            
            logit_scale = 100.0
            if hasattr(self.model, "logit_scale"):
                logit_scale = torch.clamp(self.model.logit_scale.detach(), max=np.log(100.0)).exp()
            
            probs = (logit_scale * image_features @ self.text_features.T).softmax(dim=-1).cpu().numpy()[0]

        for i, label in enumerate(self.all_labels):
            if label in self.forbidden_labels:
                if probs[i] > self.forbidden_confidence_threshold:
                    return False 
        return True