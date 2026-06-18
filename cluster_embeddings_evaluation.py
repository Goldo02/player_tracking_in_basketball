# cluster_embeddings_evaluation.py

import os
import numpy as np
from sklearn.cluster import KMeans
import umap
import argparse
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, classification_report, confusion_matrix
from scipy.optimize import linear_sum_assignment

# =====================================================
# ARGUMENTS
# =====================================================
parser = argparse.ArgumentParser(description="Evaluation script for Basketball Player Clustering")
parser.add_argument("--skip_umap", action="store_true", help="KMeans su alta dimensione (consigliato)")
parser.add_argument("--view", default="frontal", choices=["frontal", "left", "right"])
parser.add_argument("--max_iou", type=float, default=0.15, help="Soglia IoU per pulizia GT")
parser.add_argument("--only_gt", action="store_true", help="Usa solo clip con GT (divide in Train/Test interno)")
args = parser.parse_args()

MODEL = "mobileclip"
CAMERA_VIEW = args.view
BASE_DIR = f"./tmp_output/embeddings/{MODEL}/{CAMERA_VIEW}"
MODELS_DIR = "./models" 
os.makedirs(MODELS_DIR, exist_ok=True)

def compute_iou(box1, box2):
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    xi1, yi1, xi2, yi2 = max(x1_1, x1_2), max(y1_1, y1_2), min(x2_1, x2_2), min(y2_1, y2_2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = (x2_1 - x1_1)*(y2_1 - y1_1) + (x2_2 - x1_2)*(y2_2 - y1_2) - inter
    return float(inter / union) if union > 0 else 0.0

# =====================================================
# DATA LOADING
# =====================================================
train_emb, test_emb, test_labels = [], [], []

for video_name in sorted(os.listdir(BASE_DIR)):
    video_path = os.path.join(BASE_DIR, video_name)
    if not os.path.isdir(video_path): continue
    
    emb = np.load(os.path.join(video_path, "all_embeddings.npy"))
    met = np.load(os.path.join(video_path, "meta.npy"), allow_pickle=True)
    sample_gt = met[0]["gt_class_id"] if len(met) > 0 else -1

    # Logica di Split
    is_gt = sample_gt != -1
    
    # Se --only_gt, usiamo solo le clip con etichetta
    if args.only_gt and not is_gt: continue
    
    # Assegnazione Train/Test
    is_train = False
    if args.only_gt:
        is_train = "01" in video_name or "02" in video_name
    else:
        is_train = not is_gt

    if is_train:
        train_emb.append(emb)
    else:
        # Applica Filtro IoU sul Test Set
        frame_dict = {}
        for i, m in enumerate(met):
            f = m["frame"]
            if f not in frame_dict: frame_dict[f] = []
            frame_dict[f].append((i, m, m.get("box")))
        
        for f, dets in frame_dict.items():
            for i, (idx, m, box) in enumerate(dets):
                if box is None or not any(compute_iou(box, d[2]) > args.max_iou for j, d in enumerate(dets) if i != j and d[2] is not None):
                    gt = m["gt_class_id"]
                    lbl = 0 if 1<=gt<=5 else (1 if 6<=gt<=7 else (2 if 8<=gt<=12 else -1))
                    if lbl != -1:
                        test_labels.append(lbl)
                        test_emb.append(emb[idx])

X_train = np.concatenate(train_emb, axis=0)
X_test = np.array(test_emb)
y_test_true = np.array(test_labels)

# =====================================================
# CLUSTERING & EVALUATION
# =====================================================
if args.skip_umap:
    kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto").fit(X_train)
    y_pred = kmeans.predict(X_test)
    reducer = umap.UMAP(n_components=2, random_state=42).fit(X_test)
    emb_2d = reducer.transform(X_test)
    suffix = f"high_dim_{CAMERA_VIEW}"
else:
    reducer = umap.UMAP(n_components=2, random_state=42).fit(X_train)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto").fit(reducer.transform(X_train))
    emb_2d = reducer.transform(X_test)
    y_pred = kmeans.predict(emb_2d)
    suffix = f"umap_2d_{CAMERA_VIEW}"

joblib.dump(kmeans, os.path.join(MODELS_DIR, f"kmeans_{suffix}.pkl"))

# Valutazione
cm = confusion_matrix(y_test_true, y_pred)
row, col = linear_sum_assignment(-cm)
mapping = {c: r for r, c in zip(row, col)}
y_mapped = np.array([mapping[l] for l in y_pred])

print(classification_report(y_test_true, y_mapped, target_names=["Rossi", "Arbitri", "Bianchi"]))

# Plot
plt.figure(figsize=(10, 8))
plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=y_mapped, s=6, cmap="viridis")
plt.savefig(os.path.join(f"./tmp_output/embeddings/{MODEL}", f"eval_{suffix}.png"), dpi=300)
print("Evaluation completa e grafico salvato.")