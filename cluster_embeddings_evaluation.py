# cluster_embeddings.py

import os
import numpy as np
from sklearn.cluster import KMeans
import umap
import argparse
import joblib  # <--- Libreria efficiente per salvare modelli sklearn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import per la validazione statistica dei cluster
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, classification_report, confusion_matrix
from scipy.optimize import linear_sum_assignment

# =====================================================
# ARGUMENTS
# =====================================================
parser = argparse.ArgumentParser(description="Cluster MobileCLIP Embeddings and Validate with GT")
parser.add_argument(
    "--skip_umap",
    action="store_true",
    help="Salta UMAP prima del clustering (KMeans eseguito ad alta dimensione). UMAP sarà usato solo per il plot."
)
parser.add_argument(
    "--view",
    default="frontal",
    choices=["frontal", "left", "right"],
    help="Inquadratura da caricare per il clustering"
)
args = parser.parse_args()

# =====================================================
# LOAD DATA & GROUND TRUTH MAPPING
# =====================================================
MODEL = "mobileclip"
CAMERA_VIEW = args.view
BASE_DIR = f"./tmp_output/embeddings/{MODEL}/{CAMERA_VIEW}"
MODELS_DIR = "./models" 
os.makedirs(MODELS_DIR, exist_ok=True)

all_embeddings = []
all_meta = []

if not os.path.exists(BASE_DIR):
    print(f"La cartella {BASE_DIR} non esiste. Esegui prima extract_embeddings.py.")
    exit(1)

for video_name in sorted(os.listdir(BASE_DIR)):
    video_path = os.path.join(BASE_DIR, video_name)
    if not os.path.isdir(video_path):
        continue
        
    emb_file = os.path.join(video_path, "all_embeddings.npy")
    meta_file = os.path.join(video_path, "meta.npy")

    if not os.path.exists(emb_file) or not os.path.exists(meta_file):
        continue

    emb = np.load(emb_file)
    met = np.load(meta_file, allow_pickle=True)
    
    print(f"Caricato {video_name}: {emb.shape[0]} vettori")
    all_embeddings.append(emb)
    all_meta.extend(met)

if not all_embeddings:
    print("Nessun embedding trovato. Verifica il percorso.")
    exit(1)

all_embeddings = np.concatenate(all_embeddings, axis=0)
print("\nTotal embeddings caricati:", all_embeddings.shape)

# MAPPATURA CORRETTA basata sui nomi reali delle classi Roboflow
true_labels = []
for m in all_meta:
    gt_id = m["gt_class_id"]
    if 1 <= gt_id <= 5:
        macro_class = 0 # Rossi
    elif 6 <= gt_id <= 7:
        macro_class = 1 # Arbitri
    elif 8 <= gt_id <= 12: 
        macro_class = 2 # Bianchi
    else:
        macro_class = -1 
    true_labels.append(macro_class)

true_labels = np.array(true_labels)

valid_indices = true_labels != -1
all_embeddings = all_embeddings[valid_indices]
true_labels = true_labels[valid_indices]

# =====================================================
# CLUSTERING (Condizionato dal flag)
# =====================================================
if args.skip_umap:
    print("\n[Modalità 1] Esecuzione KMeans DIRETTAMENTE ad alta dimensione...")
    kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(all_embeddings)
    
    print("Esecuzione di UMAP per la sola visualizzazione grafica...")
    reducer = umap.UMAP(n_components=2, random_state=42)
    emb_2d = reducer.fit_transform(all_embeddings)
    title_str = f"KMeans Alta Dimensione ({CAMERA_VIEW})"
    
    # Salvataggio del modello addestrato ad alta dimensione (Consigliato per il tracker)
    model_suffix = f"high_dim_{CAMERA_VIEW}"
else:
    print("\n[Modalità 2] Applicazione UMAP prima del clustering...")
    reducer = umap.UMAP(n_components=2, random_state=42)
    emb_2d = reducer.fit_transform(all_embeddings)
    
    print("Esecuzione KMeans sulle coordinate 2D ottenute da UMAP...")
    kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(emb_2d)
    title_str = f"KMeans su spazio UMAP 2D ({CAMERA_VIEW})"
    
    # Salviamo anche il riduttore UMAP perché il tracker dovrà usarlo prima del KMeans
    joblib.dump(reducer, os.path.join(MODELS_DIR, f"umap_reducer_{CAMERA_VIEW}.pkl"))
    model_suffix = f"umap_2d_{CAMERA_VIEW}"

# Salva l'oggetto KMeans strutturato
kmeans_path = os.path.join(MODELS_DIR, f"kmeans_{model_suffix}.pkl")
joblib.dump(kmeans, kmeans_path)
print(f"-> Modello KMeans salvato con successo in: {kmeans_path}")

# =====================================================
# VALIDAZIONE STATISTICA CON GROUND TRUTH
# =====================================================
print("\n" + "="*50)
print("             METRICHE DI VALIDAZIONE")
print("="*50)

ari = adjusted_rand_score(true_labels, labels)
nmi = normalized_mutual_info_score(true_labels, labels)

print(f"Adjusted Rand Index (ARI)       : {ari:.4f}")
print(f"Normalized Mutual Info (NMI)    : {nmi:.4f}")

def align_cluster_labels(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}
    return np.array([mapping[label] for label in y_pred]), mapping

mapped_labels, cluster_to_gt_mapping = align_cluster_labels(true_labels, labels)

print("\nReport di classificazione post-allineamento dei Cluster:")
target_names = ["Rossi", "Arbitri", "Bianchi"]
print(classification_report(true_labels, mapped_labels, target_names=target_names))
print("="*50)

# Salva la mappatura corretta ID_Cluster -> ID_Squadra_Reale
# KMeans genera ID di cluster (0, 1, 2) in base all'inizializzazione casuale. 
# Questo dizionario dice quale ID corrisponde a Rossi (0), Arbitri (1) o Bianchi (2).
mapping_path = os.path.join(MODELS_DIR, f"cluster_mapping_{model_suffix}.pkl")
joblib.dump(cluster_to_gt_mapping, mapping_path)
print(f"-> Mappatura dei cluster salvata in: {mapping_path}")
print(f"   Mappatura corrente (ID_KMeans -> ID_Squadra): {cluster_to_gt_mapping}")

# =====================================================
# PLOT
# =====================================================
print("\nGenerazione del grafico sul piano...")
plt.figure(figsize=(10, 8))
plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels, s=4, alpha=0.7, cmap="viridis")
plt.title(f"{title_str}\nARI: {ari:.3f} | NMI: {nmi:.3f}")
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
plt.tight_layout()

target_plot_dir = f"./tmp_output/embeddings/{MODEL}"
os.makedirs(target_plot_dir, exist_ok=True) # Sicurezza nel caso non esistesse

plot_path = os.path.join(target_plot_dir, f"clusters_{CAMERA_VIEW}.png")
plt.savefig(plot_path, dpi=300)

print(f"Saved {plot_path}")