import os
import numpy as np
import argparse
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_distances

# =====================================================
# ARGUMENTS
# =====================================================
parser = argparse.ArgumentParser(description="Calcolo Correlazione Spaziale MobileCLIP vs OSNet Re-ID")
parser.add_argument(
    "--view", default="frontal", choices=["frontal", "left", "right"],
    help="Inquadratura da analizzare"
)
parser.add_argument(
    "--sample_size", default=4000, type=int,
    help="Numero massimo di campioni da usare per evitare il sovraccarico della RAM"
)
args = parser.parse_args()

VIEW = args.view
N_SAMPLES = args.sample_size

# Percorsi dei dati
PATH_REID = f"./tmp_output/embeddings/osnet_reid/{VIEW}"
PATH_CLIP = f"./tmp_output/embeddings/mobileclip/{VIEW}"

# =====================================================
# CARICAMENTO E ALLINEAMENTO DATI
# =====================================================
def load_and_align(base_dir):
    embeddings_list = []
    meta_list = []
    
    if not os.path.exists(base_dir):
        print(f"Errore: la cartella {base_dir} non esiste.")
        return None, None
        
    for video_name in sorted(os.listdir(base_dir)):
        video_path = os.path.join(base_dir, video_name)
        if not os.path.isdir(video_path):
            continue
        emb_f = os.path.join(video_path, "all_embeddings.npy")
        met_f = os.path.join(video_path, "meta.npy")
        
        if os.path.exists(emb_f) and os.path.exists(met_f):
            embeddings_list.append(np.load(emb_f))
            meta_list.extend(np.load(met_f, allow_pickle=True))
            
    if not embeddings_list:
        return None, None
        
    return np.concatenate(embeddings_list, axis=0), meta_list

print("Caricamento embeddings OSNet Re-ID...")
emb_reid, meta_reid = load_and_align(PATH_REID)

print("Caricamento embeddings MobileCLIP...")
emb_clip, meta_clip = load_and_align(PATH_CLIP)

if emb_reid is None or emb_clip is None:
    print("Assicurati di aver estratto gli embedding con entrambi i modelli per questa vista.")
    exit(1)

# Creiamo chiavi univoche (video_frame_detid) per allineare matematicamente i vettori
def build_keys(meta_data):
    return [f"{m['video']}_{m['frame']}_{m['det_id']}" for m in meta_data]

keys_reid = build_keys(meta_reid)
keys_clip = build_keys(meta_clip)

# Trova l'intersezione esatta delle immagini estratte
common_keys = sorted(list(set(keys_reid).intersection(set(keys_clip))))
print(f"Campioni totali allineati trovati: {len(common_keys)}")

if not common_keys:
    print("Errore: Nessun crop in comune trovato tra i due modelli. Controlla i metadati.")
    exit(1)

# Sotto-campionamento per velocizzare il calcolo della matrice di distanza ($O(N^2)$)
if len(common_keys) > N_SAMPLES:
    print(f"Sotto-campionamento a {N_SAMPLES} per efficienza...")
    np.random.seed(42)
    common_keys = list(np.random.choice(common_keys, N_SAMPLES, replace=False))

# Filtriamo e ordiniamo gli embedding in base alle chiavi comuni
idx_reid = [keys_reid.index(k) for k in common_keys]
idx_clip = [keys_clip.index(k) for k in common_keys]

X_reid = emb_reid[idx_reid]
X_clip = emb_clip[idx_clip]

# =====================================================
# CALCOLO DELLA CORRELAZIONE RAPPRESENTAZIONALE (RSA)
# =====================================================
print("\nCalcolo delle matrici di distanza cosina...")
# Otteniamo matrici simmetriche di dimensione (N_SAMPLES, N_SAMPLES)
dist_reid = cosine_distances(X_reid)
dist_clip = cosine_distances(X_clip)

# Estraiamo solo il triangolo superiore delle matrici (escludendo la diagonale principale che è 0)
tri_indices = np.triu_indices_from(dist_reid, k=1)
flat_dist_reid = dist_reid[tri_indices]
flat_dist_clip = dist_clip[tri_indices]

print("Calcolo del coefficiente di correlazione di Spearman...")
correlation, p_value = spearmanr(flat_dist_reid, flat_dist_clip)

print("\n" + "="*50)
print(f"RISULTATI CORRELAZIONE - VISTA: {VIEW.upper()}")
print("="*50)
print(f"Coefficiente di Spearman ($\rho$): {correlation:.4f}")
print(f"P-Value                         : {p_value}")
print("="*50)

if correlation > 0.7:
    print("Interpretazione: Correlazione FORTE. I due spazi geometrici sono molto simili.")
elif correlation > 0.4:
    print("Interpretazione: Correlazione MODERATA. Condividono la struttura macroscopica delle squadre.")
else:
    print("Interpretazione: Correlazione DEBOLE. I modelli guardano caratteristiche molto diverse.")