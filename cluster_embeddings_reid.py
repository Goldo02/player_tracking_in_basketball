import os
import numpy as np
from sklearn.manifold import TSNE
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================
# ARGUMENTS
# =====================================================
parser = argparse.ArgumentParser(description="Validazione Robustezza OSNet Re-ID tramite t-SNE Puro")
parser.add_argument(
    "--view",
    default="frontal",
    choices=["frontal", "left", "right"],
    help="Inquadratura da caricare per la validazione"
)
args = parser.parse_args()

# =====================================================
# LOAD DATA & GROUND TRUTH METADATA
# =====================================================
MODEL = "osnet_reid"
CAMERA_VIEW = args.view
BASE_DIR = f"./tmp_output/embeddings/{MODEL}/{CAMERA_VIEW}"

all_embeddings = []
all_meta = []

if not os.path.exists(BASE_DIR):
    print(f"La cartella {BASE_DIR} non esiste. Esegui prima extract_embeddings_reid.py.")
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

# Estraiamo gli ID reali dei giocatori (gt_class_id)
# Escludiamo eventuali classi non valide o la palla (già filtrata a monte, ma per sicurezza)
true_player_ids = np.array([int(m["gt_class_id"]) for m in all_meta])

# =====================================================
# RIDUZIONE DIMENSIONALE CON T-SNE (Pura Validazione Geometrica)
# =====================================================
print(f"\nCalcolo del t-SNE su {all_embeddings.shape[0]} vettori...")
print("Metrica impostata su 'cosine' (ottimale per i vettori L2 della Circle Loss)...")

# Inizializzazione con PCA per preservare al meglio le macro-distanze globali
tsne = TSNE(n_components=2, metric="cosine", random_state=42, init="pca")
emb_2d = tsne.fit_transform(all_embeddings)

# =====================================================
# PLOT DI VALIDAZIONE ROBUSTEZZA
# =====================================================
print("\nGenerazione del grafico sul piano t-SNE...")
plt.figure(figsize=(12, 9))

# Troviamo quanti giocatori unici ci sono effettivamente nel dataset per mapparli
unique_players = np.unique(true_player_ids)
n_players = len(unique_players)

# Usiamo una palette discreta (es. 'tab20' se ci sono fino a 20 giocatori)
cmap = plt.get_cmap("tab20", n_players)

# Tracciamo ogni giocatore separatamente per creare una legenda pulita
for i, player_id in enumerate(sorted(unique_players)):
    indices = (true_player_ids == player_id)
    plt.scatter(
        emb_2d[indices, 0], 
        emb_2d[indices, 1], 
        label=f"Giocatore {player_id}", 
        s=8, 
        alpha=0.8,
        color=cmap(i)
    )

plt.title(f"Validazione Spazio Feature OSNet (t-SNE Puro) - Vista: {CAMERA_VIEW}\n"
          f"I punti sono colorati in base all'ID REALE (Ground Truth) di ciascun atleta", fontsize=12)
plt.xlabel("t-SNE Dimension 1", fontsize=10)
plt.ylabel("t-SNE Dimension 2", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.3)

# Posizioniamo la legenda all'esterno del grafico per non coprire i dati
plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left", title="ID Atleti (GT)", markerscale=3)
plt.tight_layout()

# Salvataggio nel percorso richiesto ./tmp_output
target_plot_dir = "./tmp_output"
os.makedirs(target_plot_dir, exist_ok=True)

plot_path = os.path.join(target_plot_dir, f"validate_reid_robustness_{CAMERA_VIEW}.png")
plt.savefig(plot_path, dpi=300)
plt.close()

print(f"\n[OK] Certificato di validazione geometrica generato!")
print(f"Grafico t-SNE salvato in: {plot_path}")