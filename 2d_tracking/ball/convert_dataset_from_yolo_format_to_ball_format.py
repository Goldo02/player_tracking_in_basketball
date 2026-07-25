import os
import re
from glob import glob
from typing import Optional
import numpy as np
import cv2

def extract_frame_idx(filename: str) -> Optional[int]:
    """Estrae l'indice sequenziale (1, 2, 3...) dal nome del file YOLO."""
    match = re.search(r'frame_(\d+)', filename)
    if match:
        return int(match.group(1))
    return None


def interpolate_points(start_point, end_point, num_missing):
    """Esegue un'interpolazione lineare semplice tra due punti."""
    x_start, y_start = start_point
    x_end, y_end = end_point
    
    missing_xs = np.linspace(x_start, x_end, num_missing + 2)[1:-1]
    missing_ys = np.linspace(y_start, y_end, num_missing + 2)[1:-1]
    
    return [(float(x), float(y)) for x, y in zip(missing_xs, missing_ys)]


def process_dataset(dataset_root: str, output_root: str) -> None:
    track_dirs = sorted(glob(os.path.join(dataset_root, "tracking_*")))
    
    if not track_dirs:
        print(f"⚠️ Nessuna cartella di tracking trovata in {dataset_root}")
        return

    for track_dir in track_dirs:
        track_name = os.path.basename(track_dir)
        labels_root = os.path.join(track_dir, "labels")
        
        if not os.path.exists(labels_root):
            continue

        print(f"Elaborazione {track_name}...")

        label_files = glob(os.path.join(labels_root, "*.txt"))
        if not label_files:
            continue

        # Raggruppiamo i file per nome della clip
        clips_dict = {}
        for lf in label_files:
            base_name = os.path.basename(lf)
            yolo_idx = extract_frame_idx(base_name)
            if yolo_idx is None:
                continue
            
            parts = base_name.split("_frame_")
            if len(parts) > 0:
                clip_name = parts[0]
                if clip_name not in clips_dict:
                    clips_dict[clip_name] = []
                clips_dict[clip_name].append((yolo_idx, lf))

        for clip_name, file_list in clips_dict.items():
            print(f"  └─ Clip: {clip_name} (Annotazioni YOLO trovate: {len(file_list)})")
            
            yolo_data_raw = {}
            max_yolo_idx = 0

            for yolo_idx, lf_path in file_list:
                max_yolo_idx = max(max_yolo_idx, yolo_idx)

                with open(lf_path, "r") as f:
                    lines = f.readlines()
                
                for line in lines:
                    elements = line.strip().split()
                    if not elements:
                        continue
                    
                    class_id = int(elements[0])
                    # Consideriamo solo la classe 0 (palla)
                    if class_id == 0 and len(elements) >= 5:
                        x_center = float(elements[1])
                        y_center = float(elements[2])
                        w_norm = float(elements[3])
                        h_norm = float(elements[4])
                        
                        yolo_data_raw[yolo_idx] = (x_center, y_center, w_norm, h_norm)
                        break

            if not yolo_data_raw or max_yolo_idx == 0:
                print(f"     ⚠️ Nessuna annotazione valida trovata per la clip {clip_name}")
                continue

            # Ordinamento basato sull'indice YOLO (1, 2, 3...)
            sorted_raw = sorted(yolo_data_raw.items(), key=lambda item: item[0])
            
            interpolated_map = {}
            source_map = {}

            for i in range(len(sorted_raw)):
                yolo_curr, (x_curr, y_curr, w_curr, h_curr) = sorted_raw[i]
                
                # 1. Mappatura reale con passo di 5 frame, shiftata a 0-based (-1)
                # Es: yolo_idx 1 -> frame reale 0, yolo_idx 2 -> frame reale 5, ecc.
                real_frame_curr = (yolo_curr - 1) * 5
                
                interpolated_map[real_frame_curr] = (x_curr, y_curr, w_curr, h_curr)
                source_map[real_frame_curr] = "gt"

                # 2. Se c'è un elemento successivo, calcoliamo i 4 frame intermedi da interpolare
                if i < len(sorted_raw) - 1:
                    yolo_next, (x_next, y_next, w_next, h_next) = sorted_raw[i+1]
                    real_frame_next = (yolo_next - 1) * 5
                    
                    yolo_gap = yolo_next - yolo_curr
                    
                    if yolo_gap == 1:
                        num_missing = 4  # Es. 4 frame in mezzo (es. tra 0 e 5 ci sono 1, 2, 3, 4)
                        interp_xy = interpolate_points((x_curr, y_curr), (x_next, y_next), num_missing)
                        interp_wh = interpolate_points((w_curr, h_curr), (w_next, h_next), num_missing)
                        
                        for m_idx, (pt_xy, pt_wh) in enumerate(zip(interp_xy, interp_wh)):
                            m_frame = real_frame_curr + m_idx + 1
                            interpolated_map[m_frame] = (pt_xy[0], pt_xy[1], pt_wh[0], pt_wh[1])
                            source_map[m_frame] = "interpolated"
                    elif yolo_gap > 1:
                        total_missing_frames = (yolo_gap * 5) - 1
                        num_missing = total_missing_frames
                        interp_xy = interpolate_points((x_curr, y_curr), (x_next, y_next), num_missing)
                        interp_wh = interpolate_points((w_curr, h_curr), (w_next, h_next), num_missing)
                        
                        for m_idx, (pt_xy, pt_wh) in enumerate(zip(interp_xy, interp_wh)):
                            m_frame = real_frame_curr + m_idx + 1
                            interpolated_map[m_frame] = (pt_xy[0], pt_xy[1], pt_wh[0], pt_wh[1])
                            source_map[m_frame] = "interpolated"

            # L'ultimo frame massimo reale (0-based)
            max_real_frame = (max_yolo_idx - 1) * 5

            # Percorso di salvataggio
            out_dir = os.path.join(output_root, f"eval_data_{track_name}", clip_name, "gt")
            os.makedirs(out_dir, exist_ok=True)
            out_file_path = os.path.join(out_dir, "gt.txt")

            records = []
            # 3. Il ciclo parte da 0 fino a max_real_frame compreso
            for f_idx in range(0, max_real_frame + 1):
                if f_idx in interpolated_map:
                    x, y, w, h = interpolated_map[f_idx]
                    confidence = 1.00
                    source = source_map[f_idx]
                else:
                    x, y, w, h = 0.0, 0.0, 0.0, 0.0
                    confidence = 0.00
                    source = "none"

                records.append(f"{f_idx},{x:.6f},{y:.6f},{w:.6f},{h:.6f},{confidence:.2f},{source}\n")

            with open(out_file_path, "w") as f:
                f.write("frame_idx,x,y,w,h,confidence,source\n")
                f.writelines(records)

            print(f"     ✅ Salvato: {out_file_path} (Range frame reali: 0 -> {max_real_frame})")

def draw_trajectory_on_last_frame(video_path: str, gt_txt_path: str, output_image_path: str) -> None:
    """
    Apre il video, si posiziona sull'ultimo frame, legge il file di ground truth 
    e disegna l'intera traiettoria, salvando l'immagine risultante.
    """
    if not os.path.exists(video_path):
        print(f"⚠️ Video non trovato: {video_path}")
        return

    if not os.path.exists(gt_txt_path):
        print(f"⚠️ File GT non trovato: {gt_txt_path}")
        return

    # Apriamo il video con OpenCV
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"⚠️ Impossibile aprire il video: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Ci posizioniamo direttamente sull'ultimo frame disponibile
    last_frame_idx = max(0, total_frames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, last_frame_idx)
    
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print(f"⚠️ Impossibile leggere l'ultimo frame dal video: {video_path}")
        return

    h_img, w_img, _ = frame.shape

    # Leggiamo il file di ground truth salvato in precedenza
    points_to_draw = []
    with open(gt_txt_path, "r") as f:
        lines = f.readlines()
        
    for line in lines[1:]: # Salta l'header
        parts = line.strip().split(",")
        if len(parts) >= 7:
            f_idx = int(parts[0])
            x_norm = float(parts[1])
            y_norm = float(parts[2])
            confidence = float(parts[5])
            source = parts[6]
            
            # Consideriamo solo i punti validi (gt o interpolated)
            if confidence > 0 and source != "none":
                # Convertiamo le coordinate normalizzate YOLO in pixel assoluti
                cx_px = int(x_norm * w_img)
                cy_px = int(y_norm * h_img)
                points_to_draw.append((cx_px, cy_px, source))

    # Disegniamo la traiettoria sul frame
    for i in range(len(points_to_draw) - 1):
        pt1 = (points_to_draw[i][0], points_to_draw[i][1])
        pt2 = (points_to_draw[i+1][0], points_to_draw[i+1][1])
        # Linea di collegamento tra i punti della traiettoria (colore verde)
        cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

    # Disegniamo i cerchietti sui singoli punti
    for cx, cy, source in points_to_draw:
        # Colore diverso se il punto è 'gt' (Rosso) o 'interpolated' (Giallo)
        color = (0, 0, 255) if source == "gt" else (0, 255, 255)
        cv2.circle(frame, (cx, cy), 4, color, -1)

    # Creiamo la cartella di output temporanea se non esiste
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    
    # Salviamo l'immagine finale
    cv2.imwrite(output_image_path, frame)
    print(f"🖼️ Immagine con traiettoria salvata in: {output_image_path}")

if __name__ == "__main__":
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATASET_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "../../dataset"))
    OUTPUT_ROOT = os.path.join(_SCRIPT_DIR, "ball_evaluation_data")
    TRACK_NAME = "tracking_02"
    CLIP_NAME = "out4" 
    OUT_FILE_PATH = os.path.join(OUTPUT_ROOT, f"eval_data_{TRACK_NAME}", CLIP_NAME, "gt", "gt.txt")

    process_dataset(DATASET_ROOT, OUTPUT_ROOT)
    video_path = os.path.abspath(os.path.join(DATASET_ROOT, f"../dataset/tracking_02/{CLIP_NAME}.mp4")) # Modifica il path se necessario
    tmp_output_dir = os.path.abspath(os.path.join(_SCRIPT_DIR, "../../tmp_output"))
    output_image_path = os.path.join(tmp_output_dir, f"{TRACK_NAME}_{CLIP_NAME}_trajectory.jpg")

    draw_trajectory_on_last_frame(video_path, OUT_FILE_PATH, output_image_path)