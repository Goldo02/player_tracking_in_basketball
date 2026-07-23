import cv2
import numpy as np
import json
import os
import re

def load_calibration(calib_path):
    """Carica i parametri di calibrazione della camera da file JSON."""
    with open(calib_path, 'r') as f:
        calib = json.load(f)
    mtx = np.array(calib["mtx"], dtype=np.float32)
    dist = np.array(calib["dist"], dtype=np.float32)
    return mtx, dist

def extract_and_rectify_first_frames():
    """1. Estrae e rettifica il primo frame per ogni telecamera."""
    video_paths = [
        "../../dataset/tracking_02/out13.mp4",
        "../../dataset/tracking_02/out4.mp4",
        "../../dataset/tracking_02/out2.mp4"
    ]
    
    output_dir = "./tmp_rectified_frames"
    os.makedirs(output_dir, exist_ok=True)
    
    for video_path in video_paths:
        if not os.path.exists(video_path):
            print(f"Video non trovato: {video_path}")
            continue
            
        basename = os.path.basename(video_path)
        match = re.search(r'out(\d+)\.mp4', basename)
        if match:
            cam_index = match.group(1)
            # Cerca prima la calibrazione reale, altrimenti quella standard
            calib_path = os.path.join("../../camera_data", f"cam_{cam_index}", "calib", "camera_calib_real.json")
            if not os.path.exists(calib_path):
                calib_path = os.path.join("../../camera_data", f"cam_{cam_index}", "calib", "camera_calib.json")
        else:
            print(f"Impossibile estrarre l'indice della camera da: {basename}")
            continue
            
        if not os.path.exists(calib_path):
            print(f"File di calibrazione non trovato per cam {cam_index} in {calib_path}")
            continue
            
        mtx, dist = load_calibration(calib_path)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Errore nell'apertura del video: {video_path}")
            continue
            
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        map_x, map_y = cv2.initUndistortRectifyMap(mtx, dist, None, mtx, (width, height), cv2.CV_32FC1)
        
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            rectified_frame = cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR)
            out_filename = f"rectified_first_frame_out{cam_index}.jpg"
            out_filepath = os.path.join(output_dir, out_filename)
            cv2.imwrite(out_filepath, rectified_frame)
            print(f"Salvato con successo: {out_filepath}")
        else:
            print(f"Impossibile leggere il primo frame da {video_path}")

def compute_homography_matrices():
    """2. Calcola e salva le matrici di omografia basate sui punti chiave definiti."""
    # Punti sull'immagine (Image Plane Points)
    image_points = [
        [738, 958], [1848, 980], [1828, 1618], [2914, 998],
        [576, 1370], [1420, 1030], [1580, 1040], [1420, 1384],
        [2244, 1392], [2108, 1050], [3038, 1397], [2628, 1058]
    ]

    # Punti corrispondenti sul campo (Court Plane Points)
    court_points = [
        [80, 43], [448, 43], [447, 437], [815, 43],
        [211, 358], [211, 122], [369, 122], [370, 358],
        [527, 358], [527, 122], [684, 358], [684, 122]
    ]

    pts_src = np.array(image_points, dtype=np.float32)
    pts_dst = np.array(court_points, dtype=np.float32)

    # Calcolo della matrice di omografia con RANSAC
    H, status = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5.0)

    if H is not None:
        valid_points_count = np.sum(status)
        print(f"\nMatrice di Omografia calcolata (Inliers RANSAC: {valid_points_count}/{len(pts_src)})")
        
        output_dir = "../../tmp_output"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "homography_matrix.json")

        data_to_save = {
            "homography_matrix": H.tolist(),
            "inliers_count": int(valid_points_count),
            "total_points": len(pts_src)
        }

        with open(output_path, 'w') as f:
            json.dump(data_to_save, f, indent=4)
            
        print(f"Matrice salvata correttamente in: {output_path}")
    else:
        print("Errore nel calcolo dell'omografia.")

if __name__ == "__main__":
    # --- FLAG DI CONFIGURAZIONE ---
    EXTRACT_AND_RECTIFY = False   # Imposta a True per estrarre e rettificare i primi frame
    COMPUTE_HOMOGRAPHY = True    # Imposta a True per calcolare e salvare l'omografia
    # -----------------------------

    if EXTRACT_AND_RECTIFY:
        print("=== Esecuzione: Estrazione e rettifica primi frame ===")
        extract_and_rectify_first_frames()
        
    if COMPUTE_HOMOGRAPHY:
        print("\n=== Esecuzione: Calcolo e salvataggio omografia ===")
        compute_homography_matrices()