import os
import glob
import sys
import json
from pathlib import Path 
import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
os.chdir(SCRIPT_DIR)

WIDTH = 3840
HEIGHT = 2160

class GeometryProcessor:
    def __init__(self):
        self.calib_cache = {}
        self.width = WIDTH
        self.height = HEIGHT

    def get_calib_path(self, cam_id):
        path = os.path.join("../../camera_data", f"cam_{cam_id}", "calib", "camera_calib_real.json")
        if not os.path.exists(path):
            path = os.path.join("../../camera_data", f"cam_{cam_id}", "calib", "camera_calib.json")
        return path

    def load_camera_projection(self, cam_id):
        if cam_id in self.calib_cache:
            return self.calib_cache[cam_id]
        path = self.get_calib_path(cam_id)
        if not os.path.exists(path):
            raise FileNotFoundError(f"File di calibrazione non trovato per cam_{cam_id}: {path}")
        with open(path, "r") as f:
            calib = json.load(f)
        mtx = np.array(calib["mtx"], dtype=np.float32)
        dist = np.array(calib["dist"], dtype=np.float32)
        rvec = np.array(calib["rvecs"], dtype=np.float32)
        tvec = np.array(calib["tvecs"], dtype=np.float32)
        R, _ = cv2.Rodrigues(rvec)
        RT = np.hstack((R, tvec))
        P = mtx @ RT
        self.calib_cache[cam_id] = (mtx, dist, P)
        return mtx, dist, P

    def triangulate_direct(self, camera_a_name: str, camera_b_name: str, point_a_px, point_b_px, cache_ref=None):
        cam_a = int(camera_a_name.replace("out", ""))
        cam_b = int(camera_b_name.replace("out", ""))

        mtx_a, dist_a, P_a = self.load_camera_projection(cam_a)
        mtx_b, dist_b, P_b = self.load_camera_projection(cam_b)

        pts_src_arr = np.array([[[float(point_a_px[0]), float(point_a_px[1])]]], dtype=np.float32)
        pts_tgt_arr = np.array([[[float(point_b_px[0]), float(point_b_px[1])]]], dtype=np.float32)

        pt_src_undist = cv2.undistortPoints(pts_src_arr, mtx_a, dist_a, P=mtx_a)
        pt_tgt_undist = cv2.undistortPoints(pts_tgt_arr, mtx_b, dist_b, P=mtx_b)

        point_4d_hom = cv2.triangulatePoints(P_a, P_b, pt_src_undist, pt_tgt_undist)

        if point_4d_hom[3] != 0:
            X = float(point_4d_hom[0][0] / point_4d_hom[3][0]) / 1000.0
            Y = float(point_4d_hom[1][0] / point_4d_hom[3][0]) / 1000.0
            Z = float(point_4d_hom[2][0] / point_4d_hom[3][0]) / 1000.0
            
            if -30.0 <= X <= 30.0 and -20.0 <= Y <= 20.0 and -5.0 <= Z <= 10.0:
                return np.asarray([X, Y, Z], dtype=np.float32)

        return None

def yolo_to_pixel_and_feet(line, img_width=WIDTH, img_height=HEIGHT):
    parts = line.strip().split()
    if not parts:
        return None, None, None
    
    try:
        if len(parts) >= 6:
            track_id = int(parts[1])
            x_c = float(parts[2]) * img_width
            y_c = float(parts[3]) * img_height
            w = float(parts[4]) * img_width
            h = float(parts[5]) * img_height
        else:
            track_id = int(parts[0])
            x_c = float(parts[1]) * img_width
            y_c = float(parts[2]) * img_height
            w = float(parts[3]) * img_width
            h = float(parts[4]) * img_height
    except ValueError:
        return None, None, None
    
    feet_x = x_c
    feet_y = y_c + h / 2.0
    
    return track_id, (feet_x, feet_y), (x_c, y_c, w, h)

def parse_frame_number(filename):
    parts = filename.split('_')
    for i, p in enumerate(parts):
        if p == "frame" and i + 1 < len(parts):
            try:
                return int(parts[i+1])
            except ValueError:
                continue
    import re
    numbers = re.findall(r'\d+', filename)
    if numbers:
        return int(numbers[-1])
    return 0

def process_dataset():
    dataset_root = PROJECT_ROOT.parent / "dataset"
    if not dataset_root.exists():
        dataset_root = PROJECT_ROOT / "dataset"
        
    print(f"🔎 Cerco la cartella dataset in: {dataset_root.resolve()}")
    if not dataset_root.exists():
        print(f"❌ Cartella dataset non trovata!")
        return

    geom_proc = GeometryProcessor()
    
    # ---------------------------------------------------------
    # NOTA SULLE COPPIE:
    # L'ordine delle coppie definisce la priorità di tentativi.
    # Vengono valutate nell'ordine in cui compaiono nella lista.
    # Appena una coppia riesce a triangolare con successo l'ID,
    # il ciclo si interrompe (break) e viene usata quella.
    # ---------------------------------------------------------
    camera_pairs = [("out13", "out2"), ("out13", "out4"), ("out4", "out2")]
    
    subfolders = [f.path for f in os.scandir(dataset_root) if f.is_dir()]

    for folder in subfolders:
        folder_name = os.path.basename(folder)
        label_dir = os.path.join(folder, "labels")
        if not os.path.exists(label_dir): 
            continue
            
        print(f"\n📂 Elaborazione: {folder_name}")
        
        frames_data = {}
        label_files = glob.glob(os.path.join(label_dir, "*.txt"))
        
        for file_path in label_files:
            fname = os.path.basename(file_path)
            cam_name = next((cam for cam in ["out13", "out2", "out4"] if fname.startswith(cam)), None)
            if not cam_name: 
                continue
                
            frame_idx = parse_frame_number(fname)
            frames_data.setdefault(frame_idx, {}).setdefault(cam_name, {})
                
            with open(file_path, "r") as f:
                for line in f:
                    track_id, feet, _ = yolo_to_pixel_and_feet(line)
                    if track_id is not None and track_id != 0:
                        frames_data[frame_idx][cam_name][track_id] = {"feet": feet}

        output_dir = os.path.join("./person_evaluation_data", f"eval_data_{folder_name}", "gt")
        os.makedirs(output_dir, exist_ok=True)
        all_records = []

        total_frames_checked = 0
        total_triangulated_success = 0
        is_first_frame_debug = True

        for frame_idx in sorted(frames_data.keys()):
            cam_dict = frames_data[frame_idx]
            
            active_cams = list(cam_dict.keys())
            all_ids = {tid for cam in cam_dict.values() for tid in cam.keys() if tid != 0}
            
            total_frames_checked += 1
            frame_success = 0

            if is_first_frame_debug:
                print(f"\n--- [DEBUG PRIMO FRAME Trovato: {frame_idx}] ---")
                print(f"Telecamere attive in questo frame: {active_cams}")
                print(f"ID unici trovati complessivamente: {sorted(list(all_ids))}")
                for cam in active_cams:
                    print(f"  -> {cam} rileva gli ID: {sorted(list(cam_dict[cam].keys()))}")
                print("-" * 50)

            for obj_id in all_ids:
                triangulated_point = None
                used_pair = None
                debug_attempts = []

                # Scorre sequenzialmente tutte le coppie definite in camera_pairs
                for cam_a, cam_b in camera_pairs:
                    pair_str = f"({cam_a}, {cam_b})"
                    if cam_a in cam_dict and cam_b in cam_dict:
                        has_a = obj_id in cam_dict[cam_a]
                        has_b = obj_id in cam_dict[cam_b]
                        
                        if has_a and has_b:
                            try:
                                pt_a = cam_dict[cam_a][obj_id]["feet"]
                                pt_b = cam_dict[cam_b][obj_id]["feet"]
                                point_3d = geom_proc.triangulate_direct(cam_a, cam_b, pt_a, pt_b)
                                
                                if point_3d is not None and not np.isnan(point_3d[0]):
                                    triangulated_point = point_3d
                                    used_pair = (cam_a, cam_b)
                                    debug_attempts.append(f"{pair_str}: SUCCESS (Pt3D: {point_3d})")
                                    break # Interrompe i tentativi appena una coppia ha successo
                                else:
                                    debug_attempts.append(f"{pair_str}: TRIANGULATE_DIRECT returned None/NaN")
                            except Exception as e:
                                debug_attempts.append(f"{pair_str}: ERROR ({e})")
                        else:
                            debug_attempts.append(f"{pair_str}: Missing ID in {'cam_a' if not has_a else ''} {'cam_b' if not has_b else ''}")
                    else:
                        debug_attempts.append(f"{pair_str}: Camera(s) not in frame")

                if is_first_frame_debug:
                    status = f"✅ SUCCESS con {used_pair}" if triangulated_point is not None else "❌ FALLITO"
                    print(f"  ID {obj_id:2d} -> {status}")
                    for att in debug_attempts:
                        print(f"     * {att}")

                if triangulated_point is None:
                    continue
                
                frame_success += 1
                total_triangulated_success += 1

                all_records.append([
                    frame_idx, obj_id,
                    50.0 + (int(obj_id) * 70.0), 100.0, 60.0, 120.0,
                    1.0, 1,
                    float(triangulated_point[0]), float(triangulated_point[1]), 0.0
                ])

            if is_first_frame_debug:
                print("-" * 50)
                is_first_frame_debug = False

            if frame_success > 0:
                print(f"   Frame {frame_idx}: {frame_success}/{len(all_ids)} oggetti triangolati con successo.")

        print(f"📊 Riepilogo: {total_triangulated_success} record totali validi generati su {total_frames_checked} fotogrammi analizzati.")

        if all_records:
            out_file_path = os.path.join(output_dir, "out.txt")
            with open(out_file_path, "w") as f:
                for r in sorted(all_records, key=lambda x: (x[0], x[1])):
                    f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},{int(r[7])},{r[8]:.4f},{r[9]:.4f},{r[10]:.4f}\n")
            print(f"   ✅ Salvato con successo: {out_file_path}")

if __name__ == "__main__":
    process_dataset()