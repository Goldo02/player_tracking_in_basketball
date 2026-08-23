import os
import glob
import sys
import argparse
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "3d_tracking"))

from core.geometry import GeometryProcessor
from players.triangulate_ground_truth import yolo_to_pixel_and_feet, parse_frame_number

def diagnose_players_reprojection(tracking_name: str = "tracking_02", dataset_root: str | Path | None = None, reproj_threshold: float = 15.0):
    if dataset_root is None:
        dataset_root = PROJECT_ROOT.parent / "dataset"
        if not dataset_root.exists():
            dataset_root = PROJECT_ROOT / "dataset"
    else:
        dataset_root = Path(dataset_root)

    print(f"🔎 Diagnostica Reprojection Error Giocatori per: {tracking_name}")
    print(f"📁 Percorso Dataset: {dataset_root.resolve()}")

    target_folder = dataset_root / tracking_name
    if not target_folder.exists():
        # Cerca tra le sotto-cartelle
        subfolders = [f for f in dataset_root.iterdir() if f.is_dir()]
        target_folder = next((f for f in subfolders if f.name == tracking_name or f.name == f"eval_data_{tracking_name}"), None)

    if target_folder is None or not target_folder.exists():
        print(f"❌ Impossibile trovare la cartella per {tracking_name} in {dataset_root}")
        return

    label_dir = target_folder / "labels"
    if not label_dir.exists():
        print(f"❌ Cartella labels non trovata in: {target_folder}")
        return

    geom_proc = GeometryProcessor()
    camera_pairs = [("out13", "out2"), ("out13", "out4"), ("out4", "out2")]
    cam_id_map = {"out13": 13, "out2": 2, "out4": 4}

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

    errors_all = []
    errors_by_cam = {13: [], 2: [], 4: []}
    errors_by_pair = {"out13-out2": [], "out13-out4": [], "out4-out2": []}
    errors_by_player = {}
    high_error_records = []

    for frame_idx in sorted(frames_data.keys()):
        cam_dict = frames_data[frame_idx]
        all_ids = {tid for cam in cam_dict.values() for tid in cam.keys() if tid != 0}

        for obj_id in sorted(all_ids):
            triangulated_point = None
            used_pair = None

            for cam_a, cam_b in camera_pairs:
                if cam_a in cam_dict and cam_b in cam_dict:
                    if obj_id in cam_dict[cam_a] and obj_id in cam_dict[cam_b]:
                        pt_a = cam_dict[cam_a][obj_id]["feet"]
                        pt_b = cam_dict[cam_b][obj_id]["feet"]
                        try:
                            point_3d = geom_proc.triangulate_direct(cam_a, cam_b, pt_a, pt_b)
                            if point_3d is not None and not np.isnan(point_3d[0]):
                                triangulated_point = point_3d
                                used_pair = (cam_a, cam_b)
                                break
                        except Exception:
                            pass

            if triangulated_point is None or used_pair is None:
                continue

            pair_key = f"{used_pair[0]}-{used_pair[1]}"

            # Calcolo errodi riproiezione 2D sulle telecamere della coppia attiva
            for cam_name in used_pair:
                cam_id = cam_id_map[cam_name]
                pt_2d_gt = np.array(cam_dict[cam_name][obj_id]["feet"], dtype=np.float32)

                try:
                    px_pred = geom_proc.project_point(triangulated_point, cam_id)
                    if np.isfinite(px_pred).all() and np.isfinite(pt_2d_gt).all():
                        err = float(np.linalg.norm(px_pred - pt_2d_gt))
                        errors_all.append(err)
                        errors_by_cam[cam_id].append(err)
                        errors_by_pair[pair_key].append(err)
                        errors_by_player.setdefault(obj_id, []).append(err)

                        if err > reproj_threshold:
                            high_error_records.append((frame_idx, obj_id, cam_id, pair_key, err))
                except Exception:
                    pass

    if not errors_all:
        print("❌ Nessun punto riproiettato calcolato.")
        return

    err_arr = np.array(errors_all, dtype=np.float32)

    print("\n" + "="*70)
    print(f"{'DIAGNOSTICA REPROJECTION ERROR 2D GIOCATORI 3D':^70}")
    print("="*70)
    print(f" 🎯 STATISTICHE GLOBALI REPROJECTION ERROR (Piedi Giocatori):")
    print(f"    • Errore Medio (Mean):   {np.mean(err_arr):.2f} px")
    print(f"    • Errore Mediano:        {np.median(err_arr):.2f} px")
    print(f"    • Deviazione Standard:   {np.std(err_arr):.2f} px")
    print(f"    • Errore Massimo (Max):  {np.max(err_arr):.2f} px")
    print(f"    • Totale Proiezioni:     {len(err_arr)}")

    print("\n 🎥 BREAKDOWN PER SINGOLA TELECAMERA:")
    print("   " + "-"*60)
    print(f"   | {'Camera':^10} | {'Media (px)':^11} | {'Mediana (px)':^12} | {'Max (px)':^10} | {'Count':^7} |")
    print("   " + "-"*60)
    for c_id in [13, 2, 4]:
        c_list = errors_by_cam[c_id]
        if c_list:
            arr_c = np.array(c_list, dtype=np.float32)
            print(f"   | {f'Camera {c_id}':^10} | {np.mean(arr_c):11.2f} | {np.median(arr_c):12.2f} | {np.max(arr_c):10.2f} | {len(arr_c):7d} |")
    print("   " + "-"*60)

    print("\n 🔗 BREAKDOWN PER COPPIA DI TRIANGOLAZIONE:")
    print("   " + "-"*60)
    print(f"   | {'Coppia':^12} | {'Media (px)':^11} | {'Mediana (px)':^12} | {'Max (px)':^10} | {'Count':^7} |")
    print("   " + "-"*60)
    for p_key in ["out13-out2", "out13-out4", "out4-out2"]:
        p_list = errors_by_pair[p_key]
        if p_list:
            arr_p = np.array(p_list, dtype=np.float32)
            print(f"   | {p_key:^12} | {np.mean(arr_p):11.2f} | {np.median(arr_p):12.2f} | {np.max(arr_p):10.2f} | {len(arr_p):7d} |")
    print("   " + "-"*60)

    print("\n 🏃 BREAKDOWN PER GIOCATORE (TOP 5 ERRORE MEDIO ELEVATO):")
    print("   " + "-"*60)
    print(f"   | {'ID Giocatore':^12} | {'Media (px)':^11} | {'Mediana (px)':^12} | {'Max (px)':^10} | {'Count':^7} |")
    print("   " + "-"*60)
    player_stats = []
    for pid, p_errs in errors_by_player.items():
        arr_p = np.array(p_errs, dtype=np.float32)
        player_stats.append((pid, np.mean(arr_p), np.median(arr_p), np.max(arr_p), len(arr_p)))
    player_stats.sort(key=lambda x: x[1], reverse=True)
    for pid, p_mean, p_med, p_max, p_cnt in player_stats[:5]:
        print(f"   | {f'Player {pid}':^12} | {p_mean:11.2f} | {p_med:12.2f} | {p_max:10.2f} | {p_cnt:7d} |")
    print("   " + "-"*60)

    if high_error_records:
        print(f"\n⚠️  ESEMPIO OUTLIERS CON ERRORE > {reproj_threshold} px (Trovati {len(high_error_records)} record):")
        print("   " + "-"*65)
        for f_idx, pid, c_id, p_key, err_val in high_error_records[:10]:
            print(f"   • Frame {f_idx:4d} | Player {pid:2d} | Camera {c_id:2d} | Coppia {p_key:10s} | Errore: {err_val:6.2f} px")
        print("   " + "-"*65)

    print("="*70 + "\n")

def parse_args():
    parser = argparse.ArgumentParser(description="Diagnostica Reprojection Error Giocatori 3D.")
    parser.add_argument("--tracking", type=str, default="tracking_02", help="Nome della cartella di tracking (es. tracking_02)")
    parser.add_argument("--dataset-root", type=str, default=None, help="Percorso opzionale della cartella dataset")
    parser.add_argument("--reproj-threshold", type=float, default=15.0, help="Soglia in pixel per gli errori elevati")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    diagnose_players_reprojection(
        tracking_name=args.tracking,
        dataset_root=args.dataset_root,
        reproj_threshold=args.reproj_threshold
    )
