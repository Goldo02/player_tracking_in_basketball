import os
import glob
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

TRACKING_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if TRACKING_ROOT not in sys.path:
    sys.path.insert(0, TRACKING_ROOT)

from ball.geometry import BallGeometryProcessor
from ball.trajectory_evaluator import TrajectoryEvaluator
from core.visualizer import Visualizer

def main():
    parser = argparse.ArgumentParser(description="Valutazione traiettorie 3D della palla.")
    parser.add_argument(
        "--tracking", 
        type=str, 
        default="tracking_02", 
        help="Nome della cartella di tracking (es. tracking_02, tracking_03, ecc.)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Abilita i print di debug dettagliati frame-per-frame (default: False)"
    )
    parser.add_argument(
        "--show-reproj-outliers",
        action="store_true",
        default=True,
        help="Stampa a terminale i frame con errore di riproiezione > soglia (default: True)"
    )
    parser.add_argument(
        "--no-show-reproj-outliers",
        action="store_false",
        dest="show_reproj_outliers",
        help="Disabilita la stampa a terminale dei frame con errore di riproiezione elevato"
    )
    parser.add_argument(
        "--reproj-threshold",
        type=float,
        default=15.0,
        help="Soglia in pixel per gli errori di riproiezione elevati (default: 15.0 px)"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        default=False,
        help="Non aprire automaticamente il browser dopo aver salvato il grafico HTML"
    )
    args = parser.parse_args()
    tracking_folder_name = f"eval_data_{args.tracking}"

    def debug_print(*args_p, **kwargs_p):
        if args.debug:
            print(*args_p, **kwargs_p)

    print(f"--> Esecuzione in corso per: {tracking_folder_name}")

    geom = BallGeometryProcessor()
    
    mtx2, dist2, P2 = geom.load_camera_projection(2)
    mtx4, dist4, P4 = geom.load_camera_projection(4)
    mtx13, dist13, P13 = geom.load_camera_projection(13)
    
    base_dir = f"../../2d_tracking/ball/ball_evaluation_data/{tracking_folder_name}"
    
    dir_gt_cam2 = os.path.join(base_dir, "out2/gt")
    dir_gt_cam4 = os.path.join(base_dir, "out4/gt")
    dir_gt_cam13 = os.path.join(base_dir, "out13/gt")
    
    dir_pred_cam2 = os.path.join(base_dir, "out2/predictions")
    dir_pred_cam4 = os.path.join(base_dir, "out4/predictions")
    dir_pred_cam13 = os.path.join(base_dir, "out13/predictions")

    files_gt_2 = glob.glob(os.path.join(dir_gt_cam2, "*.txt"))
    files_gt_4 = glob.glob(os.path.join(dir_gt_cam4, "*.txt"))
    files_gt_13 = glob.glob(os.path.join(dir_gt_cam13, "*.txt"))
    
    gt_data_tuple = None
    df_traj_gt_savgol = None

    output_dir = "./output"
    os.makedirs(output_dir, exist_ok=True)

    if files_gt_2 and files_gt_4 and files_gt_13:
        df_gt2 = pd.read_csv(files_gt_2[0])
        df_gt4 = pd.read_csv(files_gt_4[0])
        df_gt13 = pd.read_csv(files_gt_13[0])
        
        for df_g in [df_gt2, df_gt4, df_gt13]:
            df_g['frame_idx'] = pd.to_numeric(df_g['frame_idx'], errors='coerce') + 2
            if 'confidence' in df_g.columns:
                df_g.rename(columns={'confidence': 'conf'}, inplace=True)
            for col in ['x', 'y', 'w', 'h', 'conf']:
                if col in df_g.columns:
                    df_g[col] = pd.to_numeric(df_g[col], errors='coerce')
            df_g['source'] = df_g['source'].astype(str).str.strip()

        merged_gt = pd.merge(df_gt13, df_gt4, on="frame_idx", how="outer", suffixes=('_cam13', '_cam4'))
        merged_gt = pd.merge(merged_gt, df_gt2, on="frame_idx", how="outer", suffixes=('', '_cam2'))
        
        rename_map = {}
        for col in ['x', 'y', 'w', 'h', 'conf', 'source']:
            if col in merged_gt.columns and not col.endswith('_cam13') and not col.endswith('_cam4') and not col.endswith('_cam2'):
                rename_map[col] = f"{col}_cam2"
        merged_gt.rename(columns=rename_map, inplace=True)

        frames_gt, points_gt_raw, sources_gt = [], [], []
        allowed_gt_sources = ['gt']
        dict_gt_full = merged_gt.set_index('frame_idx').to_dict('index')
        
        debug_print("\n" + "-"*50)
        debug_print(">>> ANALISI DEBUG DETTAGLIATA: GROUND TRUTH (GT) <<<")
        debug_print("-"*50)
        
        all_frames_gt = sorted(merged_gt['frame_idx'].dropna().unique())
        
        for frame_idx_float in all_frames_gt:
            if pd.isna(frame_idx_float):
                continue
            frame_idx = int(frame_idx_float)
            row = dict_gt_full[frame_idx]
            row['frame_idx'] = frame_idx
            
            has_13 = 'x_cam13' in row and row['x_cam13'] > 0 and not pd.isna(row['x_cam13'])
            has_4 = 'x_cam4' in row and row['x_cam4'] > 0 and not pd.isna(row['x_cam4'])
            has_2 = 'x_cam2' in row and row['x_cam2'] > 0 and not pd.isna(row['x_cam2'])
            
            can_pair_13_4 = has_13 and has_4
            can_pair_13_2 = has_13 and has_2
            
            if not can_pair_13_4 and not can_pair_13_2:
                debug_print(f"[GT] Frame {frame_idx}: SCARTATO -> Dati monocamera puri (Presenti solo: "
                            f"{'Cam13 ' if has_13 else ''}{'Cam4 ' if has_4 else ''}{'Cam2' if has_2 else ''})")
                continue
                
            res = None
            used_pair = None
            failure_reason = ""
            
            if can_pair_13_4:
                try:
                    res, reason = geom.process_pair(row, 'cam13', 'cam4', mtx13, dist13, P13, mtx4, dist4, P4, allowed_gt_sources)
                    if res is not None:
                        used_pair = "Cam13-Cam4"
                    else:
                        failure_reason += f"[Cam13-Cam4 fallita: {reason}] "
                except Exception as e:
                    failure_reason += f"[Errore eccezionale Cam13-Cam4: {e}] "
                    
            if res is None and can_pair_13_2:
                try:
                    res, reason = geom.process_pair(row, 'cam13', 'cam2', mtx13, dist13, P13, mtx2, dist2, P2, allowed_gt_sources)
                    if res is not None:
                        used_pair = "Cam13-Cam2"
                    else:
                        failure_reason += f"[Cam13-Cam2 fallita: {reason}]"
                except Exception as e:
                    failure_reason += f"[Errore eccezionale Cam13-Cam2: {e}]"
            
            if res is not None:
                frames_gt.append(frame_idx)
                points_gt_raw.append(res)
                sources_gt.append(f"[{used_pair}]")
                debug_print(f"[GT] Frame {frame_idx}: ACCETTATO (usato {used_pair})")
            else:
                debug_print(f"[GT] Frame {frame_idx}: SCARTATO -> {failure_reason}")

        if len(points_gt_raw) > 0:
            points_gt_raw = np.array(points_gt_raw)
            df_traj_gt = pd.DataFrame({'frame_idx': frames_gt, 'X': points_gt_raw[:, 0], 'Y': points_gt_raw[:, 1], 'Z': points_gt_raw[:, 2]})
            df_traj_gt = df_traj_gt.set_index('frame_idx').reindex(range(min(frames_gt), max(frames_gt) + 1)).interpolate(method='linear', limit=10).dropna()
            
            w_len_gt = min(15, len(df_traj_gt) if len(df_traj_gt) % 2 != 0 else len(df_traj_gt) - 1)
            if w_len_gt >= 5 and len(df_traj_gt) >= w_len_gt:
                s_x_gt = savgol_filter(df_traj_gt['X'], w_len_gt, 3)
                s_y_gt = savgol_filter(df_traj_gt['Y'], w_len_gt, 3)
                s_z_gt = savgol_filter(df_traj_gt['Z'], w_len_gt, 3)
            else:
                s_x_gt, s_y_gt, s_z_gt = df_traj_gt['X'].values, df_traj_gt['Y'].values, df_traj_gt['Z'].values
            
            gt_data_tuple = (s_x_gt, s_y_gt, s_z_gt, df_traj_gt, sources_gt)
            df_traj_gt_savgol = pd.DataFrame({'frame_idx': df_traj_gt.index, 'X': s_x_gt, 'Y': s_y_gt, 'Z': s_z_gt})

    files_pred_2 = glob.glob(os.path.join(dir_pred_cam2, "*.txt"))
    files_pred_4 = glob.glob(os.path.join(dir_pred_cam4, "*.txt"))
    files_pred_13 = glob.glob(os.path.join(dir_pred_cam13, "*.txt"))
    
    pred_data_tuple = None
    df_traj_pred_savgol = None

    if files_pred_2 and files_pred_4 and files_pred_13:
        df_pred2 = pd.read_csv(files_pred_2[0])
        df_pred4 = pd.read_csv(files_pred_4[0])
        df_pred13 = pd.read_csv(files_pred_13[0])
        
        for df_p in [df_pred2, df_pred4, df_pred13]:
            if 'confidence' in df_p.columns:
                df_p.rename(columns={'confidence': 'conf'}, inplace=True)
            for col in ['x_center', 'y_center', 'w_norm', 'h_norm', 'conf']:
                if col in df_p.columns:
                    df_p[col] = pd.to_numeric(df_p[col], errors='coerce')
            if 'x_center' in df_p.columns:
                df_p.rename(columns={'x_center': 'x', 'y_center': 'y'}, inplace=True)
            df_p['source'] = df_p['source'].astype(str).str.strip()

        merged_pred = pd.merge(df_pred13, df_pred2, on="frame_idx", how="outer", suffixes=('_cam13', '_cam2'))
        merged_pred = pd.merge(merged_pred, df_pred4, on="frame_idx", how="outer", suffixes=('', '_cam4'))
        
        rename_map_p = {}
        for col in ['x', 'y', 'w', 'h', 'conf', 'source']:
            if col in merged_pred.columns and not col.endswith('_cam13') and not col.endswith('_cam2') and not col.endswith('_cam4'):
                rename_map_p[col] = f"{col}_cam4"
        merged_pred.rename(columns=rename_map_p, inplace=True)

        frames_pred, points_pred_raw, sources_pred = [], [], []
        allowed_pred_sources = ['yolo_corrected', 'yolo_init']
        dict_pred_full = merged_pred.set_index('frame_idx').to_dict('index')
        
        debug_print("\n" + "-"*50)
        debug_print(">>> ANALISI DEBUG DETTAGLIATA: PREDICTIONS <<<")
        debug_print("-"*50)
        
        all_frames_pred = sorted(merged_pred['frame_idx'].dropna().unique())
        
        for frame_idx_float in all_frames_pred:
            if pd.isna(frame_idx_float):
                continue
            frame_idx = int(frame_idx_float)
            row = dict_pred_full[frame_idx]
            row['frame_idx'] = frame_idx
            
            has_13 = 'x_cam13' in row and row['x_cam13'] > 0 and not pd.isna(row['x_cam13'])
            has_2 = 'x_cam2' in row and row['x_cam2'] > 0 and not pd.isna(row['x_cam2'])
            has_4 = 'x_cam4' in row and row['x_cam4'] > 0 and not pd.isna(row['x_cam4'])
            
            can_pair_13_2 = has_13 and has_2
            can_pair_13_4 = has_13 and has_4
            
            if not can_pair_13_2 and not can_pair_13_4:
                debug_print(f"[PRED] Frame {frame_idx}: SCARTATO -> Dati monocamera puri (Presenti solo: "
                            f"{'Cam13 ' if has_13 else ''}{'Cam2 ' if has_2 else ''}{'Cam4' if has_4 else ''})")
                continue
                
            res = None
            used_pair = None
            failure_reason = ""
            
            if can_pair_13_2:
                try:
                    res, reason = geom.process_pair(row, 'cam13', 'cam2', mtx13, dist13, P13, mtx2, dist2, P2, allowed_pred_sources)
                    if res is not None:
                        used_pair = "Cam13-Cam2"
                    else:
                        failure_reason += f"[Cam13-Cam2 fallita: {reason}] "
                except Exception as e:
                    failure_reason += f"[Errore eccezionale Cam13-Cam2: {e}] "
                    
            if res is None and can_pair_13_4:
                try:
                    res, reason = geom.process_pair(row, 'cam13', 'cam4', mtx13, dist13, P13, mtx4, dist4, P4, allowed_pred_sources)
                    if res is not None:
                        used_pair = "Cam13-Cam4"
                    else:
                        failure_reason += f"[Cam13-Cam4 fallita: {reason}]"
                except Exception as e:
                    failure_reason += f"[Errore eccezionale Cam13-Cam4: {e}]"
            
            if res is not None:
                frames_pred.append(frame_idx)
                points_pred_raw.append(res)
                sources_pred.append(f"[{used_pair}]")
                debug_print(f"[PRED] Frame {frame_idx}: ACCETTATO (usato {used_pair})")
            else:
                debug_print(f"[PRED] Frame {frame_idx}: SCARTATO -> {failure_reason}")

        if len(points_pred_raw) > 0:
            points_pred_raw = np.array(points_pred_raw)
            df_traj_pred = pd.DataFrame({
                'frame_idx': frames_pred, 
                'X': points_pred_raw[:, 0], 
                'Y': points_pred_raw[:, 1], 
                'Z': points_pred_raw[:, 2],
                'source_pair': sources_pred
            })
            df_traj_pred = df_traj_pred.set_index('frame_idx').reindex(range(min(frames_pred), max(frames_pred) + 1))
            df_traj_pred['source_pair'] = df_traj_pred['source_pair'].ffill().bfill()
            
            df_traj_pred_interp = df_traj_pred[['X', 'Y', 'Z']].interpolate(method='linear', limit=10).dropna()
            
            w_len_pred = min(15, len(df_traj_pred_interp) if len(df_traj_pred_interp) % 2 != 0 else len(df_traj_pred_interp) - 1)
            if w_len_pred >= 5 and len(df_traj_pred_interp) >= w_len_pred:
                s_x_pred = savgol_filter(df_traj_pred_interp['X'], w_len_pred, 3)
                s_y_pred = savgol_filter(df_traj_pred_interp['Y'], w_len_pred, 3)
                s_z_pred = savgol_filter(df_traj_pred_interp['Z'], w_len_pred, 3)
            else:
                s_x_pred, s_y_pred, s_z_pred = df_traj_pred_interp['X'].values, df_traj_pred_interp['Y'].values, df_traj_pred_interp['Z'].values
            
            pred_data_tuple = (s_x_pred, s_y_pred, s_z_pred, df_traj_pred_interp, sources_pred)
            df_traj_pred_savgol = pd.DataFrame({
                'frame_idx': df_traj_pred_interp.index, 
                'X': s_x_pred, 
                'Y': s_y_pred, 
                'Z': s_z_pred,
                'source_pair': df_traj_pred.loc[df_traj_pred_interp.index, 'source_pair'].values
            })

    debug_print("\n" + "="*50 + "\n")

    if df_traj_pred_savgol is not None and df_traj_gt_savgol is not None:
        gt_2d_dict = {
            2: df_gt2 if 'df_gt2' in locals() else None,
            4: df_gt4 if 'df_gt4' in locals() else None,
            13: df_gt13 if 'df_gt13' in locals() else None,
        }
        evaluator = TrajectoryEvaluator(
            df_traj_gt_savgol,
            geometry_processor=geom,
            gt_2d_dict=gt_2d_dict,
            print_high_reproj_errors=args.show_reproj_outliers,
            reproj_error_threshold=args.reproj_threshold,
        )
        evaluator.print_final_report(df_traj_pred_savgol, df_traj_gt_savgol)

    if df_traj_gt_savgol is not None:
        gt_out_path = os.path.join(output_dir, "gt_3d_trajectory.txt")
        df_traj_gt_savgol.to_csv(gt_out_path, index=False, sep=',')
        print(f"Salvato Ground Truth 3D in: {gt_out_path}")

    if df_traj_pred_savgol is not None:
        pred_out_path = os.path.join(output_dir, "predicted_3d_trajectory.txt")
        df_traj_pred_savgol.to_csv(pred_out_path, index=False, sep=',')
        print(f"Salvato Predicted 3D in: {pred_out_path}")

    visualizer = Visualizer()
    visualizer.plot_both_trajectories(gt_data_tuple, pred_data_tuple)

if __name__ == "__main__":
    main()
