import os
import json
import glob
import numpy as np
import pandas as pd
import cv2
import plotly.graph_objects as go
import plotly.offline as pyo
from scipy.signal import savgol_filter

# ==========================================
# 1. CONFIGURAZIONE E COSTANTI
# ==========================================
WIDTH, HEIGHT = 3840, 2160
FPS = 25
FRAME_DURATION_MS = int(1000 / FPS)  # 40 ms per 25 fps

# Dimensioni palla da basket ufficiale maschile (Misura 7)
# Diametro reale = ~0.24 metri (24 cm). Valore ridotto a 4 pixel per una proporzione corretta a schermo.
BALL_SIZE = 3

# ==========================================
# 2. FUNZIONI DI CALIBRAZIONE E GEOMETRIA
# ==========================================
def load_projection_matrix(calib_path):
    with open(calib_path, 'r') as f:
        calib = json.load(f)
        
    mtx = np.array(calib["mtx"], dtype=np.float32)
    dist = np.array(calib["dist"], dtype=np.float32)
    rvec = np.array(calib["rvecs"], dtype=np.float32)
    tvec = np.array(calib["tvecs"], dtype=np.float32)
    
    R, _ = cv2.Rodrigues(rvec)
    RT = np.hstack((R, tvec))
    P = mtx @ RT
    return mtx, dist, P

def compute_fundamental_matrix(P1, P2):
    M1 = P1[:, :3]
    t1 = P1[:, 3]
    C1 = -np.linalg.inv(M1) @ t1
    
    C1_h = np.array([C1[0], C1[1], C1[2], 1.0])
    projected_C1 = P2 @ C1_h
    projected_C1 = projected_C1 / projected_C1[2]
    
    e2_skew = np.array([
        [0, -projected_C1[2], projected_C1[1]],
        [projected_C1[2], 0, -projected_C1[0]],
        [-projected_C1[1], projected_C1[0], 0]
    ])
    
    P1_pinv = np.linalg.pinv(P1)
    F = e2_skew @ P2 @ P1_pinv
    return F

def get_calib_path(cam_id):
    path = os.path.join("../../camera_data", f"cam_{cam_id}", "calib", "camera_calib_real.json")
    if not os.path.exists(path):
        path = os.path.join("../../camera_data", f"cam_{cam_id}", "calib", "camera_calib.json")
    return path

# ==========================================
# 3. CREAZIONE AMBIENTE 3D (CAMPO DA BASKET)
# ==========================================
def create_basketball_court_traces():
    court_traces = []
    
    # 1. Perimetro del campo (28m x 15m)
    outer_x = [-14, 14, 14, -14, -14]
    outer_y = [-7.5, -7.5, 7.5, 7.5, -7.5]
    outer_z = [0, 0, 0, 0, 0]
    court_traces.append(go.Scatter3d(
        x=outer_x, y=outer_y, z=outer_z,
        mode='lines', line=dict(color='white', width=3), showlegend=False
    ))
    
    # 2. Linea di metà campo
    court_traces.append(go.Scatter3d(
        x=[0, 0], y=[-7.5, 7.5], z=[0, 0],
        mode='lines', line=dict(color='white', width=3), showlegend=False
    ))
    
    # 3. Cerchio centrale
    theta = np.linspace(0, 2 * np.pi, 100)
    circle_x = 1.8 * np.cos(theta)
    circle_y = 1.8 * np.sin(theta)
    circle_z = np.zeros_like(circle_x)
    court_traces.append(go.Scatter3d(
        x=circle_x, y=circle_y, z=circle_z,
        mode='lines', line=dict(color='white', width=2), showlegend=False
    ))
    
    # 4. Aree dei tre secondi (Pitturati) e Lunette
    paint_x_r = [14, 14 - 5.8, 14 - 5.8, 14, 14]
    paint_y_r = [-2.45, -2.45, 2.45, 2.45, -2.45]
    court_traces.append(go.Scatter3d(x=paint_x_r, y=paint_y_r, z=[0]*5, mode='lines', line=dict(color='white', width=2), showlegend=False))
    
    theta_ft = np.linspace(np.pi/2, 3*np.pi/2, 50)
    ft_arc_x_r = (14 - 5.8) + 1.8 * np.cos(theta_ft)
    ft_arc_y_r = 1.8 * np.sin(theta_ft)
    court_traces.append(go.Scatter3d(x=ft_arc_x_r, y=ft_arc_y_r, z=[0]*len(ft_arc_x_r), mode='lines', line=dict(color='white', width=2), showlegend=False))

    paint_x_l = [-14, -14 + 5.8, -14 + 5.8, -14, -14]
    paint_y_l = [-2.45, -2.45, 2.45, 2.45, -2.45]
    court_traces.append(go.Scatter3d(x=paint_x_l, y=paint_y_l, z=[0]*5, mode='lines', line=dict(color='white', width=2), showlegend=False))
    
    ft_arc_x_l = (-14 + 5.8) - 1.8 * np.cos(theta_ft)
    ft_arc_y_l = 1.8 * np.sin(theta_ft)
    court_traces.append(go.Scatter3d(x=ft_arc_x_l, y=ft_arc_y_l, z=[0]*len(ft_arc_x_l), mode='lines', line=dict(color='white', width=2), showlegend=False))

    # 5. Archi da 3 punti FIBA
    basket_x_r = 12.425
    y_3p = np.linspace(-6.6, 6.6, 100)
    x_3p_r = basket_x_r - np.sqrt(np.maximum(0, 6.75**2 - y_3p**2))
    full_x_r = [14, 14] + x_3p_r.tolist() + [14, 14]
    full_y_r = [-7.5, -6.6] + y_3p.tolist() + [6.6, 7.5]
    court_traces.append(go.Scatter3d(
        x=full_x_r, y=full_y_r, z=[0]*len(full_x_r),
        mode='lines', line=dict(color='white', width=2), showlegend=False
    ))

    basket_x_l = -12.425
    x_3p_l = basket_x_l + np.sqrt(np.maximum(0, 6.75**2 - y_3p**2))
    full_x_l = [-14, -14] + x_3p_l.tolist() + [-14, -14]
    full_y_l = [-7.5, -6.6] + y_3p.tolist() + [6.6, 7.5]
    court_traces.append(go.Scatter3d(
        x=full_x_l, y=full_y_l, z=[0]*len(full_x_l),
        mode='lines', line=dict(color='white', width=2), showlegend=False
    ))

    # 6. Canestri 3D
    def add_basket_structure(baseline_x, is_right=True):
        board_x = baseline_x - 1.20 if is_right else baseline_x + 1.20
        board_z = [2.90, 3.95, 3.95, 2.90, 2.90]
        board_y = [-0.9, -0.9, 0.9, 0.9, -0.9]
        court_traces.append(go.Scatter3d(
            x=[board_x]*5, y=board_y, z=board_z,
            mode='lines', line=dict(color='silver', width=4), showlegend=False
        ))
        
        hoop_x_pos = baseline_x - 1.575 if is_right else baseline_x + 1.575
        theta_h = np.linspace(0, 2 * np.pi, 30)
        court_traces.append(go.Scatter3d(
            x=hoop_x_pos + 0.225 * np.cos(theta_h),
            y=0.225 * np.sin(theta_h),
            z=[3.05] * len(theta_h),
            mode='lines', line=dict(color='orange', width=3), showlegend=False
        ))

    add_basket_structure(baseline_x=14.0, is_right=True)
    add_basket_structure(baseline_x=-14.0, is_right=False)

    return court_traces

# ==========================================
# 4. ELABORAZIONE DATI E TRIANGOLAZIONE
# ==========================================
def process_pair(row, cam_src_key, cam_tgt_key, mtx_src, dist_src, P_src, mtx_tgt, dist_tgt, P_tgt, F, width, height, allowed_sources, epipolar_threshold=1000.0, reproj_threshold=500.0):
    source_src = row.get(f'source_{cam_src_key}', '')
    source_tgt = row.get(f'source_{cam_tgt_key}', '')
    
    if pd.isna(row.get(f'x_{cam_src_key}')) or pd.isna(row.get(f'x_{cam_tgt_key}')):
        return None
        
    if source_src not in allowed_sources or source_tgt not in allowed_sources:
        return None
        
    x_src = row[f'x_{cam_src_key}'] * width
    y_src = row[f'y_{cam_src_key}'] * height
    x_tgt = row[f'x_{cam_tgt_key}'] * width
    y_tgt = row[f'y_{cam_tgt_key}'] * height
    
    pts_src_arr = np.array([[[x_src, y_src]]], dtype=np.float32)
    pts_tgt_arr = np.array([[[x_tgt, y_tgt]]], dtype=np.float32)
    
    lines_tgt = cv2.computeCorrespondEpilines(pts_src_arr, 1, F)
    lines_tgt = lines_tgt[0][0]
    a, b, c = lines_tgt
    epi_distance = abs(a * x_tgt + b * y_tgt + c) / np.sqrt(a**2 + b**2)
    
    if epi_distance > epipolar_threshold:
        return None
        
    pt_src_undist = cv2.undistortPoints(pts_src_arr, mtx_src, dist_src, P=mtx_src)
    pt_tgt_undist = cv2.undistortPoints(pts_tgt_arr, mtx_tgt, dist_tgt, P=mtx_tgt)
    
    point_4d_hom = cv2.triangulatePoints(P_src, P_tgt, pt_src_undist, pt_tgt_undist)
    
    if point_4d_hom[3] != 0:
        X_mm = point_4d_hom[0][0] / point_4d_hom[3][0]
        Y_mm = point_4d_hom[1][0] / point_4d_hom[3][0]
        Z_mm = point_4d_hom[2][0] / point_4d_hom[3][0]
        
        pt_3d_hom = np.array([X_mm, Y_mm, Z_mm, 1.0])
        
        proj_src = P_src @ pt_3d_hom
        if proj_src[2] != 0:
            proj_src_2d = proj_src[:2] / proj_src[2]
            err_src = np.linalg.norm(proj_src_2d - np.array([x_src, y_src]))
        else:
            return None
            
        proj_tgt = P_tgt @ pt_3d_hom
        if proj_tgt[2] != 0:
            proj_tgt_2d = proj_tgt[:2] / proj_tgt[2]
            err_tgt = np.linalg.norm(proj_tgt_2d - np.array([x_tgt, y_tgt]))
        else:
            return None
            
        if err_src > reproj_threshold or err_tgt > reproj_threshold:
            return None
            
        X = float(X_mm) / 1000.0
        Y = float(Y_mm) / 1000.0
        Z = float(Z_mm) / 1000.0
        
        if not ((-16.0 <= X <= 16.0) and (-9.0 <= Y <= 9.0) and (0.0 <= Z <= 10.0)):
            return None
            
        return X, Y, Z
        
    return None

# ==========================================
# 5. FUNZIONE PRINCIPALE (MAIN)
# ==========================================
def main():
    file_cam2 = "../../2d_tracking/ball/ball_evaluation_data/eval_data_tracking_02/out2/predictions/predicted_tracking_data.txt"
    file_cam4 = "../../2d_tracking/ball/ball_evaluation_data/eval_data_tracking_02/out4/predictions/predicted_tracking_data.txt"
    file_cam13 = "../../2d_tracking/ball/ball_evaluation_data/eval_data_tracking_02/out13/predictions/predicted_tracking_data.txt"
    
    dir_gt_cam2 = "../../2d_tracking/ball/ball_evaluation_data/eval_data_tracking_02/out2/gt"
    dir_gt_cam4 = "../../2d_tracking/ball/ball_evaluation_data/eval_data_tracking_02/out4/gt"
    dir_gt_cam13 = "../../2d_tracking/ball/ball_evaluation_data/eval_data_tracking_02/out13/gt"
    
    files_gt_2 = glob.glob(os.path.join(dir_gt_cam2, "*.txt"))
    files_gt_4 = glob.glob(os.path.join(dir_gt_cam4, "*.txt"))
    files_gt_13 = glob.glob(os.path.join(dir_gt_cam13, "*.txt"))
    
    if not os.path.exists(file_cam2) or not os.path.exists(file_cam4) or not os.path.exists(file_cam13):
        print("Errore: Impossibile trovare i file di Prediction.")
        return

    col_names = ['frame_idx', 'x', 'y', 'w', 'h', 'conf', 'source']
    
    df2 = pd.read_csv(file_cam2, header=None, names=col_names)
    df4 = pd.read_csv(file_cam4, header=None, names=col_names)
    df13 = pd.read_csv(file_cam13, header=None, names=col_names)
    
    for df in [df2, df4, df13]:
        for col in ['x', 'y', 'w', 'h', 'conf']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df['source'] = df['source'].astype(str).str.strip()

    df_gt2, df_gt4, df_gt13 = None, None, None
    if files_gt_2 and files_gt_4 and files_gt_13:
        df_gt2 = pd.read_csv(files_gt_2[0], header=None, names=col_names)
        df_gt4 = pd.read_csv(files_gt_4[0], header=None, names=col_names)
        df_gt13 = pd.read_csv(files_gt_13[0], header=None, names=col_names)
        for df_g in [df_gt2, df_gt4, df_gt13]:
            for col in ['x', 'y', 'w', 'h', 'conf']:
                df_g[col] = pd.to_numeric(df_g[col], errors='coerce')
            df_g['source'] = df_g['source'].astype(str).str.strip()

    width, height = 3840, 2160 
    
    mtx2, dist2, P2 = load_projection_matrix(get_calib_path(2))
    mtx4, dist4, P4 = load_projection_matrix(get_calib_path(4))
    mtx13, dist13, P13 = load_projection_matrix(get_calib_path(13))
    
    F_13_4 = compute_fundamental_matrix(P13, P4)
    F_13_2 = compute_fundamental_matrix(P13, P2)
    
    # ------------------------------------------
    # ELABORAZIONE PREDICTIONS
    # ------------------------------------------
    merged_pred = pd.merge(df13, df4, on="frame_idx", suffixes=('_cam13', '_cam4'))
    merged_pred = pd.merge(merged_pred, df2, on="frame_idx", suffixes=('', '_cam2'))
    if 'source' in merged_pred.columns:
        merged_pred = merged_pred.rename(columns={'x': 'x_cam2', 'y': 'y_cam2', 'w': 'w_cam2', 'h': 'h_cam2', 'conf': 'conf_cam2', 'source': 'source_cam2'})
    
    strong_sources = ['yolo_corrected', 'yolo_init', 'offline_interpolated']
    
    frames_pred = []
    points_raw = []
    sources_pred = []
    
    for _, row in merged_pred.iterrows():
        if row['frame_idx'] == 'frame_idx' or pd.isna(row['frame_idx']):
            continue
        try:
            frame_idx = int(row['frame_idx'])
        except ValueError:
            continue
        
        res_13_4 = process_pair(row, 'cam13', 'cam4', mtx13, dist13, P13, mtx4, dist4, P4, F_13_4, width, height, strong_sources)
        res_13_2 = process_pair(row, 'cam13', 'cam2', mtx13, dist13, P13, mtx2, dist2, P2, F_13_2, width, height, strong_sources)
        
        valid_candidates = []
        if res_13_4 is not None:
            valid_candidates.append(('Cam13-Cam4', res_13_4, f"Cam13: {row['source_cam13']} | Cam4: {row['source_cam4']}"))
        if res_13_2 is not None:
            valid_candidates.append(('Cam13-Cam2', res_13_2, f"Cam13: {row['source_cam13']} | Cam2: {row['source_cam2']}"))
            
        if len(valid_candidates) > 0:
            pair_name, mean_point, src_desc = valid_candidates[0]
            frames_pred.append(frame_idx)
            points_raw.append(mean_point)
            sources_pred.append(f"[{pair_name}] {src_desc}")

    # ------------------------------------------
    # ELABORAZIONE GROUND TRUTH
    # ------------------------------------------
    frames_gt = []
    points_gt = []
    sources_gt = []
    
    if df_gt2 is not None and df_gt4 is not None and df_gt13 is not None:
        merged_gt = pd.merge(df_gt13, df_gt4, on="frame_idx", suffixes=('_cam13', '_cam4'))
        merged_gt = pd.merge(merged_gt, df_gt2, on="frame_idx", suffixes=('', '_cam2'))
        if 'source' in merged_gt.columns:
            merged_gt = merged_gt.rename(columns={'x': 'x_cam2', 'y': 'y_cam2', 'w': 'w_cam2', 'h': 'h_cam2', 'conf': 'conf_cam2', 'source': 'source_cam2'})
            
        for _, row in merged_gt.iterrows():
            if row['frame_idx'] == 'frame_idx' or pd.isna(row['frame_idx']):
                continue
            try:
                frame_idx = int(row['frame_idx'])
            except ValueError:
                continue
                
            valid_gt_candidates = []
            
            def test_gt_combination(allowed_list):
                res_13_4 = process_pair(row, 'cam13', 'cam4', mtx13, dist13, P13, mtx4, dist4, P4, F_13_4, width, height, allowed_list)
                res_13_2 = process_pair(row, 'cam13', 'cam2', mtx13, dist13, P13, mtx2, dist2, P2, F_13_2, width, height, allowed_list)
                
                cands = []
                if res_13_4 is not None:
                    cands.append(('GT Cam13-Cam4', res_13_4, f"Cam13: {row['source_cam13']} | Cam4: {row['source_cam4']}"))
                if res_13_2 is not None:
                    cands.append(('GT Cam13-Cam2', res_13_2, f"Cam13: {row['source_cam13']} | Cam2: {row['source_cam2']}"))
                return cands

            pure_candidates = test_gt_combination(['gt'])
            if len(pure_candidates) > 0:
                valid_gt_candidates.extend(pure_candidates)
            
            mix_candidates = test_gt_combination(['gt', 'interpolated', 'offline_interpolated'])
            for cand in mix_candidates:
                if not any(existing[0] == cand[0] and np.allclose(existing[1], cand[1]) for existing in valid_gt_candidates):
                    valid_gt_candidates.append(cand)
                
            if len(valid_gt_candidates) > 0:
                pair_name, gt_point, src_desc = valid_gt_candidates[0]
                frames_gt.append(frame_idx)
                points_gt.append(gt_point)
                sources_gt.append(f"[{pair_name}] {src_desc}")

    if len(points_raw) > 0:
        points_raw = np.array(points_raw)
        
        df_traj = pd.DataFrame({'frame_idx': frames_pred, 'X': points_raw[:, 0], 'Y': points_raw[:, 1], 'Z': points_raw[:, 2]})
        df_traj = df_traj.set_index('frame_idx').reindex(range(min(frames_pred), max(frames_pred) + 1))
        
        df_traj = df_traj.interpolate(method='linear', limit=5)
        df_traj = df_traj.dropna()
        
        window_length = 15
        polyorder = 3
        
        if len(df_traj) >= window_length:
            smoothed_x = savgol_filter(df_traj['X'], window_length, polyorder)
            smoothed_y = savgol_filter(df_traj['Y'], window_length, polyorder)
            smoothed_z = savgol_filter(df_traj['Z'], window_length, polyorder)
        else:
            smoothed_x, smoothed_y, smoothed_z = df_traj['X'].values, df_traj['Y'].values, df_traj['Z'].values

        fig = go.Figure()

        # 1. Parquet
        fig.add_trace(go.Mesh3d(
            x=[-14, 14, 14, -14], y=[-7.5, -7.5, 7.5, 7.5], z=[0, 0, 0, 0],
            color='rgb(210, 150, 90)', opacity=0.85, showlegend=False
        ))
        for trace in create_basketball_court_traces():
            fig.add_trace(trace)

        # 2. Ground Truth (Verde)
        if len(points_gt) > 0:
            points_gt = np.array(points_gt)
            fig.add_trace(go.Scatter3d(
                x=points_gt[:, 0], y=points_gt[:, 1], z=points_gt[:, 2],
                mode='lines+markers', marker=dict(size=4, color='lime'),
                line=dict(color='limegreen', width=4),
                text=[f"Frame: {f}<br>{s}" for f, s in zip(frames_gt, sources_gt)],
                hoverinfo='text',
                name='Ground Truth (GT + Interp)',
                showlegend=True
            ))

        # 3. Traccia Smussata / Filtrata (Savitzky-Golay)
        fig.add_trace(go.Scatter3d(
            x=smoothed_x, y=smoothed_y, z=smoothed_z,
            mode='lines+markers', marker=dict(size=4, color='cyan'),
            line=dict(color='deepskyblue', width=4),
            text=[f"Frame: {f}<br>{s}" for f, s in zip(df_traj.index, sources_pred[:len(df_traj)])],
            hoverinfo='text',
            name='Filtered (Savitzky-Golay)',
            showlegend=True
        ))

        # 4. Pallino di simulazione iniziale (Colore Arancione e Dimensioni Corrette)
        fig.add_trace(go.Scatter3d(
            x=[smoothed_x[0]], y=[smoothed_y[0]], z=[smoothed_z[0]],
            mode='markers', marker=dict(size=BALL_SIZE, color='orange', symbol='circle'),
            name='Simulazione Palla',
            showlegend=True
        ))

        # Creazione dei frame di animazione impostati a 25 fps
        frames = []
        for i in range(len(smoothed_x)):
            frames.append(go.Frame(
                data=[
                    go.Scatter3d(
                        x=[smoothed_x[i]], y=[smoothed_y[i]], z=[smoothed_z[i]],
                        mode='markers', marker=dict(size=BALL_SIZE, color='orange', symbol='circle')
                    )
                ],
                name=f"frame_{i}"
            ))
        fig.frames = frames

        # Indici delle tracce per la visibilità dei pulsanti
        num_court_traces = len(fig.data) - 3
        vis_pred_only = [True] * num_court_traces + [False, True, True]
        vis_gt_only = [True] * num_court_traces + [True, False, False]
        vis_both = [True] * num_court_traces + [True, True, True]
        vis_none = [True] * num_court_traces + [False, False, False]

        # Configurazione Layout e Pulsanti
        fig.update_layout(
            title="Confronto 3D - Palla da Basket Ufficiale a 25 fps",
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    x=0.1, y=1.12,
                    showactive=True,
                    buttons=[
                        dict(label="Entrambe", method="update", args=[{"visible": vis_both}, {"title": "Entrambe le Tracce Visibili"}]),
                        dict(label="Solo Predictions", method="update", args=[{"visible": vis_pred_only}, {"title": "Visualizzazione: Solo Predictions (Filtered)"}]),
                        dict(label="Solo Ground Truth", method="update", args=[{"visible": vis_gt_only}, {"title": "Visualizzazione: Solo Ground Truth (GT + Interp)"}]),
                        dict(label="Nascondi Traiettorie", method="update", args=[{"visible": vis_none}, {"title": "Visualizzazione: Solo Campo"}])
                    ]
                ),
                dict(
                    type="buttons",
                    direction="left",
                    x=0.6, y=1.12,
                    showactive=False,
                    buttons=[
                        dict(
                            label="▶ Simula a 25 fps",
                            method="animate",
                            args=[
                                None,
                                dict(
                                    frame=dict(duration=FRAME_DURATION_MS, redraw=True),
                                    fromcurrent=True,
                                    transition=dict(duration=0),
                                    mode="immediate"
                                )
                            ]
                        ),
                        dict(
                            label="⏸ Pausa",
                            method="animate",
                            args=[
                                [None],
                                dict(
                                    frame=dict(duration=0, redraw=False),
                                    mode="immediate",
                                    transition=dict(duration=0)
                                )
                            ]
                        )
                    ]
                )
            ],
            scene=dict(
                xaxis_title='Asse X (Metri)', yaxis_title='Asse Y (Metri)', zaxis_title='Altezza Z (Metri)',
                aspectmode='data',
                xaxis=dict(range=[-16, 16], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
                yaxis=dict(range=[-9, 9], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
                zaxis=dict(range=[0, 8], backgroundcolor="rgb(20, 25, 35)", gridcolor="gray"),
                camera=dict(eye=dict(x=1.2, y=-1.8, z=0.8))
            ),
            width=1920, height=1080,
            paper_bgcolor="rgb(15, 15, 15)", font=dict(color="white")
        )

        output_html = "confronto_3d_filtrato.html"
        
        # Salvataggio con auto_play=False per bloccare l'autoplay iniziale
        pyo.plot(fig, filename=output_html, auto_play=False, auto_open=False)
        print(f"Grafico interattivo con simulazione a 25 fps salvato in: {output_html}")
        
        import webbrowser
        url = 'file://' + os.path.abspath(output_html)
        print(f"Provo ad aprire il browser all'indirizzo: {url}")
        webbrowser.open(url)
    else:
        print("ATTENZIONE: Nessun punto ha superato i filtri. La lista points_raw è vuota!")

if __name__ == "__main__":
    main()