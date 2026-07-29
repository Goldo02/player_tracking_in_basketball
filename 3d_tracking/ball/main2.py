import os
import json
import numpy as np
import pandas as pd
import cv2

import plotly.graph_objects as go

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

def create_basketball_court_traces():
    """Genera le tracce Plotly per disegnare le linee del campo da basket (Standard FIBA: 28x15 metri)"""
    court_traces = []
    
    # 1. Perimetro del campo (28m x 15m, centrato in 0,0)
    # X va da -14 a 14, Y va da -7.5 a 7.5
    outer_x = [-14, 14, 14, -14, -14]
    outer_y = [-7.5, -7.5, 7.5, 7.5, -7.5]
    outer_z = [0, 0, 0, 0, 0]
    
    court_traces.append(go.Scatter3d(
        x=outer_x, y=outer_y, z=outer_z,
        mode='lines',
        line=dict(color='white', width=3),
        name='Perimetro Campo'
    ))
    
    # 2. Linea di metà campo
    court_traces.append(go.Scatter3d(
        x=[0, 0], y=[-7.5, 7.5], z=[0, 0],
        mode='lines',
        line=dict(color='white', width=3),
        name='Metà Campo'
    ))
    
    # 3. Cerchio centrale (Raggio 1.8m)
    theta = np.linspace(0, 2 * np.pi, 50)
    circle_x = 1.8 * np.cos(theta)
    circle_y = 1.8 * np.sin(theta)
    circle_z = np.zeros_like(circle_x)
    
    court_traces.append(go.Scatter3d(
        x=circle_x, y=circle_y, z=circle_z,
        mode='lines',
        line=dict(color='white', width=2),
        name='Cerchio Centrale'
    ))
    
    # 4. Aree dei tre secondi (Rettangoli di circa 5.8m x 4.9m alle estremità)
    # Canestro lato destro (X = 14) e sinistro (X = -14)
    # Area destra
    paint_x_r = [14, 14 - 5.8, 14 - 5.8, 14, 14]
    paint_y_r = [-2.45, -2.45, 2.45, 2.45, -2.45]
    paint_z_r = [0, 0, 0, 0, 0]
    court_traces.append(go.Scatter3d(x=paint_x_r, y=paint_y_r, z=paint_z_r, mode='lines', line=dict(color='white', width=2), showlegend=False))
    
    # Area sinistra
    paint_x_l = [-14, -14 + 5.8, -14 + 5.8, -14, -14]
    paint_y_l = [-2.45, -2.45, 2.45, 2.45, -2.45]
    paint_z_l = [0, 0, 0, 0, 0]
    court_traces.append(go.Scatter3d(x=paint_x_l, y=paint_y_l, z=paint_z_l, mode='lines', line=dict(color='white', width=2), showlegend=False))
    
    return court_traces

def main():
    file_cam4 = "../../2d_tracking/ball/ball_evaluation_data/eval_data_tracking_02/out4/predictions/predicted_tracking_data.txt"
    file_cam13 = "../../2d_tracking/ball/ball_evaluation_data/eval_data_tracking_02/out13/predictions/predicted_tracking_data.txt"
    
    if not os.path.exists(file_cam4) or not os.path.exists(file_cam13):
        print("Errore: Impossibile trovare i file di Prediction.")
        return
        
    col_names = ['frame_idx', 'x', 'y', 'w', 'h', 'conf', 'source']
    df4 = pd.read_csv(file_cam4, header=None, names=col_names)
    df13 = pd.read_csv(file_cam13, header=None, names=col_names)
    
    for col in ['x', 'y', 'w', 'h', 'conf']:
        df4[col] = pd.to_numeric(df4[col], errors='coerce')
        df13[col] = pd.to_numeric(df13[col], errors='coerce')
        
    df4['source'] = df4['source'].astype(str).str.strip()
    df13['source'] = df13['source'].astype(str).str.strip()
    
    width, height = 3840, 2160 
    
    calib_path_4 = os.path.join("../../camera_data", "cam_4", "calib", "camera_calib_real.json")
    if not os.path.exists(calib_path_4):
        calib_path_4 = os.path.join("../../camera_data", "cam_4", "calib", "camera_calib.json")
        
    calib_path_13 = os.path.join("../../camera_data", "cam_13", "calib", "camera_calib_real.json")
    if not os.path.exists(calib_path_13):
        calib_path_13 = os.path.join("../../camera_data", "cam_13", "calib", "camera_calib.json")

    mtx4, dist4, P4 = load_projection_matrix(calib_path_4)
    mtx13, dist13, P13 = load_projection_matrix(calib_path_13)
    
    points_pred = []
    frames_list = []
    sources_list = []
    
    merged = pd.merge(df4, df13, on="frame_idx", suffixes=('_cam4', '_cam13'))
    valid_sources = ['yolo_corrected', 'yolo_init']
    
    for index, row in merged.iterrows():
        source4 = row['source_cam4']
        source13 = row['source_cam13']
        
        if source4 in valid_sources and source13 in valid_sources:
            x4 = row['x_cam4'] * width
            y4 = row['y_cam4'] * height
            x13 = row['x_cam13'] * width
            y13 = row['y_cam13'] * height
            
            pt4 = np.array([[[x4, y4]]], dtype=np.float32)
            pt13 = np.array([[[x13, y13]]], dtype=np.float32)
            
            pt4_undist = cv2.undistortPoints(pt4, mtx4, dist4, P=mtx4)
            pt13_undist = cv2.undistortPoints(pt13, mtx13, dist13, P=mtx13)
            
            point_4d_hom = cv2.triangulatePoints(P4, P13, pt4_undist, pt13_undist)
            
            if point_4d_hom[3] != 0:
                X = float(point_4d_hom[0][0] / point_4d_hom[3][0]) / 1000.0
                Y = float(point_4d_hom[1][0] / point_4d_hom[3][0]) / 1000.0
                Z = float(point_4d_hom[2][0] / point_4d_hom[3][0]) / 1000.0
                
                points_pred.append([X, Y, Z])
                frames_list.append(int(row['frame_idx']))
                sources_list.append(f"Cam4: {source4} | Cam13: {source13}")

    points_pred = np.array(points_pred)
    
    if len(points_pred) > 0:
        fig = go.Figure()

        # 1. Aggiungiamo il pavimento in legno del campo (28x15 metri)
        fig.add_trace(go.Mesh3d(
            x=[-14, 14, 14, -14],
            y=[-7.5, -7.5, 7.5, 7.5],
            z=[0, 0, 0, 0],
            color='rgb(210, 150, 90)', # Tonalità parquet scuro
            opacity=0.85,
            name='Parquet Campo'
        ))

        # 2. Aggiungiamo le linee bianche del campo da basket
        for trace in create_basketball_court_traces():
            fig.add_trace(trace)

        # 3. Aggiungiamo la traiettoria della palla sopra il campo
        fig.add_trace(go.Scatter3d(
            x=points_pred[:, 0],
            y=points_pred[:, 1],
            z=points_pred[:, 2],
            mode='lines+markers',
            marker=dict(size=5, color='cyan'),
            line=dict(color='deepskyblue', width=5),
            text=[f"Frame: {f}<br>{s}" for f, s in zip(frames_list, sources_list)],
            name='Traiettoria Palla'
        ))

        # Impostazioni estetiche stile palazzetto sportivo
        fig.update_layout(
            title="Simulazione 3D - Traiettoria sul Campo da Basket Reale",
            scene=dict(
                xaxis_title='Asse X (Metri)',
                yaxis_title='Asse Y (Metri)',
                zaxis_title='Altezza Z (Metri)',
                xaxis=dict(range=[-16, 16], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
                yaxis=dict(range=[-9, 9], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
                zaxis=dict(range=[0, 8], backgroundcolor="rgb(20, 25, 35)", gridcolor="gray"),
                camera=dict(
                    eye=dict(x=1.2, y=-1.8, z=0.8) # Visuale prospettica d'insieme
                )
            ),
            width=1200,
            height=900,
            paper_bgcolor="rgb(15, 15, 15)",
            font=dict(color="white")
        )

        output_html = "campo_basket_3d_reale.html"
        fig.write_html(output_html)
        print(f"Grafico 3D con campo da basket reale salvato in: {output_html}")
        
        import webbrowser
        webbrowser.open('file://' + os.path.abspath(output_html))
        
    else:
        print("Attenzione: Nessun punto valido trovato.")

if __name__ == "__main__":
    main()