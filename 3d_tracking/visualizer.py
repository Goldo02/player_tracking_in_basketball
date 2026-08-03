import os
import json
import glob
import numpy as np
import pandas as pd
import cv2
import plotly.graph_objects as go
import plotly.offline as pyo
from scipy.signal import savgol_filter

WIDTH, HEIGHT = 3840, 2160
FPS = 25
FRAME_DURATION_MS = int(1000 / FPS)
BALL_SIZE = 3

class Visualizer:
    def __init__(self):
        pass

    def create_basketball_court_traces(self):
        court_traces = []
        outer_x = [-14, 14, 14, -14, -14]
        outer_y = [-7.5, -7.5, 7.5, 7.5, -7.5]
        outer_z = [0, 0, 0, 0, 0]
        court_traces.append(go.Scatter3d(
            x=outer_x, y=outer_y, z=outer_z,
            mode='lines', line=dict(color='white', width=3), showlegend=False
        ))
        
        court_traces.append(go.Scatter3d(
            x=[0, 0], y=[-7.5, 7.5], z=[0, 0],
            mode='lines', line=dict(color='white', width=3), showlegend=False
        ))
        
        theta = np.linspace(0, 2 * np.pi, 100)
        circle_x = 1.8 * np.cos(theta)
        circle_y = 1.8 * np.sin(theta)
        circle_z = np.zeros_like(circle_x)
        court_traces.append(go.Scatter3d(
            x=circle_x, y=circle_y, z=circle_z,
            mode='lines', line=dict(color='white', width=2), showlegend=False
        ))
        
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

    def plot_both_trajectories(self, gt_data, pred_data, output_html="comparison_gt_vs_predictions_3d.html"):
        fig = go.Figure()

        fig.add_trace(go.Mesh3d(
            x=[-14, 14, 14, -14], y=[-7.5, -7.5, 7.5, 7.5], z=[0, 0, 0, 0],
            color='rgb(210, 150, 90)', opacity=0.85, showlegend=False
        ))
        for trace in self.create_basketball_court_traces():
            fig.add_trace(trace)

        if gt_data is not None:
            gx, gy, gz, gdf, gsrc = gt_data
            fig.add_trace(go.Scatter3d(
                x=gx, y=gy, z=gz,
                mode='lines+markers', marker=dict(size=4, color='lime'),
                line=dict(color='limegreen', width=4),
                text=[f"Frame: {f}<br>{s}" for f, s in zip(gdf.index, gsrc[:len(gdf)])],
                hoverinfo='text', name='Ground Truth (Filtered + Field)', showlegend=True
            ))
            fig.add_trace(go.Scatter3d(
                x=[gx[0]], y=[gy[0]], z=[gz[0]],
                mode='markers', marker=dict(size=BALL_SIZE, color='lime', symbol='circle'),
                name='Palla GT (Animata)', showlegend=True
            ))

        if pred_data is not None:
            px, py, pz, pdf, psrc = pred_data
            fig.add_trace(go.Scatter3d(
                x=px, y=py, z=pz,
                mode='lines+markers', marker=dict(size=4, color='cyan'),
                line=dict(color='deepskyblue', width=4),
                text=[f"Frame: {f}<br>{s}" for f, s in zip(pdf.index, psrc[:len(pdf)])],
                hoverinfo='text', name='Predictions (Filtered + Field)', showlegend=True
            ))
            fig.add_trace(go.Scatter3d(
                x=[px[0]], y=[py[0]], z=[pz[0]],
                mode='markers', marker=dict(size=BALL_SIZE, color='orange', symbol='circle'),
                name='Palla Predetta (Animata)', showlegend=True
            ))

        max_len = 0
        if gt_data is not None: max_len = max(max_len, len(gt_data[0]))
        if pred_data is not None: max_len = max(max_len, len(pred_data[0]))

        frames = []
        for i in range(max_len):
            frame_data = []
            if gt_data is not None:
                gx, gy, gz = gt_data[0], gt_data[1], gt_data[2]
                curr_gx = [gx[i] if i < len(gx) else gx[-1]]
                curr_gy = [gy[i] if i < len(gy) else gy[-1]]
                curr_gz = [gz[i] if i < len(gz) else gz[-1]]
                frame_data.append(go.Scatter3d(x=curr_gx, y=curr_gy, z=curr_gz, mode='markers', marker=dict(size=BALL_SIZE, color='lime', symbol='circle')))
            
            if pred_data is not None:
                px, py, pz = pred_data[0], pred_data[1], pred_data[2]
                curr_px = [px[i] if i < len(px) else px[-1]]
                curr_py = [py[i] if i < len(py) else py[-1]]
                curr_pz = [pz[i] if i < len(pz) else pz[-1]]
                frame_data.append(go.Scatter3d(x=curr_px, y=curr_py, z=curr_pz, mode='markers', marker=dict(size=BALL_SIZE, color='orange', symbol='circle')))

            frames.append(go.Frame(data=frame_data, name=f"frame_{i}"))

        fig.frames = frames

        fig.update_layout(
            title="Confronto 3D: GT vs Predictions (con Field Filter e Epipolare Integrati)",
            updatemenus=[
                dict(
                    type="buttons", direction="left", x=0.6, y=1.12, showactive=False,
                    buttons=[
                        dict(label="▶ Simula a 25 fps", method="animate", args=[None, dict(frame=dict(duration=FRAME_DURATION_MS, redraw=True), fromcurrent=True, transition=dict(duration=0), mode="immediate")]),
                        dict(label="⏸ Pausa", method="animate", args=[[[None]], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
                    ]
                )
            ],
            scene=dict(
                xaxis_title='Asse X (Metri)', yaxis_title='Asse Y (Metri)', zaxis_title='Altezza Z (Metri)',
                aspectmode='manual', aspectratio=dict(x=1.6, y=1.0, z=0.5),
                xaxis=dict(range=[-16, 16], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
                yaxis=dict(range=[-9, 9], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
                zaxis=dict(range=[0, 8], backgroundcolor="rgb(20, 25, 35)", gridcolor="gray"),
                camera=dict(eye=dict(x=1.2, y=-1.8, z=0.8))
            ),
            width=1920, height=1080, paper_bgcolor="rgb(15, 15, 15)", font=dict(color="white")
        )

        pyo.plot(fig, filename=output_html, auto_play=False, auto_open=False)
        print(f"Grafico salvato in: {output_html}")
        
        import webbrowser
        url = 'file://' + os.path.abspath(output_html)
        webbrowser.open(url)