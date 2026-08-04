import os
import numpy as np
import plotly.graph_objects as go
import plotly.offline as pyo
import webbrowser

class SceneRenderer:
    def __init__(self, visualizer):
        self.visualizer = visualizer

    def build_vertical_box(self, center_xyz, width=0.55, depth=0.45, height=1.8):
        cx, cy, cz = center_xyz
        x0, x1 = cx - width / 2.0, cx + width / 2.0
        y0, y1 = cy - depth / 2.0, cy + depth / 2.0
        z0 = 0.0
        z1 = max(z0 + height, cz + height)

        corners = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ], dtype=np.float32)

        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]

        all_x, all_y, all_z = [], [], []
        for a, b in edges:
            all_x.extend([corners[a, 0], corners[b, 0], None])
            all_y.extend([corners[a, 1], corners[b, 1], None])
            all_z.extend([corners[a, 2], corners[b, 2], None])

        return np.asarray(all_x), np.asarray(all_y), np.asarray(all_z)

    def render_players_scene(self, frame_player_boxes, output_html="players_3d_tracking.html", frame_duration_ms=40, no_display=False):
        court_traces = self.visualizer.create_basketball_court_traces()
        
        # Mesh del pavimento del campo
        mesh_trace = go.Mesh3d(
            x=[-14, 14, 14, -14], y=[-7.5, -7.5, 7.5, 7.5], z=[0, 0, 0, 0],
            color="rgb(210, 150, 90)", opacity=0.85, showlegend=False,
        )

        colors = [
            "#4dd0e1", "#ffb74d", "#81c784", "#f06292",
            "#ba68c8", "#ffd54f", "#64b5f6", "#a5d6a7",
            "#ef5350", "#90caf9", "#ffcc80", "#ce93d8",
        ]

        # Funzione di supporto per generare le tracce dei 12 slot (marker + box 3D) per un determinato frame o stato iniziale
        def generate_player_traces(current_boxes_for_frame):
            traces = []
            for i in range(12):
                color = colors[i % len(colors)]
                player = next((c for c in current_boxes_for_frame if c["id"] == f"slot_{i}"), None)
                
                if player is None:
                    # Traccia vuota/invisibile se lo slot non è attivo in questo frame
                    traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", marker=dict(color=color), visible=False, hoverinfo="none"))
                    traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", line=dict(color=color), visible=False, hoverinfo="none"))
                else:
                    box_x, box_y, box_z = self.build_vertical_box(player["xyz"], width=0.5, depth=0.5, height=1.8)
                    cam_info_list = [f"{cam} (ID: {tid})" for cam, tid in player["cam_details"].items()]
                    cams_str = "<br>".join(cam_info_list)
                    fallback_note = "<br><span style='color:orange;'>⚠️ Solo Omografia (1 vista)</span>" if len(player["cam_details"]) == 1 else ""
                    hover_text = f"<b>Slot:</b> {player['slot_id']}<br><b>Telecamere e ID:</b><br>{cams_str}{fallback_note}"
                    
                    traces.append(go.Scatter3d(
                        x=[player["xyz"][0]], y=[player["xyz"][1]], z=[player["xyz"][2]],
                        mode="markers", 
                        marker=dict(size=8, color=color, symbol="circle"),
                        showlegend=False, 
                        text=[hover_text], 
                        hoverinfo="text",
                        visible=True,
                    ))
                    traces.append(go.Scatter3d(
                        x=box_x, y=box_y, z=box_z, 
                        mode="lines",
                        line=dict(color=color, width=4), 
                        showlegend=False, 
                        hoverinfo="skip",
                        visible=True,
                    ))
            return traces

        # Ordine fisso e coerente: [Mesh pavimento] + [Tracce campo] + [Tracce dei 12 giocatori]
        sorted_frame_keys = sorted(frame_player_boxes.keys())
        initial_boxes = frame_player_boxes[sorted_frame_keys[0]] if sorted_frame_keys else []
        
        initial_player_traces = generate_player_traces(initial_boxes)
        initial_data = [mesh_trace] + court_traces + initial_player_traces

        fig = go.Figure(data=initial_data)
        frames = []

        for frame_idx in sorted_frame_keys:
            frame_boxes = frame_player_boxes[frame_idx]
            current_player_traces = generate_player_traces(frame_boxes)
            
            # Mantiene esattamente la stessa sequenza strutturale anche nei singoli frame
            frame_data = [mesh_trace] + court_traces + current_player_traces
            
            frames.append(go.Frame(
                data=frame_data, 
                name=f"frame_{frame_idx}",
                layout=dict(title=dict(text=f"Player 3D tracking - Frame: {frame_idx}"))
            ))

        if frames:
            fig.frames = frames

        fig.update_layout(
            title="Player 3D tracking - Frame: Iniziale",
            scene=dict(
                xaxis_title="Asse X (m)", yaxis_title="Asse Y (m)", zaxis_title="Altezza Z (m)",
                aspectmode="manual", aspectratio=dict(x=1.6, y=1.0, z=0.4),
                xaxis=dict(range=[-20, 20], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
                yaxis=dict(range=[-12, 12], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
                zaxis=dict(range=[0, 8], backgroundcolor="rgb(20, 25, 35)", gridcolor="gray"),
                camera=dict(eye=dict(x=1.2, y=-1.8, z=0.8)),
            ),
            width=1800, height=1000, paper_bgcolor="rgb(15, 15, 15)", font=dict(color="white"),
            updatemenus=[
                dict(
                    type="buttons", direction="left", x=0.6, y=1.12, showactive=False,
                    buttons=[
                        dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=frame_duration_ms, redraw=True), fromcurrent=False, transition=dict(duration=0), mode="immediate")]),
                        dict(label="⏸ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
                    ],
                )
            ],
        )

        pyo.plot(fig, filename=output_html, auto_open=False)
        if not no_display:
            webbrowser.open(f"file://{os.path.abspath(output_html)}")
        print(f"Visualizzazione salvata in: {output_html}")