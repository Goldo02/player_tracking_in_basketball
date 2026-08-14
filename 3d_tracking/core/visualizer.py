from __future__ import annotations

import os
import webbrowser

import numpy as np
import plotly.graph_objects as go
import plotly.offline as pyo

FPS = 25
FRAME_DURATION_MS = int(1000 / FPS)
BALL_SIZE = 3


class Visualizer:
    """Shared Plotly rendering helpers for court, ball, and player 3D scenes."""

    def create_basketball_court_traces(self) -> list[go.Scatter3d]:
        court_traces: list[go.Scatter3d] = []
        outer_x = [-14, 14, 14, -14, -14]
        outer_y = [-7.5, -7.5, 7.5, 7.5, -7.5]
        court_traces.append(go.Scatter3d(x=outer_x, y=outer_y, z=[0] * 5, mode="lines", line=dict(color="white", width=3), showlegend=False))
        court_traces.append(go.Scatter3d(x=[0, 0], y=[-7.5, 7.5], z=[0, 0], mode="lines", line=dict(color="white", width=3), showlegend=False))

        theta = np.linspace(0, 2 * np.pi, 100)
        court_traces.append(go.Scatter3d(x=1.8 * np.cos(theta), y=1.8 * np.sin(theta), z=np.zeros_like(theta), mode="lines", line=dict(color="white", width=2), showlegend=False))

        for side in (-1, 1):
            baseline = 14 * side
            paint_x = [baseline, baseline - side * 5.8, baseline - side * 5.8, baseline, baseline]
            paint_y = [-2.45, -2.45, 2.45, 2.45, -2.45]
            court_traces.append(go.Scatter3d(x=paint_x, y=paint_y, z=[0] * 5, mode="lines", line=dict(color="white", width=2), showlegend=False))

            theta_ft = np.linspace(np.pi / 2, 3 * np.pi / 2, 50)
            arc_x = (baseline - side * 5.8) + side * 1.8 * np.cos(theta_ft)
            arc_y = 1.8 * np.sin(theta_ft)
            court_traces.append(go.Scatter3d(x=arc_x, y=arc_y, z=[0] * len(arc_x), mode="lines", line=dict(color="white", width=2), showlegend=False))

            basket_x = 12.425 * side
            y_3p = np.linspace(-6.6, 6.6, 100)
            x_3p = basket_x - side * np.sqrt(np.maximum(0, 6.75**2 - y_3p**2))
            full_x = [baseline, baseline] + x_3p.tolist() + [baseline, baseline]
            full_y = [-7.5, -6.6] + y_3p.tolist() + [6.6, 7.5]
            court_traces.append(go.Scatter3d(x=full_x, y=full_y, z=[0] * len(full_x), mode="lines", line=dict(color="white", width=2), showlegend=False))

            board_x = baseline - side * 1.20
            court_traces.append(go.Scatter3d(x=[board_x] * 5, y=[-0.9, -0.9, 0.9, 0.9, -0.9], z=[2.90, 3.95, 3.95, 2.90, 2.90], mode="lines", line=dict(color="silver", width=4), showlegend=False))

            hoop_x = baseline - side * 1.575
            theta_h = np.linspace(0, 2 * np.pi, 30)
            court_traces.append(go.Scatter3d(x=hoop_x + 0.225 * np.cos(theta_h), y=0.225 * np.sin(theta_h), z=[3.05] * len(theta_h), mode="lines", line=dict(color="orange", width=3), showlegend=False))

        return court_traces

    def court_floor_mesh(self) -> go.Mesh3d:
        """Return the shared basketball court floor mesh."""
        return go.Mesh3d(
            x=[-14, 14, 14, -14],
            y=[-7.5, -7.5, 7.5, 7.5],
            z=[0, 0, 0, 0],
            color="rgb(210, 150, 90)",
            opacity=0.85,
            showlegend=False,
        )

    def plot_both_trajectories(self, gt_data, pred_data, output_html: str = "comparison_gt_vs_predictions_3d.html", no_display: bool = False) -> None:
        """Render animated ground-truth and predicted ball trajectories."""
        fig = go.Figure()
        fig.add_trace(self.court_floor_mesh())
        for trace in self.create_basketball_court_traces():
            fig.add_trace(trace)

        self._add_trajectory(fig, gt_data, "Ground Truth (Filtered + Field)", "lime", "limegreen", "Palla GT (Animata)")
        self._add_trajectory(fig, pred_data, "Predictions (Filtered + Field)", "cyan", "deepskyblue", "Palla Predetta (Animata)", animated_marker_color="orange")

        max_len = max((len(data[0]) for data in (gt_data, pred_data) if data is not None), default=0)
        fig.frames = self._trajectory_frames(gt_data, pred_data, max_len)
        fig.update_layout(
            title="Confronto 3D: GT vs Predictions",
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    x=0.6,
                    y=1.12,
                    showactive=False,
                    buttons=[
                        dict(label="Play 25 fps", method="animate", args=[None, dict(frame=dict(duration=FRAME_DURATION_MS, redraw=True), fromcurrent=True, transition=dict(duration=0), mode="immediate")]),
                        dict(label="Pause", method="animate", args=[[[None]], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))]),
                    ],
                )
            ],
            scene=self.default_scene(),
            width=1920,
            height=1080,
            paper_bgcolor="rgb(15, 15, 15)",
            font=dict(color="white"),
        )
        pyo.plot(fig, filename=output_html, auto_play=False, auto_open=False)
        if not no_display:
            webbrowser.open("file://" + os.path.abspath(output_html))
        print(f"Grafico salvato in: {output_html}")

    @staticmethod
    def default_scene(x_range: list[float] | None = None, y_range: list[float] | None = None, z_range: list[float] | None = None) -> dict:
        """Return the shared 3D scene layout."""
        return dict(
            xaxis_title="Asse X (Metri)",
            yaxis_title="Asse Y (Metri)",
            zaxis_title="Altezza Z (Metri)",
            aspectmode="manual",
            aspectratio=dict(x=1.6, y=1.0, z=0.5),
            xaxis=dict(range=x_range or [-16, 16], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
            yaxis=dict(range=y_range or [-9, 9], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
            zaxis=dict(range=z_range or [0, 8], backgroundcolor="rgb(20, 25, 35)", gridcolor="gray"),
            camera=dict(eye=dict(x=1.2, y=-1.8, z=0.8)),
        )

    @staticmethod
    def _add_trajectory(
        fig: go.Figure,
        data,
        name: str,
        marker_color: str,
        line_color: str,
        animated_name: str,
        marker_size: int = BALL_SIZE,
        animated_marker_color: str | None = None,
    ) -> None:
        if data is None:
            return
        x, y, z, df, sources = data
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines+markers", marker=dict(size=4, color=marker_color), line=dict(color=line_color, width=4), text=[f"Frame: {f}<br>{s}" for f, s in zip(df.index, sources[: len(df)])], hoverinfo="text", name=name, showlegend=True))
        fig.add_trace(go.Scatter3d(x=[x[0]], y=[y[0]], z=[z[0]], mode="markers", marker=dict(size=marker_size, color=animated_marker_color or marker_color, symbol="circle"), name=animated_name, showlegend=True))

    @staticmethod
    def _trajectory_frames(gt_data, pred_data, max_len: int) -> list[go.Frame]:
        frames: list[go.Frame] = []
        for index in range(max_len):
            frame_data = []
            for data, color in ((gt_data, "lime"), (pred_data, "orange")):
                if data is None:
                    continue
                x, y, z = data[0], data[1], data[2]
                safe_index = min(index, len(x) - 1)
                frame_data.append(go.Scatter3d(x=[x[safe_index]], y=[y[safe_index]], z=[z[safe_index]], mode="markers", marker=dict(size=BALL_SIZE, color=color, symbol="circle")))
            frames.append(go.Frame(data=frame_data, name=f"frame_{index}"))
        return frames
