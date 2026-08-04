import os
import sys
import json
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import plotly.graph_objects as go
import plotly.offline as pyo
from scipy.optimize import linear_sum_assignment

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
os.chdir(SCRIPT_DIR)

sys.path.append(str(PROJECT_ROOT / "3d_tracking"))
sys.path.append(str(PROJECT_ROOT / "2d_tracking"))
sys.path.append(str(PROJECT_ROOT / "2d_tracking" / "players"))

from visualizer import Visualizer
from utils import BoundingBoxDetection


CAM_PAIRS = [
    ("out13", "out2"),
    ("out13", "out4"),
    ("out2", "out4"),
]
FPS = 25
FRAME_DURATION_MS = int(1000 / FPS)


def load_predictions(path: str):
    """Carica i file MOTChallenge: frame_idx, track_id, x, y, w, h, conf, -1, -1, -1."""
    by_frame = defaultdict(dict)
    if not os.path.exists(path):
        raise FileNotFoundError(f"File non trovato: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                continue
            try:
                frame_idx = int(float(parts[0]))
                track_id = int(float(parts[1]))
                x = float(parts[2])
                y = float(parts[3])
                w = float(parts[4])
                h = float(parts[5])
                conf = float(parts[6])
            except ValueError:
                continue

            if conf <= 0:
                continue

            court_pos = None
            if len(parts) >= 9:
                try:
                    court_x = float(parts[7])
                    court_y = float(parts[8])
                    if np.isfinite(court_x) and np.isfinite(court_y):
                        if court_x != -1.0 or court_y != -1.0:
                            court_pos = np.asarray([court_x, court_y], dtype=np.float32)
                except (TypeError, ValueError):
                    court_pos = None

            bb = BoundingBoxDetection(
                x1=x,
                y1=y,
                x2=x + w,
                y2=y + h,
                confidence=conf,
                class_id=1,
            )
            center_px = np.asarray(bb.center, dtype=np.float32)
            track_info = {
                "track_id": track_id,
                "foot_px": np.asarray(bb.feet, dtype=np.float32),
                "center_px": center_px,
                "bbox": bb,
            }
            if court_pos is not None:
                track_info["court_pos"] = court_pos
            by_frame[frame_idx][track_id] = track_info

    return by_frame


def load_camera_data(base_dir: str, camera_name: str):
    path = os.path.join(base_dir, f"{camera_name}_all.txt")
    return load_predictions(path)


def get_camera_projection(calib_path: str):
    with open(calib_path, "r") as f:
        calib = json.load(f)
    mtx = np.array(calib["mtx"], dtype=np.float32)
    dist = np.array(calib["dist"], dtype=np.float32)
    rvec = np.array(calib["rvecs"], dtype=np.float32)
    tvec = np.array(calib["tvecs"], dtype=np.float32)
    R, _ = cv2.Rodrigues(rvec)
    RT = np.hstack((R, tvec))
    P = mtx @ RT
    return mtx, dist, P


def get_calib_path(cam_id: int):
    path = os.path.join("../../camera_data", f"cam_{cam_id}", "calib", "camera_calib_real.json")
    if not os.path.exists(path):
        path = os.path.join("../../camera_data", f"cam_{cam_id}", "calib", "camera_calib.json")
    return path


def triangulate_player_direct(camera_a_name: str, camera_b_name: str, point_a_px, point_b_px, calib_cache=None):
    """Triangolazione diretta pura tra due viste."""
    if calib_cache is None:
        calib_cache = {}

    cam_a = int(camera_a_name.replace("out", ""))
    cam_b = int(camera_b_name.replace("out", ""))

    if cam_a not in calib_cache:
        calib_cache[cam_a] = get_camera_projection(get_calib_path(cam_a))
    if cam_b not in calib_cache:
        calib_cache[cam_b] = get_camera_projection(get_calib_path(cam_b))

    mtx_a, dist_a, P_a = calib_cache[cam_a]
    mtx_b, dist_b, P_b = calib_cache[cam_b]

    pts_src_arr = np.array([[[float(point_a_px[0]), float(point_a_px[1])]]], dtype=np.float32)
    pts_tgt_arr = np.array([[[float(point_b_px[0]), float(point_b_px[1])]]], dtype=np.float32)

    pt_src_undist = cv2.undistortPoints(pts_src_arr, mtx_a, dist_a, P=mtx_a)
    pt_tgt_undist = cv2.undistortPoints(pts_tgt_arr, mtx_b, dist_b, P=mtx_b)

    point_4d_hom = cv2.triangulatePoints(P_a, P_b, pt_src_undist, pt_tgt_undist)

    if point_4d_hom[3] != 0:
        X = float(point_4d_hom[0][0] / point_4d_hom[3][0]) / 1000.0
        Y = float(point_4d_hom[1][0] / point_4d_hom[3][0]) / 1000.0
        Z = float(point_4d_hom[2][0] / point_4d_hom[3][0]) / 1000.0
        if -22.0 <= X <= 22.0 and -13.0 <= Y <= 13.0 and 0.0 <= Z <= 5.0:
            return np.asarray([X, Y, Z], dtype=np.float32)

    return None


def pixel_homography_to_meters(court_pos: np.ndarray) -> np.ndarray:
    """Converte le coordinate pixel della mappa di omografia in metri reali 3D allineati al sistema globale."""
    scale = 28.0 / 735.0
    
    # Riferimento del centro del campo nella mappa di omografia pixel
    top_left_x = 80.0
    top_left_y = 43.0
    court_width_px = 735.0
    court_height_px = 15.0 * (735.0 / 28.0)
    
    center_px_x = top_left_x + (court_width_px / 2.0)
    center_px_y = top_left_y + (court_height_px / 2.0)
    
    mx = (center_px_x - court_pos[0]) * scale
    my = -(center_px_y - court_pos[1]) * scale
    
    clamped_x = np.clip(mx, -18.0, 18.0)
    clamped_y = np.clip(my, -12.0, 12.0)
    
    return np.array([clamped_x, clamped_y, 0.0], dtype=np.float32)


def build_vertical_box(center_xyz, width=0.55, depth=0.45, height=1.8):
    """Costruisce un rettangolo verticale in 3D centrato sul punto del giocatore."""
    cx, cy, cz = center_xyz
    x0, x1 = cx - width / 2.0, cx + width / 2.0
    y0, y1 = cy - depth / 2.0, cy + depth / 2.0
    z0 = 0.0
    z1 = max(z0 + height, cz + height)

    corners = np.array([
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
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


@dataclass
class PlayerSlot:
    slot_id: int
    current_ref_id: Optional[int] = None
    current_camera: Optional[str] = None
    current_other_id: Optional[int] = None
    xyz: Optional[np.ndarray] = None
    last_distance: Optional[float] = None
    stale_frames: int = 0

    def reset(self):
        self.current_ref_id = None
        self.current_camera = None
        self.current_other_id = None
        self.xyz = None
        self.last_distance = None
        self.stale_frames = 0


class PlayerSlotManager:
    def __init__(self, num_slots=12, max_stale_frames=3, match_distance=20.0, debug_frame_limit=3):
        self.num_slots = num_slots
        self.max_stale_frames = max_stale_frames
        self.match_distance = match_distance
        self.debug_frame_limit = debug_frame_limit
        self.slots = [PlayerSlot(slot_id=i) for i in range(num_slots)]

    def assign_frame(self, frame_players, calib_cache, frame_idx=None):
        matches = {}
        ref_ids = list(frame_players["out13"].keys())
        
        is_debug = frame_idx is not None and frame_idx < self.debug_frame_limit
        if is_debug:
            print(f"\n================ [DEBUG FRAME {frame_idx}] ================")
            print(f"Giocatori rilevati in out13 ({len(ref_ids)}): {ref_ids}")

        if ref_ids:
            ref_points = {}
            for tid, info in frame_players["out13"].items():
                pos = info.get("court_pos")
                if pos is not None:
                    ref_points[tid] = np.asarray(pos, dtype=np.float32)

            all_other_candidates = []
            for cam_name in ["out4", "out2"]:
                if cam_name not in frame_players or not frame_players[cam_name]:
                    continue
                for tid, info in frame_players[cam_name].items():
                    pos = info.get("court_pos")
                    if pos is not None:
                        all_other_candidates.append({
                            "camera": cam_name,
                            "track_id": tid,
                            "court_pos": np.asarray(pos, dtype=np.float32),
                            "center_px": info["center_px"],
                        })

            matched_ref_ids = set()
            if all_other_candidates and ref_points:
                num_refs = len(ref_ids)
                num_cands = len(all_other_candidates)
                
                cost_matrix = np.full((num_refs, num_cands), fill_value=1e6, dtype=np.float32)

                for i, ref_id in enumerate(ref_ids):
                    if ref_id not in ref_points:
                        continue
                    pos_ref = ref_points[ref_id]
                    for j, cand in enumerate(all_other_candidates):
                        pos_cand = cand["court_pos"]
                        if not np.isfinite(pos_ref).all() or not np.isfinite(pos_cand).all():
                            continue
                        d = float(np.linalg.norm(pos_ref - pos_cand))
                        if d <= self.match_distance:
                            cost_matrix[i, j] = d

                row_ind, col_ind = linear_sum_assignment(cost_matrix)

                for i, j in zip(row_ind, col_ind):
                    ref_id = ref_ids[i]
                    cand = all_other_candidates[j]
                    cost = float(cost_matrix[i, j])

                    if cost >= 1e5:
                        continue

                    p_a = frame_players["out13"][ref_id]["center_px"]
                    p_b = cand["center_px"]
                    cam_name = cand["camera"]

                    xyz = triangulate_player_direct("out13", cam_name, p_a, p_b, calib_cache=calib_cache)

                    if xyz is None:
                        court_pos = ref_points[ref_id]
                        xyz = pixel_homography_to_meters(court_pos)

                    matches[ref_id] = {
                        "ref_id": ref_id,
                        "other_id": cand["track_id"],
                        "other_camera": cam_name,
                        "distance": cost,
                        "xyz": xyz,
                    }
                    matched_ref_ids.add(ref_id)

            for ref_id in ref_ids:
                if ref_id not in matched_ref_ids:
                    court_pos = ref_points.get(ref_id, None)
                    if court_pos is not None and np.isfinite(court_pos).all():
                        fallback_xyz = pixel_homography_to_meters(court_pos)
                    else:
                        fallback_xyz = np.array([0.0, 0.0, 0.0], dtype=np.float32)

                    matches[ref_id] = {
                        "ref_id": ref_id,
                        "other_id": None,
                        "other_camera": "direct_court",
                        "distance": 999.0,
                        "xyz": fallback_xyz,
                    }

        for slot in self.slots:
            slot.assigned_this_frame = False

        for match in sorted(matches.values(), key=lambda m: m["distance"]):
            ref_id = match["ref_id"]
            slot_candidates = [slot for slot in self.slots if slot.current_ref_id == ref_id]
            if not slot_candidates:
                slot_candidates = [slot for slot in self.slots if slot.current_ref_id is None or slot.stale_frames >= self.max_stale_frames]
            if not slot_candidates:
                slot_candidates = [slot for slot in self.slots if not getattr(slot, "assigned_this_frame", False)]
            if not slot_candidates:
                continue
            
            slot = sorted(slot_candidates, key=lambda s: (s.stale_frames, s.slot_id))[0]
            slot.current_ref_id = ref_id
            slot.current_camera = match["other_camera"]
            slot.current_other_id = match["other_id"]
            slot.xyz = match["xyz"]
            slot.last_distance = match["distance"]
            slot.stale_frames = 0
            slot.assigned_this_frame = True

        current_boxes = []
        for slot in self.slots:
            if slot.current_ref_id is None or not getattr(slot, "assigned_this_frame", False):
                slot.stale_frames += 1
                if slot.stale_frames >= self.max_stale_frames:
                    slot.reset()
                continue
            if slot.xyz is not None:
                cam_details = {
                    "out13": slot.current_ref_id
                }
                if slot.current_camera and slot.current_camera not in ("direct_court", None) and slot.current_other_id is not None:
                    cam_details[slot.current_camera] = slot.current_other_id

                current_boxes.append({
                    "id": f"slot_{slot.slot_id}",
                    "slot_id": slot.slot_id,
                    "cam_details": cam_details,
                    "xyz": slot.xyz.copy()
                })

        if is_debug:
            print(f"--- Slot Assegnati con successo nel Frame {frame_idx}: {len(current_boxes)} su {len(ref_ids)} ref totali ---")
            for box in current_boxes:
                print(f"   Slot {box['slot_id']} -> Cam/IDs: {box['cam_details']} a coordinate XYZ: {box['xyz']}")

        return current_boxes


def collect_3d_player_tracks(tracking_name: str, max_match_distance=20.0, max_frames: int | None = None, debug_frame_limit: int = 3):
    project_root = PROJECT_ROOT
    data_dir = project_root / "2d_tracking" / "players" / "person_evaluation_data" / tracking_name / "predictions" / "baseline_bytetrack" / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Directory delle predizioni non trovata: {data_dir}")

    view_data = {}
    for cam_name in ["out2", "out4", "out13"]:
        view_data[cam_name] = load_camera_data(str(data_dir), cam_name)

    calib_cache = {}
    slot_manager = PlayerSlotManager(num_slots=12, max_stale_frames=3, match_distance=max_match_distance, debug_frame_limit=debug_frame_limit)

    frame_player_boxes = {}
    all_frames = sorted({frame for data in view_data.values() for frame in data.keys()})
    if max_frames is not None:
        all_frames = [frame for frame in all_frames if frame < max_frames]

    for frame_idx in all_frames:
        frame_players = {}
        for camera_name in ["out2", "out4", "out13"]:
            view_players = {}
            for track_id, info in view_data[camera_name].get(frame_idx, {}).items():
                court_pos = info.get("court_pos")
                if court_pos is None:
                    continue
                view_players[track_id] = {
                    "foot_px": info["foot_px"],
                    "center_px": info["center_px"],
                    "court_pos": court_pos,
                    "bbox": info["bbox"],
                }
            frame_players[camera_name] = view_players

        current_boxes = slot_manager.assign_frame(frame_players, calib_cache, frame_idx=frame_idx)
        frame_player_boxes[frame_idx] = current_boxes

    return defaultdict(list), frame_player_boxes


def render_scene(track_history, frame_player_boxes, output_html="players_3d_tracking.html", no_display=False):
    data_traces = []
    visualizer = Visualizer()

    court_traces = []
    for trace in visualizer.create_basketball_court_traces():
        court_traces.append(trace)

    court_traces.append(go.Mesh3d(
        x=[-14, 14, 14, -14],
        y=[-7.5, -7.5, 7.5, 7.5],
        z=[0, 0, 0, 0],
        color="rgb(210, 150, 90)",
        opacity=0.8,
        showlegend=False,
    ))

    data_traces.extend(court_traces)

    colors = [
        "#4dd0e1", "#ffb74d", "#81c784", "#f06292",
        "#ba68c8", "#ffd54f", "#64b5f6", "#a5d6a7",
        "#ef5350", "#90caf9", "#ffcc80", "#ce93d8",
    ]

    for i in range(12):
        data_traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", showlegend=False, hoverinfo="skip"))
        data_traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", showlegend=False, hoverinfo="skip"))

    fig = go.Figure(data=data_traces)

    frames = []
    for frame_idx in sorted(frame_player_boxes.keys()):
        player_traces = []
        for i in range(12):
            player = None
            for candidate in frame_player_boxes[frame_idx]:
                if candidate["id"] == f"slot_{i}":
                    player = candidate
                    break
            if player is None:
                player_traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", visible=False, hoverinfo="none"))
                player_traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", visible=False, hoverinfo="none"))
            else:
                box_x, box_y, box_z = build_vertical_box(player["xyz"], width=0.5, depth=0.5, height=1.8)
                
                cam_info_list = [f"{cam} (ID: {tid})" for cam, tid in player["cam_details"].items()]
                cams_str = "<br>".join(cam_info_list)
                is_fallback = len(player["cam_details"]) == 1
                fallback_note = "<br><span style='color:orange;'>⚠️ Solo Omografia (1 vista)</span>" if is_fallback else ""
                hover_text = f"<b>Slot:</b> {player['slot_id']}<br><b>Telecamere e ID:</b><br>{cams_str}{fallback_note}"
                
                player_traces.append(go.Scatter3d(
                    x=[player["xyz"][0]], y=[player["xyz"][1]], z=[player["xyz"][2]],
                    mode="markers",
                    marker=dict(size=8, color=colors[i % len(colors)], symbol="circle"),
                    showlegend=False,
                    text=[hover_text],
                    hoverinfo="text",
                ))
                player_traces.append(go.Scatter3d(
                    x=box_x, y=box_y, z=box_z,
                    mode="lines",
                    line=dict(color=colors[i % len(colors)], width=4),
                    showlegend=False,
                    hoverinfo="skip",
                ))
        
        frame_data = court_traces + player_traces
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
            xaxis_title="Asse X (m)",
            yaxis_title="Asse Y (m)",
            zaxis_title="Altezza Z (m)",
            aspectmode="manual",
            aspectratio=dict(x=1.6, y=1.0, z=0.4),
            xaxis=dict(range=[-20, 20], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
            yaxis=dict(range=[-12, 12], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
            zaxis=dict(range=[0, 8], backgroundcolor="rgb(20, 25, 35)", gridcolor="gray"),
            camera=dict(eye=dict(x=1.2, y=-1.8, z=0.8)),
        ),
        width=1800,
        height=1000,
        paper_bgcolor="rgb(15, 15, 15)",
        font=dict(color="white"),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.6,
                y=1.12,
                showactive=False,
                buttons=[
                    dict(
                        label="▶ Play", 
                        method="animate", 
                        args=[
                            None, 
                            dict(
                                frame=dict(duration=FRAME_DURATION_MS, redraw=True), 
                                fromcurrent=False,  # <-- Impostato a False per ripartire dall'inizio se necessario
                                transition=dict(duration=0), 
                                mode="immediate"
                            )
                        ]
                    ),
                    dict(
                        label="⏸ Pause", 
                        method="animate", 
                        args=[
                            [None], 
                            dict(
                                frame=dict(duration=0, redraw=False), 
                                mode="immediate", 
                                transition=dict(duration=0)
                            )
                        ]
                    ),
                ],
            )
        ],
    )

    pyo.plot(fig, filename=output_html, auto_open=False)
    if not no_display:
        import webbrowser
        webbrowser.open(f"file://{os.path.abspath(output_html)}")

    print(f"Visualizzazione salvata in: {output_html}")


def parse_args():
    parser = argparse.ArgumentParser(description="Triangolazione 3D dei giocatori da viste multiple.")
    parser.add_argument("--tracking", type=str, default="tracking_02", help="Nome della cartella di tracking (es. tracking_02)")
    parser.add_argument("--match-distance", type=float, default=20.0, help="Soglia massima di distanza in pixel per l'associazione ungherese")
    parser.add_argument("--max-frames", type=int, default=None, help="Esegue l'algoritmo solo fino a questo numero di frame")
    parser.add_argument("--debug-frame-limit", type=int, default=3, help="Stampa il dettaglio completo dei primi N frame durante il debug")
    parser.add_argument("--output", type=str, default="players_3d_tracking.html", help="File HTML di output")
    parser.add_argument("--no-display", action="store_true", help="Non apre il browser dopo aver salvato l'HTML")
    return parser.parse_args()


def main():
    args = parse_args()
    tracking_name = f"eval_data_{args.tracking}"
    track_history, frame_player_boxes = collect_3d_player_tracks(
        tracking_name,
        max_match_distance=args.match_distance,
        max_frames=args.max_frames,
        debug_frame_limit=args.debug_frame_limit,
    )

    output_path = os.path.abspath(args.output)
    render_scene(track_history, frame_player_boxes, output_html=output_path, no_display=args.no_display)


if __name__ == "__main__":
    main()