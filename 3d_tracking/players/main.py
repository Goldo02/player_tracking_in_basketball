import os
import sys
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

from geometry_transform import GeometryTransform
from visualizer import Visualizer
from homography_map import HomographyMap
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


def map_foot_to_court(h_mapper: HomographyMap, view_name: str, point_px):
    """Mappa un punto del giocatore dal piano immagine al campo 2D.

    Per i giocatori triangoliamo il centro della bbox, non i piedi, perché il centro
    del corpo è il punto che ha senso in 3D sul campo e che passa i filtri di calibrazione.
    """
    mapped = h_mapper.map_unrectified_points_into_2d_real_world_plane(view_name, [list(map(float, point_px))])
    if not mapped:
        return None
    return np.asarray(mapped[0], dtype=np.float32)


def match_players_across_views(frame_a, frame_b, max_distance=200.0):
    """Match fra due viste usando la distanza Euclidea del centro del giocatore sul piano del campo."""
    if not frame_a or not frame_b:
        return []

    ids_a = list(frame_a.keys())
    ids_b = list(frame_b.keys())
    points_a = np.asarray([frame_a[tid]["court_pos"] for tid in ids_a], dtype=np.float32)
    points_b = np.asarray([frame_b[tid]["court_pos"] for tid in ids_b], dtype=np.float32)

    if len(points_a) == 0 or len(points_b) == 0:
        return []

    diff = points_a[:, None, :] - points_b[None, :, :]
    cost = np.linalg.norm(diff, axis=2)
    if not np.isfinite(cost).any():
        return []

    row_idx, col_idx = linear_sum_assignment(cost)
    matches = []
    for i, j in zip(row_idx, col_idx):
        d = float(cost[i, j])
        if d <= max_distance:
            matches.append((ids_a[i], ids_b[j], d))
    return matches


def get_camera_projection(geom: GeometryTransform, cam_index: int, cache: dict):
    if cam_index not in cache:
        calib_path = geom.get_calib_path(cam_index)
        cache[cam_index] = geom.load_projection_matrix(calib_path)
    return cache[cam_index]


def triangulate_player(geom: GeometryTransform, camera_a_name: str, camera_b_name: str, point_a_px, point_b_px, calib_cache=None):
    """Triangolazione tramite GeometryTransform.process_pair, così usiamo la calibrazione e i filtri definiti nel modulo condiviso."""
    if calib_cache is None:
        calib_cache = {}

    cam_a = int(camera_a_name.replace("out", ""))
    cam_b = int(camera_b_name.replace("out", ""))
    mtx_a, dist_a, P_a = get_camera_projection(geom, cam_a, calib_cache)
    mtx_b, dist_b, P_b = get_camera_projection(geom, cam_b, calib_cache)

    cam_key_a = f"cam{cam_a}"
    cam_key_b = f"cam{cam_b}"

    row = {
        f"x_{cam_key_a}": float(point_a_px[0]) / 3840.0,
        f"y_{cam_key_a}": float(point_a_px[1]) / 2160.0,
        f"source_{cam_key_a}": "baseline_bytetrack",
        f"x_{cam_key_b}": float(point_b_px[0]) / 3840.0,
        f"y_{cam_key_b}": float(point_b_px[1]) / 2160.0,
        f"source_{cam_key_b}": "baseline_bytetrack",
    }

    result, reason = geom.process_pair(
        row,
        cam_key_a,
        cam_key_b,
        mtx_a,
        dist_a,
        P_a,
        mtx_b,
        dist_b,
        P_b,
        ["baseline_bytetrack"],
        max_epi_dist=1e9,
    )
    if result is None:
        return None
    return np.asarray(result, dtype=np.float32)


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
    xyz: Optional[np.ndarray] = None
    last_distance: Optional[float] = None
    stale_frames: int = 0

    def reset(self):
        self.current_ref_id = None
        self.current_camera = None
        self.xyz = None
        self.last_distance = None
        self.stale_frames = 0


class PlayerSlotManager:
    def __init__(self, num_slots=12, max_stale_frames=3, match_distance=200.0, debug_frame_limit=3):
        self.num_slots = num_slots
        self.max_stale_frames = max_stale_frames
        self.match_distance = match_distance
        self.debug_frame_limit = debug_frame_limit
        self.slots = [PlayerSlot(slot_id=i) for i in range(num_slots)]

    def _debug_frame(self, frame_idx, frame_players, matches, current_boxes):
        if self.debug_frame_limit is None or frame_idx >= self.debug_frame_limit:
            return

        print(f"\n=== DEBUG FRAME {frame_idx} ===")
        for cam_name in ["out13", "out4", "out2"]:
            if cam_name not in frame_players:
                continue
            print(f"--- Camera {cam_name} ---")
            for tid in sorted(frame_players[cam_name].keys()):
                info = frame_players[cam_name][tid]
                print(f"  id={tid:>3} court={np.asarray(info['court_pos'], dtype=np.float32).round(3).tolist()} center_px={np.asarray(info['center_px'], dtype=np.float32).round(1).tolist()}")

        print("--- Matches candidate accepted ---")
        if not matches:
            print("  nessun match valido")
        else:
            for m in sorted(matches, key=lambda x: x["distance"]):
                print(f"  ref_id={m['ref_id']} other_camera={m['other_camera']} other_id={m['other_id']} distance={m['distance']:.2f} xyz={np.asarray(m['xyz'], dtype=np.float32).round(3).tolist()}")

        print("--- Slot finali ---")
        if not current_boxes:
            print("  nessuno slot attivo")
        else:
            for box in current_boxes:
                print(f"  id={box['id']} ref_id={box['ref_id']} xyz={np.asarray(box['xyz'], dtype=np.float32).round(3).tolist()}")

    def _match_camera_pair(self, ref_ids, frame_other, max_distance):
        if not ref_ids or not frame_other:
            return []

        ids_ref = list(ref_ids)
        ids_other = list(frame_other.keys())
        points_ref = np.asarray([frame_other.get(tid, {}).get("court_pos", None) for tid in ids_ref], dtype=object)
        points_other = np.asarray([frame_other[tid]["court_pos"] for tid in ids_other], dtype=np.float32)
        valid_ref = []
        valid_ref_ids = []
        for idx, tid in enumerate(ids_ref):
            pos = frame_other.get(tid)
            if pos is not None:
                # for the caller we don't want to use the frame itself; this branch is never used
                pass
        # Build the actual distance matrix using the source frame that is passed in as ref frame.
        # The caller passes a specific camera frame dictionary; we will use its own keys as the reference set.
        return []

    def assign_frame(self, frame_players, geom, calib_cache, h_mapper, frame_idx=None):
        matches = []
        ref_ids = list(frame_players["out13"].keys())
        if ref_ids:
            other_candidates = []
            for cam_name in ["out4", "out2"]:
                if cam_name not in frame_players or not frame_players[cam_name]:
                    continue
                for track_id, info in frame_players[cam_name].items():
                    other_candidates.append({
                        "camera": cam_name,
                        "track_id": track_id,
                        "court_pos": info["court_pos"],
                        "center_px": info["center_px"],
                    })

            if other_candidates:
                ref_points = np.asarray([frame_players["out13"][tid]["court_pos"] for tid in ref_ids], dtype=np.float32)
                other_points = np.asarray([cand["court_pos"] for cand in other_candidates], dtype=np.float32)

                diff = ref_points[:, None, :] - other_points[None, :, :]
                cost = np.linalg.norm(diff, axis=2)
                row_idx, col_idx = linear_sum_assignment(cost)

                if frame_idx is not None and frame_idx < self.debug_frame_limit:
                    print(f"\n[DEBUG_MATCH] Frame {frame_idx}: Hungarian matrix shape={cost.shape} ref_ids={ref_ids} other_ids={[c['track_id'] for c in other_candidates]}")
                    for ri, r in enumerate(ref_ids):
                        row_dists = [f"{float(cost[ri, cj]):.2f}" for cj in range(len(other_candidates))]
                        print(f"  out13[{r}] -> {row_dists}")

                for i, j in zip(row_idx, col_idx):
                    d = float(cost[i, j])
                    if d > self.match_distance:
                        if frame_idx is not None and frame_idx < self.debug_frame_limit:
                            print(f"[DEBUG_MATCH] scartato out13[{ref_ids[i]}] <-> {other_candidates[j]['camera']}[{other_candidates[j]['track_id']}] distanza={d:.2f} > {self.match_distance}")
                        continue

                    ref_id = ref_ids[i]
                    other = other_candidates[j]
                    if ref_id in {m["ref_id"] for m in matches}:
                        if frame_idx is not None and frame_idx < self.debug_frame_limit:
                            print(f"[DEBUG_MATCH] scartato out13[{ref_id}] già associato in matches")
                        continue

                    p_a = frame_players["out13"][ref_id]["center_px"]
                    p_b = other["center_px"]
                    xyz = triangulate_player(geom, "out13", other["camera"], p_a, p_b, calib_cache=calib_cache)
                    if xyz is None:
                        if frame_idx is not None and frame_idx < self.debug_frame_limit:
                            print(f"[DEBUG_MATCH] scartato triangolazione out13[{ref_id}] <-> {other['camera']}[{other['track_id']}]")
                        continue

                    matches.append({
                        "ref_id": ref_id,
                        "other_id": other["track_id"],
                        "other_camera": other["camera"],
                        "distance": d,
                        "xyz": xyz,
                    })
                    if frame_idx is not None and frame_idx < self.debug_frame_limit:
                        print(f"[DEBUG_MATCH] OK out13[{ref_id}] <-> {other['camera']}[{other['track_id']}] d={d:.2f} xyz={np.asarray(xyz, dtype=np.float32).round(3).tolist()}")

        matched_ref_ids = {m["ref_id"] for m in matches}
        for slot in self.slots:
            slot.assigned_this_frame = False

        for match in sorted(matches, key=lambda m: m["distance"]):
            ref_id = match["ref_id"]
            slot_candidates = [slot for slot in self.slots if slot.current_ref_id == ref_id]
            if not slot_candidates:
                slot_candidates = [slot for slot in self.slots if slot.current_ref_id is None or slot.stale_frames >= self.max_stale_frames]
            if not slot_candidates:
                continue
            slot = sorted(slot_candidates, key=lambda s: (s.stale_frames, s.slot_id))[0]
            slot.current_ref_id = ref_id
            slot.current_camera = match["other_camera"]
            slot.xyz = match["xyz"]
            slot.last_distance = match["distance"]
            slot.stale_frames = 0
            slot.assigned_this_frame = True

        current_boxes = []
        for slot in self.slots:
            if slot.current_ref_id is None:
                slot.stale_frames += 1
                if slot.stale_frames >= self.max_stale_frames:
                    slot.reset()
                continue
            if not getattr(slot, "assigned_this_frame", False):
                slot.stale_frames += 1
                if slot.stale_frames >= self.max_stale_frames:
                    slot.reset()
                continue
            if slot.xyz is not None:
                current_boxes.append({"id": f"slot_{slot.slot_id}", "ref_id": slot.current_ref_id, "xyz": slot.xyz.copy()})

        if frame_idx is not None and frame_idx < self.debug_frame_limit:
            self._debug_frame(frame_idx, frame_players, matches, current_boxes)

        return current_boxes


def collect_3d_player_tracks(tracking_name: str, max_match_distance=200.0, max_frames: int | None = None, debug_frame_limit: int = 3):
    """Estrae punti 3D per i giocatori e li mantiene in max 12 slot."""
    project_root = PROJECT_ROOT
    data_dir = project_root / "2d_tracking" / "players" / "person_evaluation_data" / tracking_name / "predictions" / "baseline_bytetrack" / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Directory delle predizioni non trovata: {data_dir}")

    view_data = {}
    for cam_name in ["out2", "out4", "out13"]:
        view_data[cam_name] = load_camera_data(str(data_dir), cam_name)
        print(f"[DEBUG] Camera {cam_name}: {len(view_data[cam_name])} frames caricati, track per frame: {sum(len(v) for v in view_data[cam_name].values())}")

    h_mapper = HomographyMap(output_dir=str(project_root / "tmp_output"), camera_data_dir=str(project_root / "camera_data"))
    h_mapper.load_homography_matrices("homography_matrices.json")

    geom = GeometryTransform()
    calib_cache = {}
    slot_manager = PlayerSlotManager(num_slots=12, max_stale_frames=3, match_distance=max_match_distance, debug_frame_limit=debug_frame_limit)

    frame_player_boxes = {}
    all_frames = sorted({frame for data in view_data.values() for frame in data.keys()})
    if max_frames is not None:
        all_frames = [frame for frame in all_frames if frame < max_frames]
    print(f"[DEBUG] Frames totali da elaborare: {len(all_frames)} (min={min(all_frames)}, max={max(all_frames)})")

    for frame_idx in all_frames:
        frame_players = {}
        for camera_name in ["out2", "out4", "out13"]:
            view_players = {}
            for track_id, info in view_data[camera_name].get(frame_idx, {}).items():
                center_px = info["center_px"]
                court_pos = map_foot_to_court(h_mapper, camera_name, center_px)
                if court_pos is None:
                    continue
                view_players[track_id] = {
                    "foot_px": info["foot_px"],
                    "center_px": center_px,
                    "court_pos": court_pos,
                    "bbox": info["bbox"],
                }
            frame_players[camera_name] = view_players

        current_boxes = slot_manager.assign_frame(frame_players, geom, calib_cache, h_mapper, frame_idx=frame_idx)
        frame_player_boxes[frame_idx] = current_boxes
        print(f"[DEBUG] Frame {frame_idx}: salvati {len(current_boxes)} giocatori in slot (max 12)")

    return defaultdict(list), frame_player_boxes


def render_scene(track_history, frame_player_boxes, output_html="players_3d_tracking.html", no_display=False):
    """Visualizza solo i rettangoli correnti dei giocatori, senza traiettoria."""
    data_traces = []
    visualizer = Visualizer()

    for trace in visualizer.create_basketball_court_traces():
        data_traces.append(trace)

    data_traces.append(go.Mesh3d(
        x=[-14, 14, 14, -14],
        y=[-7.5, -7.5, 7.5, 7.5],
        z=[0, 0, 0, 0],
        color="rgb(210, 150, 90)",
        opacity=0.8,
        showlegend=False,
    ))

    colors = [
        "#4dd0e1", "#ffb74d", "#81c784", "#f06292",
        "#ba68c8", "#ffd54f", "#64b5f6", "#a5d6a7",
        "#ef5350", "#90caf9", "#ffcc80", "#ce93d8",
    ]

    max_players = max((len(v) for v in frame_player_boxes.values()), default=0)
    max_players = max(max_players, 1)

    initial_frame = min(frame_player_boxes.keys()) if frame_player_boxes else 0
    dynamic_traces = []
    for i in range(12):
        player = None
        if frame_player_boxes and initial_frame in frame_player_boxes:
            for candidate in frame_player_boxes[initial_frame]:
                if candidate["id"] == f"slot_{i}":
                    player = candidate
                    break
        if player is None:
            dynamic_traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", visible=False, hoverinfo="skip"))
            dynamic_traces.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", visible=False, hoverinfo="skip"))
        else:
            box_x, box_y, box_z = build_vertical_box(player["xyz"], width=0.5, depth=0.5, height=1.8)
            dynamic_traces.append(go.Scatter3d(
                x=[player["xyz"][0]], y=[player["xyz"][1]], z=[player["xyz"][2]],
                mode="markers",
                marker=dict(size=7, color=colors[i % len(colors)], symbol="circle"),
                showlegend=False,
                hoverinfo="skip",
            ))
            dynamic_traces.append(go.Scatter3d(
                x=box_x, y=box_y, z=box_z,
                mode="lines",
                line=dict(color=colors[i % len(colors)], width=4),
                showlegend=False,
                hoverinfo="skip",
            ))

    data_traces.extend(dynamic_traces)
    fig = go.Figure(data=data_traces)

    frames = []
    for frame_idx in sorted(frame_player_boxes.keys()):
        frame_data = []
        for i in range(12):
            player = None
            for candidate in frame_player_boxes[frame_idx]:
                if candidate["id"] == f"slot_{i}":
                    player = candidate
                    break
            if player is None:
                frame_data.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", visible=False, hoverinfo="skip"))
                frame_data.append(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", visible=False, hoverinfo="skip"))
            else:
                box_x, box_y, box_z = build_vertical_box(player["xyz"], width=0.5, depth=0.5, height=1.8)
                frame_data.append(go.Scatter3d(
                    x=[player["xyz"][0]], y=[player["xyz"][1]], z=[player["xyz"][2]],
                    mode="markers",
                    marker=dict(size=7, color=colors[i % len(colors)], symbol="circle"),
                    showlegend=False,
                    hoverinfo="skip",
                ))
                frame_data.append(go.Scatter3d(
                    x=box_x, y=box_y, z=box_z,
                    mode="lines",
                    line=dict(color=colors[i % len(colors)], width=4),
                    showlegend=False,
                    hoverinfo="skip",
                ))
        frames.append(go.Frame(data=frame_data, name=f"frame_{frame_idx}"))

    if frames:
        fig.frames = frames

    fig.update_layout(
        title="Player 3D tracking - rettangoli per slot",
        scene=dict(
            xaxis_title="Asse X (m)",
            yaxis_title="Asse Y (m)",
            zaxis_title="Altezza Z (m)",
            aspectmode="manual",
            aspectratio=dict(x=1.6, y=1.0, z=0.4),
            xaxis=dict(range=[-16, 16], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
            yaxis=dict(range=[-9, 9], backgroundcolor="rgb(30, 30, 30)", gridcolor="gray"),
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
                    dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=FRAME_DURATION_MS, redraw=True), fromcurrent=True, transition=dict(duration=0), mode="immediate")]),
                    dict(label="⏸ Pause", method="animate", args=[[[None]], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))]),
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
    parser = argparse.ArgumentParser(description="Triangolazione 3D dei giocatori da 2 viste con matching omografico.")
    parser.add_argument("--tracking", type=str, default="tracking_02", help="Nome della cartella di tracking (es. tracking_02)")
    parser.add_argument("--match-distance", type=float, default=800.0, help="Soglia massima di distanza sul piano omografico del campo tra centri dei giocatori corrispondenti")
    parser.add_argument("--max-frames", type=int, default=None, help="Esegue l'algoritmo solo fino a questo numero di frame (utile per il debugging dei primi N frame)")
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
