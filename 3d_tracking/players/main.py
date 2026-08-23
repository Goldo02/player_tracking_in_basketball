import os
import sys
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
os.chdir(SCRIPT_DIR)

sys.path.append(str(PROJECT_ROOT / "3d_tracking"))
sys.path.append(str(PROJECT_ROOT / "2d_tracking"))
sys.path.append(str(PROJECT_ROOT / "2d_tracking" / "players"))

from core.geometry import GeometryProcessor
from core.visualizer import Visualizer
from utils import BoundingBoxDetection

from players.evaluation_utils import MOTChallengeResultExporter
from players.player_slot import PlayerSlotManager
from players.scene_renderer import SceneRenderer

FPS = 25
FRAME_DURATION_MS = int(1000 / FPS)

def load_predictions(path: str):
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
                x, y, w, h, conf = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
            except ValueError:
                continue

            if conf <= 0:
                continue

            court_pos = None
            if len(parts) >= 9:
                try:
                    court_x, court_y = float(parts[7]), float(parts[8])
                    if np.isfinite(court_x) and np.isfinite(court_y) and (court_x != -1.0 or court_y != -1.0):
                        court_pos = np.asarray([court_x, court_y], dtype=np.float32)
                except (TypeError, ValueError):
                    pass

            bb = BoundingBoxDetection(x1=x, y1=y, x2=x + w, y2=y + h, confidence=conf, class_id=1)
            by_frame[frame_idx][track_id] = {
                "track_id": track_id,
                "foot_px": np.asarray(bb.feet, dtype=np.float32),
                "center_px": np.asarray(bb.center, dtype=np.float32),
                "bbox": bb,
                **({"court_pos": court_pos} if court_pos is not None else {})
            }
    return by_frame


def collect_3d_player_tracks(tracking_name: str, pipeline: str = "baseline_bytetrack", max_match_distance=20.0, max_frames: int | None = None, debug_frame_limit: int = 3):
    data_dir = PROJECT_ROOT / "2d_tracking" / "players" / "person_evaluation_data" / tracking_name / "predictions" / pipeline / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Directory delle predizioni non trovata: {data_dir}")

    view_data = {cam: load_predictions(str(data_dir / f"{cam}_all.txt")) for cam in ["out2", "out4", "out13"]}
    
    geometry_processor = GeometryProcessor()
    slot_manager = PlayerSlotManager(num_slots=12, max_stale_frames=12, match_distance=max_match_distance, debug_frame_limit=debug_frame_limit)
    
    exporter = MOTChallengeResultExporter()

    frame_player_boxes = {}
    all_frames = sorted({frame for data in view_data.values() for frame in data.keys()})
    if max_frames is not None:
        all_frames = [f for f in all_frames if f < max_frames]

    for frame_idx in all_frames:
        frame_players = {}
        for camera_name in ["out2", "out4", "out13"]:
            view_players = {}
            for track_id, info in view_data[camera_name].get(frame_idx, {}).items():
                if "court_pos" in info:
                    view_players[track_id] = {
                        "court_pos": info["court_pos"],
                        "feet_px": info.get("foot_px"),
                        "center_px": info.get("center_px")
                    }
            frame_players[camera_name] = view_players

        current_boxes = slot_manager.assign_frame(frame_players, frame_idx=frame_idx, geometry_processor=geometry_processor)
        frame_player_boxes[frame_idx] = current_boxes

        exporter.add_tracks(frame_idx, current_boxes)

    clip_name = tracking_name.replace("eval_data_", "") if tracking_name.startswith("eval_data_") else tracking_name
    exporter.save(clip_name, tracker_name=pipeline)

    return defaultdict(list), frame_player_boxes


def parse_args():
    parser = argparse.ArgumentParser(description="Triangolazione 3D dei giocatori da viste multiple.")
    parser.add_argument("--tracking", type=str, default="tracking_02", help="Nome della cartella di tracking")
    parser.add_argument("--pipeline", type=str, default="baseline_botsort", help="Nome della pipeline/predizione 2D da utilizzare")
    parser.add_argument("--match-distance", type=float, default=35.0, help="Soglia massima di distanza in pixel")
    parser.add_argument("--max-frames", type=int, default=None, help="Esegue l'algoritmo fino a questo numero di frame")
    parser.add_argument("--debug-frame-limit", type=int, default=3, help="Stampa il dettaglio dei primi N frame")
    parser.add_argument("--output", type=str, default="players_3d_tracking.html", help="File HTML di output")
    parser.add_argument("--no-display", action="store_true", help="Non apre il browser dopo il salvataggio")
    return parser.parse_args()


def main():
    args = parse_args()
    tracking_name = f"eval_data_{args.tracking}"
    track_history, frame_player_boxes = collect_3d_player_tracks(
        tracking_name,
        pipeline=args.pipeline,
        max_match_distance=args.match_distance,
        max_frames=args.max_frames,
        debug_frame_limit=args.debug_frame_limit,
    )

    visualizer = Visualizer()
    renderer = SceneRenderer(visualizer)
    renderer.render_players_scene(
        frame_player_boxes, 
        output_html=os.path.abspath(args.output), 
        frame_duration_ms=FRAME_DURATION_MS, 
        no_display=args.no_display
    )


if __name__ == "__main__":
    main()