from detection import RoiFilter 
from utils import BoundingBoxTracking, FrameDrawer
from video_utils import VideoProcessor, VideoBuffer
import argparse
import os
from typing import List
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
from tqdm import tqdm  # Libreria per la barra progressiva e stima del tempo

from collections import defaultdict
from typing import List, Dict, Tuple
import numpy as np

class TrajectoryManager:
    def __init__(self, max_trail_len: int = 100, max_gap_frames: int = 10):
        self.max_trail_len = max_trail_len
        self.max_gap_frames = max_gap_frames
        
        self.tracking_trails = defaultdict(list)
        self.last_seen_frame = {}
        
        # Buffer separato per accumulare TUTTA la history senza limiti per l'offline
        self.full_history_trails = defaultdict(list)

    def _interpolate_points(self, start_point, end_point, num_missing):
        x_start, y_start = start_point
        x_end, y_end = end_point
        
        missing_xs = np.linspace(x_start, x_end, num_missing + 2)[1:-1]
        missing_ys = np.linspace(y_start, y_end, num_missing + 2)[1:-1]
        
        return [(float(x), float(y)) for x, y in zip(missing_xs, missing_ys)]

    def update(self, active_tracks: List, frame_idx: int) -> dict:
        current_ids = set()
        
        for track in active_tracks:
            track_id = getattr(track, 'track_id', 0)
            current_ids.add(track_id)
            
            if hasattr(track, 'feet') and track.feet is not None:
                current_position = track.feet
            elif hasattr(track, 'center') and track.center is not None:
                current_position = track.center
            elif hasattr(track, 'x') and hasattr(track, 'y'):
                current_position = (track.x, track.y)
            else:
                continue

            # Salviamo sempre nel buffer globale completo
            self.full_history_trails[track_id].append((frame_idx, current_position))

            trail = self.tracking_trails.setdefault(track_id, [])

            if track_id in self.last_seen_frame:
                last_idx = self.last_seen_frame[track_id]
                gap_frames = frame_idx - last_idx

                if 1 < gap_frames <= self.max_gap_frames and trail:
                    last_point = trail[-1][1]
                    num_missing = gap_frames - 1
                    interpolated_points = self._interpolate_points(last_point, current_position, num_missing)

                    for i, point in enumerate(interpolated_points):
                        interp_frame_idx = last_idx + i + 1
                        trail.append((interp_frame_idx, point))
                        self.full_history_trails[track_id].append((interp_frame_idx, point))

            trail.append((frame_idx, current_position))
            self.last_seen_frame[track_id] = frame_idx

            if len(trail) > self.max_trail_len:
                self.tracking_trails[track_id] = trail[-self.max_trail_len:]

        for old_id in list(self.tracking_trails.keys()):
            if old_id not in current_ids:
                last_seen_idx = self.last_seen_frame.get(old_id, frame_idx)
                if (frame_idx - last_seen_idx) > self.max_gap_frames:
                    self.tracking_trails.pop(old_id, None)
                    self.last_seen_frame.pop(old_id, None)
        
        simplified_trails = {}
        for track_id, points in self.tracking_trails.items():
            simplified_trails[track_id] = [p[1] for p in points]
            
        return simplified_trails

    def post_process_offline(self) -> dict:
        """Restituisce la traiettoria completa basata su full_history_trails."""
        offline_trails = {}
        for track_id, points in self.full_history_trails.items():
            sorted_points = sorted(points, key=lambda x: x[0])
            offline_trails[track_id] = [p[1] for p in sorted_points]
        return offline_trails

    def get_interpolated_map(self, track_id: int) -> Dict[int, Tuple[float, float]]:
        """Inalterato come richiesto."""
        interpolated = {}
        if track_id not in self.tracking_trails:
            return interpolated

        for item in self.tracking_trails[track_id]:
            try:
                fidx = int(item[0])
                x, y = item[1]
                interpolated[fidx] = (float(x), float(y))
            except Exception:
                continue

        return interpolated