import os
import sys
from typing import List, Optional, Tuple
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../players')))

from utils import BoundingBoxDetection

class Gating:
    def __init__(
        self,
        match_distance: float = 50.0,
        match_distance_growth: float = 65.0,
        max_search_radius: float = 400.0,
    ):
        self.match_distance = match_distance
        self.match_distance_growth = match_distance_growth
        self.max_search_radius = max_search_radius

    @staticmethod
    def euclidean_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return float(np.linalg.norm(np.array(a) - np.array(b)))

    def get_search_radius(self, missed_frames: int) -> float:
        radius = self.match_distance + missed_frames * self.match_distance_growth
        return min(radius, self.max_search_radius)

    def select_candidate(
        self,
        detections: List[BoundingBoxDetection],
        predicted_center: Optional[Tuple[float, float]],
        search_radius: float,
    ) -> Tuple[Optional[BoundingBoxDetection], List[Tuple[BoundingBoxDetection, float]]]:
        if predicted_center is None or not detections:
            return None, []

        gated = [
            (self.euclidean_distance(predicted_center, d.center), d)
            for d in detections
            if self.euclidean_distance(predicted_center, d.center) <= search_radius
        ]

        if not gated:
            return None, []

        candidate_distances = [(d, dist) for dist, d in gated]
        best_dist, best_detection = min(gated, key=lambda x: x[0])
        return best_detection, candidate_distances

    @staticmethod
    def select_best_detection(detections: List[BoundingBoxDetection]) -> Optional[BoundingBoxDetection]:
        return max(detections, key=lambda d: d.confidence) if detections else None