import os
import sys
import cv2
import numpy as np
from typing import Optional, Tuple

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../players')))

from utils import BoundingBoxDetection

class BallKalmanTracker:
    def __init__(
        self,
        fps: float = 25.0,
        max_missed_frames: int = 5,
        process_noise_scale: float = 2.0,
        measurement_noise_scale: float = 0.2,
        error_covariance_scale: float = 100.0,
    ):
        self.fps = fps
        self.max_missed_frames = max_missed_frames
        self.process_noise_scale = process_noise_scale
        self.measurement_noise_scale = measurement_noise_scale
        self.error_covariance_scale = error_covariance_scale

        self.dt = 1.0 / self.fps
        self.kalman = cv2.KalmanFilter(6, 2)
        self._setup_matrices()
        self.is_active = False
        self.missed_frames = 0
        self.last_prediction: Optional[Tuple[float, float]] = None

    def _setup_matrices(self) -> None:
        dt, dt2 = self.dt, 0.5 * self.dt * self.dt
        self.kalman.transitionMatrix = np.array([
            [1, 0, dt,  0, dt2,   0],
            [0, 1,  0, dt,   0, dt2],
            [0, 0,  1,  0,  dt,   0],
            [0, 0,  0,  1,   0,  dt],
            [0, 0,  0,  0,   1,   0],
            [0, 0,  0,  0,   0,   1],
        ], dtype=np.float32)
        self.kalman.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
        ], dtype=np.float32)
        self.kalman.processNoiseCov = (
            np.diag([1.0, 1.0, 8.0, 8.0, 25.0, 25.0]).astype(np.float32)
            * self.process_noise_scale
        )
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * self.measurement_noise_scale
        self.kalman.errorCovPost = np.eye(6, dtype=np.float32) * self.error_covariance_scale

    def initialize(self, detection: BoundingBoxDetection, velocity: Optional[Tuple[float, float]] = None) -> None:
        cx, cy = detection.center
        vx, vy = velocity if velocity is not None else (0.0, 0.0)
        self.kalman.statePost = np.array([[cx], [cy], [vx], [vy], [0.0], [0.0]], dtype=np.float32)
        self.kalman.statePre = self.kalman.statePost.copy()
        self.is_active = True
        self.missed_frames = 0
        self.last_prediction = (cx, cy)

    def predict(self) -> Optional[Tuple[float, float]]:
        if not self.is_active:
            return None
        p = self.kalman.predict()
        self.last_prediction = (float(p[0, 0]), float(p[1, 0]))
        return self.last_prediction

    def correct(self, detection: BoundingBoxDetection) -> Tuple[float, float]:
        cx, cy = detection.center
        corrected = self.kalman.correct(np.array([[cx], [cy]], dtype=np.float32))
        self.missed_frames = 0
        self.last_prediction = (float(corrected[0, 0]), float(corrected[1, 0]))
        return self.last_prediction

    def mark_missed(self) -> None:
        if not self.is_active:
            return
        self.missed_frames += 1
        if self.missed_frames >= self.max_missed_frames:
            self.reset()

    def reset(self) -> None:
        self.is_active = False
        self.missed_frames = 0
        self.last_prediction = None
        self.kalman = cv2.KalmanFilter(6, 2)
        self._setup_matrices()