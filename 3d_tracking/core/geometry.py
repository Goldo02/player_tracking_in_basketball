from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from .filters import FieldFilter

WIDTH = 3840
HEIGHT = 2160

Point2D = Sequence[float]
Point3DArray = np.ndarray


@dataclass(frozen=True)
class CameraProjection:
    """Intrinsic, distortion, and projection matrices for one calibrated camera."""

    matrix: np.ndarray
    distortion: np.ndarray
    projection: np.ndarray

    def as_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(matrix, distortion, projection)`` for OpenCV call sites."""
        return self.matrix, self.distortion, self.projection


class GeometryProcessor:
    """Shared camera calibration, undistortion, projection, and triangulation logic."""

    def __init__(
        self,
        camera_data_dir: str | Path | None = None,
        image_size: tuple[int, int] = (WIDTH, HEIGHT),
        field_filter: FieldFilter | None = None,
        direct_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    ) -> None:
        self.width, self.height = image_size
        project_root = Path(__file__).resolve().parents[2]
        self.camera_data_dir = Path(camera_data_dir) if camera_data_dir else project_root / "camera_data"
        self.field_filter = field_filter
        self.direct_bounds = direct_bounds or ((-30.0, 30.0), (-20.0, 20.0), (-5.0, 10.0))
        self.calib_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get_calib_path(self, cam_id: int | str) -> Path:
        """Return the preferred calibration file path for a camera."""
        camera_id = int(cam_id)
        calib_dir = self.camera_data_dir / f"cam_{camera_id}" / "calib"
        real_path = calib_dir / "camera_calib_real.json"
        fallback_path = calib_dir / "camera_calib.json"
        return real_path if real_path.exists() else fallback_path

    def load_camera_projection(self, cam_id: int | str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load and cache camera calibration as ``(mtx, dist, P)``."""
        camera_id = int(cam_id)
        if camera_id in self.calib_cache:
            return self.calib_cache[camera_id]

        path = self.get_calib_path(camera_id)
        if not path.exists():
            raise FileNotFoundError(f"Calibration file not found for cam_{camera_id}: {path}")

        with path.open("r", encoding="utf-8") as handle:
            calib = json.load(handle)

        projection = self._build_projection(calib)
        self.calib_cache[camera_id] = projection.as_tuple()
        return self.calib_cache[camera_id]

    def load_camera(self, cam_id: int | str) -> CameraProjection:
        """Load camera calibration as a typed ``CameraProjection`` object."""
        return CameraProjection(*self.load_camera_projection(cam_id))

    def undistort_point(self, point_px: Point2D, matrix: np.ndarray, distortion: np.ndarray) -> np.ndarray:
        """Undistort one image-space point while keeping pixel-coordinate output."""
        point = np.asarray([[[float(point_px[0]), float(point_px[1])]]], dtype=np.float32)
        return cv2.undistortPoints(point, matrix, distortion, P=matrix)

    def triangulate_points(
        self,
        point_a_px: Point2D,
        point_b_px: Point2D,
        camera_a: CameraProjection | tuple[np.ndarray, np.ndarray, np.ndarray],
        camera_b: CameraProjection | tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> Point3DArray | None:
        """Triangulate corresponding pixel points and return meters in world coordinates."""
        cam_a = self._coerce_camera(camera_a)
        cam_b = self._coerce_camera(camera_b)
        point_a = self.undistort_point(point_a_px, cam_a.matrix, cam_a.distortion)
        point_b = self.undistort_point(point_b_px, cam_b.matrix, cam_b.distortion)
        point_4d = cv2.triangulatePoints(cam_a.projection, cam_b.projection, point_a, point_b)

        w = float(point_4d[3][0])
        if w == 0.0:
            return None

        xyz = (point_4d[:3, 0] / w / 1000.0).astype(np.float32)
        if not np.isfinite(xyz).all():
            return None
        return xyz

    def triangulate_direct(
        self,
        camera_a_name: str,
        camera_b_name: str,
        point_a_px: Point2D,
        point_b_px: Point2D,
    ) -> Point3DArray | None:
        """Triangulate points from camera names such as ``out13`` and validate loose bounds."""
        cam_a = self._camera_id_from_name(camera_a_name)
        cam_b = self._camera_id_from_name(camera_b_name)
        xyz = self.triangulate_points(
            point_a_px,
            point_b_px,
            self.load_camera_projection(cam_a),
            self.load_camera_projection(cam_b),
        )
        if xyz is None or not self._inside_direct_bounds(xyz):
            return None
        return xyz

    def project_point(self, point_xyz_m: Point3DArray, cam_id: int | str) -> np.ndarray:
        """Project a 3D point in meters into one camera's image plane."""
        mtx, dist, _ = self.load_camera_projection(cam_id)
        path = self.get_calib_path(cam_id)
        with path.open("r", encoding="utf-8") as handle:
            calib = json.load(handle)
        rvec = np.asarray(calib["rvecs"], dtype=np.float32)
        tvec = np.asarray(calib["tvecs"], dtype=np.float32)
        point_mm = np.asarray(point_xyz_m, dtype=np.float32).reshape(1, 1, 3) * 1000.0
        image_points, _ = cv2.projectPoints(point_mm, rvec, tvec, mtx, dist)
        return image_points.reshape(2)

    @staticmethod
    def _build_projection(calib: Mapping[str, object]) -> CameraProjection:
        matrix = np.asarray(calib["mtx"], dtype=np.float32)
        distortion = np.asarray(calib["dist"], dtype=np.float32)
        rvec = np.asarray(calib["rvecs"], dtype=np.float32)
        tvec = np.asarray(calib["tvecs"], dtype=np.float32)
        rotation, _ = cv2.Rodrigues(rvec)
        projection = matrix @ np.hstack((rotation, tvec))
        return CameraProjection(matrix, distortion, projection)

    @staticmethod
    def _coerce_camera(camera: CameraProjection | tuple[np.ndarray, np.ndarray, np.ndarray]) -> CameraProjection:
        if isinstance(camera, CameraProjection):
            return camera
        return CameraProjection(*camera)

    @staticmethod
    def _camera_id_from_name(camera_name: str) -> int:
        return int(camera_name.replace("out", "").replace("cam", ""))

    def _inside_direct_bounds(self, xyz: Point3DArray) -> bool:
        return all(bounds[0] <= float(value) <= bounds[1] for value, bounds in zip(xyz, self.direct_bounds))
