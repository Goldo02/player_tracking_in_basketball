from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from core.filters import FieldFilter
from core.geometry import GeometryProcessor

from .epipolar_geometry import EpipolarGeometryFilter


class BallGeometryProcessor(GeometryProcessor):
    """Geometry processor for ball trajectories with ball-only epipolar filtering."""

    def __init__(self, *args, epipolar_filter: EpipolarGeometryFilter | None = None, field_filter: FieldFilter | None = None, **kwargs) -> None:
        super().__init__(*args, field_filter=field_filter or FieldFilter(x_bounds=(-15.0, 15.0), y_bounds=(-8.5, 8.5), max_height=10.0), direct_bounds=((-22.0, 22.0), (-13.0, 13.0), (0.0, 5.0)), **kwargs)
        self.epipolar_filter = epipolar_filter or EpipolarGeometryFilter(width=self.width, height=self.height)

    def process_pair(
        self,
        row,
        cam_src_key: str,
        cam_tgt_key: str,
        mtx_src: np.ndarray,
        dist_src: np.ndarray,
        P_src: np.ndarray,
        mtx_tgt: np.ndarray,
        dist_tgt: np.ndarray,
        P_tgt: np.ndarray,
        allowed_sources: Iterable[str],
        max_epi_dist: float = 225.0,
    ) -> tuple[tuple[float, float, float] | None, str]:
        """Validate, epipolar-filter, and triangulate one ball detection pair."""
        source_src = str(row.get(f"source_{cam_src_key}", "")).strip()
        source_tgt = str(row.get(f"source_{cam_tgt_key}", "")).strip()
        allowed = set(allowed_sources)

        if pd.isna(row.get(f"x_{cam_src_key}")) or pd.isna(row.get(f"x_{cam_tgt_key}")):
            return None, "Dati mancanti (NaN)"
        if source_src not in allowed or source_tgt not in allowed:
            return None, f"Sorgenti non valide (src: '{source_src}', tgt: '{source_tgt}')"
        if source_src == "none" or source_tgt == "none":
            return None, "Sorgente 'none'"

        x_src = float(row[f"x_{cam_src_key}"]) * self.width
        y_src = float(row[f"y_{cam_src_key}"]) * self.height
        x_tgt = float(row[f"x_{cam_tgt_key}"]) * self.width
        y_tgt = float(row[f"y_{cam_tgt_key}"]) * self.height
        if x_src == 0.0 or y_src == 0.0 or x_tgt == 0.0 or y_tgt == 0.0:
            return None, "Coordinate a zero (0.0)"

        pair_identifier = "13_4" if {cam_src_key, cam_tgt_key} == {"cam13", "cam4"} else "13_2"
        src_point = (x_src, y_src) if cam_src_key == "cam13" else (x_tgt, y_tgt)
        tgt_point = (x_tgt, y_tgt) if cam_src_key == "cam13" else (x_src, y_src)
        is_valid_epipolar, epi_dist = self.epipolar_filter.check_epipolar_constraint(src_point, tgt_point, pair_type=pair_identifier, max_distance_px=max_epi_dist)
        if not is_valid_epipolar:
            return None, f"Rifiutato da EpipolarGeometryFilter (Distanza: {epi_dist:.2f}px > {max_epi_dist}px)"

        xyz = self.triangulate_points((x_src, y_src), (x_tgt, y_tgt), (mtx_src, dist_src, P_src), (mtx_tgt, dist_tgt, P_tgt))
        if xyz is None:
            return None, "Triangolazione fallita (W=0)"

        x, y, z = (float(value) for value in xyz)
        if self.field_filter is not None and not self.field_filter.is_valid_point(x, y, z):
            return None, f"Rifiutato da FieldFilter (X={x:.2f}, Y={y:.2f}, Z={z:.2f})"
        return (x, y, z), "OK"

