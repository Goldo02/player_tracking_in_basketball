from __future__ import annotations

from typing import Literal, Sequence

import cv2
import numpy as np

WIDTH = 3840
HEIGHT = 2160
PairType = Literal["13_4", "13_2"]


class EpipolarGeometryFilter:
    """Ball-only epipolar consistency check for calibrated camera pairs."""

    def __init__(self, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.width = width
        self.height = height
        self.pts_13_4_cam13 = np.array(
            [[230, 1832], [675, 1091], [916, 1259], [1097, 1093], [552, 811], [647, 777], [1836, 1390], [1830, 1612]],
            dtype=np.float32,
        )
        self.pts_13_4_cam4 = np.array(
            [[3090, 832], [1554, 2072], [1523, 1080], [335, 1289], [2371, 246], [1873, 250], [775, 560], [1254, 518]],
            dtype=np.float32,
        )
        self.pts_13_2_cam13 = np.array(
            [[1836, 1390], [1830, 1612], [363, 1875], [275, 1884], [2598, 1115], [2772, 1287], [3455, 1875], [3587, 1886], [3065, 816], [3152, 851], [3220, 884]],
            dtype=np.float32,
        )
        self.pts_13_2_cam2 = np.array(
            [[2787, 510], [2300, 402], [2542, 102], [2465, 29], [3146, 1362], [1958, 986], [387, 524], [274, 369], [1711, 170], [1224, 82], [898, 344]],
            dtype=np.float32,
        )
        self.F_13_4, _ = cv2.findFundamentalMat(self.pts_13_4_cam13, self.pts_13_4_cam4, cv2.FM_RANSAC, 3.0, 0.99)
        self.F_13_2, _ = cv2.findFundamentalMat(self.pts_13_2_cam13, self.pts_13_2_cam2, cv2.FM_RANSAC, 3.0, 0.99)

    def check_epipolar_constraint(
        self,
        pt_src: Sequence[float],
        pt_tgt: Sequence[float],
        pair_type: PairType = "13_4",
        max_distance_px: float = 50.0,
    ) -> tuple[bool, float]:
        """Return whether the target point lies close enough to the source epipolar line."""
        pt_src_arr = np.array([[[float(pt_src[0]), float(pt_src[1])]]], dtype=np.float32)
        pt_tgt_arr = np.array([float(pt_tgt[0]), float(pt_tgt[1])], dtype=np.float32)
        fundamental = self.F_13_4 if pair_type == "13_4" else self.F_13_2
        if fundamental is None:
            return True, 0.0

        lines = cv2.computeCorrespondEpilines(pt_src_arr, 1, fundamental)
        if lines is None:
            return False, float("inf")

        a, b, c = lines[0][0]
        denominator = np.sqrt(a**2 + b**2)
        if denominator == 0:
            return False, float("inf")

        distance = abs(a * pt_tgt_arr[0] + b * pt_tgt_arr[1] + c) / denominator
        return distance <= max_distance_px, float(distance)

