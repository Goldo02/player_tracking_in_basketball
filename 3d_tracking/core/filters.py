from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldFilter:
    """Validate 3D coordinates against court bounds expressed in meters."""

    x_bounds: tuple[float, float] = (-15.0, 15.0)
    y_bounds: tuple[float, float] = (-8.5, 8.5)
    max_height: float = 10.0
    min_height: float = 0.0

    def is_valid_point(self, x: float, y: float, z: float) -> bool:
        """Return True when the point lies inside the configured play volume."""
        return (
            self.x_bounds[0] <= x <= self.x_bounds[1]
            and self.y_bounds[0] <= y <= self.y_bounds[1]
            and self.min_height <= z <= self.max_height
        )

