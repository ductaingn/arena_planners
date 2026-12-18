"""A robot-centred crop of an OccupancyGrid, sent to the planner process.

`CostmapGrid` stays in the bridge (a whole costmap per tick is too big for the wire); a planner that scores its own
candidate trajectories against a grid (e.g. NavDP steered by capability zones) gets this crop instead: a dict with the
int8 cells (row = y, column = x, map axes as in the OccupancyGrid), the resolution, the crop's origin in the map, and
`age_ticks`: how many ticks in a row the source grid has not been republished (0 on a fresh message). A publisher that
falls silent (the social cost layer stops publishing its zones while it has no people) leaves its last grid in the
collector, so the planner uses `age_ticks` to drop a stale crop.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import Generator


class LocalGridGenerator(Generator[dict]):
    """`size_m` x `size_m` window of the OccupancyGrid datasource named `source` around `robot_pose_from_tf` (declare
    both before this generator); None until both exist."""

    requires: dict = {"grid": None, "robot_pose_from_tf": None}

    def __init__(self, name: str, source: str = "costmap", size_m: float = 8.0, **kwargs: Any) -> None:
        super().__init__(name, **kwargs)
        self._source = str(source)
        self._size_m = float(size_m)
        self.required_keys = [self._source, "robot_pose_from_tf"]
        self._last_grid: Any = None
        self._age = 0

    def reset(self) -> None:
        self._last_grid, self._age = None, 0

    def _generate(self, **kwargs: Any) -> dict | None:
        grid = kwargs[self._source]
        pose = kwargs["robot_pose_from_tf"]
        if grid is None or pose is None or grid.resolution <= 0.0 or grid.data.size == 0:
            return None
        # the collector makes a new grid object per message, so the same object means no message since last tick
        self._age = self._age + 1 if grid is self._last_grid else 0
        self._last_grid = grid
        out = crop(grid.data, grid.resolution, grid.origin_x, grid.origin_y, float(pose[0]), float(pose[1]), self._size_m)
        out["age_ticks"] = self._age
        return out


def crop(
    data: np.ndarray, resolution: float, origin_x: float, origin_y: float, x: float, y: float, size_m: float
) -> dict:
    """Window of `data` centred on (x, y); cells outside the grid are 0 (no cost)."""
    n = max(1, int(round(size_m / resolution)))
    c0 = int(np.floor((x - origin_x) / resolution)) - n // 2
    r0 = int(np.floor((y - origin_y) / resolution)) - n // 2
    out = np.zeros((n, n), dtype=np.int8)
    rs, re = max(r0, 0), min(r0 + n, data.shape[0])
    cs, ce = max(c0, 0), min(c0 + n, data.shape[1])
    if rs < re and cs < ce:
        out[rs - r0 : re - r0, cs - c0 : ce - c0] = data[rs:re, cs:ce]
    return {
        "grid": out,
        "resolution": float(resolution),
        "origin": [origin_x + c0 * resolution, origin_y + r0 * resolution],
    }
