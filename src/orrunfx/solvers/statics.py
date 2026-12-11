# SPDX-License-Identifier: GPL-3.0-or-later
"""Static colliders every Newton-based solver adds to its own model: the tank, or a ground plane."""

from __future__ import annotations

import newton
import numpy as np
import warp as wp

WALL = 0.1  # half-thickness of the static tank walls [m]


def add_static_colliders(b: newton.ModelBuilder, scene, mu: float = 0.5) -> None:
    cfg = newton.ModelBuilder.ShapeConfig(mu=mu)
    if scene.tank is None:
        b.add_ground_plane(cfg=cfg)
        return
    lo, hi = np.array(scene.tank.lo), np.array(scene.tank.hi)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    walls = [
        ((c[0], c[1], lo[2] - WALL), (h[0] + 2 * WALL, h[1] + 2 * WALL, WALL)),  # floor
        ((lo[0] - WALL, c[1], c[2]), (WALL, h[1] + 2 * WALL, h[2])),
        ((hi[0] + WALL, c[1], c[2]), (WALL, h[1] + 2 * WALL, h[2])),
        ((c[0], lo[1] - WALL, c[2]), (h[0], WALL, h[2])),
        ((c[0], hi[1] + WALL, c[2]), (h[0], WALL, h[2])),
    ]
    for pos, he in walls:
        b.add_shape_box(-1, xform=wp.transform(pos, wp.quat_identity()), hx=he[0], hy=he[1], hz=he[2], cfg=cfg)
