# SPDX-License-Identifier: GPL-3.0-or-later
"""Ray casting for viewport tools: which object is under the cursor, and
where a ray meets a horizontal plane. Pure numpy, so it is easy to test."""

from __future__ import annotations

import numpy as np

from .viewport import quat_to_matrix


def ray_aabb(o, d, lo, hi) -> float | None:
    """Distance along the ray to an axis-aligned box, or None if it misses."""
    o, d = np.asarray(o, float), np.asarray(d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(d == 0, 1e-12, d)
    t1, t2 = (np.asarray(lo) - o) * inv, (np.asarray(hi) - o) * inv
    tmin, tmax = np.max(np.minimum(t1, t2)), np.min(np.maximum(t1, t2))
    if tmax < max(tmin, 0.0):
        return None
    return float(tmin if tmin > 0 else tmax)


def ray_obb(o, d, centre, rotation, half) -> float | None:
    """Distance to an oriented box (rotation is a 3x3 matrix)."""
    R = np.asarray(rotation, float)
    lo = np.asarray(o, float) - centre
    return ray_aabb(lo @ R, np.asarray(d, float) @ R, -np.asarray(half), np.asarray(half))


def ray_plane_z(o, d, z: float):
    """Where the ray meets the plane at height z (None when parallel or behind)."""
    if abs(d[2]) < 1e-9:
        return None
    t = (z - o[2]) / d[2]
    return None if t <= 0 else np.asarray(o) + t * np.asarray(d)


def object_boxes(scene, snapshot=None, hidden=()) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """(name, centre, rotation, half size) of every visible object, at the shown frame."""
    out = []
    bodies = getattr(snapshot, "bodies", None)
    for i, b in enumerate(scene.rigid_boxes):
        if b.name in hidden:
            continue
        if bodies is not None and i < len(bodies):
            c, R = bodies[i][:3], quat_to_matrix(bodies[i][3:])
        else:
            c, R = np.array(b.position, float), np.eye(3)
        out.append((b.name, np.asarray(c, float), R, np.array(b.half_extents, float)))
    pts = getattr(snapshot, "points", None)
    for f in scene.fluids:
        if f.name in hidden:
            continue
        if pts is not None and len(pts):
            lo, hi = pts.min(0), pts.max(0)
        else:
            lo, hi = np.array(f.lo, float), np.array(f.hi, float)
        out.append((f.name, (lo + hi) / 2, np.eye(3), (hi - lo) / 2))
    return out


def pick(scene, snapshot, o, d, hidden=()) -> str | None:
    """Name of the nearest object the ray hits. Rigid bodies win over fluid
    when both are hit, because a body inside the water is what you aimed at."""
    best = None
    for name, c, R, half in object_boxes(scene, snapshot, hidden):
        t = ray_obb(o, d, c, R, half)
        if t is None:
            continue
        is_fluid = any(f.name == name for f in scene.fluids)
        key = (is_fluid, t)
        if best is None or key < best[0]:
            best = (key, name)
    return best[1] if best else None
