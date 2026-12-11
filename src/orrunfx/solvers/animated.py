# SPDX-License-Identifier: GPL-3.0-or-later
"""Keyframed colliders.

Animated objects are not simulated; they follow their keys and push every
solver coupled to them (one way). This is how characters and props enter a
shot until animated meshes and mocap import land: a stand-in box per limb or
prop.

The scheduler drives this solver by time (``substeps = 0``): at every sync
point it calls ``advance_to(t)`` and the coupler hands the new poses and
velocities to the consumers.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from ..coupling.interfaces import BoxColliders
from ..scene.scene import AnimatedBox, Scene


def _quat_from_euler(deg) -> np.ndarray:
    """(x, y, z, w) for XYZ Euler angles in degrees (X applied first)."""
    hx, hy, hz = (math.radians(a) / 2 for a in deg)
    qx = np.array([math.sin(hx), 0, 0, math.cos(hx)])
    qy = np.array([0, math.sin(hy), 0, math.cos(hy)])
    qz = np.array([0, 0, math.sin(hz), math.cos(hz)])
    return _qmul(qz, _qmul(qy, qx))


def _qmul(a, b) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def _slerp(a, b, t) -> np.ndarray:
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + t * (b - a)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def sample(box: AnimatedBox, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Position and quaternion (x, y, z, w) at time t; held constant outside the keys."""
    keys = sorted(box.keys, key=lambda k: k.time)
    if not keys:
        raise ValueError(f"animated box {box.name!r} has no keys")
    if t <= keys[0].time:
        return np.array(keys[0].position, float), _quat_from_euler(keys[0].rotation)
    if t >= keys[-1].time:
        return np.array(keys[-1].position, float), _quat_from_euler(keys[-1].rotation)
    for k0, k1 in zip(keys, keys[1:], strict=False):
        if k0.time <= t <= k1.time:
            u = (t - k0.time) / max(k1.time - k0.time, 1e-12)
            p = (1 - u) * np.array(k0.position, float) + u * np.array(k1.position, float)
            q = _slerp(_quat_from_euler(k0.rotation), _quat_from_euler(k1.rotation), u)
            return p, q
    raise AssertionError("unreachable")


def velocity(box: AnimatedBox, t: float, h: float = 1.0e-4) -> np.ndarray:
    """(linear, angular) world-frame velocity at time t, by central differences."""
    p0, q0 = sample(box, t - h)
    p1, q1 = sample(box, t + h)
    lin = (p1 - p0) / (2 * h)
    dq = _qmul(q1, q0 * np.array([-1, -1, -1, 1]))  # q1 * conj(q0)
    if dq[3] < 0:
        dq = -dq
    ang = 2.0 * dq[:3] / (2 * h)
    return np.concatenate([lin, ang])


class AnimatedSolver:
    substeps = 0  # driven by time, not stepped

    def __init__(self, name: str = "anim"):
        self.name = name

    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        self.boxes = [o for o in scene.colliders() if o.solver == self.name]
        for b in self.boxes:
            if not isinstance(b, AnimatedBox):
                raise TypeError(f"{b.name!r} is not an animated box")
            if not b.keys:
                raise ValueError(f"animated box {b.name!r} has no keys")
        n = len(self.boxes)
        self._half = wp.array([b.half_extents for b in self.boxes], dtype=wp.vec3, device=device)
        self._body = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=device)
        self._q = wp.zeros(n, dtype=wp.transform, device=device)
        self._qd = wp.zeros(n, dtype=wp.spatial_vector, device=device)
        self.reset()

    def reset(self) -> None:
        self.advance_to(0.0)

    def advance_to(self, t: float) -> None:
        self.time = t
        if not self.boxes:
            return
        q = np.zeros((len(self.boxes), 7), np.float32)
        qd = np.zeros((len(self.boxes), 6), np.float32)
        for i, b in enumerate(self.boxes):
            p, r = sample(b, t)
            q[i, :3], q[i, 3:] = p, r
            qd[i] = velocity(b, t)
        self._q.assign(q)
        self._qd.assign(qd)

    def step(self, dt: float) -> None:
        self.advance_to(self.time + dt)

    def stats(self) -> dict:
        q = self._q.numpy()
        return {"bodies": {b.name: {"position": q[i, :3].tolist(), "rotation": q[i, 3:].tolist()} for i, b in enumerate(self.boxes)}}

    def colliders(self) -> BoxColliders | None:
        if not self.boxes:
            return None
        return BoxColliders(len(self.boxes), self._q, self._half, self._qd, self._body)

    def body_transforms(self) -> np.ndarray:
        return self._q.numpy()
