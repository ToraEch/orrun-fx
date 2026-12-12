# SPDX-License-Identifier: GPL-3.0-or-later
"""Rigid implants in the skin: a metal plug in the neck, a socket, a bolt.

An implant is bound rigidly to one joint and never stretches. The skin around it:

- **rim**: sheet particles within ``rim_width`` of the rim curve (where skin meets the
  flange) and those under the implant are pinned to the joint: they move with it rigidly
  and the sim never moves them. Splats on ``covered`` particles are under the metal;
- **collider**: every other particle is pushed out of its capped
  cylinders each substep, so skin bunches and slides around it and never clips through.

The implant is not part of the body field: the skin rides the anatomy, and the implant
only collides with it. Coordinates are the joint's bind frame (body = bind @ local).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import warp as wp


@dataclass
class Implant:
    name: str
    joint: str
    cylinders: list[tuple[np.ndarray, np.ndarray, float]]  # (a, b, radius) in the joint's bind frame
    rim: np.ndarray | None = None  # (K, 3) closed curve in the joint's bind frame
    rim_width: float = 0.003  # metres of skin either side of the rim held rigidly
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> Implant:
        """From an implant JSON (``collider_joint`` cylinders, ``rim_joint`` curve, ``joint``)."""
        d = json.loads(Path(path).read_text())
        cyl = [
            (np.asarray(c["a"], np.float64), np.asarray(c["b"], np.float64), float(c["radius"]))
            for c in d["collider_joint"]
        ]
        rim = np.asarray(d["rim_joint"], np.float64) if d.get("rim_joint") else None
        return cls(d.get("name", Path(path).stem), d["joint"], cyl, rim)

    def seated(self, skin: np.ndarray, bind: np.ndarray) -> Implant:
        """A copy moved along its axis so its rim sits on this skin (rest points, body
        space). An implant authored on one surface (the field's) then fits a sheet that
        lies a few millimetres off it."""
        if self.rim is None:
            return self
        R, t0 = bind[:3, :3], bind[:3, 3]
        a, b, _ = self.cylinders[0]
        u = R @ (b - a)
        u /= np.linalg.norm(u)
        rim = self.rim @ R.T + t0
        c = rim.mean(axis=0)
        reach = np.linalg.norm(rim - c, axis=1).max()
        rel = skin - c
        t = rel @ u
        radial = np.linalg.norm(rel - np.outer(t, u), axis=1)
        m = (radial < reach) & (np.abs(t) < 0.03)
        if not m.any():
            return self
        shift = R.T @ (u * float(np.median(t[m])))  # in the joint frame
        cyl = [(a + shift, b + shift, r) for a, b, r in self.cylinders]
        return Implant(
            self.name,
            self.joint,
            cyl,
            self.rim + shift,
            self.rim_width,
            {**self.extra, "seat_shift_m": float(np.median(t[m]))},
        )

    def world_cylinders(self, joint_world: np.ndarray) -> np.ndarray:
        """(C, 7): a, b, radius posed by the joint's world matrix."""
        R, t = joint_world[:3, :3], joint_world[:3, 3]
        return np.array([[*(R @ a + t), *(R @ b + t), r] for a, b, r in self.cylinders])


def capped_cylinder_np(p: np.ndarray, a: np.ndarray, b: np.ndarray, r: float) -> np.ndarray:
    """Exact signed distance to a capped cylinder (Quilez), numpy reference of the kernel."""
    ba = b - a
    pa = p - a
    baba = ba @ ba
    paba = pa @ ba
    x = np.linalg.norm(pa * baba - np.outer(paba, ba), axis=1) - r * baba
    y = np.abs(paba - baba * 0.5) - baba * 0.5
    x2, y2 = x * x, y * y * baba
    d = np.where(np.maximum(x, y) < 0.0, -np.minimum(x2, y2), np.where(x > 0, x2, 0.0) + np.where(y > 0, y2, 0.0))
    return np.sign(d) * np.sqrt(np.abs(d)) / baba


@wp.func
def capped_cylinder(p: wp.vec3, a: wp.vec3, b: wp.vec3, r: float):
    ba = b - a
    pa = p - a
    baba = wp.dot(ba, ba)
    paba = wp.dot(pa, ba)
    x = wp.length(pa * baba - ba * paba) - r * baba
    y = wp.abs(paba - baba * 0.5) - baba * 0.5
    x2 = x * x
    y2 = y * y * baba
    d = float(0.0)  # noqa: UP018 (Warp needs a dynamic variable)
    if wp.max(x, y) < 0.0:
        d = -wp.min(x2, y2)
    else:
        if x > 0.0:
            d = d + x2
        if y > 0.0:
            d = d + y2
    return wp.sign(d) * wp.sqrt(wp.abs(d)) / baba


@wp.func
def implant_distance(p: wp.vec3, cyl: wp.array2d(dtype=float), t: float, n: int):
    """Distance to the union of the implants' cylinders (rows: a0 b0 r a1 b1 r), lerped in time."""
    best = float(1.0e9)  # noqa: UP018
    for c in range(n):
        a = wp.lerp(wp.vec3(cyl[c, 0], cyl[c, 1], cyl[c, 2]), wp.vec3(cyl[c, 7], cyl[c, 8], cyl[c, 9]), t)
        b = wp.lerp(wp.vec3(cyl[c, 3], cyl[c, 4], cyl[c, 5]), wp.vec3(cyl[c, 10], cyl[c, 11], cyl[c, 12]), t)
        best = wp.min(best, capped_cylinder(p, a, b, cyl[c, 6]))
    return best


@wp.kernel
def solve_implants(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    cyl: wp.array2d(dtype=float),
    n_cyl: int,
    t: float,
    dt: float,
    skin_gap: float,
):
    """Push skin out of the implants (a few cylinders, so every particle tests them all)."""
    i = wp.tid()
    if inv_mass[i] == 0.0:
        return
    p = x[i]
    d = implant_distance(p, cyl, t, n_cyl) - skin_gap
    if d >= 0.0:
        return
    h = 1.0e-4
    g = wp.vec3(
        implant_distance(p + wp.vec3(h, 0.0, 0.0), cyl, t, n_cyl)
        - implant_distance(p - wp.vec3(h, 0.0, 0.0), cyl, t, n_cyl),
        implant_distance(p + wp.vec3(0.0, h, 0.0), cyl, t, n_cyl)
        - implant_distance(p - wp.vec3(0.0, h, 0.0), cyl, t, n_cyl),
        implant_distance(p + wp.vec3(0.0, 0.0, h), cyl, t, n_cyl)
        - implant_distance(p - wp.vec3(0.0, 0.0, h), cyl, t, n_cyl),
    )
    gl = wp.length(g)
    if gl < 1.0e-12:
        return
    push = g / gl * (-d)
    x[i] = p + push
    v[i] = v[i] + push / dt


def under_footprint(points: np.ndarray, a: np.ndarray, b: np.ndarray, r: float, depth: float = 0.01) -> np.ndarray:
    """Points inside the cylinder's radius and between ``depth`` below its base ``a`` and its top ``b``."""
    ab = b - a
    L = np.linalg.norm(ab)
    u = ab / max(L, 1e-12)
    t = (points - a) @ u
    radial = np.linalg.norm((points - a) - np.outer(t, u), axis=1)
    return (radial < r) & (t > -depth) & (t < L)


def rim_distance(points: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """Distance from each point to the closed polyline ``rim``."""
    a, b = rim, np.roll(rim, -1, axis=0)
    best = np.full(len(points), np.inf)
    for s in range(len(a)):
        ab = b[s] - a[s]
        t = np.clip(((points - a[s]) @ ab) / max(ab @ ab, 1e-18), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(points - (a[s] + t[:, None] * ab), axis=1))
    return best
