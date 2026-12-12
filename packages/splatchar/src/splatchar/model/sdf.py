# SPDX-License-Identifier: GPL-3.0-or-later
"""Signed distance primitives and operations, vectorised over points with numpy.

Every function takes points ``p`` of shape (N, 3) in metres and returns distances (N,):
negative inside, positive outside. Primitives are exact distances. Hard booleans keep the
zero set exact but interior distances become lower bounds, as in every SDF modeller.

Blend formulas follow the public-domain conventions of Inigo Quilez's articles and the
hg_sdf library (MIT): smooth = polynomial smin, round = quarter-circle fillet,
chamfer = 45 degree bevel, groove = a channel cut along another surface.
"""

from __future__ import annotations

import numpy as np

SQRT_HALF = np.sqrt(0.5)


def _len(v: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("...i,...i->...", v, v))


# ---------------------------------------------------------------- primitives (local frame)


def box(p: np.ndarray, size, round_: float = 0.0) -> np.ndarray:
    """Box centred at the origin with full edge lengths ``size``; ``round_`` rounds every edge."""
    half = 0.5 * np.asarray(size, np.float64)
    r = min(float(round_), float(half.min()))
    q = np.abs(p) - (half - r)
    return _len(np.maximum(q, 0.0)) + np.minimum(q.max(axis=1), 0.0) - r


def sphere(p: np.ndarray, radius: float) -> np.ndarray:
    return _len(p) - radius


def cylinder(p: np.ndarray, radius: float, height: float, round_: float = 0.0) -> np.ndarray:
    """Capped cylinder along local z, centred at the origin."""
    r = min(float(round_), radius, 0.5 * height)
    d = np.stack([_len(p[:, :2]) - (radius - r), np.abs(p[:, 2]) - (0.5 * height - r)], 1)
    return np.minimum(d.max(axis=1), 0.0) + _len(np.maximum(d, 0.0)) - r


def torus(p: np.ndarray, major: float, minor: float) -> np.ndarray:
    """Ring in the local xy plane around z."""
    q = np.stack([_len(p[:, :2]) - major, p[:, 2]], 1)
    return _len(q) - minor


def capsule(p: np.ndarray, a, b, radius: float) -> np.ndarray:
    a = np.asarray(a, np.float64)
    ba = np.asarray(b, np.float64) - a
    pa = p - a
    h = np.clip((pa @ ba) / max(ba @ ba, 1e-18), 0.0, 1.0)
    return _len(pa - h[:, None] * ba) - radius


def cone(p: np.ndarray, radius1: float, radius2: float, height: float) -> np.ndarray:
    """Capped cone along local z from radius1 at z=-h/2 to radius2 at z=+h/2 (exact, after Quilez)."""
    h = 0.5 * height
    q = np.stack([_len(p[:, :2]), p[:, 2]], 1)
    k1 = np.array([radius2, h])
    k2 = np.array([radius2 - radius1, 2.0 * h])
    ca = np.stack([q[:, 0] - np.minimum(q[:, 0], np.where(q[:, 1] < 0, radius1, radius2)), np.abs(q[:, 1]) - h], 1)
    t = np.clip(((k1 - q) @ k2) / (k2 @ k2), 0.0, 1.0)
    cb = q - k1 + t[:, None] * k2
    s = np.where((cb[:, 0] < 0) & (ca[:, 1] < 0), -1.0, 1.0)
    return s * np.sqrt(np.minimum(np.einsum("ij,ij->i", ca, ca), np.einsum("ij,ij->i", cb, cb)))


def polygon2d(q: np.ndarray, verts) -> np.ndarray:
    """Exact signed distance to a closed 2D polygon (any winding, may be concave). q: (N, 2)."""
    v = np.asarray(verts, np.float64)
    d = np.einsum("ij,ij->i", q - v[0], q - v[0])
    s = np.ones(len(q))
    n = len(v)
    for i in range(n):
        a, b = v[i], v[i - 1]
        e = b - a
        w = q - a
        t = np.clip((w @ e) / (e @ e), 0.0, 1.0)
        bb = w - t[:, None] * e
        d = np.minimum(d, np.einsum("ij,ij->i", bb, bb))
        c1 = q[:, 1] >= a[1]
        c2 = q[:, 1] < b[1]
        c3 = e[0] * w[:, 1] > e[1] * w[:, 0]
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
    return s * np.sqrt(d)


def extrude(p: np.ndarray, d2: np.ndarray, depth: float, round_: float = 0.0) -> np.ndarray:
    """Extrude a 2D distance (already evaluated on p.xy) along local z, centred, with rounded caps."""
    r = float(round_)
    w = np.stack([d2 + r, np.abs(p[:, 2]) - (0.5 * depth - r)], 1)
    return np.minimum(w.max(axis=1), 0.0) + _len(np.maximum(w, 0.0)) - r


def revolve(p: np.ndarray, verts) -> np.ndarray:
    """Revolve a 2D profile given in (radius, z) around local z."""
    q = np.stack([_len(p[:, :2]), p[:, 2]], 1)
    return polygon2d(q, verts)


# ---------------------------------------------------------------- booleans with seam treatments


def union(a, b, blend: str = "sharp", r: float = 0.0):
    if blend == "sharp" or r <= 0:
        return np.minimum(a, b)
    if blend == "smooth":
        h = np.maximum(r - np.abs(a - b), 0.0) / r
        return np.minimum(a, b) - h * h * r * 0.25
    if blend == "round":
        u = np.stack([np.maximum(r - a, 0.0), np.maximum(r - b, 0.0)], 1)
        return np.maximum(r, np.minimum(a, b)) - _len(u)
    if blend == "chamfer":
        return np.minimum(np.minimum(a, b), (a - r + b) * SQRT_HALF)
    raise ValueError(f"unknown blend {blend!r}")


def intersect(a, b, blend: str = "sharp", r: float = 0.0):
    if blend == "sharp" or r <= 0:
        return np.maximum(a, b)
    if blend == "smooth":
        h = np.maximum(r - np.abs(a - b), 0.0) / r
        return np.maximum(a, b) + h * h * r * 0.25
    if blend == "round":
        u = np.stack([np.maximum(r + a, 0.0), np.maximum(r + b, 0.0)], 1)
        return np.minimum(-r, np.maximum(a, b)) + _len(u)
    if blend == "chamfer":
        return np.maximum(np.maximum(a, b), (a + r + b) * SQRT_HALF)
    raise ValueError(f"unknown blend {blend!r}")


def subtract(a, b, blend: str = "sharp", r: float = 0.0):
    """a minus b (b is the cutter)."""
    return intersect(a, -b, blend, r)


def groove(a, b, depth: float, width: float):
    """Cut a channel of ``depth`` and half-width ``width`` into a, centred on b's surface."""
    return np.maximum(a, np.minimum(a + depth, width - np.abs(b)))


# ---------------------------------------------------------------- transforms


def rotation_matrix(deg_xyz) -> np.ndarray:
    """Rotation from Euler angles in degrees, applied X then Y then Z (extrinsic)."""
    x, y, z = np.radians(np.asarray(deg_xyz, np.float64))
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx
