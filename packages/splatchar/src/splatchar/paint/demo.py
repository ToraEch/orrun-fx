# SPDX-License-Identifier: GPL-3.0-or-later
"""A hard-surface demo prop made of surfels (boxes and cylinders), for tests and the
add-on's "Add demo prop": something with sharp edges and cavities for edge-wear and
dirt smart materials, without needing a scan."""

from __future__ import annotations

import numpy as np

from .scene import PaintScene


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """(N, 3, 3) rotations -> (N, 4) wxyz (Shepperd, vectorised)."""
    R = np.asarray(R, np.float64)
    tr = np.trace(R, axis1=1, axis2=2)
    cand = np.stack([tr, R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], 1)
    k = np.argmax(cand, 1)
    q = np.empty((len(R), 4))
    for case in range(4):
        m = k == case
        r = R[m]
        if case == 0:
            s = np.sqrt(1 + tr[m]) * 2
            q[m] = np.stack(
                [0.25 * s, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 1, 0] - r[:, 0, 1]) / s],
                1,
            )
        elif case == 1:
            s = np.sqrt(1 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]) * 2
            q[m] = np.stack(
                [(r[:, 2, 1] - r[:, 1, 2]) / s, 0.25 * s, (r[:, 0, 1] + r[:, 1, 0]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s],
                1,
            )
        elif case == 2:
            s = np.sqrt(1 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2]) * 2
            q[m] = np.stack(
                [(r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, 0.25 * s, (r[:, 1, 2] + r[:, 2, 1]) / s],
                1,
            )
        else:
            s = np.sqrt(1 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1]) * 2
            q[m] = np.stack(
                [(r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s, (r[:, 1, 2] + r[:, 2, 1]) / s, 0.25 * s],
                1,
            )
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def frames_from_normals(n: np.ndarray) -> np.ndarray:
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    helper = np.where(np.abs(n[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    t = np.cross(helper, n)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.stack([t, np.cross(n, t), n], -1)


def _box(lo, hi, h, rng):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts, nrm = [], []
    for ax in range(3):
        u, v = [a for a in range(3) if a != ax]
        nu, nv = max(int((hi[u] - lo[u]) / h), 1), max(int((hi[v] - lo[v]) / h), 1)
        gu, gv = np.meshgrid((np.arange(nu) + 0.5) / nu, (np.arange(nv) + 0.5) / nv, indexing="ij")
        for side in (0, 1):
            p = np.zeros((nu * nv, 3))
            p[:, u] = lo[u] + (hi[u] - lo[u]) * (gu.ravel() + rng.uniform(-0.25, 0.25, nu * nv) / nu)
            p[:, v] = lo[v] + (hi[v] - lo[v]) * (gv.ravel() + rng.uniform(-0.25, 0.25, nu * nv) / nv)
            p[:, ax] = hi[ax] if side else lo[ax]
            n = np.zeros_like(p)
            n[:, ax] = 1 if side else -1
            pts.append(p)
            nrm.append(n)
    return np.concatenate(pts), np.concatenate(nrm)


def _inside_box(p, lo, hi, eps):
    return np.all((p > np.asarray(lo) + eps) & (p < np.asarray(hi) - eps), axis=1)


def _cylinder_x(x0, x1, cy, cz, r, h, rng):
    nl = max(int((x1 - x0) / h), 1)
    na = max(int(2 * np.pi * r / h), 6)
    gl, ga = np.meshgrid((np.arange(nl) + 0.5) / nl, (np.arange(na) + 0.5) / na, indexing="ij")
    a = 2 * np.pi * (ga.ravel() + rng.uniform(-0.25, 0.25, gl.size) / na)
    x = x0 + (x1 - x0) * gl.ravel()
    side = np.stack([x, cy + r * np.cos(a), cz + r * np.sin(a)], 1)
    side_n = np.stack([np.zeros_like(x), np.cos(a), np.sin(a)], 1)
    nr = max(int(r / h), 1)
    caps, caps_n = [], []
    for k in range(nr):
        rr = r * (k + 0.5) / nr
        m = max(int(2 * np.pi * rr / h), 3)
        aa = 2 * np.pi * (np.arange(m) + 0.5) / m
        ring = np.stack([np.full(m, x1), cy + rr * np.cos(aa), cz + rr * np.sin(aa)], 1)
        caps.append(ring)
        caps_n.append(np.tile([1.0, 0, 0], (m, 1)))
    return np.concatenate([side, *caps]), np.concatenate([side_n, *caps_n])


def demo_prop(spacing: float = 0.002, seed: int = 0) -> PaintScene:
    """A blocky gun-like prop about 0.5 m long: receiver, barrel with a muzzle, grip,
    magazine, stock and a top rail, as surfels with outward normals."""
    rng = np.random.default_rng(seed)
    h = float(spacing)
    boxes = [
        ((-0.15, -0.025, -0.04), (0.15, 0.025, 0.04)),  # receiver
        ((-0.12, -0.018, -0.16), (-0.07, 0.018, -0.04)),  # grip
        ((0.02, -0.02, -0.17), (0.07, 0.02, -0.04)),  # magazine
        ((-0.33, -0.02, -0.06), (-0.15, 0.02, 0.03)),  # stock
        ((-0.10, -0.012, 0.04), (0.12, 0.012, 0.055)),  # top rail
    ]
    pts, nrm = [], []
    for lo, hi in boxes:
        p, n = _box(lo, hi, h, rng)
        keep = np.ones(len(p), bool)
        for lo2, hi2 in boxes:
            if (lo2, hi2) != (lo, hi):
                keep &= ~_inside_box(p, lo2, hi2, -1e-4)
        pts.append(p[keep])
        nrm.append(n[keep])
    p, n = _cylinder_x(0.15, 0.34, 0.0, 0.012, 0.012, h, rng)  # barrel
    pts.append(p)
    nrm.append(n)
    p, n = _cylinder_x(0.34, 0.37, 0.0, 0.012, 0.017, h, rng)  # muzzle
    pts.append(p)
    nrm.append(n)
    pos, nrm = np.concatenate(pts), np.concatenate(nrm)
    R = frames_from_normals(nrm)
    scl = np.column_stack([np.full(len(pos), 0.75 * h), np.full(len(pos), 0.75 * h), np.zeros(len(pos))])
    return PaintScene(pos, matrix_to_quat(R), scl, np.full(len(pos), 1.0), meta={"kind": "demo", "name": "DemoProp"})
