# SPDX-License-Identifier: GPL-3.0-or-later
"""Bakes from the splats themselves: curvature and ambient occlusion.

Splats have no mesh, so both bakes go through a voxel grid built from the splat
centres. Curvature is the divergence of the (blurred) splat normal field: for a
sphere of radius r it is 2 / r, positive on convex edges and negative in creases.
Ambient occlusion marches hemisphere rays from each splat through an occupancy
grid of the splats.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Grid:
    origin: np.ndarray  # (3,) world position of voxel (0, 0, 0)'s centre
    h: float  # voxel size, metres
    shape: tuple[int, int, int]

    def coords(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p, np.float64) - self.origin) / self.h


def make_grid(positions: np.ndarray, h: float | None = None, res: int = 128, pad: int = 4) -> Grid:
    lo, hi = positions.min(0), positions.max(0)
    if h is None:
        h = float((hi - lo).max()) / res
    h = max(float(h), 1e-6)
    shape = tuple(int(x) for x in np.ceil((hi - lo) / h).astype(int) + 1 + 2 * pad)
    return Grid(lo - pad * h, h, shape)


def splat_trilinear(grid: Grid, positions: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Scatter values (N,) or (N, C) into the grid with trilinear weights."""
    c = grid.coords(positions)
    i0 = np.floor(c).astype(np.int64)
    f = c - i0
    vals = values[:, None] if values.ndim == 1 else values
    out = np.zeros((*grid.shape, vals.shape[1]))
    flat = out.reshape(-1, vals.shape[1])
    sx, sy, sz = grid.shape
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (f[:, 0] if dx else 1 - f[:, 0])
                    * (f[:, 1] if dy else 1 - f[:, 1])
                    * (f[:, 2] if dz else 1 - f[:, 2])
                )
                ix = np.clip(i0[:, 0] + dx, 0, sx - 1)
                iy = np.clip(i0[:, 1] + dy, 0, sy - 1)
                iz = np.clip(i0[:, 2] + dz, 0, sz - 1)
                np.add.at(flat, (ix * sy + iy) * sz + iz, vals * w[:, None])
    return out if values.ndim > 1 else out[..., 0]


def sample_trilinear(grid: Grid, vol: np.ndarray, positions: np.ndarray) -> np.ndarray:
    c = grid.coords(positions)
    i0 = np.floor(c).astype(np.int64)
    f = c - i0
    sx, sy, sz = grid.shape
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (f[:, 0] if dx else 1 - f[:, 0])
                    * (f[:, 1] if dy else 1 - f[:, 1])
                    * (f[:, 2] if dz else 1 - f[:, 2])
                )
                v = vol[
                    np.clip(i0[:, 0] + dx, 0, sx - 1),
                    np.clip(i0[:, 1] + dy, 0, sy - 1),
                    np.clip(i0[:, 2] + dz, 0, sz - 1),
                ]
                out = out + (w[:, None] * v if v.ndim > 1 else w * v)
    return out


def blur(vol: np.ndarray, passes: int) -> np.ndarray:
    """Approximate Gaussian blur: repeated [1, 2, 1] / 4 along x, y and z (sigma^2 = passes / 2 voxels)."""
    v = vol.astype(np.float64, copy=True)
    for _ in range(int(passes)):
        for ax in range(3):
            p = np.pad(v, [(1, 1) if i == ax else (0, 0) for i in range(v.ndim)], mode="edge")
            lo, mid, hi = ([slice(None)] * v.ndim for _ in range(3))
            lo[ax], mid[ax], hi[ax] = slice(0, -2), slice(1, -1), slice(2, None)
            v = 0.25 * p[tuple(lo)] + 0.5 * p[tuple(mid)] + 0.25 * p[tuple(hi)]
    return v


def _auto_h(positions: np.ndarray, radius: np.ndarray | None, res: int) -> float:
    ext = float((positions.max(0) - positions.min(0)).max())
    h = ext / res
    if radius is not None and len(radius):
        h = max(h, 2.0 * float(np.median(radius)))
    return h


# ---------------------------------------------------------------- normals
def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        1,
    )


def orient_normals(
    positions: np.ndarray, rotations: np.ndarray, scales: np.ndarray, res: int = 160, hint: np.ndarray | None = None
) -> np.ndarray:
    """Flip splats whose normal (smallest-scale axis) points into the object.

    Outward is ``hint`` where given (a PLY's own nx, ny, nz), else down the gradient of
    the blurred splat density. A flip is a half turn about the splat's largest axis,
    which leaves the Gaussian itself unchanged."""
    from .scene import quat_to_matrix

    pos = np.asarray(positions, np.float64)
    if len(pos) < 8:
        return np.asarray(rotations, np.float64)
    R = quat_to_matrix(rotations)
    nax = np.argmin(scales, 1)
    n = R[np.arange(len(R)), :, nax]
    out_dir = np.zeros_like(pos) if hint is None else np.asarray(hint, np.float64)
    need = np.linalg.norm(out_dir, axis=1) < 0.5
    if need.any():
        # inside a closed surface, rays hit the far wall; outside they escape. Compare
        # hits along +n and -n (a few rays in a narrow cone each way).
        rad = np.sort(np.asarray(scales, np.float64), 1)[:, 1:].mean(1)
        h = _auto_h(pos, rad, res)
        ext = float((pos.max(0) - pos.min(0)).max())
        g, occ = _occupancy(pos, h, ext)
        idx = np.nonzero(need)[0]
        cone = _hemisphere(5) * [0.35, 0.35, 1.0]
        cone /= np.linalg.norm(cone, axis=1, keepdims=True)
        plus = _hits(g, occ, pos[idx], n[idx], cone, ext, h)
        minus = _hits(g, occ, pos[idx], -n[idx], cone, ext, h)
        d = np.where(plus > minus, -1.0, np.where(plus < minus, 1.0, 0.0))
        out_dir[idx] = d[:, None] * n[idx]
        tie = idx[d == 0]
        if len(tie):  # open surfaces: fall back to the density gradient
            gd = make_grid(pos, res=res)
            dens = blur(splat_trilinear(gd, pos, np.ones(len(pos))), 4)
            grad = np.stack(np.gradient(dens, gd.h), -1)
            out_dir[tie] = -sample_trilinear(gd, grad, pos[tie])
    flip = np.einsum("ni,ni->n", n, out_dir) < 0
    if not flip.any():
        return np.asarray(rotations, np.float64)
    big = np.argmax(scales, 1)
    e = np.zeros((len(pos), 4))
    e[np.arange(len(pos)), 1 + big] = 1.0
    q = np.asarray(rotations, np.float64).copy()
    q[flip] = _quat_mul(q[flip], e[flip])
    return q


# ---------------------------------------------------------------- bakes
def bake_curvature(
    positions: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray | None = None,
    edge_width: float = 0.01,
    h: float | None = None,
    radius: np.ndarray | None = None,
    res: int = 160,
) -> np.ndarray:
    """Per-splat curvature in [-1, 1]: tanh(divergence of the normal field * edge_width / 2).

    ``edge_width`` (metres) sets how broad a feature counts as an edge: a rounded edge
    of that radius maps to about 0.76. Convex is positive, concave negative."""
    pos = np.asarray(positions, np.float64)
    # voxels between a quarter and two thirds of the edge width: fine enough for the edge,
    # and the blur stays at most 8 passes
    h = h or max(min(_auto_h(pos, radius, res), edge_width / 1.5), edge_width / 4)
    g = make_grid(pos, h=h, pad=max(4, int(np.ceil(2 * edge_width / h))))
    w = np.ones(len(pos)) if weights is None else np.asarray(weights, np.float64)
    field = splat_trilinear(g, pos, np.asarray(normals, np.float64) * w[:, None])
    sigma_vox = max(edge_width / h * 0.5, 0.7)
    field = blur(field, int(np.ceil(2 * sigma_vox**2)))
    mag = np.linalg.norm(field, axis=-1, keepdims=True)
    field = field / np.maximum(mag, 1e-9 + 1e-3 * mag.max())
    div = sum(np.gradient(field[..., a], g.h, axis=a) for a in range(3))
    # sample just outside the surface: on thin parts (a grip, a finger) the far side's
    # opposite normals blur into the field and fake an edge in the middle of a face
    nrm = np.asarray(normals, np.float64)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return np.tanh(sample_trilinear(g, div, pos + 0.5 * edge_width * nrm) * edge_width * 0.5)


def _hemisphere(k: int) -> np.ndarray:
    """k cosine-weighted directions about +z (Fibonacci spiral)."""
    i = np.arange(k) + 0.5
    r = np.sqrt(i / k)
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(1 - r * r, 0))], 1)


def _occupancy(pos: np.ndarray, h: float, reach: float) -> tuple[Grid, np.ndarray]:
    g = make_grid(pos, h=h, pad=int(np.ceil(reach / h)) + 2)
    return g, blur(splat_trilinear(g, pos, np.ones(len(pos))) > 0, 1) > 0.3


def _frames(nrm: np.ndarray, twist: bool = True) -> tuple[np.ndarray, np.ndarray]:
    helper = np.where(np.abs(nrm[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    t = np.cross(helper, nrm)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    b = np.cross(nrm, t)
    if twist:  # a hashed twist about the normal decorrelates the rays of neighbours
        a = (np.arange(len(nrm)) * 0.6180339887) % 1.0 * 2 * np.pi
        c, s = np.cos(a)[:, None], np.sin(a)[:, None]
        t, b = c * t + s * b, -s * t + c * b
    return t, b


def _hits(g: Grid, occ: np.ndarray, pos, nrm, dirs, distance: float, h: float, chunk: int = 4096) -> np.ndarray:
    """Fraction of rays (dirs about each normal) that hit occupied voxels within distance."""
    t, b = _frames(nrm)
    sx, sy, sz = g.shape
    steps = np.arange(2.0 * h, distance, h)
    out = np.empty(len(pos))
    for a in range(0, len(pos), chunk):
        sl = slice(a, a + chunk)
        world = dirs[None, :, 0:1] * t[sl, None] + dirs[None, :, 1:2] * b[sl, None] + dirs[None, :, 2:3] * nrm[sl, None]
        start = pos[sl, None, :] + 1.5 * h * nrm[sl, None, :]
        hit = np.zeros(world.shape[:2], bool)
        for d in steps:
            q = g.coords((start + d * world).reshape(-1, 3)).round().astype(np.int64)
            inside = (q >= 0).all(1) & (q[:, 0] < sx) & (q[:, 1] < sy) & (q[:, 2] < sz)
            v = np.zeros(len(q), bool)
            qi = q[inside]
            v[inside] = occ[qi[:, 0], qi[:, 1], qi[:, 2]]
            hit |= v.reshape(hit.shape)
            if hit.all():
                break
        out[sl] = hit.mean(1)
    return out


def bake_ao(
    positions: np.ndarray,
    normals: np.ndarray,
    radius: np.ndarray | None = None,
    distance: float | None = None,
    rays: int = 24,
    h: float | None = None,
    res: int = 128,
    chunk: int = 4096,
) -> np.ndarray:
    """Per-splat ambient occlusion in [0, 1] (1 = open sky). Rays of length ``distance``
    (default a fifth of the object's size) march through an occupancy grid of the splats."""
    pos = np.asarray(positions, np.float64)
    nrm = np.asarray(normals, np.float64)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    ext = float((pos.max(0) - pos.min(0)).max())
    distance = float(distance or 0.2 * ext)
    h = h or _auto_h(pos, radius, res)
    g, occ = _occupancy(pos, h, distance)
    return 1.0 - _hits(g, occ, pos, nrm, _hemisphere(rays), distance, h, chunk)
