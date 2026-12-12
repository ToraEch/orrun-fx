# SPDX-License-Identifier: GPL-3.0-or-later
"""Field to mesh: dual contouring with exact Hermite data (sharp) or surface nets (smooth).

The recipe is evaluated on a regular grid. For every grid edge whose ends change sign, the
crossing is found by bisection on the exact field and its normal by the field's gradient.
Each cell with crossings gets one vertex:

* ``sharp`` (dual contouring, Ju et al. 2002): the point that best fits all the tangent
  planes in the cell (a small least-squares problem, solved with a truncated SVD and
  biased toward the mass point). Edges and corners land where planes meet, so a 90 degree
  edge stays a 90 degree edge, aligned with the grid or not.
* ``smooth`` (surface nets): the mass point of the crossings, which rounds every edge off.
  It is the baseline the sharp mode is measured against.

Faces are the quads around each crossing edge, split into triangles along the diagonal
that keeps the surface closest to the field.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def grid_for(lo, hi, voxel: float) -> tuple[np.ndarray, tuple[int, int, int]]:
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    n = np.maximum(np.ceil((hi - lo) / voxel).astype(int) + 1, 2)
    return lo, (int(n[0]), int(n[1]), int(n[2]))


def contour(
    dist: Callable[[np.ndarray], np.ndarray],
    grad: Callable[[np.ndarray], np.ndarray],
    lo,
    hi,
    voxel: float,
    mode: str = "sharp",
    svd_tol: float = 0.1,
    chunk: int = 1_000_000,
    max_cells: int = 40_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Mesh the zero set of ``dist`` inside [lo, hi] with cells of ``voxel`` metres. Returns (points, tris)."""
    origin, (nx, ny, nz) = grid_for(lo, hi, voxel)
    if nx * ny * nz > max_cells:
        raise ValueError(
            f"voxel {voxel * 1000:.3g} mm needs a {nx}x{ny}x{nz} grid ({nx * ny * nz / 1e6:.0f}M cells, over the "
            f"{max_cells / 1e6:.0f}M limit of this dense CPU contourer); use a coarser voxel"
        )
    gx = origin[0] + voxel * np.arange(nx)
    gy = origin[1] + voxel * np.arange(ny)
    gz = origin[2] + voxel * np.arange(nz)
    P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    D = np.concatenate([dist(P[s : s + chunk]) for s in range(0, len(P), chunk)]).reshape(nx, ny, nz)
    inside = D < 0

    ncx, ncy, ncz = nx - 1, ny - 1, nz - 1
    cell_index = -np.ones((ncx, ncy, ncz), np.int64)
    A = np.zeros((ncx, ncy, ncz, 3, 3))
    b = np.zeros((ncx, ncy, ncz, 3))
    msum = np.zeros((ncx, ncy, ncz, 3))
    mcnt = np.zeros((ncx, ncy, ncz))
    quads = []

    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        s0, s1 = inside[tuple(sl0)], inside[tuple(sl1)]
        cross = s0 != s1
        idx = np.argwhere(cross)  # grid vertex (i,j,k) of the edge's lower end
        if len(idx) == 0:
            continue
        step = np.zeros(3)
        step[axis] = voxel
        a = origin + idx * voxel
        da = D[tuple(idx.T)]
        db = D[tuple((idx + np.eye(3, dtype=int)[axis]).T)]
        # bisection on the exact field, seeded by the linear guess
        t0 = np.zeros(len(idx))
        t1 = np.ones(len(idx))
        fa = da.copy()
        for _ in range(12):
            tm = 0.5 * (t0 + t1)
            fm = dist(a + tm[:, None] * step)
            same = np.sign(fm) == np.sign(fa)
            t0 = np.where(same, tm, t0)
            fa = np.where(same, fm, fa)
            t1 = np.where(same, t1, tm)
        del db
        x = a + (0.5 * (t0 + t1))[:, None] * step
        nrm = grad(x)
        # the 4 cells sharing this edge
        o1, o2 = [ax for ax in range(3) if ax != axis]
        cells = []
        for d1, d2 in ((0, 0), (-1, 0), (-1, -1), (0, -1)):
            c = idx.copy()
            c[:, o1] += d1
            c[:, o2] += d2
            cells.append(c)
        valid = np.ones(len(idx), bool)
        for c in cells:
            valid &= (c >= 0).all(1) & (c[:, 0] < ncx) & (c[:, 1] < ncy) & (c[:, 2] < ncz)
        for c in cells:
            cc = c[valid]
            ci = tuple(cc.T)
            nn = nrm[valid]
            xx = x[valid]
            np.add.at(A, ci, nn[:, :, None] * nn[:, None, :])
            np.add.at(b, ci, nn * np.einsum("ij,ij->i", nn, xx)[:, None])
            np.add.at(msum, ci, xx)
            np.add.at(mcnt, ci, 1.0)
        # The cell loop runs counter-clockwise in the (o1, o2) plane, so its quad normal is +axis
        # for axes 0 and 2 and -axis for axis 1. Outward is +axis when the lower end is inside.
        flip = s0[tuple(idx.T)] ^ (axis == 1)
        quads.append((np.stack([c[valid] for c in cells], 1), flip[valid], axis))

    active = mcnt > 0
    act_idx = np.argwhere(active)
    cell_index[active] = np.arange(len(act_idx))
    mass = msum[active] / mcnt[active][:, None]
    if mode == "smooth":
        verts = mass
    else:
        Aa, ba = A[active], b[active]
        rhs = ba - np.einsum("nij,nj->ni", Aa, mass)
        U, S, Vt = np.linalg.svd(Aa)
        Sinv = np.where(S > svd_tol * S[:, :1], 1.0 / np.maximum(S, 1e-30), 0.0)
        dx = np.einsum("nji,nj,nkj,nk->ni", Vt, Sinv, U, rhs)
        verts = mass + dx
        # keep each vertex within its cell (slightly padded) so folds cannot appear
        cmin = origin + act_idx * voxel
        verts = np.clip(verts, cmin - 0.5 * voxel, cmin + 1.5 * voxel)

    tris = []
    for cells, flip, _axis in quads:
        q = cell_index[tuple(cells.reshape(-1, 3).T)].reshape(-1, 4)
        q = np.where(flip[:, None], q, q[:, ::-1])
        tris.append(_split_quads(q, verts, dist))
    tris = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
    return verts, tris


def _split_quads(q: np.ndarray, v: np.ndarray, dist) -> np.ndarray:
    """Split each quad along the diagonal whose midpoint lies closer to the zero set."""
    m02 = 0.5 * (v[q[:, 0]] + v[q[:, 2]])
    m13 = 0.5 * (v[q[:, 1]] + v[q[:, 3]])
    use02 = np.abs(dist(m02)) <= np.abs(dist(m13))
    t02 = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 0)
    t13 = np.concatenate([q[:, [0, 1, 3]], q[:, [1, 2, 3]]], 0)
    pick = np.concatenate([use02, use02])
    return np.where(pick[:, None], t02, t13)
