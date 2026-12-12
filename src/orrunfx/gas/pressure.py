# SPDX-License-Identifier: GPL-3.0-or-later
"""Pressure solve on the sparse grid: conjugate gradients with a multigrid preconditioner (MGPCG).

The system is the 7-point Poisson stencil over FLUID voxels: AIR neighbours (outside the active region,
open domain sides) hold pressure 0, SOLID neighbours (colliders, closed walls) add no flux. Plain
conjugate gradients needs hundreds of iterations on a big grid; one multigrid V-cycle per iteration as
a preconditioner brings that to about ten whatever the size (McAdams, Sifakis and Teran 2010).

Coarse levels are ``TileGrid``s themselves, with voxels twice the size per level, so the sparse layout
and kernels are shared: a coarse voxel is FLUID when any of its eight children is, SOLID when all are.
Damped Jacobi smooths every level, which keeps the V-cycle symmetric (CG needs that) and runs fully in
parallel. Everything is gather-only: no atomics, same answer every run.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .grid import TILE, GridView, TileGrid, index, kind_at, voxel_of


@wp.func
def neighbours(g: GridView, kind: wp.array(dtype=wp.int32), x: wp.array(dtype=float), i: int, j: int, k: int):
    """(diagonal, sum of FLUID neighbours' x) of the Poisson row at (i, j, k)."""
    diag = float(0.0)
    s = float(0.0)
    for q in range(6):
        a = i
        b = j
        c = k
        if q == 0:
            a = i - 1
        elif q == 1:
            a = i + 1
        elif q == 2:
            b = j - 1
        elif q == 3:
            b = j + 1
        elif q == 4:
            c = k - 1
        else:
            c = k + 1
        kd = kind_at(g, kind, a, b, c)
        if kd != 2:
            diag += 1.0
        if kd == 1:
            s += x[index(g, a, b, c)]
    return diag, s


@wp.kernel
def k_apply(g: GridView, kind: wp.array(dtype=wp.int32), x: wp.array(dtype=float), out: wp.array(dtype=float)):
    n, i, j, k = voxel_of(g, wp.tid())
    if kind[n] != 1:
        out[n] = 0.0
        return
    d, s = neighbours(g, kind, x, i, j, k)
    out[n] = d * x[n] - s


@wp.kernel
def k_residual(g: GridView, kind: wp.array(dtype=wp.int32), x: wp.array(dtype=float), b: wp.array(dtype=float), r: wp.array(dtype=float)):
    n, i, j, k = voxel_of(g, wp.tid())
    if kind[n] != 1:
        r[n] = 0.0
        return
    d, s = neighbours(g, kind, x, i, j, k)
    r[n] = b[n] - (d * x[n] - s)


@wp.kernel
def k_jacobi(g: GridView, kind: wp.array(dtype=wp.int32), x: wp.array(dtype=float), b: wp.array(dtype=float),
             out: wp.array(dtype=float), omega: float):
    n, i, j, k = voxel_of(g, wp.tid())
    if kind[n] != 1:
        out[n] = 0.0
        return
    d, s = neighbours(g, kind, x, i, j, k)
    if d == 0.0:  # a voxel walled in on every side: no equation
        out[n] = 0.0
        return
    out[n] = x[n] + omega * (b[n] - (d * x[n] - s)) / d


@wp.kernel
def k_coarsen_kind(f: GridView, fkind: wp.array(dtype=wp.int32), c: GridView, ckind: wp.array(dtype=wp.int32)):
    n, i, j, k = voxel_of(c, wp.tid())
    fluid = int(0)
    solid = int(0)
    for a in range(2):
        for b in range(2):
            for d in range(2):
                kd = kind_at(f, fkind, 2 * i + a, 2 * j + b, 2 * k + d)
                if kd == 1:
                    fluid += 1
                elif kd == 2:
                    solid += 1
    out = int(0)
    if fluid > 0:
        out = 1
    elif solid == 8:
        out = 2
    ckind[n] = out


@wp.kernel
def k_restrict(f: GridView, fr: wp.array(dtype=float), c: GridView, ckind: wp.array(dtype=wp.int32), cb: wp.array(dtype=float)):
    """Coarse right-hand side: half the sum of the eight children (the stencil has no 1/h^2, so a coarse
    row is 4x a fine one; 4 x mean = sum / 2)."""
    n, i, j, k = voxel_of(c, wp.tid())
    if ckind[n] != 1:
        cb[n] = 0.0
        return
    s = float(0.0)
    for a in range(2):
        for b in range(2):
            for d in range(2):
                m = index(f, 2 * i + a, 2 * j + b, 2 * k + d)
                if m >= 0:
                    s += fr[m]
    cb[n] = 0.5 * s


@wp.kernel
def k_prolong_add(f: GridView, fkind: wp.array(dtype=wp.int32), fx: wp.array(dtype=float), c: GridView, cx: wp.array(dtype=float)):
    n, i, j, k = voxel_of(f, wp.tid())
    if fkind[n] != 1:
        return
    m = index(c, i >> 1, j >> 1, k >> 1)
    if m >= 0:
        fx[n] = fx[n] + cx[m]


@wp.kernel
def k_axpy(g: GridView, a: wp.array(dtype=float), x: wp.array(dtype=float), y: wp.array(dtype=float), sign: float):
    """y += sign * a[0] * x  (a is a one-value device array, so no host round trip)."""
    n, i, j, k = voxel_of(g, wp.tid())
    y[n] = y[n] + sign * a[0] * x[n]


@wp.kernel
def k_xpay(g: GridView, x: wp.array(dtype=float), beta: wp.array(dtype=float), p: wp.array(dtype=float)):
    """p = x + beta[0] * p."""
    n, i, j, k = voxel_of(g, wp.tid())
    p[n] = x[n] + beta[0] * p[n]


@wp.kernel
def k_ratio(num: wp.array(dtype=float), den: wp.array(dtype=float), out: wp.array(dtype=float)):
    d = den[0]
    if d == 0.0:
        out[0] = 0.0
    else:
        out[0] = num[0] / d


class Level:
    def __init__(self, grid: TileGrid):
        self.grid = grid
        for name in ("x", "b", "r", "t"):
            grid.add_field(name)
        grid.add_field("kind", wp.int32)


class PressureSolver:
    """MGPCG on a TileGrid. Call ``solve(kind, rhs, p)``; ``p`` is the warm start and the answer."""

    def __init__(self, grid: TileGrid, tolerance: float = 1.0e-4, max_iterations: int = 200,
                 smooth: int = 2, coarse_iterations: int = 40, omega: float = 2.0 / 3.0, multigrid: bool = True):
        self.grid = grid
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.smooth = smooth
        self.coarse_iterations = coarse_iterations
        self.omega = omega
        self.multigrid = multigrid
        self.levels: list[Level] = []
        self._topology = None
        self.last_iterations = 0
        self.last_residual = 0.0
        for name in ("pcg_r", "pcg_z", "pcg_p", "pcg_ap"):
            grid.add_field(name)
        d = grid.device
        self._s = {k: wp.zeros(1, dtype=float, device=d) for k in ("rz", "pap", "alpha", "beta", "rz_new")}

    # -- hierarchy -----------------------------------------------------------
    def _build_levels(self, kind: wp.array) -> None:
        """Coarse grids for the current fine topology (rebuilt when tiles change)."""
        g = self.grid
        key = (g.n_active, g.active_tiles().tobytes())
        if key != self._topology:
            self._topology = key
            self.levels = []
            tiles = g.active_tiles()
            shape = np.array(g.shape)
            dx = g.dx
            while self.multigrid and len(tiles) > 1 and max(shape) > 2 * TILE:
                tiles = np.unique(tiles >> 1, axis=0)
                shape = (shape + 1) // 2
                dx *= 2.0
                hi = g.origin + shape * dx
                cg = TileGrid(g.origin, hi, dx, device=g.device, capacity=len(tiles), closed=g.closed, wind=g.wind)
                if cg.shape != tuple(int(s) for s in shape):  # float rounding of the box: force the size
                    raise RuntimeError("coarse grid size mismatch")
                mask = np.zeros(cg.tiles_shape, dtype=bool)
                mask[tuple(tiles.T)] = True
                lvl = Level(cg)
                cg.set_tiles(mask)
                self.levels.append(lvl)
                if len(self.levels) >= 8:
                    break
        # kinds follow the fine kinds every solve (colliders move)
        fine_view, fine_kind = g.view, kind
        for lvl in self.levels:
            cg = lvl.grid
            wp.launch(k_coarsen_kind, cg.threads, [fine_view, fine_kind, cg.view, cg["kind"]], device=g.device)
            fine_view, fine_kind = cg.view, cg["kind"]

    # -- preconditioner --------------------------------------------------------
    def _smooth(self, view, kind, x, b, tmp, count: int, n: int) -> None:
        for _ in range(count):
            wp.launch(k_jacobi, n, [view, kind, x, b, tmp, self.omega], device=self.grid.device)
            wp.copy(x, tmp)

    def _vcycle(self, b: wp.array, z: wp.array, kind: wp.array) -> None:
        g = self.grid
        d = g.device
        z.zero_()
        tmp = g.add_field("mg_t")
        if not self.levels:
            self._smooth(g.view, kind, z, b, tmp, self.coarse_iterations, g.threads)
            return
        r = g.add_field("mg_r")
        self._smooth(g.view, kind, z, b, tmp, self.smooth, g.threads)
        wp.launch(k_residual, g.threads, [g.view, kind, z, b, r], device=d)
        self._down(0, g.view, r)
        wp.launch(k_prolong_add, g.threads, [g.view, kind, z, self.levels[0].grid.view, self.levels[0].grid["x"]], device=d)
        self._smooth(g.view, kind, z, b, tmp, self.smooth, g.threads)

    def _down(self, li: int, fine_view, fine_r) -> None:
        lvl = self.levels[li]
        cg = lvl.grid
        d = cg.device
        n = cg.threads
        wp.launch(k_restrict, n, [fine_view, fine_r, cg.view, cg["kind"], cg["b"]], device=d)
        cg["x"].zero_()
        last = li == len(self.levels) - 1
        if last:
            self._smooth(cg.view, cg["kind"], cg["x"], cg["b"], cg["t"], self.coarse_iterations, n)
            return
        self._smooth(cg.view, cg["kind"], cg["x"], cg["b"], cg["t"], self.smooth, n)
        wp.launch(k_residual, n, [cg.view, cg["kind"], cg["x"], cg["b"], cg["r"]], device=d)
        self._down(li + 1, cg.view, cg["r"])
        nxt = self.levels[li + 1].grid
        wp.launch(k_prolong_add, n, [cg.view, cg["kind"], cg["x"], nxt.view, nxt["x"]], device=d)
        self._smooth(cg.view, cg["kind"], cg["x"], cg["b"], cg["t"], self.smooth, n)

    # -- solve -----------------------------------------------------------------
    def _dot(self, a: wp.array, b: wp.array, out: wp.array) -> None:
        wp.utils.array_inner(a, b, out=out)

    def solve(self, kind: wp.array, rhs: wp.array, p: wp.array) -> dict:
        """Solve A p = rhs over FLUID voxels, starting from the values already in ``p``."""
        g = self.grid
        d = g.device
        n = g.threads
        if n == 0:
            return {"iterations": 0, "residual": 0.0}
        self._build_levels(kind)
        r, z, q, ap = g["pcg_r"], g["pcg_z"], g["pcg_p"], g["pcg_ap"]
        s = self._s
        wp.launch(k_residual, n, [g.view, kind, p, rhs, r], device=d)
        bnorm = float(np.abs(rhs.numpy()).max()) if rhs.size else 0.0
        target = self.tolerance * max(bnorm, 1e-30)
        res = float(np.abs(r.numpy()).max())
        it = 0
        if res > target:
            self._precondition(r, z, kind)
            wp.copy(q, z)
            self._dot(r, z, s["rz"])
            while it < self.max_iterations:
                it += 1
                wp.launch(k_apply, n, [g.view, kind, q, ap], device=d)
                self._dot(q, ap, s["pap"])
                wp.launch(k_ratio, 1, [s["rz"], s["pap"], s["alpha"]], device=d)
                wp.launch(k_axpy, n, [g.view, s["alpha"], q, p, 1.0], device=d)
                wp.launch(k_axpy, n, [g.view, s["alpha"], ap, r, -1.0], device=d)
                res = float(np.abs(r.numpy()).max())
                if res <= target:
                    break
                self._precondition(r, z, kind)
                self._dot(r, z, s["rz_new"])
                wp.launch(k_ratio, 1, [s["rz_new"], s["rz"], s["beta"]], device=d)
                wp.copy(s["rz"], s["rz_new"])
                wp.launch(k_xpay, n, [g.view, z, s["beta"], q], device=d)
        self.last_iterations = it
        self.last_residual = res / max(bnorm, 1e-30)
        return {"iterations": it, "residual": self.last_residual}

    def _precondition(self, r: wp.array, z: wp.array, kind: wp.array) -> None:
        if self.multigrid:
            self._vcycle(r, z, kind)
        else:  # plain Jacobi preconditioner: z = r / diag (a single damped sweep from zero with omega 1)
            z.zero_()
            tmp = self.grid.add_field("mg_t")
            wp.launch(k_jacobi, self.grid.threads, [self.grid.view, kind, z, r, tmp, 1.0], device=self.grid.device)
            wp.copy(z, tmp)
