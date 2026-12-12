# SPDX-License-Identifier: GPL-3.0-or-later
"""The field body: bones, organs, muscles and fat as one signed distance field.

The inner field (``muscles.MuscleField``) folds bones, organs and muscles together
with each part's own blend. The outer field is the body's surface. Every row is
grown by its owner's fat thickness (a round cone offset outward is again a round
cone), and all rows are folded with one wide skin blend, so fat fills the hollows
between muscles the way subcutaneous fat does. Splats ride on the outer surface
through the simulated skin sheet; no mesh is needed.

Everything here is the numpy reference. Rows that cannot change the result are
culled exactly (the polynomial smooth minimum returns the plain minimum once two
distances differ by more than the blend), so large grids stay cheap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .anatomy import FatLayer
from .muscles import MuscleField, PosedField, round_cone_sdf, smin

BLOCK = 4096  # points per block in grid evaluation
BRICK = 0.06  # metres, size of the spatial cells points are grouped by before blocking


def _fold(points: np.ndarray, a, b, ra, rb, k, rows=None) -> np.ndarray:
    """Smooth union of round-cone rows in row order, culling rows that cannot matter."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    rows = np.arange(len(ra)) if rows is None else np.asarray(rows)
    out = np.empty(len(p))
    if not len(rows):
        out.fill(np.inf)
        return out
    a, b, ra, rb, k = a[rows], b[rows], ra[rows], rb[rows], k[rows]
    centre = 0.5 * (a + b)
    reach = 0.5 * np.linalg.norm(b - a, axis=1) + np.maximum(ra, rb)
    kmax = float(k.max())
    cc = np.einsum("ij,ij->i", centre, centre)
    aa = np.einsum("ij,ij->i", a, a)
    # blocks of nearby points cull far more rows than blocks in input order
    cell = np.floor((p - p.min(0)) / BRICK).astype(np.int64) if len(p) > BLOCK else np.zeros((len(p), 3), np.int64)
    order = np.lexsort((cell[:, 2], cell[:, 1], cell[:, 0]))
    for s in range(0, len(p), BLOCK):
        sel = order[s : s + BLOCK]
        q = p[sel]
        cand = np.arange(len(ra))
        if len(ra) > 64:
            # whole-block cull: bound the field over the block with the rows nearest its centre,
            # then keep only rows that can come within that bound of some point in the block
            bc = 0.5 * (q.min(0) + q.max(0))
            br = float(np.linalg.norm(q - bc, axis=1).max())
            dcb = np.linalg.norm(centre - bc, axis=1)
            near = np.argpartition(dcb, 63)[:64]
            ub = (np.linalg.norm(q[:, None] - a[near][None], axis=2) - ra[near][None]).min(1).max()
            cand = np.nonzero(dcb - reach - br <= ub + 3 * kmax)[0]
        ca, cra = a[cand], ra[cand]
        qq = np.einsum("ij,ij->i", q, q)[:, None]
        dc = np.sqrt(np.maximum(qq - 2 * q @ centre[cand].T + cc[cand][None], 0.0))
        lower = dc - reach[cand][None]  # no point of row r is closer than this
        da = np.sqrt(np.maximum(qq - 2 * q @ ca.T + aa[cand][None], 0.0))
        upper = (da - cra[None]).min(1)  # some row is at least this close
        live = lower <= (upper + 3 * kmax)[:, None]  # margin so a skipped row changes nothing
        d = np.full(len(q), np.inf)
        for c in np.nonzero(live.any(0))[0]:
            r = cand[c]
            idx = np.nonzero(live[:, c])[0]
            di = round_cone_sdf(q[idx], a[r], b[r], ra[r], rb[r])
            cur = d[idx]
            first = np.isinf(cur)
            d[idx] = np.where(first, di, smin(np.where(first, di, cur), di, k[r]))
        out[sel] = d
    return out


@dataclass
class PosedBody:
    inner: PosedField
    fat: np.ndarray  # (M,) metres per row
    skin_k: float
    density: np.ndarray  # (M,) kg/m3 per row (bone 1900, muscle 1060, organ as given)
    softness: np.ndarray  # (M,) 0 rigid .. 1 very soft

    def primitives(self) -> dict:
        """Outer rows for GPU kernels, already grown by their fat: the surface is
        d = +inf; for each row, d = smin(d, round_cone(a, b, ra, rb), k)."""
        f = self.inner
        return {
            "a": f.a,
            "b": f.b,
            "ra": f.ra + self.fat,
            "rb": f.rb + self.fat,
            "k": np.full(len(f.ra), self.skin_k),
            "owner": list(f.owner),
            "fat": self.fat,
            "density": self.density,
            "softness": self.softness,
        }

    def sdf(self, points: np.ndarray) -> np.ndarray:
        """Signed distance to the body's outer surface (skin), negative inside."""
        f = self.inner
        return _fold(points, f.a, f.b, f.ra + self.fat, f.rb + self.fat, np.full(len(f.ra), self.skin_k))

    def inner_sdf(self, points: np.ndarray) -> np.ndarray:
        """Signed distance to bones, organs and muscles (under the fat)."""
        f = self.inner
        return _fold(points, f.a, f.b, f.ra, f.rb, f.k)

    def gradient(self, points: np.ndarray, eps: float = 2e-4, inner: bool = False) -> np.ndarray:
        fn = self.inner_sdf if inner else self.sdf
        p = np.asarray(points, np.float64).reshape(-1, 3)
        g = np.stack([fn(p + e) - fn(p - e) for e in np.eye(3) * eps], 1) / (2 * eps)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)

    def project(self, points: np.ndarray, steps: int = 4) -> np.ndarray:
        """Move points onto the outer surface along the field's gradient."""
        p = np.asarray(points, np.float64).reshape(-1, 3).copy()
        for _ in range(steps):
            p -= self.sdf(p)[:, None] * self.gradient(p)
        return p

    def fat_depth(self, points: np.ndarray) -> np.ndarray:
        """Distance from the skin inward to muscle, organ or bone at each point."""
        return self.inner_sdf(points) - self.sdf(points)

    def bounds(self, pad: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
        f = self.inner
        r = np.maximum(f.ra, f.rb) + self.fat
        lo = np.minimum(f.a - r[:, None], f.b - r[:, None]).min(0) - pad - self.skin_k
        hi = np.maximum(f.a + r[:, None], f.b + r[:, None]).max(0) + pad + self.skin_k
        return lo, hi

    def mesh(self, voxel: float = 0.006, inner: bool = False, project: bool = True):
        """Extract the surface as a quad mesh (surface nets). Returns (points, quads)."""
        lo, hi = self.bounds()
        return surface_nets(self.inner_sdf if inner else self.sdf, lo, hi, voxel, project_fn=self if project else None)

    def sample(self, n: int, voxel: float = 0.006, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """n points spread evenly over the outer surface, with their outward normals."""
        pts, quads = self.mesh(voxel)
        tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        p = pts[tri]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(tri), n, p=area / area.sum())
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
        q = p[pick, 0] + u[:, None] * (p[pick, 1] - p[pick, 0]) + v[:, None] * (p[pick, 2] - p[pick, 0])
        q = self.project(q, 3)
        return q, self.gradient(q)


class BodyField:
    """Rest data of a character's field body; ``at_pose`` gives a posed body."""

    def __init__(self, ch, field: MuscleField | None = None):
        self.ch = ch
        self.field = field or MuscleField(ch)
        self.fat_layer = getattr(ch, "fat_layer", None) or FatLayer()
        organs = {f"organ:{o.name}": o for o in getattr(ch, "organs", [])}
        self._organs = organs

    def _prop(self, owner: str, name: str, bone: float, muscle: float) -> float:
        if owner.startswith("bone:"):
            return bone
        organ = self._organs.get(owner)
        return float(getattr(organ, name)) if organ else muscle

    def at_pose(self, world=None, activations=None) -> PosedBody:
        f = self.field.at_pose(world, activations)
        fl = self.fat_layer
        # per-row fat, density and softness do not depend on the pose: worked out once
        # (like MuscleField, the field reads the anatomy at its first pose; edit it -> new field)
        key = tuple(f.owner)
        if getattr(self, "_rows_key", None) != key:
            fat = fl.row_thickness(f.owner)
            density = np.array([self._prop(o, "density", 1900.0, 1060.0) for o in f.owner])
            soft = np.array([self._prop(o, "softness", 0.0, 0.3) for o in f.owner])
            self._rows_key, self._rows = key, (fat, density, soft)
        fat, density, soft = self._rows
        return PosedBody(f, fat.copy(), fl.skin_blend, density.copy(), soft.copy())


# ---------------------------------------------------------------- surface extraction
def sdf_grid(fn, lo, hi, voxel: float, coarse: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Field values on a regular lattice: (values (nx, ny, nz), lattice origin).

    A coarse pass every ``coarse`` voxels finds the narrow band; only lattice points
    near the surface are evaluated exactly. Far points keep the nearest coarse value,
    which has the right sign because a distance field changes no faster than distance."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    n = np.maximum(np.ceil((hi - lo) / voxel).astype(int) + 1, 2)
    axes = [lo[i] + voxel * np.arange(n[i]) for i in range(3)]
    if coarse <= 1 or n.min() < 3 * coarse:
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        return fn(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)).reshape(n), lo
    cax = [np.arange(0, n[i] + coarse - 1, coarse) for i in range(3)]
    CX, CY, CZ = np.meshgrid(*[lo[i] + voxel * cax[i] for i in range(3)], indexing="ij")
    cv = fn(np.stack([CX.ravel(), CY.ravel(), CZ.ravel()], 1)).reshape(CX.shape)
    # nearest coarse sample of every fine lattice point
    near = [np.minimum(np.rint(np.arange(n[i]) / coarse).astype(int), len(cax[i]) - 1) for i in range(3)]
    vals = cv[np.ix_(*near)].copy()
    band = voxel * coarse * np.sqrt(3) + voxel
    todo = np.argwhere(np.abs(vals) < band)
    if len(todo):
        pts = lo + voxel * todo
        vals[tuple(todo.T)] = fn(pts)
    return vals, lo


def surface_nets(fn, lo, hi, voxel: float, project_fn=None):
    """Naive surface nets: one vertex per cell the surface crosses, one quad per crossed
    lattice edge, wound so normals point outward (toward positive values)."""
    f, origin = sdf_grid(fn, lo, hi, voxel)
    nx, ny, nz = f.shape
    inside = f < 0
    # cells with a sign change
    c = np.zeros((nx - 1, ny - 1, nz - 1), np.int8)
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for i, j, k in corners:
        c += inside[i : nx - 1 + i, j : ny - 1 + j, k : nz - 1 + k]
    active = (c > 0) & (c < 8)
    cell_ids = -np.ones(active.shape, np.int64)
    cells = np.argwhere(active)
    cell_ids[tuple(cells.T)] = np.arange(len(cells))
    # vertex = mean of edge crossings inside each active cell
    acc = np.zeros((len(cells), 3))
    cnt = np.zeros(len(cells))
    edges = []  # the 12 edges of a cell
    for ax in range(3):
        for u in (0, 1):
            for v in (0, 1):
                e0 = [0, 0, 0]
                o1, o2 = [a for a in range(3) if a != ax]
                e0[o1], e0[o2] = u, v
                e1 = list(e0)
                e1[ax] = 1
                edges.append((tuple(e0), tuple(e1)))
    ci, cj, ck = cells.T
    for e0, e1 in edges:
        f0 = f[ci + e0[0], cj + e0[1], ck + e0[2]]
        f1 = f[ci + e1[0], cj + e1[1], ck + e1[2]]
        cross = (f0 < 0) != (f1 < 0)
        t = np.where(cross, f0 / np.where(cross, f0 - f1, 1.0), 0.0)
        pos = np.stack([ci, cj, ck], 1) + np.array(e0) + t[:, None] * (np.array(e1) - np.array(e0))
        acc += np.where(cross[:, None], pos, 0.0)
        cnt += cross
    verts = origin + voxel * acc / np.maximum(cnt, 1)[:, None]
    # quads around each crossed lattice edge
    quads = []
    for axis in range(3):
        o1, o2 = [a for a in range(3) if a != axis]
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        a0, a1 = inside[tuple(sl0)], inside[tuple(sl1)]
        cross = a0 != a1
        idx = np.argwhere(cross)
        # the edge must have all four neighbouring cells inside the grid
        ok = (idx[:, o1] >= 1) & (idx[:, o2] >= 1) & (idx[:, o1] < f.shape[o1] - 1) & (idx[:, o2] < f.shape[o2] - 1)
        idx = idx[ok]
        outward_pos = a0[tuple(idx.T)]  # inside at the low end: the surface faces +axis
        quad = []
        for d1, d2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
            cidx = idx.copy()
            cidx[:, o1] -= 1 - d1
            cidx[:, o2] -= 1 - d2
            quad.append(cell_ids[tuple(cidx.T)])
        q = np.stack(quad, 1)
        # (o1, o2, axis) is right-handed for axis 0 and 2, left-handed for axis 1
        flip = outward_pos ^ (axis == 1)
        q = np.where(flip[:, None], q, q[:, ::-1])
        quads.append(q)
    quads = np.concatenate(quads) if quads else np.zeros((0, 4), np.int64)
    quads = quads[(quads >= 0).all(1)]
    if project_fn is not None and len(verts):
        verts = project_fn.project(verts, 2)
    return verts, quads
