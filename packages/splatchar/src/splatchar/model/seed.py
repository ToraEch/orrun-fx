# SPDX-License-Identifier: GPL-3.0-or-later
"""Seed 2D surfels on a field model, keeping hard edges hard.

Surfels are placed on the exact zero set (samples are projected with Newton steps on the
field) and take the field gradient as their normal, so flat panels are exactly flat.

``crease=True`` adds the hard-surface treatment from docs/research/hard-surface-splats.md:

* creases are mesh edges whose dihedral angle exceeds ``crease_angle``;
* ordinary surfels near a crease shrink across it so their footprint (2 sigma) never
  crosses the edge;
* rows of thin crease surfels run along every crease on both faces, set in by exactly
  their footprint, so the edge is covered right up to the line and nothing overhangs.

``quality`` measures the two failure modes on the surfels themselves, with no renderer:
overhang (how far footprints hang outside the solid, which reads as soft or fuzzy edges)
and holes (surface points whose accumulated opacity is under one half).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..surfels import sample_surface
from .contour import contour


@dataclass
class ModelSurfels:
    center: np.ndarray  # (N, 3)
    normal: np.ndarray  # (N, 3)
    tangent: np.ndarray  # (N, 3) first tangent axis (along the nearest crease when near one)
    scale: np.ndarray  # (N, 2) sigma along tangent and bitangent, metres
    opacity: np.ndarray  # (N,)
    owner: np.ndarray  # (N,) shape index into Recipe.shape_ids()
    crease: np.ndarray  # (N,) bool: part of a crease row

    def __len__(self) -> int:
        return len(self.center)

    @property
    def bitangent(self) -> np.ndarray:
        return np.cross(self.normal, self.tangent)

    def quaternions(self) -> np.ndarray:
        """Rotation (w, x, y, z) taking local x, y, z to tangent, bitangent, normal."""
        m = np.stack([self.tangent, self.bitangent, self.normal], -1)
        return _mat_to_quat(m)


def project(recipe, p: np.ndarray, iters: int = 4) -> np.ndarray:
    for _ in range(iters):
        d = recipe.distance(p)
        g = recipe.gradient(p)
        p = p - d[:, None] * g
    return p


def crease_edges(points: np.ndarray, tris: np.ndarray, angle_deg: float):
    """Mesh edges whose two faces meet at more than ``angle_deg``: (edges (E,2), face pairs (E,2))."""
    p = points[tris]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area2 = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(area2[:, None], 1e-30)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    f = np.tile(np.arange(len(tris)), 3)
    key = np.sort(e, 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, f = key[order], f[order]
    same = (key[1:] == key[:-1]).all(1)
    i = np.nonzero(same)[0]
    e2, f2 = key[i], np.stack([f[i], f[i + 1]], 1)
    cosang = np.einsum("ij,ij->i", fn[f2[:, 0]], fn[f2[:, 1]])
    sharp = cosang < np.cos(np.radians(angle_deg))
    return e2[sharp], f2[sharp], fn


def seed(
    recipe,
    spacing: float,
    crease: bool = True,
    crease_angle: float = 30.0,
    voxel: float | None = None,
    opacity: float = 0.95,
    sigma_per_spacing: float = 0.75,
    seed_: int = 0,
    edge_sigma: float | None = None,
) -> ModelSurfels:
    from scipy.spatial import cKDTree

    lo, hi = recipe.bounds()
    voxel = voxel or max(spacing, float(np.max(hi - lo)) / 200.0)
    pts, tris = contour(recipe.distance, recipe.gradient, lo, hi, voxel, mode="sharp")
    rng = np.random.default_rng(seed_)
    area = 0.5 * np.linalg.norm(np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]), axis=1)
    n = max(int(area.sum() / spacing**2), 1)
    ti, bary = sample_surface(pts, tris, n, rng)
    c = np.einsum("ij,ijk->ik", bary, pts[tris[ti]])
    c = project(recipe, c)
    nrm = recipe.gradient(c)
    sigma = sigma_per_spacing * spacing
    tan = _any_tangent(nrm)
    sc = np.full((len(c), 2), sigma)
    is_crease = np.zeros(len(c), bool)

    if crease:
        ce, cf, fn = crease_edges(pts, tris, crease_angle)
        if len(ce):
            a, b = pts[ce[:, 0]], pts[ce[:, 1]]
            # distance from each surfel to the nearest crease segment, and that segment's direction
            mid = 0.5 * (a + b)
            seglen = np.linalg.norm(b - a, axis=1)
            tree = cKDTree(mid)
            k = min(8, len(mid))
            _, nb = tree.query(c, k=k)
            nb = nb.reshape(len(c), -1)
            best = np.full(len(c), np.inf)
            bdir = np.zeros((len(c), 3))
            for j in range(nb.shape[1]):
                s = nb[:, j]
                ab = b[s] - a[s]
                t = np.clip(
                    np.einsum("ij,ij->i", c - a[s], ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-30), 0, 1
                )
                d = np.linalg.norm(c - (a[s] + t[:, None] * ab), axis=1)
                better = d < best
                best = np.where(better, d, best)
                bdir[better] = ab[better]
            near = best < 2.0 * sigma + 0.5 * voxel
            u = bdir - np.einsum("ij,ij->i", bdir, nrm)[:, None] * nrm
            un = np.linalg.norm(u, axis=1)
            ok = near & (un > 1e-12)
            tan[ok] = u[ok] / un[ok, None]
            # shrink across the crease so 2 sigma stays inside the face
            sc[ok, 1] = np.clip(0.5 * best[ok], 0.1 * sigma, sigma)
            # crease rows: along each crease, on both faces. Row k has across-sigma edge_sigma * 2^k and
            # sits 2 sigma in from the edge, so the footprint ends exactly at the edge and the soft fringe
            # of the first row is only ``edge_sigma`` wide (pixel-sharp when edge_sigma is under a pixel).
            sig_rows = []
            sk = edge_sigma or spacing / 40.0
            while sk < 0.25 * spacing:
                sig_rows.append(sk)
                sk *= 2.0
            sig_rows.append(0.25 * spacing)
            rows_c, rows_t, rows_s = [], [], []
            for side in (0, 1):
                fi = cf[:, side]
                tri = tris[fi]
                third = pts[tri].sum(1) - a - b  # the triangle's vertex opposite the crease edge
                ed = (b - a) / np.maximum(seglen[:, None], 1e-30)
                inward = np.cross(fn[fi], ed)
                flip = np.einsum("ij,ij->i", inward, third - mid) < 0
                inward[flip] *= -1
                m = np.maximum(np.ceil(seglen / (0.5 * spacing)).astype(int), 1)
                seg = np.repeat(np.arange(len(ce)), m)
                tt = (np.concatenate([np.arange(k_) for k_ in m]) + 0.5) / np.repeat(m, m)
                base = a[seg] + tt[:, None] * (b[seg] - a[seg])
                for sx in sig_rows:
                    rows_c.append(base + 2.0 * sx * inward[seg])
                    rows_t.append(ed[seg])
                    rows_s.append(np.stack([np.repeat(0.6 * seglen / m, m), np.full(len(seg), sx)], 1))
            rc = project(recipe, np.concatenate(rows_c), iters=3)
            rn = recipe.gradient(rc)
            rt = np.concatenate(rows_t)
            rt = rt - np.einsum("ij,ij->i", rt, rn)[:, None] * rn
            rt /= np.maximum(np.linalg.norm(rt, axis=1, keepdims=True), 1e-30)
            c = np.concatenate([c, rc])
            nrm = np.concatenate([nrm, rn])
            tan = np.concatenate([tan, rt])
            sc = np.concatenate([sc, np.concatenate(rows_s)])
            is_crease = np.concatenate([is_crease, np.ones(len(rc), bool)])

    tan = tan - np.einsum("ij,ij->i", tan, nrm)[:, None] * nrm
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-30)
    if crease:
        sc = fit_footprints(
            recipe,
            c,
            nrm,
            tan,
            sc,
            tol=0.02 * spacing,
            min_sigma=min(0.02 * sigma, 0.5 * (edge_sigma or spacing / 40.0)),
        )
    out = ModelSurfels(c, nrm, tan, sc, np.full(len(c), opacity), np.zeros(len(c), np.int64), is_crease)
    if crease:
        out = repair_holes(recipe, out, spacing, pts, tris, rng, min_sigma=0.5 * (edge_sigma or spacing / 40.0))
    out.owner = recipe.evaluate(out.center)[1]
    return out


def repair_holes(recipe, s: ModelSurfels, spacing, pts, tris, rng, min_sigma, rounds: int = 3) -> ModelSurfels:
    """Add small surfels wherever the surface is not covered (alpha under 0.5), fitted to the solid."""
    from scipy.spatial import cKDTree

    area = 0.5 * np.linalg.norm(np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]), axis=1)
    n = int(4 * area.sum() / spacing**2)
    sig = 0.25 * spacing
    for _ in range(rounds):
        ti, bary = sample_surface(pts, tris, n, rng)
        x = project(recipe, np.einsum("ij,ijk->ik", bary, pts[tris[ti]]))
        xn = recipe.gradient(x)
        holes = coverage(s, x, xn, spacing) < 0.6
        if not holes.any():
            break
        hx, hn = x[holes], xn[holes]
        # thin the hole points so new surfels are about one sigma apart
        keep = np.ones(len(hx), bool)
        tree = cKDTree(hx)
        for i in range(len(hx)):
            if keep[i]:
                for j in tree.query_ball_point(hx[i], sig):
                    if j > i:
                        keep[j] = False
        hx, hn = hx[keep], hn[keep]
        ht = _any_tangent(hn)
        hs = fit_footprints(recipe, hx, hn, ht, np.full((len(hx), 2), sig), tol=0.02 * spacing, min_sigma=min_sigma)
        s = ModelSurfels(
            np.concatenate([s.center, hx]),
            np.concatenate([s.normal, hn]),
            np.concatenate([s.tangent, ht]),
            np.concatenate([s.scale, hs]),
            np.concatenate([s.opacity, np.full(len(hx), s.opacity[0])]),
            np.zeros(len(s) + len(hx), np.int64),
            np.concatenate([s.crease, np.zeros(len(hx), bool)]),
        )
    return s


def fit_footprints(recipe, c, nrm, tan, sc, tol: float, min_sigma: float, iters: int = 12) -> np.ndarray:
    """Shrink each footprint, axis by axis, until its 2 sigma ellipse stays inside the solid.

    The exact field says where a footprint hangs past an edge or a corner, so this one rule
    handles creases met at any angle, corners where creases meet, and curved silhouettes."""
    sc = sc.copy()
    bt = np.cross(nrm, tan)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    todo = np.arange(len(c))
    for _ in range(iters):
        if len(todo) == 0:
            break
        worst = np.full(len(todo), -np.inf)
        wang = np.zeros(len(todo))
        for a_ in ang:
            q = c[todo] + 2.0 * (np.cos(a_) * sc[todo, :1] * tan[todo] + np.sin(a_) * sc[todo, 1:] * bt[todo])
            f = recipe.distance(q)
            better = f > worst
            worst = np.where(better, f, worst)
            wang = np.where(better, a_, wang)
        bad = worst > tol
        todo, wang = todo[bad], wang[bad]
        along = np.abs(np.cos(wang)) >= np.abs(np.sin(wang))
        sc[todo[along], 0] = np.maximum(sc[todo[along], 0] * 0.7, min_sigma)
        sc[todo[~along], 1] = np.maximum(sc[todo[~along], 1] * 0.7, min_sigma)
    return sc


def quality(
    recipe, s: ModelSurfels, spacing: float, n_check: int = 200_000, seed_: int = 1, debug: bool = False
) -> dict:
    """Overhang (metres) of each footprint at 2 sigma, and the hole fraction on the true surface."""
    from scipy.spatial import cKDTree

    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    t, bt = s.tangent, s.bitangent
    over = np.zeros(len(s))
    for a_ in ang:
        q = s.center + 2.0 * (np.cos(a_) * s.scale[:, :1] * t + np.sin(a_) * s.scale[:, 1:] * bt)
        over = np.maximum(over, recipe.distance(q))
    over = np.maximum(over, 0.0)

    # holes: accumulated opacity at points on the true surface
    lo, hi = recipe.bounds()
    voxel = max(spacing, float(np.max(hi - lo)) / 160.0)
    pts, tris = contour(recipe.distance, recipe.gradient, lo, hi, voxel, mode="sharp")
    rng = np.random.default_rng(seed_)
    ti, bary = sample_surface(pts, tris, n_check, rng)
    x = project(recipe, np.einsum("ij,ijk->ik", bary, pts[tris[ti]]))
    xn = recipe.gradient(x)
    alpha = coverage(s, x, xn, spacing)
    holes = alpha < 0.5
    ce, _, _ = crease_edges(pts, tris, 30.0)
    near = np.zeros(len(x), bool)
    if len(ce):
        dc, _ = cKDTree(0.5 * (pts[ce[:, 0]] + pts[ce[:, 1]])).query(x)
        near = dc < spacing
    extra = {"_alpha": alpha, "_x": x, "_near": near} if debug else {}
    return extra | {
        "surfels": int(len(s)),
        "crease_surfels": int(s.crease.sum()),
        "overhang_p99_m": float(np.percentile(over, 99)),
        "overhang_max_m": float(over.max()),
        "hole_fraction": float(holes.mean()),
        "mean_alpha": float(alpha.mean()),
        "hole_fraction_near_crease": float(holes[near].mean()) if near.any() else 0.0,
        "hole_fraction_elsewhere": float(holes[~near].mean()) if (~near).any() else 0.0,
    }


def coverage(s: ModelSurfels, x: np.ndarray, xn: np.ndarray, spacing: float, k: int = 160) -> np.ndarray:
    """Accumulated opacity of the surfels at surface points x with normals xn."""
    from scipy.spatial import cKDTree

    tree = cKDTree(s.center)
    rmax = 3.0 * float(s.scale.max())
    dist_, nb = tree.query(x, k=min(k, len(s)), distance_upper_bound=rmax)
    nb = nb.reshape(len(x), -1)
    dist_ = dist_.reshape(len(x), -1)
    trans = np.ones(len(x))
    for j in range(nb.shape[1]):
        ok = np.isfinite(dist_[:, j])
        i = np.where(ok, nb[:, j], 0)
        d = x - s.center[i]
        facing = np.einsum("ij,ij->i", xn, s.normal[i]) > 0.5
        plane = np.abs(np.einsum("ij,ij->i", d, s.normal[i])) < spacing
        u = np.einsum("ij,ij->i", d, s.tangent[i]) / np.maximum(s.scale[i, 0], 1e-30)
        v = np.einsum("ij,ij->i", d, np.cross(s.normal[i], s.tangent[i])) / np.maximum(s.scale[i, 1], 1e-30)
        w = s.opacity[i] * np.exp(-0.5 * (u * u + v * v))
        trans *= np.where(ok & facing & plane, 1.0 - w, 1.0)
    return 1.0 - trans


def _any_tangent(n: np.ndarray) -> np.ndarray:
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t = np.cross(n, a)
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Batch rotation matrices (N,3,3) to quaternions (w,x,y,z)."""
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = np.empty((len(m), 4))
    w = np.sqrt(np.maximum(1 + tr, 0)) / 2
    x = np.sqrt(np.maximum(1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 0)) / 2
    y = np.sqrt(np.maximum(1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 0)) / 2
    z = np.sqrt(np.maximum(1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2], 0)) / 2
    q[:, 0] = w
    q[:, 1] = np.copysign(x, m[:, 2, 1] - m[:, 1, 2])
    q[:, 2] = np.copysign(y, m[:, 0, 2] - m[:, 2, 0])
    q[:, 3] = np.copysign(z, m[:, 1, 0] - m[:, 0, 1])
    return q / np.linalg.norm(q, axis=1, keepdims=True)
