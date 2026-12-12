"""Layer order for garments: inner layers first, each outer one starting clear of what is under it.

Marvelous Designer lets a pattern be put on a layer: 0 next to the body, higher numbers outside. Here a
garment has a ``layer`` (and a panel may override it). Before a simulation starts, every vertex of a
higher layer that its placement left inside, or too close to, a lower layer is pushed out along the
direction away from the body, until it is ``gap`` clear of the highest lower layer at that spot. The
push is spread over the vertex's neighbours, fading out, so the cloth moves as a sheet and does not
spike. The solver then keeps the order: ZOZO's contact never lets cloth pass through cloth.

"Away from the body" is measured from the nearest point on the obstacles (a character's collision
mesh, collider boxes). With none, from the vertical axis through the garments' middle. A lower layer
counts at a vertex where it covers the same spot of the body from the same side: its own nearest body
point is close and its direction from the body agrees.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

LAYER_CLEARANCE = 4.0e-3  # clearance between a layer and the one under it at the start [m]
SAME_SIDE = 0.7  # cosine: a lower layer counts where its direction from the body is this close to ours
SPREAD_DISTANCE = 0.06  # a push fades out over this much cloth around it [m]


def closest_on_triangles(p: np.ndarray, points: np.ndarray, tris: np.ndarray, k: int = 24) -> np.ndarray:
    """Nearest point on a triangle mesh for each of ``p`` (checked against the triangles nearest each)."""
    p = np.asarray(p, float).reshape(-1, 3)
    a, b, c = (points[tris[:, i]] for i in range(3))
    centre = (a + b + c) / 3.0
    k = min(k, len(tris))
    _, cand = cKDTree(centre).query(p, k=k)
    cand = np.asarray(cand).reshape(len(p), k)
    q = np.repeat(p, k, axis=0)
    best = _closest_point_triangle(q, a[cand.ravel()], b[cand.ravel()], c[cand.ravel()]).reshape(len(p), k, 3)
    d = np.linalg.norm(best - p[:, None, :], axis=2)
    return best[np.arange(len(p)), np.argmin(d, axis=1)]


def _closest_point_triangle(p, a, b, c) -> np.ndarray:
    """Vectorised closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(denom != 0, vb / denom, 0.0)
        w = np.where(denom != 0, vc / denom, 0.0)
        out = a + ab * v[:, None] + ac * w[:, None]  # inside the face
        t_ab = np.clip(d1 / (d1 - d3), 0, 1)
        t_ac = np.clip(d2 / (d2 - d6), 0, 1)
        t_bc = np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1)
    on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    on_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    out = np.where(on_bc[:, None], b + (c - b) * np.nan_to_num(t_bc)[:, None], out)
    out = np.where(on_ac[:, None], a + ac * np.nan_to_num(t_ac)[:, None], out)
    out = np.where(on_ab[:, None], a + ab * np.nan_to_num(t_ab)[:, None], out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, out)
    return out


def _anchors(x: np.ndarray, obstacles: Sequence[tuple[np.ndarray, np.ndarray]], axis: np.ndarray) -> np.ndarray:
    """The point each of ``x`` is measured out from: the nearest obstacle point, or the axis."""
    if not obstacles:
        return np.column_stack([np.full(len(x), axis[0]), np.full(len(x), axis[1]), x[:, 2]])
    best, dist = None, None
    for pts, tris in obstacles:
        q = closest_on_triangles(x, np.asarray(pts, float), np.asarray(tris, np.int64))
        d = np.linalg.norm(q - x, axis=1)
        if best is None:
            best, dist = q, d
        else:
            closer = d < dist
            best[closer], dist[closer] = q[closer], d[closer]
    return best


def _neighbours(triangles: np.ndarray, n: int) -> sparse.csr_matrix:
    """Row-normalised vertex adjacency (each row averages a vertex's neighbours)."""
    t = np.asarray(triangles, np.int64)
    i = np.concatenate([t[:, 0], t[:, 1], t[:, 2], t[:, 1], t[:, 2], t[:, 0]])
    j = np.concatenate([t[:, 1], t[:, 2], t[:, 0], t[:, 0], t[:, 1], t[:, 2]])
    a = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    a.data[:] = 1.0
    deg = np.asarray(a.sum(axis=1)).ravel()
    return sparse.diags(1.0 / np.maximum(deg, 1.0)) @ a


def stack_layers(
    sheets: Sequence[dict],
    obstacles: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    clearance: float = LAYER_CLEARANCE,
) -> dict[str, float]:
    """Push higher layers out until each starts clear of the layers under it. Changes positions in place.

    ``sheets``: one dict per garment with ``name``, ``positions`` (N, 3), ``triangles`` (M, 3),
    ``layers`` (N,) the layer of each vertex, ``resolution`` (edge length) and ``offset`` (its contact
    offset). ``obstacles``: (points, triangles) of the bodies the garments are worn on.
    Returns the largest push given to each garment [m].
    """
    moved = {s["name"]: 0.0 for s in sheets}
    if len({int(v) for s in sheets for v in np.unique(s["layers"])}) < 2:
        return moved
    allx = np.concatenate([np.asarray(s["positions"], float) for s in sheets])
    axis = allx.mean(axis=0)
    info = []
    for s in sheets:
        x = np.asarray(s["positions"], float)
        info.append({"nb": _neighbours(s["triangles"], len(x)), "layers": np.asarray(s["layers"], int)})
    levels = sorted({int(v) for s in sheets for v in np.unique(s["layers"])})
    for lv in levels[1:]:
        # everything under this layer, where it is now (lower layers were settled first)
        lower_x, lower_h, lower_off = [], [], []
        for s, inf in zip(sheets, info, strict=True):
            sel = inf["layers"] < lv
            if np.any(sel):
                lower_x.append(np.asarray(s["positions"], float)[sel])
                lower_off.append(np.full(int(sel.sum()), float(s["offset"])))
                lower_h.append(np.full(int(sel.sum()), float(s["resolution"])))
        if not lower_x:
            continue
        lx = np.concatenate(lower_x)
        lb = _anchors(lx, obstacles, axis)
        ld = np.linalg.norm(lx - lb, axis=1)
        ln = (lx - lb) / np.maximum(ld, 1e-12)[:, None]
        loff = np.concatenate(lower_off)
        tree = cKDTree(lb)
        reach = 1.5 * max(np.concatenate(lower_h).max(), max(float(s["resolution"]) for s in sheets))
        for s, inf in zip(sheets, info, strict=True):
            sel = np.flatnonzero(inf["layers"] == lv)
            if not len(sel):
                continue
            x = np.asarray(s["positions"], float)
            b = _anchors(x[sel], obstacles, axis)
            d = np.linalg.norm(x[sel] - b, axis=1)
            n = (x[sel] - b) / np.maximum(d, 1e-12)[:, None]
            need = np.zeros(len(x))
            gap = clearance + float(s["offset"])
            for k, near in enumerate(tree.query_ball_point(b, reach)):
                if not near:
                    continue
                near = np.asarray(near)
                same = near[ln[near] @ n[k] > SAME_SIDE]
                if not len(same):
                    continue
                top = float(np.max(ld[same] + loff[same]))
                need[sel[k]] = max(top + gap - d[k], 0.0)
            if not np.any(need > 0):
                continue
            # spread the push over the sheet within this layer, fading to 5% over SPREAD_DISTANCE
            rings = max(int(np.ceil(SPREAD_DISTANCE / float(s["resolution"]))), 1)
            keep = 0.05 ** (1.0 / rings)
            push = need.copy()
            mask = inf["layers"] == lv
            for _ in range(rings):
                push = np.where(mask, np.maximum(need, keep * (inf["nb"] @ push)), 0.0)
            push[push < 0.05 * need.max()] = 0.0
            idx = np.flatnonzero(push > 0)
            bi = _anchors(x[idx], obstacles, axis)
            di = np.linalg.norm(x[idx] - bi, axis=1)
            ni = (x[idx] - bi) / np.maximum(di, 1e-12)[:, None]
            x[idx] += ni * push[idx][:, None]
            s["positions"][...] = x
            moved[s["name"]] = max(moved[s["name"]], float(push.max()))
    return moved


def vertex_layers(garment, vertex_panel: np.ndarray) -> np.ndarray:
    """Layer of each vertex of a built garment: its panel's, or the garment's."""
    per_panel = np.array([garment.layer if p.layer is None else p.layer for p in garment.panels], int)
    return per_panel[np.asarray(vertex_panel, int)]


def check_layers(garments) -> None:
    for g in garments:
        if not isinstance(g.layer, (int, np.integer)) or isinstance(g.layer, bool):
            raise ValueError(f"garment {g.name!r}: layer must be a whole number")
        for p in g.panels:
            if p.layer is not None and (not isinstance(p.layer, (int, np.integer)) or isinstance(p.layer, bool)):
                raise ValueError(f"garment {g.name!r} panel {p.name!r}: layer must be a whole number")
        if not 0.0 <= g.contact_offset <= 0.02:
            raise ValueError(f"garment {g.name!r}: contact_offset must be between 0 and 0.02 m")


_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                   [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])  # fmt: skip


def box_obstacle(centre, half_extents, rotation=None) -> tuple[np.ndarray, np.ndarray]:
    """A box as (points, triangles), for ``stack_layers``."""
    r = np.eye(3) if rotation is None else np.asarray(rotation, float)
    return (_CORNERS * np.asarray(half_extents, float)) @ r.T + np.asarray(centre, float), _FACES.copy()
