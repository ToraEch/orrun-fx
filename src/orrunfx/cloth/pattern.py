# SPDX-License-Identifier: GPL-3.0-or-later
"""Flat sewing patterns to simulation meshes.

A garment is made the way a tailor makes it: flat panels cut from cloth and
sewn along their edges. Each panel's flat 2D shape is the cloth's rest shape,
so the sim never tries to restore wrinkles or stretch from a draped mesh
(the NeDO tests showed draped rest shapes overstretch). Panels are placed in
3D around the body, optionally curved around it, and the seams pull them
together during the first frames, as in Marvelous Designer.

Meshing: each outline edge is split into segments of about the target
length (seamed edges get the same count on both sides so seam vertices pair
one to one), the inside is filled with a hexagonal lattice, and the points
are Delaunay triangulated. Lattice points keep clear of the boundary so every
outline segment is a mesh edge; that is checked, not assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

Vec2 = tuple[float, float]


@dataclass
class PanelMesh:
    """One flat panel: 2D rest positions, triangles and the vertices on each outline edge."""

    uv: np.ndarray  # (N, 2) rest positions in metres
    triangles: np.ndarray  # (M, 3) counter-clockwise in uv
    edges: list[list[int]]  # per outline edge: vertex ids from its start corner to its end corner
    folds: list[tuple[float, ...]] = field(default_factory=list)  # fold lines, ends moved onto outline points
    darts: list[tuple[list[int], list[int]]] = field(default_factory=list)  # per dart: its two legs, edge to tip

    @property
    def boundary(self) -> list[int]:
        out: list[int] = []
        for e in self.edges:
            out += e[:-1]
        return out


@dataclass
class GarmentMesh:
    """All panels of a garment in one vertex list, with seam pairs between them."""

    rest: np.ndarray  # (N, 2) flat rest positions (each panel in its own plane)
    positions: np.ndarray  # (N, 3) placed in the world
    triangles: np.ndarray  # (M, 3) global vertex ids
    tri_panel: np.ndarray  # (M,) panel index per triangle
    vertex_panel: np.ndarray  # (N,) panel index per vertex
    panel_offset: list[int]  # first global vertex of each panel
    panel_edges: list[list[list[int]]]  # per panel, per outline edge: global vertex ids
    seam_pairs: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))  # (S, 2)
    seam_of_pair: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))  # (S,) seam index
    panel_folds: list[list[tuple[float, ...]]] = field(default_factory=list)  # per panel, as meshed


# -- geometry helpers ---------------------------------------------------------------
def polygon_area(outline) -> float:
    p = np.asarray(outline, float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _inside(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd point in polygon test, vectorised over points."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x0, y0 = poly[:, 0][None, :], poly[:, 1][None, :]
    x1, y1 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    crosses = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return (np.count_nonzero(crosses & (x < xint), axis=1) % 2) == 1


def _dist_to_polygon(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    a = poly[None, :, :]
    b = np.roll(poly, -1, axis=0)[None, :, :]
    p = points[:, None, :]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-30), 0.0, 1.0)
    d = p - (a + t[..., None] * ab)
    return np.sqrt((d * d).sum(-1)).min(axis=1)


def _curve_map(curves, n_edges: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Edge index -> its two cubic Bézier control points, from ``Panel.curves`` rows (edge, c1u, c1v, c2u, c2v)."""
    out = {}
    for row in curves or ():
        if len(row) != 5:
            raise ValueError("a curved edge is (edge, c1 u, c1 v, c2 u, c2 v)")
        e = int(row[0])
        if not 0 <= e < n_edges:
            raise ValueError(f"the outline has no edge {e} to curve")
        if e in out:
            raise ValueError(f"edge {e} is curved twice")
        out[e] = (np.array(row[1:3], float), np.array(row[3:5], float))
    return out


def _bezier(a, c1, c2, b, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, float)[:, None]
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t**2 * c2 + t**3 * b


def _edge_dense(a, b, ctrl, n: int = 256) -> np.ndarray:
    """Points along an edge from a to b (n + 1 of them on a curve, just the ends on a straight edge)."""
    if ctrl is None:
        return np.array([a, b], float)
    return _bezier(a, ctrl[0], ctrl[1], b, np.linspace(0.0, 1.0, n + 1))


def _edge_points(a, b, ctrl, count: int) -> np.ndarray:
    """``count`` points from a (included) towards b (excluded), evenly spaced along the edge."""
    dense = _edge_dense(np.asarray(a, float), np.asarray(b, float), ctrl)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    s = arc[-1] * np.arange(count) / count
    return np.column_stack([np.interp(s, arc, dense[:, 0]), np.interp(s, arc, dense[:, 1])])


def outline_polygon(outline, curves=None) -> np.ndarray:
    """The outline with its curved edges sampled finely: the panel's true shape, as a polygon."""
    p = np.asarray(outline, float)
    cm = _curve_map(curves, len(p))
    parts = [_edge_dense(p[i], p[(i + 1) % len(p)], cm.get(i))[:-1] for i in range(len(p))]
    return np.concatenate(parts)


def edge_lengths(outline, curves=None) -> list[float]:
    p = np.asarray(outline, float)
    cm = _curve_map(curves, len(p))
    return [
        float(np.linalg.norm(np.diff(_edge_dense(p[i], p[(i + 1) % len(p)], cm.get(i)), axis=0), axis=1).sum())
        for i in range(len(p))
    ]


def default_edge_counts(outline, h: float, curves=None) -> list[int]:
    return [max(1, int(round(L / h))) for L in edge_lengths(outline, curves)]


# -- meshing --------------------------------------------------------------------------
def _hole_points(holes) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """For each square hole (u, v, size): its edge points, and a graded ring of points around it."""
    edge, ring = [], []
    for u, v, d in holes:
        for side, n in ((d, 3), (2.6 * d, 4)):  # 3 segments a side on the hole, 4 on the ring at 2.6x
            t = np.linspace(-0.5, 0.5, n + 1)[:-1] * side
            half = side / 2
            sq = np.concatenate([
                np.column_stack([t, np.full(n, -half)]), np.column_stack([np.full(n, half), t]),
                np.column_stack([-t, np.full(n, half)]), np.column_stack([np.full(n, -half), -t]),
            ]) + (u, v)  # fmt: skip
            (edge if side == d else ring).append(sq)
    return edge, ring


def diamond_points(row, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An inner (diamond) dart (u, v, width, length): its outline corners, and its left and right point
    chains from the top tip round to the bottom one (tips shared), about h / 2 apart."""
    if len(row) != 4:
        raise ValueError(f"an inner dart is (u, v, width, length), not {tuple(row)}")
    u, v, w, L = (float(x) for x in row)
    if w <= 0 or L <= 0 or w >= L:
        raise ValueError(f"inner dart at ({u:.3f}, {v:.3f}): needs 0 < width < length")
    top, bottom = np.array([u, v + L / 2]), np.array([u, v - L / 2])
    left, right = np.array([u - w / 2, v]), np.array([u + w / 2, v])
    n = max(2, int(math.ceil(math.hypot(w / 2, L / 2) / (0.5 * h))))
    t = np.linspace(0.0, 1.0, n + 1)[:, None]

    def chain(side):
        return np.concatenate([top + t * (side - top), (side + t * (bottom - side))[1:]])

    return np.array([top, right, bottom, left]), chain(left), chain(right)


def _dist_to_segment(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-30), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def fold_sides(uv: np.ndarray, folds) -> list[np.ndarray]:
    """For each fold line, which points lie on its left (the side that folds), by the line's direction."""
    out = []
    for line in folds or ():
        a, b = np.array(line[0:2], float), np.array(line[2:4], float)
        d = b - a
        out.append((d[0] * (uv[:, 1] - a[1]) - d[1] * (uv[:, 0] - a[0])) > 1e-6 * float(np.linalg.norm(d)))
    return out


def folded_rest(uv: np.ndarray, folds) -> np.ndarray:
    """The panel's local 3D rest shape (u, v, 0) folded along its fold lines, for bending's rest angles.

    Each line (u0, v0, u1, v1, angle) turns the part on its left about the line by ``angle`` degrees
    (positive lifts it towards local +z), in order.
    """
    x = np.column_stack([uv, np.zeros(len(uv))])
    for line, left in zip(folds or (), fold_sides(uv, folds), strict=True):
        a = np.array([line[0], line[1], 0.0])
        k = np.array([line[2] - line[0], line[3] - line[1], 0.0])
        k /= np.linalg.norm(k)
        th = math.radians(float(line[4]))
        p = x[left] - a
        # Rodrigues' rotation about the line (left part turns towards +z for a positive angle)
        p = p * math.cos(th) + np.cross(k, p) * math.sin(th) + np.outer(p @ k, k) * (1 - math.cos(th))
        x[left] = p + a
    return x


def dart_outline(outline, darts, curves=None):
    """The outline with each dart's wedge cut into its edge.

    ``darts``: (edge, at, width, depth) rows: a wedge ``width`` wide where it meets edge ``edge`` (its middle
    at share ``at`` of the edge), its tip ``depth`` in from the edge, square to it. Returns the new
    outline, for each new edge the original edge it lies on (or -1 for a dart's leg), and per dart the
    indices of its two legs in the new outline (the first runs from the edge to the tip, the second back).
    """
    poly = np.asarray(outline, float)
    n = len(poly)
    if not darts:
        return poly, list(range(n)), []
    sign = 1.0 if polygon_area(poly) > 0 else -1.0
    curved = {int(c[0]) for c in curves or ()}
    by_edge: dict[int, list[tuple[float, float, float, int]]] = {}
    for k, d in enumerate(darts):
        if len(d) != 4:
            raise ValueError("a dart is (edge, at, width, depth)")
        e, at, width, depth = int(d[0]), float(d[1]), float(d[2]), float(d[3])
        if not 0 <= e < n:
            raise ValueError(f"a dart names edge {e}; the panel has {n} edges")
        if e in curved:
            raise ValueError(f"edge {e} is curved; darts go on straight edges")
        if not 0 < at < 1 or width <= 0 or depth <= 0:
            raise ValueError("a dart needs 0 < at < 1 and a positive width and depth")
        by_edge.setdefault(e, []).append((at, width, depth, k))
    out, owner, legs = [], [], [None] * len(darts)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        L = float(np.linalg.norm(b - a))
        t = (b - a) / L
        inward = sign * np.array([-t[1], t[0]])
        out.append(a)
        owner.append(i)
        last = 0.0
        for at, width, depth, k in sorted(by_edge.get(i, [])):
            s0, s1 = at * L - width / 2, at * L + width / 2
            if s0 <= last + 1e-9 or s1 >= L - 1e-9:
                raise ValueError(f"a dart {width * 1000:.0f} mm wide at {at:.2f} of edge {i} does not fit on the edge")
            last = s1
            tip = a + t * (at * L) + inward * depth
            if not _inside(tip[None], poly)[0] or _dist_to_polygon(tip[None], poly)[0] < 0.25 * depth:
                raise ValueError(f"a dart {depth * 1000:.0f} mm deep on edge {i} reaches out of the panel")
            j = len(out)
            out += [a + t * s0, tip, a + t * s1]
            owner += [-1, -1, i]
            legs[k] = (j, j + 1)  # edge j: from the edge to the tip; edge j + 1: from the tip back to the edge
    return np.array(out), owner, legs


def mesh_panel(outline, h: float, edge_counts: list[int] | None = None, holes=(), curves=None, folds=None,
               darts=None, inner_darts=None) -> PanelMesh:  # fmt: skip
    """Triangulate a simple polygon (any winding) with target edge length ``h``, darts cut in.

    ``darts``: (edge, at, width, depth) wedges cut into straight outline edges (see ``dart_outline``); the
    panel's edges keep their numbers and each darted edge lists its points as one edge across the dart
    (the far leg's edge point left out: sewn, it meets the near one). ``PanelMesh.darts`` holds each
    dart's two legs, to sew shut. The other arguments are as for ``_mesh_outline``.
    """
    if not darts:
        return _mesh_outline(outline, h, edge_counts, holes, curves, folds, inner_darts)
    poly = np.asarray(outline, float)
    n = len(poly)
    counts = list(edge_counts) if edge_counts is not None else default_edge_counts(poly, h, curves)
    if len(counts) != n or min(counts) < 1:
        raise ValueError("edge_counts needs one count >= 1 per outline edge")
    big, owner, legs = dart_outline(poly, darts, curves)
    lengths = [float(np.linalg.norm(big[(j + 1) % len(big)] - big[j])) for j in range(len(big))]
    new_counts = [0] * len(big)
    for i in range(n):
        parts = [j for j, o in enumerate(owner) if o == i]
        if len(parts) == 1:
            new_counts[parts[0]] = counts[i]
            continue
        if counts[i] < len(parts):
            raise ValueError(f"edge {i} needs at least {len(parts)} points for its darts; use a finer resolution")
        share = np.array([lengths[j] for j in parts]) / sum(lengths[j] for j in parts)
        c = np.maximum(1, np.floor(share * counts[i]).astype(int))
        while c.sum() < counts[i]:
            c[int(np.argmax(share * counts[i] - c))] += 1
        while c.sum() > counts[i]:
            c[int(np.argmax(np.where(c > 1, c - share * counts[i], -np.inf)))] -= 1
        for j, cj in zip(parts, c, strict=True):
            new_counts[j] = int(cj)
    for j0, j1 in legs:
        m = max(2, int(math.ceil(max(lengths[j0], lengths[j1]) / h)))
        new_counts[j0] = new_counts[j1] = m
    big_curves = None
    if curves:
        first = {o: j for j, o in reversed(list(enumerate(owner))) if o >= 0}
        big_curves = [(first[int(c[0])], *c[1:]) for c in curves]
    m = _mesh_outline(big, h, new_counts, holes, big_curves, folds, inner_darts)
    edges = []
    for i in range(n):
        ids: list[int] = []
        for j in (j for j, o in enumerate(owner) if o == i):
            ids += m.edges[j] if not ids else m.edges[j][1:]
        edges.append(ids)
    pairs = [(m.edges[j0], m.edges[j1][::-1]) for j0, j1 in legs] + m.darts
    return PanelMesh(uv=m.uv, triangles=m.triangles, edges=edges, folds=m.folds, darts=pairs)


def _mesh_outline(outline, h: float, edge_counts: list[int] | None = None, holes=(), curves=None, folds=None,
                  inner_darts=()) -> PanelMesh:  # fmt: skip
    """Triangulate a simple polygon (any winding) with target edge length ``h``.

    ``edge_counts`` forces the number of segments on each outline edge; edge i
    runs from outline[i] to outline[i + 1]. ``holes``: (u, v, size) of square holes punched through
    the panel (a belt's holes for a buckle's prong); the mesh is graded finer around each one.
    ``curves``: (edge, c1 u, c1 v, c2 u, c2 v) rows making those edges cubic Béziers (a neckline, an armhole).
    ``folds``: (u0, v0, u1, v1, angle) internal lines the mesh follows exactly (checked), to fold along.
    ``inner_darts``: (u, v, width, length) diamonds cut out of the panel's inside, their left and right
    sides returned in ``PanelMesh.darts`` to sew shut (a fitted waist on a dress front).
    """
    from scipy.spatial import Delaunay

    poly = np.asarray(outline, dtype=float)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise ValueError("outline must be a list of at least three (u, v) points")
    if h <= 0:
        raise ValueError("resolution must be positive")
    n_edges = len(poly)
    cm = _curve_map(curves, n_edges)
    shape = outline_polygon(poly, curves)  # the true outline, curved edges sampled
    area = polygon_area(shape)
    if abs(area) < 1e-12:
        raise ValueError("outline has no area")
    counts = list(edge_counts) if edge_counts is not None else default_edge_counts(poly, h, curves)
    if len(counts) != n_edges or min(counts) < 1:
        raise ValueError("edge_counts needs one count >= 1 per outline edge")

    # boundary points, edge by edge
    pts: list[np.ndarray] = []
    edges: list[list[int]] = []
    for i in range(n_edges):
        a, b = poly[i], poly[(i + 1) % n_edges]
        start = len(pts)
        pts.extend(_edge_points(a, b, cm.get(i), counts[i]))
        edges.append(list(range(start, start + counts[i])) + [None])  # end filled below
    nb = len(pts)
    for i in range(n_edges):
        edges[i][-1] = edges[(i + 1) % n_edges][0]

    # interior: hexagonal lattice clear of the boundary
    seg = max(L / c for L, c in zip(edge_lengths(poly, curves), counts, strict=True))
    lo, hi = shape.min(0), shape.max(0)
    dy = h * math.sqrt(3.0) / 2.0
    rows = np.arange(lo[1] + dy / 2, hi[1], dy)
    lattice = []
    for r, y in enumerate(rows):
        xs = np.arange(lo[0] + (h / 2 if r % 2 else h / 4), hi[0], h)
        lattice.append(np.stack([xs, np.full_like(xs, y)], 1))
    inner = np.concatenate(lattice) if lattice else np.zeros((0, 2))
    if len(inner):
        inner = inner[_inside(inner, shape)]
        inner = inner[_dist_to_polygon(inner, shape) > 0.6 * max(h, seg)]

    # fold lines: points along each one, so the mesh has an edge line there to fold along
    fold_pts, snapped = [], []
    bpts = np.array(pts)
    for line in folds or ():
        a, b = np.array(line[0:2], float), np.array(line[2:4], float)
        if float(np.linalg.norm(b - a)) <= 0:
            raise ValueError("a fold line needs two different end points")
        # an end on the outline takes over the outline point nearest it (a corner stays put: then the
        # end moves to the corner), so the line meets the mesh there; seams keep their point counts
        corners = {e[0] for e in edges}
        for end in (a, b):
            if _dist_to_polygon(end[None], shape)[0] > 1e-6:
                continue
            d = np.linalg.norm(bpts - end, axis=1)
            k = int(np.argmin(d))
            if k in corners or d[k] < 1e-12:
                end[:] = bpts[k]
            else:
                bpts[k] = end
                pts[k] = end.copy()
        snapped.append((float(a[0]), float(a[1]), float(b[0]), float(b[1]), float(line[4])))
        L = float(np.linalg.norm(b - a))
        n = max(2, int(math.ceil(L / (0.5 * h))))
        t = np.linspace(0.0, 1.0, n + 1)[1:-1]
        on = a + t[:, None] * (b - a)
        if not _inside(on, shape).all():
            raise ValueError(f"fold line {tuple(line[:4])} leaves the panel")
        if not len(on):
            raise ValueError(f"fold line {tuple(line[:4])} is too short for the resolution")
        fold_pts.append(on)
        if len(inner):
            inner = inner[_dist_to_segment(inner, a, b) > 0.4 * h]
    holes = [(float(u), float(v), float(d)) for u, v, d in holes]
    hole_edge, hole_ring = _hole_points(holes)
    for (u, v, d), ring in zip(holes, hole_ring, strict=True):
        if d <= 0 or not _inside(ring, shape).all() or (_dist_to_polygon(ring, shape) < 0.25 * d).any():
            raise ValueError(f"a hole of {d * 1000:.0f} mm at ({u:.3f}, {v:.3f}) does not fit in the panel")
        if len(inner):
            inner = inner[np.max(np.abs(inner - (u, v)), axis=1) > 1.3 * d + 0.5 * h]
    for i, (u, v, d) in enumerate(holes):
        for u2, v2, d2 in holes[i + 1 :]:
            if max(abs(u - u2), abs(v - v2)) < 1.3 * (d + d2):
                raise ValueError(f"holes at ({u:.3f}, {v:.3f}) and ({u2:.3f}, {v2:.3f}) are too close together")

    diamonds = []
    for row in inner_darts or ():
        corners, lch, rch = diamond_points(row, h)
        if not _inside(corners, shape).all() or (_dist_to_polygon(corners, shape) < 0.5 * h).any():
            raise ValueError(f"inner dart at ({row[0]:.3f}, {row[1]:.3f}) does not fit in the panel")
        if any(_inside(corners, d[0]).any() or _inside(d[0], corners).any() for d in diamonds):
            raise ValueError(f"inner dart at ({row[0]:.3f}, {row[1]:.3f}) overlaps another")
        for hu, hv, hd in holes:
            if np.max(np.abs(corners - (hu, hv)), axis=1).min() < 1.3 * hd or _inside(np.array([[hu, hv]]), corners)[0]:
                raise ValueError(f"inner dart at ({row[0]:.3f}, {row[1]:.3f}) runs into a hole")
        diamonds.append((corners, lch, rch))
        if len(inner):
            ring = np.concatenate([lch, rch])
            near = np.min(np.linalg.norm(inner[:, None, :] - ring[None, :, :], axis=2), axis=1)
            inner = inner[(near > 0.45 * h) & ~_inside(inner, corners)]
    dart_pts = [np.concatenate([lch, rch[1:-1]]) for _, lch, rch in diamonds]
    extra = [*hole_edge, *hole_ring, *fold_pts, *dart_pts]
    uv = np.concatenate([np.array(pts), inner, *extra]) if len(inner) or extra else np.array(pts)
    if len(uv) == 3:  # a small triangle panel is one triangle (Qhull needs four points to triangulate)
        tri = np.array([[0, 1, 2]])
    else:
        tri = Delaunay(uv, qhull_options="QJ Pp" if len(uv) < 5 else "Qbb Qc Qz").simplices
    cent = uv[tri].mean(1)
    keep = _inside(cent, np.array(pts))  # the boundary as meshed, so no triangle hangs over a curve's chord
    for u, v, d in holes:
        keep &= np.max(np.abs(cent - (u, v)), axis=1) > d / 2
    for corners, _, _ in diamonds:
        keep &= ~_inside(cent, corners)
    tri = tri[keep]
    # counter-clockwise in uv
    e1, e2 = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
    flip = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    tri = tri[np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-14 * h * h]

    # every outline segment must be a triangle edge
    have = {tuple(sorted(e)) for t in tri for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    for i in range(nb):
        j = (i + 1) % nb
        if (min(i, j), max(i, j)) not in have:
            raise ValueError(
                f"meshing lost outline segment {i}-{j}; use a finer resolution or fewer forced edge points"
            )
    if fold_pts:
        start = len(uv) - sum(len(f) for f in fold_pts)
        for line, on in zip(snapped, fold_pts, strict=True):
            ids = list(range(start, start + len(on)))
            start += len(on)
            # an end on the outline is an outline point now; an end inside the panel is left open
            ends = []
            for k in (0, 2):
                d = np.linalg.norm(uv[:nb] - np.array(line[k:k + 2], float), axis=1)
                ends.append(int(np.argmin(d)) if d.min() < 1e-12 else None)
            chain = [e for e in (ends[0], *ids, ends[1]) if e is not None]
            for i, j in zip(chain[:-1], chain[1:], strict=True):
                if (min(i, j), max(i, j)) not in have:
                    raise ValueError(f"meshing lost fold line {tuple(line[:4])}; use a finer resolution")
    pairs = []
    start = len(uv) - sum(len(d) for d in dart_pts)
    for (_, lch, rch), pts_d in zip(diamonds, dart_pts, strict=True):
        n = len(lch)
        left = list(range(start, start + n))
        right = [left[0], *range(start + n, start + n + n - 2), left[-1]]
        start += len(pts_d)
        for chain_ids in (left, right):
            for i, j in zip(chain_ids[:-1], chain_ids[1:], strict=True):
                if (min(i, j), max(i, j)) not in have:
                    raise ValueError("meshing lost an inner dart's side; use a finer resolution or a wider dart")
        pairs.append((left, right))
    return PanelMesh(uv=uv, triangles=tri.astype(np.int32), edges=edges, folds=snapped, darts=pairs)


def strap_polyline(strap) -> np.ndarray:
    """The points a strap is laid through: start, its path, end."""
    return np.array([strap.start, *strap.path, strap.end], float)


def strap_length(strap) -> float:
    return float(np.linalg.norm(np.diff(strap_polyline(strap), axis=0), axis=1).sum())


def lay_strap(strap, uv: np.ndarray) -> np.ndarray:
    """Positions for a strip mesh's (across, along) coordinates laid along the strap's polyline.

    Each row sits at its arc length along the polyline, so the laid strap is not stretched. Its width
    faces ``strap.across`` made square to the local direction (default: horizontal, square to it).
    """
    pts = strap_polyline(strap)
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    if np.any(seg_len < 1e-9):
        raise ValueError(f"strap {strap.name!r}: two points of its path coincide")
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    k = np.clip(np.searchsorted(cum, uv[:, 1], side="right") - 1, 0, len(seg) - 1)
    d = seg[k] / seg_len[k, None]
    centre = pts[k] + d * (uv[:, 1] - cum[k])[:, None]
    if strap.across is not None:
        across = np.broadcast_to(np.array(strap.across, float), d.shape).copy()
    else:
        across = np.cross(d, (0.0, 0.0, 1.0))
        flat = np.linalg.norm(across, axis=1) < 1e-6
        across[flat] = np.cross(d[flat], (0.0, 1.0, 0.0))
    across -= d * np.sum(across * d, axis=1)[:, None]
    n = np.linalg.norm(across, axis=1)
    if np.any(n < 1e-6):
        raise ValueError(f"strap {strap.name!r}: across runs along the strap")
    return centre + across / n[:, None] * uv[:, 0:1]


def _grid_lines(lo: float, hi: float, h: float, keep: list[float]) -> np.ndarray:
    """Evenly spaced lines from lo to hi about h apart, plus the ``keep`` lines (a hole's edges), with
    even lines too close to a kept one dropped so no cell is a sliver."""
    n = max(2, int(round((hi - lo) / h)))
    even = np.linspace(lo, hi, n + 1)
    keep = [k for k in keep if lo < k < hi]
    near = [any(abs(e - k) < 0.35 * h for k in keep) and lo < e < hi for e in even]
    return np.unique(np.concatenate([even[~np.array(near, bool)], keep]))


def strip_mesh(width: float, length: float, h: float, holes=()) -> PanelMesh:
    """Structured mesh for a long narrow strip (straps, webbing, tethers).

    u runs across the width (centred on 0), v along the length from 0. Edges:
    0 = start (v = 0), 1 = right side, 2 = end (v = length), 3 = left side.
    ``holes``: (distance from the start, size) of square holes on the centre line, punched through
    (a belt's holes for a buckle's prong); the grid gets lines on their edges.
    """
    if width <= 0 or length <= 0:
        raise ValueError("strap width and length must be positive")
    holes = [(float(c), float(d)) for c, d in holes]
    for c, d in holes:
        if not (0 < d < width - 2 * min(h, width / 4) and d / 2 < c < length - d / 2):
            raise ValueError(f"a strap hole of {d * 1000:.0f} mm at {c * 1000:.0f} mm does not fit in the strap")
    u = _grid_lines(-width / 2, width / 2, h, sorted({x for _, d in holes for x in (-d / 2, d / 2)}))
    v = _grid_lines(0.0, length, h, sorted(x for c, d in holes for x in (c - d / 2, c + d / 2)))
    nw, nl = len(u) - 1, len(v) - 1
    uu, vv = np.meshgrid(u, v)  # rows along v
    uv = np.stack([uu.ravel(), vv.ravel()], 1)

    def vid(i, j):  # i across, j along
        return j * (nw + 1) + i

    def punched(i, j):
        cu, cv = (u[i] + u[i + 1]) / 2, (v[j] + v[j + 1]) / 2
        return any(abs(cu) < d / 2 and abs(cv - c) < d / 2 for c, d in holes)

    tris = []
    for j in range(nl):
        for i in range(nw):
            if punched(i, j):
                continue
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            # alternate the diagonal so the strip has no built-in twist bias
            if (i + j) % 2:
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    edges = [
        [vid(i, 0) for i in range(nw + 1)],
        [vid(nw, j) for j in range(nl + 1)],
        [vid(i, nl) for i in range(nw, -1, -1)],
        [vid(0, j) for j in range(nl, -1, -1)],
    ]
    tris = np.array(tris, np.int32)
    used = np.zeros(len(uv), bool)
    used[tris.ravel()] = True
    if not used.all():  # drop the points left inside a hole
        new = np.cumsum(used) - 1
        uv, tris = uv[used], new[tris].astype(np.int32)
        edges = [[int(new[k]) for k in e] for e in edges]
    return PanelMesh(uv=uv, triangles=tris, edges=edges)


# -- placement ------------------------------------------------------------------------
def euler_matrix(deg) -> np.ndarray:
    """Rotation matrix from XYZ Euler angles in degrees (applied X, then Y, then Z)."""
    ax, ay, az = (math.radians(a) for a in deg)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def place(uv: np.ndarray, position, rotation, wrap_radius: float = 0.0, cone_apex: float | None = None) -> np.ndarray:
    """Pattern (u, v) to world: local X = u, local Y = v, then rotate and translate.

    With ``wrap_radius`` > 0 the panel is rolled (without stretching) around
    a cylinder whose axis is parallel to local Y and lies ``wrap_radius``
    behind the panel (local -Z), so front and back panels can be curved
    around a body before sewing.

    With ``cone_apex`` as well, the panel is rolled onto a cone instead: the
    apex sits on the panel's centre line (u = 0) at v = ``cone_apex``, and
    ``wrap_radius`` is the cone's radius at v = 0. A flared skirt or a cape is
    cut as a sector of a circle, and a cone is what such a sector rolls into,
    so the panel starts in its natural shape without stretching.
    """
    u, v = uv[:, 0], uv[:, 1]
    if wrap_radius > 0 and cone_apex is not None:
        if cone_apex <= 0:
            raise ValueError("cone_apex must lie above the panel's v = 0 line")
        k = wrap_radius / cone_apex  # sine of the cone's half angle
        if k >= 1.0:
            raise ValueError("wrap_radius must be smaller than cone_apex (a cone opens less than flat)")
        rho = np.hypot(u, cone_apex - v)
        phi = np.arctan2(u, cone_apex - v)
        psi, r = phi / k, k * rho
        along = cone_apex - rho * math.sqrt(1.0 - k * k)
        local = np.stack([r * np.sin(psi), along, r * np.cos(psi) - wrap_radius], 1)
    elif wrap_radius > 0:
        a = u / wrap_radius
        local = np.stack([wrap_radius * np.sin(a), v, wrap_radius * (np.cos(a) - 1.0)], 1)
    else:
        local = np.stack([u, v, np.zeros_like(u)], 1)
    return local @ euler_matrix(rotation).T + np.asarray(position, float)


def _row_extent(outline, v: float) -> tuple[float, float]:
    """Leftmost and rightmost u where the horizontal line at ``v`` crosses the outline."""
    pts = np.asarray(outline, float)
    us = []
    for (u0, v0), (u1, v1) in zip(pts, np.roll(pts, -1, axis=0), strict=True):
        if min(v0, v1) - 1e-9 <= v <= max(v0, v1) + 1e-9:
            if abs(v1 - v0) < 1e-12:
                us += [u0, u1]
            else:
                us.append(u0 + (u1 - u0) * (v - v0) / (v1 - v0))
    if not us:  # above or below the panel: use the nearest outline point's row
        i = int(np.argmin(np.abs(pts[:, 1] - v)))
        return _row_extent(outline, float(pts[i, 1]))
    return min(us), max(us)


GAP_AT_SEAM = 0.003  # metres a ring-laid row stops short of each end


def _ring_path(ring, depth: float) -> np.ndarray:
    """The path a row is laid along: the ring (with half depth ``depth``) and its leads, about its centre."""
    a, t0, t1 = float(ring[2]), float(ring[4]), float(ring[5])
    lead0, lead1 = (float(ring[6]), float(ring[7])) if len(ring) > 6 else (0.0, 0.0)
    th = np.radians(np.linspace(t0, t1, 361))
    c, s = np.cos(th), np.sin(th)
    cx, sy = np.sign(c) * np.abs(c) ** 0.5, np.sign(s) * np.abs(s) ** 0.5
    pts = np.stack([a * cx, depth * sy], 1)
    if lead0 > 0:
        pts = np.vstack([pts[0] * (1 - lead0 * np.linspace(1, 0, 20)[:-1, None]), pts])
    if lead1 > 0:
        pts = np.vstack([pts, pts[-1] * (1 - lead1 * np.linspace(0, 1, 20)[1:, None])])
    return pts


def ring_length(ring) -> float:
    """How long a row the ring takes without being made deeper (see ``ring_points``)."""
    return float(np.linalg.norm(np.diff(_ring_path(ring, float(ring[3])), axis=0), axis=1).sum())


def ring_points(u: np.ndarray, lo: float, width: float, ring) -> np.ndarray:
    """Lay one row of a panel, from ``lo`` to ``lo + width`` in u, along a ring by arc length.

    ``ring`` = (centre x, centre y, half width, half depth, angle from, angle to[, lead in, lead out]),
    in world metres and degrees. The ring is a superellipse (|x/a|^4 + |y/b|^4 = 1), which hugs a
    box-shaped body part closely enough that two legs side by side do not overlap. A lead (a fraction
    from 0 to 1) adds a straight run from that far in towards the centre out to the ring's start (or
    back in from its end): the crotch extension of trousers lies under the body that way. A row
    longer than the path gets a deeper ring, so it is not stretched (a shorter one is stretched a
    little rather than cut into the body); the points at angles 0 and 180 stay put, so a front and a
    back panel of different widths still meet at the sides, where the seams are.
    """
    ax, ay, a, b = map(float, ring[:4])

    def path(depth: float) -> np.ndarray:
        return _ring_path(ring, depth)

    def arc_of(pts: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])

    depths = b * np.linspace(1.0, 4.0, 61)
    depth = float(np.interp(width, [arc_of(path(d))[-1] for d in depths], depths))
    pts = path(depth)
    arc = arc_of(pts)
    # each end stops a few millimetres short of the path's end, so the two panels meeting there touch
    # without lying on top of each other (a solver reads coincident cloth as intersecting)
    end = min(GAP_AT_SEAM, 0.25 * arc[-1])
    target = end + (np.asarray(u, float) - lo) / max(width, 1e-9) * (arc[-1] - 2 * end)
    return np.stack([ax + np.interp(target, arc, pts[:, 0]), ay + np.interp(target, arc, pts[:, 1])], 1)


def _turn(w: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``w`` turned by the smallest rotation that takes unit vector ``a`` to unit vector ``b``."""
    k = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1.0 + 1e-9:
        return w
    return w + np.cross(k, w) + np.cross(k, np.cross(k, w)) / (1.0 + c)


def spine_points(uv: np.ndarray, spine, radius: float, rotation) -> np.ndarray:
    """Lay a panel around a bent tube: a sleeve around an arm that bends at the elbow.

    ``spine`` is the tube's centre line as (v, x, y, z) points: the row at pattern height v goes round
    the tube there, across the line's direction, at ``radius`` and by arc length (u = 0 on the side the
    panel's local Z faces at the spine's top, carried down the line without twisting). The line is
    rounded first until it bends no tighter than the tube is wide, so rows do not cross inside a bend,
    and runs on straight past its ends.
    """
    sp = np.asarray(spine, float)
    sp = sp[np.argsort(sp[:, 0])]
    if len(sp) < 2 or radius <= 0:
        raise ValueError("a spine needs two or more points and a wrap radius")
    step = 0.005
    lo = min(float(uv[:, 1].min()), sp[0, 0]) - 4 * step
    hi = max(float(uv[:, 1].max()), sp[-1, 0]) + 4 * step
    vs = np.arange(lo, hi + step, step)
    c = np.stack([np.interp(vs, sp[:, 0], sp[:, k]) for k in (1, 2, 3)], 1)
    below, above = vs < sp[0, 0], vs > sp[-1, 0]
    c[below] = sp[0, 1:] + (vs[below, None] - sp[0, 0]) * (sp[1, 1:] - sp[0, 1:]) / (sp[1, 0] - sp[0, 0])
    c[above] = sp[-1, 1:] + (vs[above, None] - sp[-1, 0]) * (sp[-1, 1:] - sp[-2, 1:]) / (sp[-1, 0] - sp[-2, 0])

    def tangents(c):
        t = np.gradient(c, axis=0)
        return t / np.linalg.norm(t, axis=1, keepdims=True)

    for _ in range(40):  # round the line until its bends are wider than the tube
        t = tangents(c)
        bend = np.linalg.norm(np.diff(t, axis=0), axis=1) / np.linalg.norm(np.diff(c, axis=0), axis=1)
        if bend.max() * radius < 0.7:
            break
        for _ in range(25):
            c[1:-1] = 0.25 * c[:-2] + 0.5 * c[1:-1] + 0.25 * c[2:]
    t = tangents(c)
    m = euler_matrix(rotation)
    x = np.zeros_like(c)
    n = np.zeros_like(c)
    y0 = m[:, 1] / np.linalg.norm(m[:, 1])
    x[-1], n[-1] = _turn(m[:, 0], y0, t[-1]), _turn(m[:, 2], y0, t[-1])
    for i in range(len(c) - 2, -1, -1):
        x[i], n[i] = _turn(x[i + 1], t[i + 1], t[i]), _turn(n[i + 1], t[i + 1], t[i])
    f = np.clip((uv[:, 1] - vs[0]) / step, 0, len(vs) - 1 - 1e-9)
    i = f.astype(int)
    w = (f - i)[:, None]
    cc = c[i] * (1 - w) + c[i + 1] * w
    xx = x[i] * (1 - w) + x[i + 1] * w
    nn = n[i] * (1 - w) + n[i + 1] * w
    xx /= np.linalg.norm(xx, axis=1, keepdims=True)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    a = (uv[:, 0] / radius)[:, None]
    return cc + radius * (np.sin(a) * xx + np.cos(a) * nn)


def arrange(uv: np.ndarray, panel) -> np.ndarray:
    """A panel's start position: ``place`` it, then, with ``rings``, set each point's x and y by
    laying its row around the rings instead (see ``ring_points``).

    ``rings`` is a list of (v, ring...) in increasing v: a row between two rings goes along both and
    takes the blend of the two by height, a row below the first or above the last follows that one.
    With ``spine`` the panel goes round a bent tube instead (see ``spine_points``); with ``path`` each
    row runs along that line by arc length.
    The height of each point still comes from ``place``. Trousers use this to start each leg rolled
    around its own leg and the top rolled around the hips.
    """
    if getattr(panel, "spine", None):
        return spine_points(uv, panel.spine, panel.wrap_radius, panel.rotation)
    pos = place(uv, panel.position, panel.rotation, panel.wrap_radius, getattr(panel, "cone_apex", None))
    if getattr(panel, "path", None):
        pts = np.asarray(panel.path, float)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        s = uv[:, 0] - float(outline_polygon(panel.outline, getattr(panel, "curves", None))[:, 0].min())
        if s.max() > arc[-1] + 1e-6:
            raise ValueError(f"panel {panel.name!r}: its path is {arc[-1]:.3f} m long, shorter than the panel")
        pos[:, 0], pos[:, 1] = np.interp(s, arc, pts[:, 0]), np.interp(s, arc, pts[:, 1])
        return pos
    rings = getattr(panel, "rings", None)
    if not rings:
        return pos
    vs = np.array([float(r[0]) for r in rings])
    out = pos.copy()
    for v in np.unique(uv[:, 1]):
        sel = uv[:, 1] == v
        lo, hi = _row_extent(outline_polygon(panel.outline, getattr(panel, "curves", None)), float(v))
        j = int(np.clip(np.searchsorted(vs, v), 1, len(vs) - 1)) if len(vs) > 1 else 0
        i = max(j - 1, 0)
        w = 0.0 if vs[j] <= vs[i] else float(np.clip((v - vs[i]) / (vs[j] - vs[i]), 0.0, 1.0))
        p0 = ring_points(uv[sel, 0], lo, hi - lo, rings[i][1:])
        p1 = ring_points(uv[sel, 0], lo, hi - lo, rings[j][1:])
        out[sel, :2] = p0 * (1 - w) + p1 * w
    return out


def euler_from_matrix(m) -> tuple[float, float, float]:
    """XYZ Euler angles in degrees for a rotation matrix (the inverse of ``euler_matrix``)."""
    m = np.asarray(m, float)
    ay = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    if abs(m[2, 0]) < 1.0 - 1e-9:
        ax = math.atan2(m[2, 1], m[2, 2])
        az = math.atan2(m[1, 0], m[0, 0])
    else:  # gimbal lock: put all of the remaining turn on X
        ax = math.atan2(-m[1, 2], m[1, 1])
        az = 0.0
    return (math.degrees(ax), math.degrees(ay), math.degrees(az))


# -- garments ---------------------------------------------------------------------------
def _tack_point(where: str, index: dict, pedges) -> int:
    parts = where.split(":")
    if len(parts) != 3:
        raise ValueError(f"a tack point is 'panel:edge:k', not {where!r}")
    pn, e, k = parts[0], int(parts[1]), int(parts[2])
    if pn not in index:
        raise ValueError(f"tack names unknown panel {pn!r}")
    edges = pedges[index[pn]]
    if not 0 <= e < len(edges):
        raise ValueError(f"panel {pn!r} has no edge {e}")
    if not -len(edges[e]) <= k < len(edges[e]):
        raise ValueError(f"edge {e} of panel {pn!r} has {len(edges[e])} points; there is no point {k}")
    return int(edges[e][k])


def build_garment(panels, seams, h: float, tacks=()) -> GarmentMesh:
    """Mesh and place every panel and pair the seam vertices.

    ``panels``: objects with name, outline, position, rotation, wrap_radius (and optionally cone_apex).
    ``seams``: objects with a, a_edge, b, b_edge, reverse. ``tacks``: objects with a and b, each a
    "panel:edge:k" point; they pair like seams, numbered after them in ``seam_of_pair``.
    """
    names = [p.name for p in panels]
    if len(set(names)) != len(names):
        raise ValueError("panel names must be unique")
    index = {n: i for i, n in enumerate(names)}
    counts = [default_edge_counts(p.outline, h, getattr(p, "curves", None)) for p in panels]
    for s in seams:
        for pn, e in ((s.a, s.a_edge), (s.b, s.b_edge)):
            if pn not in index:
                raise ValueError(f"seam names unknown panel {pn!r}")
            if not 0 <= e < len(panels[index[pn]].outline):
                raise ValueError(f"panel {pn!r} has no edge {e}")
        ia, ib = index[s.a], index[s.b]
        if (ia, s.a_edge) == (ib, s.b_edge):
            raise ValueError("a seam cannot sew an edge to itself")
        n = max(counts[ia][s.a_edge], counts[ib][s.b_edge])
        counts[ia][s.a_edge] = counts[ib][s.b_edge] = n
    # forcing one seam's count can change another seam on the same edge; iterate to a fixed point
    for _ in range(len(seams) + 1):
        changed = False
        for s in seams:
            ia, ib = index[s.a], index[s.b]
            n = max(counts[ia][s.a_edge], counts[ib][s.b_edge])
            if counts[ia][s.a_edge] != n or counts[ib][s.b_edge] != n:
                counts[ia][s.a_edge] = counts[ib][s.b_edge] = n
                changed = True
        if not changed:
            break

    rest, pos, tris, tri_panel, vpanel, offsets, pedges, pfolds, pdarts = [], [], [], [], [], [], [], [], []
    off = 0
    for i, p in enumerate(panels):
        m = mesh_panel(p.outline, h, counts[i], getattr(p, "holes", None) or (), getattr(p, "curves", None),
                       getattr(p, "folds", None), getattr(p, "darts", None), getattr(p, "inner_darts", None))  # fmt: skip
        rest.append(m.uv)
        laid = any(getattr(p, k, None) for k in ("rings", "spine", "path")) or p.wrap_radius > 0
        pfolds.append(m.folds)
        if m.folds and not laid:
            # a flat-placed panel starts folded (short of fully shut, so its layers start apart)
            start = [(*f[:4], max(-170.0, min(170.0, float(f[4])))) for f in m.folds]
            pos.append(folded_rest(m.uv, start) @ euler_matrix(p.rotation).T + np.asarray(p.position, float))
        else:
            pos.append(arrange(m.uv, p))
        tris.append(m.triangles + off)
        tri_panel.append(np.full(len(m.triangles), i, np.int32))
        vpanel.append(np.full(len(m.uv), i, np.int32))
        offsets.append(off)
        pedges.append([[v + off for v in e] for e in m.edges])
        pdarts.append([([v + off for v in a], [v + off for v in b]) for a, b in m.darts])
        off += len(m.uv)

    pairs = []
    for si, s in enumerate(seams):
        ea = pedges[index[s.a]][s.a_edge]
        eb = pedges[index[s.b]][s.b_edge]
        eb = eb[::-1] if s.reverse else eb
        pairs += [(a, b, si) for a, b in zip(ea, eb, strict=True)]
    for ti, t in enumerate(tacks):
        a, b = _tack_point(t.a, index, pedges), _tack_point(t.b, index, pedges)
        if a == b:
            raise ValueError(f"tack {t.a} - {t.b} joins a point to itself")
        pairs.append((a, b, len(seams) + ti))
    k = len(seams) + len(tacks)  # darts are numbered after the tacks
    for legs in pdarts:
        for a_ids, b_ids in legs:
            pairs += [(a, b, k) for a, b in zip(a_ids, b_ids, strict=True)]
            k += 1
    # corners shared by two seams would be paired twice; keep each pair once
    seen, uniq, owner = set(), [], []
    for a, b, si in pairs:
        key = (min(a, b), max(a, b))
        if a != b and key not in seen:
            seen.add(key)
            uniq.append(key)
            owner.append(si)
    return GarmentMesh(
        rest=np.concatenate(rest),
        positions=np.concatenate(pos),
        triangles=np.concatenate(tris).astype(np.int32),
        tri_panel=np.concatenate(tri_panel),
        vertex_panel=np.concatenate(vpanel),
        panel_offset=offsets,
        panel_edges=pedges,
        seam_pairs=np.array(uniq, np.int32).reshape(-1, 2),
        seam_of_pair=np.array(owner, np.int32),
        panel_folds=pfolds,
    )
