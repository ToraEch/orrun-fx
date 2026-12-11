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


def edge_lengths(outline) -> list[float]:
    p = np.asarray(outline, float)
    return [float(np.linalg.norm(p[(i + 1) % len(p)] - p[i])) for i in range(len(p))]


def default_edge_counts(outline, h: float) -> list[int]:
    return [max(1, int(round(L / h))) for L in edge_lengths(outline)]


# -- meshing --------------------------------------------------------------------------
def mesh_panel(outline, h: float, edge_counts: list[int] | None = None) -> PanelMesh:
    """Triangulate a simple polygon (any winding) with target edge length ``h``.

    ``edge_counts`` forces the number of segments on each outline edge; edge i
    runs from outline[i] to outline[i + 1].
    """
    from scipy.spatial import Delaunay

    poly = np.asarray(outline, dtype=float)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise ValueError("outline must be a list of at least three (u, v) points")
    if h <= 0:
        raise ValueError("resolution must be positive")
    area = polygon_area(poly)
    if abs(area) < 1e-12:
        raise ValueError("outline has no area")
    n_edges = len(poly)
    counts = list(edge_counts) if edge_counts is not None else default_edge_counts(poly, h)
    if len(counts) != n_edges or min(counts) < 1:
        raise ValueError("edge_counts needs one count >= 1 per outline edge")

    # boundary points, edge by edge
    pts: list[np.ndarray] = []
    edges: list[list[int]] = []
    for i in range(n_edges):
        a, b = poly[i], poly[(i + 1) % n_edges]
        start = len(pts)
        for k in range(counts[i]):
            pts.append(a + (b - a) * (k / counts[i]))
        edges.append(list(range(start, start + counts[i])) + [None])  # end filled below
    nb = len(pts)
    for i in range(n_edges):
        edges[i][-1] = edges[(i + 1) % n_edges][0]

    # interior: hexagonal lattice clear of the boundary
    seg = max(L / c for L, c in zip(edge_lengths(poly), counts, strict=True))
    lo, hi = poly.min(0), poly.max(0)
    dy = h * math.sqrt(3.0) / 2.0
    rows = np.arange(lo[1] + dy / 2, hi[1], dy)
    lattice = []
    for r, y in enumerate(rows):
        xs = np.arange(lo[0] + (h / 2 if r % 2 else h / 4), hi[0], h)
        lattice.append(np.stack([xs, np.full_like(xs, y)], 1))
    inner = np.concatenate(lattice) if lattice else np.zeros((0, 2))
    if len(inner):
        inner = inner[_inside(inner, poly)]
        inner = inner[_dist_to_polygon(inner, poly) > 0.6 * max(h, seg)]

    uv = np.concatenate([np.array(pts), inner]) if len(inner) else np.array(pts)
    tri = Delaunay(uv, qhull_options="QJ Pp" if len(uv) < 4 else "Qbb Qc Qz").simplices
    cent = uv[tri].mean(1)
    tri = tri[_inside(cent, poly)]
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
    return PanelMesh(uv=uv, triangles=tri.astype(np.int32), edges=edges)


def strip_mesh(width: float, length: float, h: float) -> PanelMesh:
    """Structured mesh for a long narrow strip (straps, webbing, tethers).

    u runs across the width (centred on 0), v along the length from 0. Edges:
    0 = start (v = 0), 1 = right side, 2 = end (v = length), 3 = left side.
    """
    if width <= 0 or length <= 0:
        raise ValueError("strap width and length must be positive")
    nw = max(2, int(round(width / h)))
    nl = max(2, int(round(length / h)))
    u = np.linspace(-width / 2, width / 2, nw + 1)
    v = np.linspace(0.0, length, nl + 1)
    uu, vv = np.meshgrid(u, v)  # rows along v
    uv = np.stack([uu.ravel(), vv.ravel()], 1)

    def vid(i, j):  # i across, j along
        return j * (nw + 1) + i

    tris = []
    for j in range(nl):
        for i in range(nw):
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
    return PanelMesh(uv=uv, triangles=np.array(tris, np.int32), edges=edges)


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
def build_garment(panels, seams, h: float) -> GarmentMesh:
    """Mesh and place every panel and pair the seam vertices.

    ``panels``: objects with name, outline, position, rotation, wrap_radius (and optionally cone_apex).
    ``seams``: objects with a, a_edge, b, b_edge, reverse.
    """
    names = [p.name for p in panels]
    if len(set(names)) != len(names):
        raise ValueError("panel names must be unique")
    index = {n: i for i, n in enumerate(names)}
    counts = [default_edge_counts(p.outline, h) for p in panels]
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

    rest, pos, tris, tri_panel, vpanel, offsets, pedges = [], [], [], [], [], [], []
    off = 0
    for i, p in enumerate(panels):
        m = mesh_panel(p.outline, h, counts[i])
        rest.append(m.uv)
        pos.append(place(m.uv, p.position, p.rotation, p.wrap_radius, getattr(p, "cone_apex", None)))
        tris.append(m.triangles + off)
        tri_panel.append(np.full(len(m.triangles), i, np.int32))
        vpanel.append(np.full(len(m.uv), i, np.int32))
        offsets.append(off)
        pedges.append([[v + off for v in e] for e in m.edges])
        off += len(m.uv)

    pairs = []
    for si, s in enumerate(seams):
        ea = pedges[index[s.a]][s.a_edge]
        eb = pedges[index[s.b]][s.b_edge]
        eb = eb[::-1] if s.reverse else eb
        pairs += [(a, b, si) for a, b in zip(ea, eb, strict=True)]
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
    )
