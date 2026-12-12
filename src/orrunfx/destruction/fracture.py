# SPDX-License-Identifier: GPL-3.0-or-later
"""Material fracture: break a closed solid into pieces that look like the material.

A solid is cut into Voronoi cells around seed points (cells are cut with exact mesh booleans from
manifold3d, Apache-2.0). How the seeds are laid out decides how the break looks:

=========  ==================================================================================
voronoi    seeds spread evenly: plain chunks
concrete   seeds crowd around the impact, and some seeds bring a cluster of small ones: big
           chunks with crumbs and a rough break near the hit
glass      seeds on rings and spokes around the impact, one layer through the pane: long
           radial shards that get bigger away from the hit
wood       cells measured in a space squashed along the grain: long splinters along it
stone      cells measured in a space stretched across the bedding plane: flat slabs
=========  ==================================================================================

Measuring cells in a squashed space (wood, stone) is an affine map: the solid is mapped, cut with
ordinary Voronoi planes and the pieces are mapped back, so cuts stay flat and pieces stay convex
wherever the solid is.

Broken faces get **interior detail**: they are subdivided and pushed in and out by noise. The noise is
a function of the rest position and moves every point along the same normal on both sides of a crack,
and it fades to nothing at the facet's rim, so two glued neighbours still fit together exactly.

Each piece also gets a **collision proxy**: the convex hull of its flat-cut shape, pulled in by
``padding`` so glued neighbours do not touch (Houdini's collision padding). Simulation runs on the
proxies; renders use the detailed pieces.

Glue facets (``Facet``) record which pieces touch, where and over what area: the constraint
network (glue.py) is built from them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

STYLES = ("auto", "voronoi", "concrete", "glass", "wood", "stone")


@dataclass
class FractureSettings:
    pieces: int = 40
    style: str = "auto"  # auto: the material's own style
    seed: int = 0
    impact: tuple[float, float, float] | None = None  # world point the break centres on; None: no centre
    impact_focus: float = 1.0  # how strongly pieces crowd round the impact (0 = evenly spread)
    grain: tuple[float, float, float] | None = None  # wood: grain direction; stone: bedding plane normal
    anisotropy: float = 0.0  # 0: the style's own (wood 5, stone 3)
    detail: float = 0.0  # interior detail: noise height as a share of the piece size (0 = flat cuts)
    detail_size: float = 0.0  # edge length of the detail mesh [m]; 0 = a sixth of the average piece size
    padding: float = 0.002  # collision proxies are pulled in this far [m]
    min_volume: float = 0.0  # pieces smaller than this [m^3] are merged into a neighbour; 0 = 1e-4 of the solid

    def key(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True, default=list)


@dataclass
class Piece:
    index: int
    centre: np.ndarray  # rest centre of mass, world
    vertices: np.ndarray  # render mesh, relative to centre (with interior detail)
    faces: np.ndarray
    interior: np.ndarray  # bool per face: a broken face (render with the interior look)
    hull_vertices: np.ndarray  # collision proxy, relative to centre
    hull_faces: np.ndarray
    volume: float
    cell: int  # the seed this piece came from (pieces of one cell in a hollow solid share it)

    def size(self) -> float:
        return float(np.max(np.ptp(self.hull_vertices, axis=0)))


@dataclass
class Facet:
    """Where two pieces touch: the area, centre and normal (from ``a`` to ``b``) of the shared face."""

    a: int
    b: int
    centre: np.ndarray
    normal: np.ndarray
    area: float


@dataclass
class Fracture:
    pieces: list[Piece]
    facets: list[Facet]
    volume: float  # of the whole solid
    style: str
    stats: dict = field(default_factory=dict)


# -- geometry helpers ------------------------------------------------------------------------------


def box_mesh(half_extents) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(half_extents, dtype=float)
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * h
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int64)
    return v, f


def mass_properties(v: np.ndarray, f: np.ndarray) -> tuple[float, np.ndarray]:
    """Volume and centroid of a closed triangle mesh (divergence theorem)."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = vol6.sum() / 6.0
    if abs(vol) < 1e-15:
        return 0.0, v.mean(axis=0)
    cen = (vol6[:, None] * (a + b + c)).sum(axis=0) / (24.0 * vol)
    return float(vol), cen


def winding_inside(points: np.ndarray, v: np.ndarray, f: np.ndarray, chunk: int = 256) -> np.ndarray:
    """True where points are inside the closed mesh (generalised winding number > 1/2)."""
    out = np.zeros(len(points), dtype=bool)
    tri = v[f]
    for s in range(0, len(points), chunk):
        p = points[s:s + chunk]
        a, b, c = (tri[None, :, k, :] - p[:, None, :] for k in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        det = np.einsum("pij,pij->pi", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("pij,pij->pi", a, b) * lc + np.einsum("pij,pij->pi", b, c) * la
               + np.einsum("pij,pij->pi", c, a) * lb)
        w = np.arctan2(det, den).sum(axis=1) / (2.0 * np.pi)
        out[s:s + chunk] = w > 0.5
    return out


def _sample_inside(v, f, n, rng, weight=None, oversample=8) -> np.ndarray:
    """``n`` points inside the mesh, drawn with probability proportional to ``weight(points)``."""
    lo, hi = v.min(axis=0), v.max(axis=0)
    got: list[np.ndarray] = []
    total = 0
    for _ in range(64):
        cand = rng.uniform(lo, hi, size=(max(64, n * oversample), 3))
        cand = cand[winding_inside(cand, v, f)]
        if weight is not None and len(cand):
            w = weight(cand)
            cand = cand[rng.uniform(0.0, 1.0, len(cand)) < w / max(w.max(), 1e-12)]
        got.append(cand)
        total += len(cand)
        if total >= n:
            break
    pts = np.concatenate(got) if got else np.zeros((0, 3))
    if len(pts) < 1:
        raise ValueError("could not place fracture seeds inside the solid (is the mesh closed?)")
    return pts[:n]


def _plate_frame(v: np.ndarray):
    """Centre and axes of a slab-like solid: two in-plane axes and the thin axis (PCA of its points)."""
    c = v.mean(axis=0)
    _, _, vt = np.linalg.svd(v - c, full_matrices=False)
    return c, vt[0], vt[1], vt[2]


def _orthonormal(d) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    n = np.linalg.norm(d)
    if n < 1e-12:
        raise ValueError("grain direction must not be zero")
    return d / n


def _stretch_matrix(axis: np.ndarray, factor: float) -> np.ndarray:
    """Scales by ``factor`` along ``axis`` and leaves the perpendicular plane alone."""
    return np.eye(3) + (factor - 1.0) * np.outer(axis, axis)


# -- seeds -----------------------------------------------------------------------------------------


def seed_points(v: np.ndarray, f: np.ndarray, s: FractureSettings, style: str, rng) -> np.ndarray:
    n = max(1, int(s.pieces))
    size = float(np.linalg.norm(np.ptp(v, axis=0)))
    impact = None if s.impact is None else np.asarray(s.impact, dtype=float)
    weight = None
    if impact is not None and s.impact_focus > 0 and style in ("concrete", "voronoi", "wood", "stone"):
        r0 = size / max(4.0, n ** (1 / 3) * 2.0)

        def weight(p):
            r = np.linalg.norm(p - impact, axis=1)
            return (r0 / (r + r0)) ** (1.5 * s.impact_focus)

    if style == "glass":
        return _glass_seeds(v, f, n, impact, rng, s.impact_focus)
    if style == "concrete":
        n_main = max(1, int(round(n * 0.7)))
        main = _sample_inside(v, f, n_main, rng, weight)
        # clusters of small seeds round some of the big ones: chunks with crumbs
        n_small = n - len(main)
        if n_small <= 0:
            return main
        hosts = main[rng.integers(0, len(main), size=max(1, n_small // 4))]
        spread = size / max(2.0, n ** (1 / 3)) * 0.25
        small = hosts[rng.integers(0, len(hosts), size=n_small)] + rng.normal(0.0, spread, size=(n_small, 3))
        small = small[winding_inside(small, v, f)]
        return np.concatenate([main, small])
    return _sample_inside(v, f, n, rng, weight)


def _glass_seeds(v, f, n, impact, rng, focus) -> np.ndarray:
    """Rings and spokes round the impact in the pane's plane: radial shards, small near the hit."""
    c, e1, e2, e3 = _plate_frame(v)
    if impact is None:
        impact = c
    # project the impact onto the pane's middle plane
    o = impact - np.dot(impact - c, e3) * e3
    rel = v - o
    radius = float(np.max(np.hypot(rel @ e1, rel @ e2))) * 0.6
    # radial cracks run out from the hit and a few rings cross them: shards are longer than wide when a
    # ring's width beats the gap between spokes, 2 pi r / spokes
    spokes = int(np.clip(round(np.sqrt(n) * 2.4), 6, 32))
    rings = max(1, int(round(n / spokes)))
    growth = 1.0 + 1.2 * max(focus, 0.0)  # each ring this much wider than the last
    widths = growth ** np.arange(rings)
    edges = np.concatenate([[0.0], np.cumsum(widths)]) / widths.sum() * radius
    pts = []
    base = rng.uniform(0, 2 * np.pi)
    # each spoke keeps one angle (small wobble) from ring to ring, so radial cracks run straight out
    wobble = rng.uniform(-0.12, 0.12, size=spokes) * 2 * np.pi / spokes
    for k in range(rings):
        r = 0.5 * (edges[k] + edges[k + 1])
        step = 2 if k == 0 and spokes >= 6 else 1  # the ring at the hit: fewer, smaller pieces
        for j in range(0, spokes, step):
            a = base + 2 * np.pi * (j + 0.5 * (step - 1)) / spokes + wobble[j] * (0.3 if k == 0 else 1.0)
            rr = r * rng.uniform(0.93, 1.07)
            pts.append(o + rr * (np.cos(a) * e1 + np.sin(a) * e2))
    pts = np.array(pts)
    # keep seeds whose cell can reach the pane: drop those far outside its outline (cells still cover it)
    return pts


# -- cutting ---------------------------------------------------------------------------------------


def _manifold(v, f):
    import manifold3d as m3d

    mesh = m3d.Mesh(vert_properties=np.ascontiguousarray(v, dtype=np.float32),
                    tri_verts=np.ascontiguousarray(f, dtype=np.uint32))
    try:
        out = m3d.Manifold(mesh)
    except Exception as e:  # noqa: BLE001 - manifold3d raises its own error type
        raise ValueError(f"the solid is not a closed, clean surface ({e}); fix it in Blender "
                         "(3D Print toolbox: Check All) before breaking it") from None
    if out.status() != m3d.Error.NoError:
        raise ValueError(f"the solid is not a closed, clean surface ({out.status().name}); fix it in Blender "
                         "(3D Print toolbox: Check All) before breaking it")
    return out


def _arrays(man) -> tuple[np.ndarray, np.ndarray]:
    mesh = man.to_mesh()
    return np.asarray(mesh.vert_properties[:, :3], dtype=float), np.asarray(mesh.tri_verts, dtype=np.int64)


def voronoi_cells(solid, seeds: np.ndarray):
    """Cut ``solid`` (a manifold3d Manifold) into the Voronoi cells of ``seeds``.

    Returns, per seed, the cell's manifold (possibly empty) and the planes that cut it as
    (other seed, unit normal towards it, offset) with the cell on the side ``n . x <= offset``.
    Planes are tried nearest first and skipped once they lie beyond the cell, so this is exact and
    close to linear in the number of seeds.
    """
    out = []
    for i, si in enumerate(seeds):
        cell = solid
        d = np.linalg.norm(seeds - si, axis=1)
        order = np.argsort(d)
        v, _ = _arrays(cell)
        reach = float(np.max(np.linalg.norm(v - si, axis=1))) if len(v) else 0.0
        cuts = []
        for j in order:
            if j == i:
                continue
            if d[j] * 0.5 > reach:
                break
            if d[j] < 1e-9:
                continue
            n = (seeds[j] - si) / d[j]
            off = float(np.dot(n, 0.5 * (si + seeds[j])))
            before = cell.volume()
            cut = cell.trim_by_plane(tuple(-n), -off)
            if cut.volume() < before - 1e-12 * max(before, 1.0):
                cuts.append((int(j), n, off))
                cell = cut
                if cell.is_empty():
                    break
                v, _ = _arrays(cell)
                reach = float(np.max(np.linalg.norm(v - si, axis=1))) if len(v) else 0.0
        out.append((cell, cuts))
    return out


# -- interior detail -------------------------------------------------------------------------------


def _fade(x):
    return x * x * x * (x * (x * 6 - 15) + 10)


def _hash_grad(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    k = (h & 0xFFFF).astype(float) / 65535.0
    g = ((h >> 16) & 0xFFFF).astype(float) / 65535.0
    phi = 2 * np.pi * k
    z = 2 * g - 1
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)


def gradient_noise(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """3D gradient (Perlin-style) noise in about [-1, 1], vectorised."""
    p = np.asarray(p, dtype=float)
    i0 = np.floor(p).astype(np.int64)
    t = p - i0
    u = _fade(t)
    out = np.zeros(len(p))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                g = _hash_grad(i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz, seed)
                d = t - np.array([dx, dy, dz], dtype=float)
                w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
                out += w * np.einsum("ij,ij->i", g, d)
    return out * 1.6


def fbm(p: np.ndarray, seed: int = 0, octaves: int = 4) -> np.ndarray:
    out = np.zeros(len(p))
    amp, freq, total = 1.0, 1.0, 0.0
    for k in range(octaves):
        out += amp * gradient_noise(p * freq, seed + 101 * k)
        total += amp
        amp *= 0.5
        freq *= 2.03
    return out / total


def _subdivide(v: np.ndarray, f: np.ndarray, mark: np.ndarray, max_edge: float, max_rounds: int = 8):
    """Split edges longer than ``max_edge`` on marked faces; faces that share a split edge split too,
    so the mesh stays closed (red-green refinement). Returns vertices, faces, mark."""
    v = [tuple(x) for x in v]
    verts = np.array(v, dtype=float)
    for _ in range(max_rounds):
        e = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1)  # (F, 3, 2)
        ln = np.linalg.norm(verts[e[:, :, 0]] - verts[e[:, :, 1]], axis=2)
        split_here = mark[:, None] & (ln > max_edge)
        if not split_here.any():
            break
        keys = np.sort(e[split_here], axis=1)
        keys = np.unique(keys, axis=0)
        mid_index = {}
        new = []
        base = len(verts)
        for k, (a, b) in enumerate(keys):
            mid_index[(int(a), int(b))] = base + k
            new.append(0.5 * (verts[a] + verts[b]))
        verts = np.concatenate([verts, np.array(new)])
        out_f, out_m = [], []
        for tri, m in zip(f, mark):
            a, b, c = (int(x) for x in tri)
            mids = [mid_index.get((min(p, q), max(p, q))) for p, q in ((a, b), (b, c), (c, a))]
            ns = sum(x is not None for x in mids)
            if ns == 0:
                out_f.append((a, b, c))
                out_m.append(m)
                continue
            mab, mbc, mca = mids
            if ns == 3:
                tris = [(a, mab, mca), (mab, b, mbc), (mca, mbc, c), (mab, mbc, mca)]
            elif ns == 1:
                if mab is not None:
                    tris = [(a, mab, c), (mab, b, c)]
                elif mbc is not None:
                    tris = [(a, b, mbc), (a, mbc, c)]
                else:
                    tris = [(a, b, mca), (mca, b, c)]
            else:
                if mab is None:
                    tris = [(a, b, mbc), (a, mbc, mca), (mca, mbc, c)]
                elif mbc is None:
                    tris = [(a, mab, mca), (mab, b, c), (mab, c, mca)]
                else:
                    tris = [(a, mab, c), (mab, b, mbc), (mab, mbc, c)]
            out_f += tris
            out_m += [m] * len(tris)
        f = np.array(out_f, dtype=np.int64)
        mark = np.array(out_m, dtype=bool)
    return verts, f, mark


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest of the segments a-b. p (P, 3), a and b (S, 3)."""
    if len(a) == 0:
        return np.full(len(p), np.inf)
    ab = b - a
    t = np.einsum("psk,sk->ps", p[:, None, :] - a[None], ab) / np.maximum(np.einsum("sk,sk->s", ab, ab), 1e-20)
    t = np.clip(t, 0.0, 1.0)
    q = a[None] + t[..., None] * ab[None]
    return np.min(np.linalg.norm(p[:, None, :] - q, axis=2), axis=1)


# -- the whole break -------------------------------------------------------------------------------


def _facet_faces(v, f, n, off, tol):
    """Faces of a cell lying on the plane n . x = off with outward normal +n."""
    c = v[f].mean(axis=1)
    nn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area2 = np.linalg.norm(nn, axis=1)
    nn = nn / np.maximum(area2, 1e-30)[:, None]
    on = (np.abs(c @ n - off) < tol) & (nn @ n > 0.99)
    return on, 0.5 * area2


def _boundary_segments(f_sub: np.ndarray, v: np.ndarray):
    e = np.concatenate([f_sub[:, [0, 1]], f_sub[:, [1, 2]], f_sub[:, [2, 0]]])
    k = np.sort(e, axis=1)
    uniq, cnt = np.unique(k, axis=0, return_counts=True)
    b = uniq[cnt == 1]
    return v[b[:, 0]], v[b[:, 1]]


def fracture(vertices, faces, material_style: str, s: FractureSettings) -> Fracture:
    """Break the closed mesh (world coordinates) into pieces. Deterministic for a given seed."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    style = material_style if s.style == "auto" else s.style
    if style not in STYLES[1:]:
        raise ValueError(f"unknown fracture style {style!r}; choose from {list(STYLES)}")
    rng = np.random.default_rng(s.seed)
    total_vol, _ = mass_properties(v, f)
    if total_vol <= 0:
        raise ValueError("the solid has no volume (is it closed, with normals pointing out?)")

    # squashed metric for wood (along the grain) and stone (across the bedding)
    m = np.eye(3)
    if style in ("wood", "stone"):
        c, e1, _, e3 = _plate_frame(v)
        if s.grain is not None:
            axis = _orthonormal(s.grain)
        else:
            axis = e1 if style == "wood" else np.array([0.0, 0.0, 1.0])
        k = s.anisotropy or (5.0 if style == "wood" else 3.0)
        m = _stretch_matrix(axis, 1.0 / k if style == "wood" else k)
    minv = np.linalg.inv(m)

    seeds = seed_points(v, f, s, style, rng) if s.pieces > 1 else np.mean(v, axis=0, keepdims=True)
    vm = v @ m.T
    seeds_m = seeds @ m.T
    solid = _manifold(vm, f)
    cells = voronoi_cells(solid, seeds_m)

    size = float(np.linalg.norm(np.ptp(v, axis=0)))
    tol = 1e-5 * max(size, 1e-3)
    min_vol = s.min_volume or 1e-4 * total_vol

    # pieces: connected parts of every cell, mapped back to world space
    raw = []  # (cell index, vertices world, faces, cuts in world)
    for i, (cell, cuts) in enumerate(cells):
        if cell.is_empty():
            continue
        parts = cell.decompose() if cell.genus() >= 0 else [cell]
        for part in parts:
            pv, pf = _arrays(part)
            pw = pv @ minv.T
            # planes in world space: n_m . (M x) = off  ->  (M^T n_m) . x = off
            wcuts = []
            for j, n_m, off in cuts:
                nw = m.T @ n_m
                ln = np.linalg.norm(nw)
                wcuts.append((j, nw / ln, off / ln))
            raw.append((i, pw, pf, wcuts))

    # merge slivers into the neighbour they share the most area with
    vols = [mass_properties(pw, pf)[0] for _, pw, pf, _ in raw]
    pieces_geo = [(i, pw, pf, cuts, vol) for (i, pw, pf, cuts), vol in zip(raw, vols) if vol > 0]

    # facets between parts of neighbouring cells
    facet_info = []  # per part: {other cell: (on mask, area, centre)}
    for i, pw, pf, cuts, vol in pieces_geo:
        info = {}
        for j, n, off in cuts:
            on, areas = _facet_faces(pw, pf, n, off, tol)
            if on.any():
                a = float(areas[on].sum())
                cen = (pw[pf[on]].mean(axis=1) * areas[on, None]).sum(axis=0) / max(a, 1e-30)
                lo, hi = pw[pf[on]].reshape(-1, 3).min(axis=0), pw[pf[on]].reshape(-1, 3).max(axis=0)
                info[j] = (on, a, cen, n, off, lo, hi)
        facet_info.append(info)

    # merge pieces below min_vol into their biggest-facet neighbour (as one rigid group: union)
    groups = list(range(len(pieces_geo)))

    def root(k):
        while groups[k] != k:
            groups[k] = groups[groups[k]]
            k = groups[k]
        return k

    cell_parts: dict[int, list[int]] = {}
    for k, (i, *_rest) in enumerate(pieces_geo):
        cell_parts.setdefault(i, []).append(k)

    def touching(ka, kb):
        """Shared facet area between part ka and part kb, or 0."""
        ia, ib = pieces_geo[ka][0], pieces_geo[kb][0]
        fa, fb = facet_info[ka].get(ib), facet_info[kb].get(ia)
        if fa is None or fb is None:
            return 0.0, None
        lo, hi = np.maximum(fa[5], fb[5]), np.minimum(fa[6], fb[6])
        if np.any(hi < lo - tol * 10):
            return 0.0, None
        return min(fa[1], fb[1]), (fa, fb)

    neighbours: list[tuple[int, int, float, tuple]] = []
    for ka in range(len(pieces_geo)):
        for j in facet_info[ka]:
            for kb in cell_parts.get(j, []):
                if kb <= ka:
                    continue
                area, both = touching(ka, kb)
                if area > 0:
                    neighbours.append((ka, kb, area, both))

    for ka in sorted(range(len(pieces_geo)), key=lambda k: pieces_geo[k][4]):
        if pieces_geo[ka][4] >= min_vol:
            continue
        best = max((nb for nb in neighbours if ka in nb[:2]), key=lambda nb: nb[2], default=None)
        if best is not None:
            other = best[1] if best[0] == ka else best[0]
            groups[root(ka)] = root(other)

    merged: dict[int, list[int]] = {}
    for k in range(len(pieces_geo)):
        merged.setdefault(root(k), []).append(k)

    from scipy.spatial import ConvexHull

    piece_size = (total_vol / max(len(merged), 1)) ** (1 / 3)  # the same for every piece: cracks must match
    detail_size = s.detail_size or piece_size / 6.0
    pieces: list[Piece] = []
    part_to_piece: dict[int, int] = {}
    flat: list[tuple] = []  # per piece: (members, vertices, faces, interior, hull source)
    for members in merged.values():
        vs, fs, interior_masks, offs = [], [], [], 0
        for k in members:
            i, pw, pf, cuts, vol = pieces_geo[k]
            mask = np.zeros(len(pf), dtype=bool)
            for j, (on, *_r) in facet_info[k].items():
                mask |= on
            vs.append(pw)
            fs.append(pf + offs)
            interior_masks.append(mask)
            offs += len(pw)
        pv, pf, interior = np.concatenate(vs), np.concatenate(fs), np.concatenate(interior_masks)
        flat.append((members, pv, pf, interior, pv.copy()))
    rough = [(pv, pf, inside) for _, pv, pf, inside, _ in flat]
    if s.detail > 0:
        rough = _rough([_subdivide(pv, pf, inside, detail_size) if inside.any() else (pv, pf, inside)
                        for pv, pf, inside in rough], s, detail_size, piece_size)
    for (members, pv0, pf0, _inside0, hull_src), (pv, pf, interior) in zip(flat, rough, strict=True):
        vol, cen = mass_properties(pv0, pf0)
        hull = ConvexHull(hull_src)
        hv = hull_src[hull.vertices]
        remap = {int(o): n for n, o in enumerate(hull.vertices)}
        hf = np.array([[remap[int(x)] for x in tri] for tri in hull.simplices], dtype=np.int64)
        # orient hull faces outward
        hc = hv.mean(axis=0)
        nrm = np.cross(hv[hf[:, 1]] - hv[hf[:, 0]], hv[hf[:, 2]] - hv[hf[:, 0]])
        flip = np.einsum("ij,ij->i", nrm, hv[hf[:, 0]] - hc) < 0
        hf[flip] = hf[flip][:, [0, 2, 1]]
        # pull the proxy in by the padding (scale about the centre, never below half size)
        rel = hv - cen
        ext = np.max(np.linalg.norm(rel, axis=1))
        shrink = max(0.5, 1.0 - s.padding / max(ext, 1e-9))
        idx = len(pieces)
        for k in members:
            part_to_piece[k] = idx
        pieces.append(Piece(idx, cen, pv - cen, pf, interior, rel * shrink, hf, vol, pieces_geo[members[0]][0]))

    facets: list[Facet] = []
    seen: dict[tuple[int, int], int] = {}
    for ka, kb, area, (fa, fb) in neighbours:
        pa, pb = part_to_piece[ka], part_to_piece[kb]
        if pa == pb:
            continue
        key = (min(pa, pb), max(pa, pb))
        n = fa[3] if pa == key[0] else -fa[3]
        cen = 0.5 * (fa[2] + fb[2])
        if key in seen:  # two parts of the same merged pieces touch twice: add up
            fct = facets[seen[key]]
            tot = fct.area + area
            fct.centre = (fct.centre * fct.area + cen * area) / tot
            fct.area = tot
            continue
        seen[key] = len(facets)
        facets.append(Facet(key[0], key[1], cen, n, area))

    stats = {"seeds": int(len(seeds)), "pieces": len(pieces), "facets": len(facets),
             "volume_error": float(abs(sum(p.volume for p in pieces) - total_vol) / total_vol)}
    return Fracture(pieces, facets, total_vol, style, stats)


def _crease_points(v: np.ndarray, f: np.ndarray, spacing: float, angle_deg: float = 5.0) -> np.ndarray:
    """Points every ``spacing`` along the mesh's creases (edges whose faces meet at an angle): the rims of
    flat broken faces, where they meet the outside or another crack."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    face = np.tile(np.arange(len(f)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, face = key[order], face[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    i = np.nonzero(same)[0]
    cos = np.einsum("ij,ij->i", n[face[i]], n[face[i + 1]])
    crease = key[i[cos < np.cos(np.radians(angle_deg))]]
    if not len(crease):
        return np.zeros((0, 3))
    a, b = v[crease[:, 0]], v[crease[:, 1]]
    ln = np.linalg.norm(b - a, axis=1)
    k = np.maximum(1, np.ceil(ln / max(spacing, 1e-9)).astype(int))
    t = np.concatenate([np.arange(kk + 1) / kk for kk in k])
    rep = np.repeat(np.arange(len(a)), k + 1)
    return a[rep] + t[:, None] * (b - a)[rep]


def _rough(parts, s: FractureSettings, detail_size: float, piece_size: float):
    """Push the broken faces of every piece in and out. ``parts`` holds (vertices, faces, interior) of the flat,
    subdivided pieces. The push at a point is one smooth function of where the point is (noise of its rest
    position, along its crack's normal, fading to nothing at every crease), so the two sides of a crack move
    together whatever their triangles are."""
    from scipy.spatial import cKDTree

    rims = [_crease_points(v, f, detail_size * 0.5) for v, f, _ in parts]
    rim = np.concatenate([r for r in rims if len(r)]) if any(len(r) for r in rims) else np.zeros((0, 3))
    tree = cKDTree(rim) if len(rim) else None
    amp = s.detail * piece_size * 2.0
    width = detail_size * 2.0
    scale = max(detail_size * 3.0, 1e-6)
    out = []
    for v, f, inside in parts:
        vids = np.unique(f[inside])
        if not len(vids) or tree is None:
            out.append((v, f, inside))
            continue
        # normals of the broken faces at their points (a crack is flat before it is roughened)
        fn = np.cross(v[f[inside][:, 1]] - v[f[inside][:, 0]], v[f[inside][:, 2]] - v[f[inside][:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, f[inside][:, k], fn)
        nrm = vn[vids] / np.maximum(np.linalg.norm(vn[vids], axis=1, keepdims=True), 1e-30)
        d, _ = tree.query(v[vids])
        fall = np.clip(d / width, 0.0, 1.0)
        fall = fall * fall * (3 - 2 * fall)
        x = v[vids] / scale
        push = np.stack([fbm(x, s.seed * 7919 + 11 * k) for k in range(3)], axis=1)
        along = np.einsum("ij,ij->i", push, nrm)  # the same for n and -n: both sides of a crack agree
        moved = v.copy()
        moved[vids] += (amp * along * fall)[:, None] * nrm
        out.append((moved, f, inside))
    return out


def fracture_key(vertices, faces, material: str, s: FractureSettings) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(vertices, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(faces, dtype=np.int64).tobytes())
    h.update(material.encode())
    h.update(s.key().encode())
    return h.hexdigest()[:24]


_CACHE: dict[str, Fracture] = {}


def fracture_cached(vertices, faces, material_style: str, s: FractureSettings) -> Fracture:
    key = fracture_key(vertices, faces, material_style, s)
    hit = _CACHE.get(key)
    if hit is None:
        hit = _CACHE[key] = fracture(vertices, faces, material_style, s)
        if len(_CACHE) > 32:
            _CACHE.pop(next(iter(_CACHE)))
    return hit
