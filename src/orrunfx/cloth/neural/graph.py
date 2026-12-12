# SPDX-License-Identifier: GPL-3.0-or-later
"""A garment as a graph the drape network reads, and the body as a cloud of surface points.

Edges come in three kinds, each stored in both directions:

    MESH   the triangle edges, with their flat (pattern) rest length
    BEND   the two far corners of every pair of triangles sharing an edge, which carries bending
    SEAM   sewn vertex pairs, with rest length 0 (the network learns to pull them shut)

The body is any set of closed surfaces (the box mannequin or a character's mesh), turned into points
with outward normals. The nearest body point and its normal tell each cloth vertex where the body is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

MESH, BEND, SEAM = 0, 1, 2
EDGE_KINDS = 3
MATERIAL_DIM = 4


def material_vector(m) -> np.ndarray:
    """What the network knows of a sheet material: log10 areal density, stretch and bend, thickness in mm."""
    return np.array([np.log10(m.areal_density), np.log10(m.stretch), np.log10(m.bend), m.thickness * 1e3], np.float32)


def _undirected(pairs: np.ndarray) -> np.ndarray:
    if not len(pairs):
        return np.zeros((0, 2), np.int64)
    return np.unique(np.sort(pairs, axis=1), axis=0)


def _both_ways(e: np.ndarray) -> np.ndarray:
    return np.concatenate([e, e[:, ::-1]]) if len(e) else np.zeros((0, 2), np.int64)


@dataclass
class ClothGraph:
    """One garment (or several, concatenated): everything about it that does not change while it drapes."""

    rest: np.ndarray  # (N, 2) flat pattern positions [m], each panel in its own plane
    triangles: np.ndarray  # (M, 3)
    seams: np.ndarray  # (S, 2) sewn vertex pairs
    material: np.ndarray  # (N, MATERIAL_DIM) per vertex
    panel: np.ndarray = field(default=None)  # (N,) panel index per vertex
    # derived (filled by __post_init__)
    edges: np.ndarray = field(default=None, init=False)  # (E, 2) directed: sender, receiver
    kind: np.ndarray = field(default=None, init=False)  # (E,) MESH, BEND or SEAM
    rest_len: np.ndarray = field(default=None, init=False)  # (E,) flat rest length [m]; 0 for seams
    seam_flag: np.ndarray = field(default=None, init=False)  # (N,) 1 on sewn vertices
    border_flag: np.ndarray = field(default=None, init=False)  # (N,) 1 on panel outlines

    def __post_init__(self) -> None:
        self.rest = np.asarray(self.rest, np.float64)
        self.triangles = np.asarray(self.triangles, np.int64).reshape(-1, 3)
        self.seams = np.asarray(self.seams, np.int64).reshape(-1, 2)
        self.material = np.asarray(self.material, np.float32).reshape(len(self.rest), MATERIAL_DIM)
        n = len(self.rest)
        self.panel = np.zeros(n, np.int64) if self.panel is None else np.asarray(self.panel, np.int64)
        t = self.triangles
        half = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        mesh = _undirected(half)
        # bend edges: the vertex opposite each triangle edge, paired across edges two triangles share
        opp = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        key = np.sort(half, axis=1)
        order = np.lexsort((key[:, 1], key[:, 0]))
        k, o = key[order], opp[order]
        same = np.all(k[1:] == k[:-1], axis=1)
        bend = _undirected(np.stack([o[:-1][same], o[1:][same]], axis=1))
        bend = bend[bend[:, 0] != bend[:, 1]]
        seam = _undirected(self.seams)
        parts = [(mesh, MESH), (bend, BEND), (seam, SEAM)]
        self.edges = np.concatenate([_both_ways(e) for e, _ in parts]).astype(np.int64).reshape(-1, 2)
        self.kind = np.concatenate([np.full(2 * len(e), c, np.int64) for e, c in parts])
        flat = np.linalg.norm(self.rest[self.edges[:, 0]] - self.rest[self.edges[:, 1]], axis=1) if len(self.edges) else np.zeros(0)
        self.rest_len = np.where(self.kind == SEAM, 0.0, flat)
        self.seam_flag = np.zeros(n, np.float32)
        if len(self.seams):
            self.seam_flag[self.seams.ravel()] = 1.0
        # outline edges belong to one triangle only
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        count = cnt[inv.ravel()]
        self.border_flag = np.zeros(n, np.float32)
        self.border_flag[key[count == 1].ravel()] = 1.0

    @property
    def n(self) -> int:
        return len(self.rest)

    @classmethod
    def from_garment(cls, garment, gm=None) -> tuple[ClothGraph, np.ndarray]:
        """Graph of a scene ``Garment`` and its start (layout) positions, meshed the way the solvers mesh it."""
        from .. import materials as mats
        from ..pattern import build_garment

        gm = gm or build_garment(garment.panels, garment.seams, garment.resolution, getattr(garment, "tacks", ()))
        per_panel = np.stack([material_vector(mats.sheet(p.material)) for p in garment.panels])
        g = cls(gm.rest, gm.triangles, gm.seam_pairs, per_panel[gm.vertex_panel], gm.vertex_panel)
        return g, np.asarray(gm.positions, np.float64)

    @staticmethod
    def concat(graphs: list[ClothGraph]) -> tuple[ClothGraph, np.ndarray]:
        """Several garments as one graph (vertex ids offset); also returns where each starts."""
        offs = np.cumsum([0] + [g.n for g in graphs])
        g = ClothGraph(
            np.concatenate([g.rest for g in graphs]),
            np.concatenate([g.triangles + o for g, o in zip(graphs, offs, strict=False)]),
            np.concatenate([g.seams + o for g, o in zip(graphs, offs, strict=False)]),
            np.concatenate([g.material for g in graphs]),
            np.concatenate([g.panel for g in graphs]),
        )
        return g, offs


# -- the body ---------------------------------------------------------------------------------------
@dataclass
class BodyCloud:
    """Points on the body's surface with outward normals; answers "where is the body nearest to x"."""

    points: np.ndarray  # (P, 3)
    normals: np.ndarray  # (P, 3) unit, outward
    _tree: cKDTree | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, np.float64).reshape(-1, 3)
        n = np.asarray(self.normals, np.float64).reshape(-1, 3)
        self.normals = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        if not len(self.points):
            raise ValueError("a body needs at least one surface point")

    @property
    def tree(self) -> cKDTree:
        if self._tree is None:
            self._tree = cKDTree(self.points)
        return self._tree

    def nearest(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest surface point, its normal, and the signed distance (negative = inside the body)."""
        _, i = self.tree.query(np.asarray(x, np.float64), k=1)
        p, n = self.points[i], self.normals[i]
        return p, n, np.einsum("ij,ij->i", x - p, n)

    @classmethod
    def from_boxes(cls, boxes, t: float = 0.0, spacing: float = 0.015) -> BodyCloud:
        """Sample the outside of a set of animated boxes (the mannequin) at time ``t``.

        Points that fall inside another box are dropped: where boxes overlap, only the outer skin counts.
        """
        from ..pattern import euler_matrix  # same XYZ convention as the animated-box solver

        poses = []
        for b in boxes:
            pos, rot = _pose_at(b.keys, t)
            poses.append((np.asarray(b.half_extents, float), euler_matrix(rot), np.asarray(pos, float)))
        pts, nrm = [], []
        for he, r, c in poses:
            p, n = _box_surface(he, spacing)
            pts.append(p @ r.T + c)
            nrm.append(n @ r.T)
        p, n = np.concatenate(pts), np.concatenate(nrm)
        keep = np.ones(len(p), bool)
        start = 0
        for i in range(len(poses)):
            cnt = len(pts[i])
            for j, (he2, r2, c2) in enumerate(poses):
                if j == i:
                    continue
                local = (p[start : start + cnt] - c2) @ r2
                keep[start : start + cnt] &= ~np.all(np.abs(local) < he2 - 1e-4, axis=1)
            start += cnt
        return cls(p[keep], n[keep])

    @classmethod
    def from_mesh(cls, points, triangles) -> BodyCloud:
        """A closed triangle mesh: its vertices and area-weighted vertex normals, plus face centres."""
        v = np.asarray(points, np.float64).reshape(-1, 3)
        t = np.asarray(triangles, np.int64).reshape(-1, 3)
        fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, t[:, k], fn)
        used = np.zeros(len(v), bool)
        used[t.ravel()] = True
        centres = v[t].mean(axis=1)
        return cls(np.concatenate([v[used], centres]), np.concatenate([vn[used], fn]))


def _pose_at(keys, t: float):
    if not keys:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    k = keys[0]
    for key in keys:
        if key.time <= t + 1e-9:
            k = key
    return k.position, k.rotation


def _box_surface(he: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Points on a box's six faces (grid at about ``spacing``, edges included) with face normals."""
    pts, nrm = [], []
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        na = max(2, int(np.ceil(2 * he[a] / spacing)) + 1)
        nb = max(2, int(np.ceil(2 * he[b] / spacing)) + 1)
        ua, ub = np.meshgrid(np.linspace(-he[a], he[a], na), np.linspace(-he[b], he[b], nb), indexing="ij")
        for sign in (-1.0, 1.0):
            p = np.zeros((ua.size, 3))
            p[:, a], p[:, b], p[:, axis] = ua.ravel(), ub.ravel(), sign * he[axis]
            n = np.zeros_like(p)
            n[:, axis] = sign
            pts.append(p)
            nrm.append(n)
    return np.concatenate(pts), np.concatenate(nrm)
