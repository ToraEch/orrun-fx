# SPDX-License-Identifier: GPL-3.0-or-later
"""Control cages: box-model a low-poly cage with polygon verbs, get a smooth solid field.

A cage is a closed polygon mesh (any n-gons) plus optional crease edges. Catmull-Clark
subdivision (with infinitely sharp creases) gives the limit-like surface; its signed
distance is the field. Orientation is repaired before use, so a cage with flipped faces
still gives a clean solid: the artist never sees a bad normal.

Polygon verbs (all return a new Cage): extrude, inset, move, scale, mirror, crease.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np


def _ekey(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


@dataclass
class Cage:
    verts: np.ndarray  # (V, 3)
    faces: list[list[int]]
    creases: set[tuple[int, int]] = field(default_factory=set)

    # ---------------------------------------------------------------- io

    def to_dict(self) -> dict:
        return {
            "verts": np.round(self.verts, 9).tolist(),
            "faces": [list(map(int, f)) for f in self.faces],
            "creases": sorted([list(e) for e in self.creases]),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Cage:
        return cls(
            np.asarray(d["verts"], np.float64).reshape(-1, 3),
            [list(map(int, f)) for f in d["faces"]],
            {_ekey(int(a), int(b)) for a, b in d.get("creases", [])},
        )

    @classmethod
    def cube(cls, size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)) -> Cage:
        h = 0.5 * np.asarray(size, np.float64)
        c = np.asarray(center, np.float64)
        v = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], np.float64) * h + c
        faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
        return cls(v, faces)

    def copy(self) -> Cage:
        return Cage(self.verts.copy(), [list(f) for f in self.faces], set(self.creases))

    # ---------------------------------------------------------------- topology

    def edges(self) -> dict[tuple[int, int], list[int]]:
        out: dict[tuple[int, int], list[int]] = defaultdict(list)
        for fi, f in enumerate(self.faces):
            for i in range(len(f)):
                out[_ekey(f[i], f[(i + 1) % len(f)])].append(fi)
        return out

    def open_edges(self) -> list[tuple[int, int]]:
        return [e for e, fs in self.edges().items() if len(fs) != 2]

    def oriented(self) -> Cage:
        """Make face winding consistent (BFS over shared edges) and outward (positive volume)."""
        c = self.copy()
        if not c.faces:
            return c
        emap = c.edges()
        seen = [False] * len(c.faces)
        for start in range(len(c.faces)):
            if seen[start]:
                continue
            seen[start] = True
            dq = deque([start])
            while dq:
                fi = dq.popleft()
                f = c.faces[fi]
                directed = {(f[i], f[(i + 1) % len(f)]) for i in range(len(f))}
                for i in range(len(f)):
                    a, b = f[i], f[(i + 1) % len(f)]
                    for gj in emap[_ekey(a, b)]:
                        if seen[gj]:
                            continue
                        g = c.faces[gj]
                        gd = {(g[k], g[(k + 1) % len(g)]) for k in range(len(g))}
                        if (a, b) in gd:  # same direction on a shared edge: flipped neighbour
                            c.faces[gj] = g[::-1]
                        seen[gj] = True
                        dq.append(gj)
                del directed
        if c.signed_volume() < 0:
            c.faces = [f[::-1] for f in c.faces]
        return c

    def signed_volume(self) -> float:
        vol = 0.0
        for f in self.faces:
            p0 = self.verts[f[0]]
            for i in range(1, len(f) - 1):
                vol += np.dot(p0, np.cross(self.verts[f[i]], self.verts[f[i + 1]])) / 6.0
        return float(vol)

    def face_normal(self, fi: int) -> np.ndarray:
        f = self.faces[fi]
        p = self.verts[f]
        n = np.zeros(3)
        for i in range(len(f)):  # Newell
            a, b = p[i], p[(i + 1) % len(f)]
            n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
        return n / max(np.linalg.norm(n), 1e-18)

    # ---------------------------------------------------------------- polygon verbs

    def extrude(self, faces: list[int], distance: float) -> Cage:
        """Extrude faces (as one region) along their average normal; side walls are added."""
        c = self.oriented()
        sel = set(int(f) for f in faces)
        n = np.mean([c.face_normal(f) for f in sel], axis=0)
        n /= max(np.linalg.norm(n), 1e-18)
        boundary: dict[tuple[int, int], int] = {}
        for fi in sel:
            f = c.faces[fi]
            for i in range(len(f)):
                e = (f[i], f[(i + 1) % len(f)])
                if (e[1], e[0]) in boundary:
                    del boundary[(e[1], e[0])]
                else:
                    boundary[e] = fi
        region = sorted({v for fi in sel for v in c.faces[fi]})
        newv = {v: len(c.verts) + i for i, v in enumerate(region)}
        c.verts = np.vstack([c.verts, c.verts[region] + distance * n])
        for fi in sel:
            c.faces[fi] = [newv[v] for v in c.faces[fi]]
        for a, b in boundary:
            c.faces.append([a, b, newv[b], newv[a]])
        c.creases = {_ekey(newv.get(a, a), newv.get(b, b)) for a, b in c.creases}
        return c

    def inset(self, faces: list[int], amount: float) -> Cage:
        """Inset each face individually by ``amount`` (fraction 0..1 toward its centre)."""
        c = self.copy()
        for fi in faces:
            f = c.faces[fi]
            centre = c.verts[f].mean(0)
            base = len(c.verts)
            c.verts = np.vstack([c.verts, c.verts[f] + amount * (centre - c.verts[f])])
            inner = list(range(base, base + len(f)))
            for i in range(len(f)):
                j = (i + 1) % len(f)
                c.faces.append([f[i], f[j], inner[j], inner[i]])
            c.faces[fi] = inner
        return c

    def move(self, verts: list[int], delta) -> Cage:
        c = self.copy()
        c.verts[np.asarray(verts, int)] += np.asarray(delta, np.float64)
        return c

    def scale(self, verts: list[int], factor, center=None) -> Cage:
        c = self.copy()
        idx = np.asarray(verts, int)
        ctr = c.verts[idx].mean(0) if center is None else np.asarray(center, np.float64)
        c.verts[idx] = ctr + (c.verts[idx] - ctr) * np.asarray(factor, np.float64)
        return c

    def crease(self, edges: list[list[int]], sharp: bool = True) -> Cage:
        c = self.copy()
        for a, b in edges:
            (c.creases.add if sharp else c.creases.discard)(_ekey(int(a), int(b)))
        return c

    def crease_faces(self, faces: list[int]) -> Cage:
        """Crease every edge of the given faces (a hard rim, like a bevel-free hard edge)."""
        es = [[f[i], f[(i + 1) % len(f)]] for fi in faces for f in [self.faces[fi]] for i in range(len(f))]
        return self.crease(es)

    def mirror(self, axis: int = 0, merge_tol: float = 1e-6) -> Cage:
        """Mirror across the plane axis=0, welding vertices that lie on it."""
        c = self.copy()
        on = np.abs(c.verts[:, axis]) <= merge_tol
        mv = c.verts.copy()
        mv[:, axis] *= -1
        idx = np.arange(len(c.verts))
        remap = np.where(on, idx, len(c.verts) + np.cumsum(~on) - 1)
        c.verts = np.vstack([c.verts, mv[~on]])
        mirrored = [[int(remap[v]) for v in f[::-1]] for f in self.faces]
        # drop faces that lie entirely on the mirror plane (they would be internal)
        keep = [f for f in self.faces if not all(on[v] for v in f)]
        c.faces = keep + [f for f, o in zip(mirrored, self.faces, strict=True) if not all(on[v] for v in o)]
        c.creases = set(self.creases) | {_ekey(int(remap[a]), int(remap[b])) for a, b in self.creases}
        return c

    # ---------------------------------------------------------------- subdivision

    def subdivide(self, levels: int = 2) -> Cage:
        c = self.oriented()
        for _ in range(levels):
            c = _catmull_clark(c)
        return c

    def triangles(self) -> tuple[np.ndarray, np.ndarray]:
        tris = []
        for f in self.faces:
            for i in range(1, len(f) - 1):
                tris.append([f[0], f[i], f[i + 1]])
        return self.verts.copy(), np.asarray(tris, np.int64).reshape(-1, 3)


def _catmull_clark(c: Cage) -> Cage:
    V = c.verts
    emap = c.edges()
    nf = len(c.faces)
    fpts = np.array([V[f].mean(0) for f in c.faces])
    eidx = {e: i for i, e in enumerate(emap)}
    ne = len(eidx)
    sharp_e = {e for e, fs in emap.items() if len(fs) != 2 or e in c.creases}
    epts = np.zeros((ne, 3))
    for e, i in eidx.items():
        a, b = e
        if e in sharp_e:
            epts[i] = 0.5 * (V[a] + V[b])
        else:
            f0, f1 = emap[e]
            epts[i] = 0.25 * (V[a] + V[b] + fpts[f0] + fpts[f1])
    vfaces: dict[int, list[int]] = defaultdict(list)
    for fi, f in enumerate(c.faces):
        for v in f:
            vfaces[v].append(fi)
    vedges: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for e in emap:
        vedges[e[0]].append(e)
        vedges[e[1]].append(e)
    vpts = V.copy()
    for v in range(len(V)):
        es = vedges.get(v, [])
        if not es:
            continue
        sh = [e for e in es if e in sharp_e]
        if len(sh) >= 3:
            vpts[v] = V[v]
        elif len(sh) == 2:
            o = [e[0] if e[1] == v else e[1] for e in sh]
            vpts[v] = (6 * V[v] + V[o[0]] + V[o[1]]) / 8.0
        else:
            n = len(es)
            F = fpts[vfaces[v]].mean(0)
            R = np.mean([0.5 * (V[e[0]] + V[e[1]]) for e in es], axis=0)
            vpts[v] = (F + 2 * R + (n - 3) * V[v]) / n
    nv = len(V)
    verts = np.vstack([vpts, epts, fpts])
    faces = []
    for fi, f in enumerate(c.faces):
        k = len(f)
        fp = nv + ne + fi
        for i in range(k):
            a, b, pv = f[i], f[(i + 1) % k], f[i - 1]
            faces.append([a, nv + eidx[_ekey(a, b)], fp, nv + eidx[_ekey(pv, a)]])
    creases = set()
    for e in c.creases:
        if e in eidx:
            m = nv + eidx[e]
            creases.add(_ekey(e[0], m))
            creases.add(_ekey(e[1], m))
    del nf
    return Cage(verts, faces, creases)


# ---------------------------------------------------------------- signed distance to a closed triangle mesh


class MeshField:
    """Signed distance to a closed, consistently oriented triangle mesh.

    Unsigned distance is exact against the k triangles whose centroids are nearest; the sign
    comes from the angle-weighted pseudo-normal of the closest feature (Baerentzen and Aanaes),
    which is exact for closed oriented meshes.
    """

    def __init__(self, points: np.ndarray, tris: np.ndarray, k: int = 12):
        from scipy.spatial import cKDTree

        self.P = np.asarray(points, np.float64)
        self.T = np.asarray(tris, np.int64)
        p = self.P[self.T]
        fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        self.fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-18)
        # angle-weighted vertex normals
        vn = np.zeros_like(self.P)
        for i in range(3):
            a = p[:, (i + 1) % 3] - p[:, i]
            b = p[:, (i + 2) % 3] - p[:, i]
            ang = np.arccos(
                np.clip(
                    np.einsum("ij,ij->i", a, b)
                    / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-18),
                    -1,
                    1,
                )
            )
            np.add.at(vn, self.T[:, i], self.fn * ang[:, None])
        self.vn = vn
        # edge normals: sum of the two adjacent face normals, indexed per (tri, local edge)
        en_map: dict[tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros(3))
        for t, (a, b, c) in enumerate(self.T):
            for u, v in ((a, b), (b, c), (c, a)):
                en_map[_ekey(int(u), int(v))] = en_map[_ekey(int(u), int(v))] + self.fn[t]
        self.en = np.zeros((len(self.T), 3, 3))  # edge j of tri t: (v_j, v_{j+1})
        for t, tri in enumerate(self.T):
            for j in range(3):
                self.en[t, j] = en_map[_ekey(int(tri[j]), int(tri[(j + 1) % 3]))]
        self.tree = cKDTree(p.mean(1))
        self.k = min(k, len(self.T))

    def smooth_normal(self, q: np.ndarray) -> np.ndarray:
        """Vertex normals interpolated at the closest point (Phong), for shading without facets."""
        q = np.asarray(q, np.float64)
        _, cand = self.tree.query(q, k=self.k)
        cand = cand.reshape(len(q), -1)
        best = np.full(len(q), np.inf)
        bt = np.zeros(len(q), np.int64)
        bcp = np.zeros((len(q), 3))
        for j in range(cand.shape[1]):
            t = cand[:, j]
            cp, _, _ = closest_point_triangle(q, self.P[self.T[t, 0]], self.P[self.T[t, 1]], self.P[self.T[t, 2]])
            d2 = np.einsum("ij,ij->i", q - cp, q - cp)
            better = d2 < best
            best = np.where(better, d2, best)
            bt = np.where(better, t, bt)
            bcp[better] = cp[better]
        a, b, c = (self.P[self.T[bt, i]] for i in range(3))
        v0, v1, v2 = b - a, c - a, bcp - a
        d00, d01, d11 = (np.einsum("ij,ij->i", x, y) for x, y in ((v0, v0), (v0, v1), (v1, v1)))
        d20, d21 = np.einsum("ij,ij->i", v2, v0), np.einsum("ij,ij->i", v2, v1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
        w1 = (d11 * d20 - d01 * d21) / den
        w2 = (d00 * d21 - d01 * d20) / den
        vn = self.vn / np.maximum(np.linalg.norm(self.vn, axis=1, keepdims=True), 1e-30)
        n = (
            (1 - w1 - w2)[:, None] * vn[self.T[bt, 0]]
            + w1[:, None] * vn[self.T[bt, 1]]
            + w2[:, None] * vn[self.T[bt, 2]]
        )
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        # at creases the shared vertex normal would soften the edge: keep the face normal there
        hard = np.einsum("ij,ij->i", n, self.fn[bt]) < np.cos(np.radians(25.0))
        n[hard] = self.fn[bt[hard]]
        return n

    def __call__(self, q: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        q = np.asarray(q, np.float64)
        out = np.empty(len(q))
        for s in range(0, len(q), chunk):
            out[s : s + chunk] = self._eval(q[s : s + chunk])
        return out

    def _eval(self, q: np.ndarray) -> np.ndarray:
        _, cand = self.tree.query(q, k=self.k)
        cand = cand.reshape(len(q), -1)
        best = np.full(len(q), np.inf)
        bsign_n = np.zeros((len(q), 3))
        bcp = np.zeros((len(q), 3))
        for j in range(cand.shape[1]):
            t = cand[:, j]
            cp, region, li = closest_point_triangle(q, self.P[self.T[t, 0]], self.P[self.T[t, 1]], self.P[self.T[t, 2]])
            d2 = np.einsum("ij,ij->i", q - cp, q - cp)
            better = d2 < best
            if not better.any():
                continue
            n = self.fn[t].copy()
            m_e = region == 1
            n[m_e] = self.en[t[m_e], li[m_e]]
            m_v = region == 2
            n[m_v] = self.vn[self.T[t[m_v], li[m_v]]]
            best = np.where(better, d2, best)
            bsign_n[better] = n[better]
            bcp[better] = cp[better]
        s = np.where(np.einsum("ij,ij->i", q - bcp, bsign_n) < 0, -1.0, 1.0)
        return s * np.sqrt(best)


def closest_point_triangle(p, a, b, c):
    """Vectorised closest point on triangles (Ericson). Returns (point, region, local index):
    region 0 = face, 1 = edge (local edge index j means vertices j, j+1), 2 = vertex (local index)."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp_ = p - c
    d5 = np.einsum("ij,ij->i", ab, cp_)
    d6 = np.einsum("ij,ij->i", ac, cp_)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    n = len(p)
    out = np.empty((n, 3))
    region = np.zeros(n, np.int64)
    li = np.zeros(n, np.int64)
    done = np.zeros(n, bool)

    def put(mask, pt, reg, idx):
        m = mask & ~done
        out[m] = pt[m] if np.ndim(pt) == 2 else pt
        region[m] = reg
        li[m] = idx
        done[m] = True

    put((d1 <= 0) & (d2 <= 0), a, 2, 0)
    put((d3 >= 0) & (d4 <= d3), b, 2, 1)
    put((d6 >= 0) & (d5 <= d6), c, 2, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[:, None] * ab, 1, 0)
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[:, None] * ac, 1, 2)
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + w2[:, None] * (c - b), 1, 1)
        denom = 1.0 / (va + vb + vc)
        vv = vb * denom
        ww = vc * denom
        put(np.ones(n, bool), a + ab * vv[:, None] + ac * ww[:, None], 0, 0)
    return out, region, li
