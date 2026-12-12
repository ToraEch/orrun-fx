# SPDX-License-Identifier: GPL-3.0-or-later
"""A field model is a recipe: named nodes in a tree, saved as JSON with an edit history.

Node kinds
----------
Shapes (leaves), each with an optional ``transform`` {translate, rotate (degrees XYZ), scale}:
    box {size, round}, sphere {radius}, cylinder {radius, height, round}, torus {major, minor},
    capsule {a, b, radius}, cone {radius1, radius2, height},
    profile {points (2D), mode: extrude {depth} | revolve, round},
    cage {cage: Cage dict, levels}
Operations:
    union / intersect {children, blend: sharp|smooth|round|chamfer, radius}
    subtract {children: [base, cutter, ...], blend, radius}
    groove {children: [base, guide], depth, width}
    shell {child, thickness}  offset {child, amount}
    mirror {child, axis}  array {child, count, step}  radial {child, count, axis}
    displace {child, pattern: knurl|bumps|ripples, amplitude, scale}

Evaluating returns the distance and, per point, the index of the shape that owns the
surface there, which is how "click the result" finds the cage or cutter behind a pixel.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import sdf
from .cage import Cage, MeshField

SHAPES = {"box", "sphere", "cylinder", "torus", "capsule", "cone", "profile", "cage", "halfspace", "edge"}
BOOLEANS = {"union", "intersect", "subtract"}
MODIFIERS = {"groove", "shell", "offset", "mirror", "array", "radial", "displace"}
KINDS = SHAPES | BOOLEANS | MODIFIERS
FORMAT = "splatchar.model/0.1"


class RecipeError(ValueError):
    pass


@dataclass
class Recipe:
    name: str = "model"
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    root: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    material: dict[str, Any] = field(default_factory=dict)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    # ---------------------------------------------------------------- io

    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "name": self.name,
            "root": self.root,
            "nodes": self.nodes,
            "material": self.material,
            "history": self.history,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Recipe:
        if d.get("format") != FORMAT:
            raise RecipeError(f"not a {FORMAT} file")
        return cls(d.get("name", "model"), d["nodes"], d.get("root"), d.get("history", []), d.get("material", {}))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    @classmethod
    def load(cls, path: str | Path) -> Recipe:
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ---------------------------------------------------------------- editing (each edit is undoable)

    def _snapshot(self, verb: str, args: dict) -> None:
        self.history.append(
            {"verb": verb, "args": args, "before": {"nodes": copy.deepcopy(self.nodes), "root": self.root}}
        )
        self._cache.clear()

    def add(self, node_id: str, node: dict, make_root: bool | None = None) -> None:
        check_node(node_id, node, self.nodes)
        if node_id in self.nodes:
            raise RecipeError(f"node {node_id!r} already exists; use set")
        self._snapshot("add", {"id": node_id, "node": node})
        self.nodes[node_id] = copy.deepcopy(node)
        if make_root or (make_root is None and (self.root is None or self.root in children_of(node))):
            self.root = node_id
        self._trial()

    def set(self, node_id: str, changes: dict) -> None:
        if node_id not in self.nodes:
            raise RecipeError(f"no node {node_id!r}")
        new = {**self.nodes[node_id], **changes}
        check_node(node_id, new, {k: v for k, v in self.nodes.items() if k != node_id})
        self._snapshot("set", {"id": node_id, "changes": changes})
        self.nodes[node_id] = new
        self._trial()

    def _trial(self) -> None:
        """Evaluate the edited model once; on any error the edit is undone and reported."""
        try:
            if self.root is not None:
                self.evaluate(np.zeros((1, 3)))
                self.bounds()
            for k in self.nodes:
                self.evaluate(np.zeros((1, 3)), k)
        except Exception as e:  # noqa: BLE001 - any failure means the edit is invalid
            self.undo()
            raise RecipeError(f"edit rejected, model unchanged: {e}") from e

    def remove(self, node_id: str) -> None:
        if node_id not in self.nodes:
            raise RecipeError(f"no node {node_id!r}")
        users = [k for k, n in self.nodes.items() if node_id in children_of(n)]
        if users:
            raise RecipeError(f"node {node_id!r} is used by {users}")
        self._snapshot("remove", {"id": node_id})
        del self.nodes[node_id]
        if self.root == node_id:
            self.root = None

    def set_root(self, node_id: str) -> None:
        if node_id not in self.nodes:
            raise RecipeError(f"no node {node_id!r}")
        self._snapshot("set_root", {"id": node_id})
        self.root = node_id

    def undo(self) -> str | None:
        if not self.history:
            return None
        h = self.history.pop()
        self.nodes, self.root = h["before"]["nodes"], h["before"]["root"]
        self._cache.clear()
        return h["verb"]

    # ---------------------------------------------------------------- evaluation

    def shape_ids(self) -> list[str]:
        return [k for k, n in self.nodes.items() if n["kind"] in SHAPES]

    def evaluate(self, p: np.ndarray, node_id: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Distance (N,) and owning shape index (N,) into ``shape_ids()``."""
        node_id = node_id or self.root
        if node_id is None:
            raise RecipeError("empty model: add a shape first")
        ids = {k: i for i, k in enumerate(self.shape_ids())}
        return self._eval(node_id, np.asarray(p, np.float64).reshape(-1, 3), ids)

    def distance(self, p: np.ndarray) -> np.ndarray:
        return self.evaluate(p)[0]

    def gradient(self, p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Unit outward normals by central differences (tetrahedral, 4 evaluations)."""
        p = np.asarray(p, np.float64)
        k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
        g = np.zeros_like(p)
        for kk in k:
            g += kk * self.distance(p + eps * kk)[:, None]
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-18)
        return self._smooth_cage_normals(p, g)

    def _smooth_cage_normals(self, p: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Where a cage owns the surface, shade with its interpolated vertex normals instead of the
        faceted finite-difference normal. Blend zones (where the two disagree by over 30 degrees) keep
        the finite-difference normal. Works through transforms, mirrors, radial copies and shells."""
        ids = self.shape_ids()
        cages = [i for i, k in enumerate(ids) if self.nodes[k]["kind"] == "cage"]
        if not cages or len(p) == 0:
            return g
        _, owner, q, M = self._eval(self.root, p, {k: i for i, k in enumerate(ids)}, track=True)
        for ci in cages:
            m = np.nonzero(owner == ci)[0]
            if len(m) == 0:
                continue
            nid = ids[ci]
            n = self.nodes[nid]
            self._shape(nid, n, q[m[:1]])  # make sure the cage field is built and cached
            mf = self._cache[("cage", nid, json.dumps(n["cage"], sort_keys=True), int(n.get("levels", 2)))]
            sn = np.einsum("nij,nj->ni", M[m], mf.smooth_normal(q[m]))
            dot = np.einsum("ij,ij->i", sn, g[m])
            ok = np.abs(dot) > np.cos(np.radians(30.0))
            sn[dot < 0] *= -1
            g[m[ok]] = sn[ok]
        return g

    def _eval(self, nid: str, p: np.ndarray, ids: dict[str, int], track: bool = False):
        n = self.nodes[nid]
        t = n.get("transform")
        if t and n["kind"] not in SHAPES:  # a transform on an operation moves its whole result
            q, s = _to_local(p, t)
            out = list(self._eval_node(nid, q, ids, track))
            out[0] = out[0] * s
            if track and "rotate" in t:
                out[3] = np.einsum("ij,njk->nik", sdf.rotation_matrix(t["rotate"]), out[3])
            return tuple(out)
        return self._eval_node(nid, p, ids, track)

    def _eval_node(self, nid: str, p: np.ndarray, ids: dict[str, int], track: bool = False):
        """Returns (distance, owner) or, with track, (distance, owner, owner-local point, normal matrix)
        where the normal matrix takes a normal in the owner's local frame to world."""
        n = self.nodes[nid]
        kind = n["kind"]
        N = len(p)
        if kind in SHAPES:
            q, s = _to_local(p, n.get("transform"))
            d = self._shape(nid, n, q) * s
            o = np.full(N, ids[nid], np.int64)
            if not track:
                return d, o
            R = sdf.rotation_matrix(n["transform"]["rotate"]) if "rotate" in (n.get("transform") or {}) else np.eye(3)
            return d, o, q, np.broadcast_to(R, (N, 3, 3)).copy()

        def pick(mask, a, b):
            # choose b where mask, else a, for every tracked array
            out = [np.where(mask, b[0], a[0]), np.where(mask, b[1], a[1])]
            if track:
                out += [np.where(mask[:, None], b[2], a[2]), np.where(mask[:, None, None], b[3], a[3])]
            return out

        if kind in BOOLEANS:
            ch = n["children"]
            cur = list(self._eval(ch[0], p, ids, track))
            blend, r = n.get("blend", "sharp"), float(n.get("radius", 0.0))
            cull, bound = None, None
            if kind == "subtract" and len(ch) > 2 and len(p) >= 256:
                blo, bhi = self._bounds_cached(ch[0])
                # exact for 0.5% of the part's size below the surface too, so gradients there stay clean
                cull, bound = self._culler(ch[1:], p, 2.0 * r + 0.005 * float(np.max(bhi - blo)) + 1e-5, kind)
            for c in ch[1:]:
                if cull is not None:
                    # Bounding-box culling: a child's field is at least its box distance, so points outside
                    # its padded box keep the current result exactly near the surface; deep inside or far
                    # away they get a conservative bound (right sign, never overestimated).
                    near = cull(c)
                    if not near.all():
                        d = cur[0]
                        cur[0] = np.maximum(d, bound)
                        cur[0][near] = d[near]
                        if not near.any():
                            continue
                        sub = list(self._eval(c, p[near], ids, track))
                        part = [a[near] for a in cur]
                        d, d2 = part[0], sub[0]
                        if kind == "union":
                            nd, take = sdf.union(d, d2, blend, r), d2 < d
                        else:
                            nd, take = sdf.subtract(d, d2, blend, r), -d2 > d
                        res = pick(take, part, sub)
                        res[0] = nd
                        merged = []
                        for a, b in zip(cur, res, strict=True):
                            a = a.copy()  # arrays may alias the caller's points
                            a[near] = b
                            merged.append(a)
                        cur = merged
                        continue
                nxt = list(self._eval(c, p, ids, track))
                d, d2 = cur[0], nxt[0]
                if kind == "union":
                    nd, take = sdf.union(d, d2, blend, r), d2 < d
                elif kind == "intersect":
                    nd, take = sdf.intersect(d, d2, blend, r), d2 > d
                else:
                    nd, take = sdf.subtract(d, d2, blend, r), -d2 > d
                cur = pick(take, cur, nxt)
                cur[0] = nd
            return tuple(cur)
        if kind == "groove":
            A = list(self._eval(n["children"][0], p, ids, track))
            B = list(self._eval(n["children"][1], p, ids, track))
            d = sdf.groove(A[0], B[0], float(n["depth"]), float(n["width"]))
            cur = pick(d > A[0] + 1e-12, A, B)
            cur[0] = d
            return tuple(cur)
        child = n["child"]
        if kind in ("shell", "offset", "displace"):
            cur = list(self._eval(child, p, ids, track))
            if kind == "shell":
                cur[0] = np.abs(cur[0]) - 0.5 * float(n["thickness"])
            elif kind == "offset":
                cur[0] = cur[0] - float(n["amount"])
            else:
                cur[0] = cur[0] - float(n["amplitude"]) * _pattern(n.get("pattern", "bumps"), p / float(n["scale"]))
            return tuple(cur)
        if kind == "mirror":
            ax = int(n.get("axis", 0))
            q = p.copy()
            neg = q[:, ax] < 0
            q[:, ax] = np.abs(q[:, ax])
            cur = list(self._eval(child, q, ids, track))
            if track:
                cur[3][neg, ax, :] *= -1  # reflect the normal back into the negative half
            return tuple(cur)
        if kind in ("array", "radial"):
            count = int(n["count"])
            best = None
            for i in range(count):
                if kind == "array":
                    q = p - i * np.asarray(n["step"], np.float64)
                    Rt = None
                else:
                    ang = [0.0, 0.0, 0.0]
                    ang[int(n.get("axis", 2))] = -360.0 * i / count
                    Rm = sdf.rotation_matrix(ang)
                    q = p @ Rm.T
                    Rt = Rm.T
                cur = list(self._eval(child, q, ids, track))
                if track and Rt is not None:
                    cur[3] = np.einsum("ij,njk->nik", Rt, cur[3])
                best = cur if best is None else pick(cur[0] < best[0], best, cur)
            return tuple(best)
        raise RecipeError(f"unknown kind {kind!r}")

    def _shape(self, nid: str, n: dict, q: np.ndarray) -> np.ndarray:
        k = n["kind"]
        if k == "box":
            return sdf.box(q, n["size"], n.get("round", 0.0))
        if k == "sphere":
            return sdf.sphere(q, n["radius"])
        if k == "cylinder":
            return sdf.cylinder(q, n["radius"], n["height"], n.get("round", 0.0))
        if k == "torus":
            return sdf.torus(q, n["major"], n["minor"])
        if k == "capsule":
            return sdf.capsule(q, n["a"], n["b"], n["radius"])
        if k == "cone":
            return sdf.cone(q, n["radius1"], n["radius2"], n["height"])
        if k == "halfspace":
            nn = np.asarray(n["normal"], np.float64)
            return q @ (nn / np.linalg.norm(nn)) - float(n.get("offset", 0.0))
        if k == "edge":
            return self._edge_field(n, q)
        if k == "profile":
            if n.get("mode", "extrude") == "revolve":
                return sdf.revolve(q, n["points"])
            return sdf.extrude(q, sdf.polygon2d(q[:, :2], n["points"]), n["depth"], n.get("round", 0.0))
        if k == "cage":
            key = ("cage", nid, json.dumps(n["cage"], sort_keys=True), int(n.get("levels", 2)))
            mf = self._cache.get(key)
            if mf is None:
                sub = Cage.from_dict(n["cage"]).subdivide(int(n.get("levels", 2)))
                mf = MeshField(*sub.triangles())
                self._cache[key] = mf
            return mf(q)
        raise RecipeError(f"unknown shape {k!r}")

    # ------------------------------------------------------------ edges that follow their faces

    def face_plane(self, ref: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """A box face (or cylinder cap) named {shape, face: "+x" ... "-z"} as it is now: outward normal,
        a point on it, and its two in-plane half-extent vectors (rectangle; caps give a square)."""
        n = self.nodes[ref["shape"]]
        face = ref["face"]
        ax, sgn = "xyz".index(face[1]), (1.0 if face[0] == "+" else -1.0)
        t = n.get("transform") or {}
        R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
        s = float(t.get("scale", 1.0))
        off = np.asarray(t.get("translate", (0, 0, 0)), np.float64) + np.asarray(ref.get("offset", (0, 0, 0)))
        if n["kind"] == "box":
            h = 0.5 * np.asarray(n["size"], np.float64)
        elif n["kind"] == "cylinder" and ax == 2:
            h = np.array([n["radius"], n["radius"], 0.5 * n["height"]], np.float64)
        else:
            raise RecipeError(f"edge: {ref['shape']} face {face} is not a flat box face or cylinder cap")
        e = np.zeros(3)
        e[ax] = sgn
        others = [i for i in range(3) if i != ax]
        u, v = np.zeros(3), np.zeros(3)
        u[others[0]], v[others[1]] = h[others[0]], h[others[1]]
        normal = -(R @ e) if ref.get("inside") else R @ e  # inside: the face of a cutter, seen from the cut
        return normal, off + s * (R @ (e * h)), s * (R @ u), s * (R @ v)

    def edge_geometry(self, n: dict):
        """Edge line between the two referenced faces, as they are now: point E, direction d, normals and
        the run [s0, s1] along d where both faces exist."""
        (n0, p0, u0, v0), (n1, p1, u1, v1) = (self.face_plane(f) for f in n["faces"])
        d = np.cross(n0, n1)
        if np.linalg.norm(d) < 1e-9:
            raise RecipeError("edge: the two faces are parallel")
        d /= np.linalg.norm(d)
        E = np.linalg.solve(np.stack([n0, n1, d]), np.array([n0 @ p0, n1 @ p1, d @ (0.5 * (p0 + p1))]))
        spans = []
        for p, u, v in ((p0, u0, v0), (p1, u1, v1)):
            c = np.array([(p + a * u + b * v - E) @ d for a in (-1, 1) for b in (-1, 1)])
            spans.append((c.min(), c.max()))
        s0, s1 = max(spans[0][0], spans[1][0]), min(spans[0][1], spans[1][1])
        return E, d, n0, n1, s0, s1

    def rim_geometry(self, n: dict):
        """A circular edge where a flat face meets a cylinder's wall: (plane ref, wall ref, the
        cylinder's centre, axis, radius and scale), checking that the plane is square to the axis."""
        walls = [f for f in n["faces"] if f["face"] == "wall"]
        if len(walls) != 1:
            return None
        wall = walls[0]
        plane = next(f for f in n["faces"] if f is not wall)
        c = self.nodes[wall["shape"]]
        if c["kind"] != "cylinder":
            raise RecipeError("edge: a wall face must belong to a cylinder")
        t = c.get("transform") or {}
        R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
        s = float(t.get("scale", 1.0))
        centre = np.asarray(t.get("translate", (0, 0, 0)), np.float64) + np.asarray(wall.get("offset", (0, 0, 0)))
        axis = R[:, 2]
        n0, p0, *_ = self.face_plane(plane)
        if abs(n0 @ axis) < 0.999:
            raise RecipeError("edge: the flat face must be square to the cylinder's axis")
        return plane, wall, centre, axis, float(c["radius"]) * s, n0, p0

    def _edge_field(self, n: dict, p: np.ndarray) -> np.ndarray:
        r, mode = float(n["radius"]), n.get("mode", "round")
        rim = self.rim_geometry(n)
        if rim is not None:  # circular rim: the same 2D profile, swept around the cylinder's axis
            plane, wall, centre, axis, rad, n0, p0 = rim
            h0 = (p - p0) @ n0
            q = p - centre
            rho = np.linalg.norm(q - np.outer(q @ axis, axis), axis=1)
            h1 = (rad - rho) if wall.get("inside") else (rho - rad)
            if n.get("convex", True):
                body = np.maximum(np.maximum(h0, h1), -sdf.intersect(h0, h1, mode, r))
            else:
                body = np.maximum(sdf.union(h0, h1, mode, r), -np.minimum(h0, h1))
            return np.maximum(body, np.sqrt(h0 * h0 + (rho - rad) ** 2) - 2.5 * r)
        E, d, n0, n1, s0, s1 = self.edge_geometry(n)
        h0, h1 = (p - E) @ n0, (p - E) @ n1
        if n.get("convex", True):
            body = np.maximum(np.maximum(h0, h1), -sdf.intersect(h0, h1, mode, r))
            inward = -(n0 + n1)
        else:
            body = np.maximum(sdf.union(h0, h1, mode, r), -np.minimum(h0, h1))
            inward = n0 + n1
        inward = inward / np.linalg.norm(inward)
        w = np.cross(d, inward)
        q = p - (E + 0.5 * (s0 + s1) * d)
        local = np.stack([q @ d, q @ inward, q @ w], 1)
        box = sdf.box(local, [max(s1 - s0, 1e-9), 4.0 * r, 4.0 * r])
        return np.maximum(body, box)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Conservative axis-aligned bounds, following the tree: cutters add nothing, intersections clip."""
        if self.root is None:
            raise RecipeError("empty model: add a shape first")
        lo, hi = self._node_bounds(self.root)
        pad = 0.01 * float(np.max(hi - lo))
        return lo - pad, hi + pad

    def lipschitz(self) -> float:
        """Upper bound on how much the field can overestimate distance (1 for exact fields)."""
        L = 1.0
        for n in self.nodes.values():
            k = n["kind"]
            if k in BOOLEANS and n.get("blend", "sharp") in ("round", "chamfer") and float(n.get("radius", 0)) > 0:
                L = max(L, np.sqrt(2.0) * 1.05)
            elif k == "groove":
                L = max(L, 1.5)
            elif k == "displace":
                L = max(L, 1.0 + 2 * np.pi * 2 * abs(float(n["amplitude"])) / float(n["scale"]))
        return float(L)

    def _culler(self, kids: list[str], p: np.ndarray, margin: float, kind: str):
        """Bin points into a grid once; return (near(child) -> bool mask, bound). Cutters only see points
        inside their padded box. A culled point keeps max(d, bound): exact wherever d >= -margin (all of
        the surface), and deep inside the base a value of the right sign whose size is underestimated."""
        boxes = np.array([self._bounds_cached(c) for c in kids])  # (n, 2, 3)
        lo, hi = boxes[:, 0] - margin, boxes[:, 1] + margin
        size = float(np.median(np.max(hi - lo, axis=1)))
        plo = p.min(0)
        ncell = np.maximum(np.ceil((p.max(0) - plo) / size).astype(np.int64) + 1, 1)
        cell = np.clip(np.floor((p - plo) / size).astype(np.int64), 0, ncell - 1)
        key = (cell[:, 0] * ncell[1] + cell[:, 1]) * ncell[2] + cell[:, 2]
        order = np.argsort(key, kind="stable")
        skey = key[order]
        clo = np.clip(np.floor((lo - plo) / size).astype(np.int64), 0, ncell - 1)
        chi = np.clip(np.floor((hi - plo) / size).astype(np.int64), 0, ncell - 1)
        bound = np.full(len(p), -margin)
        index = {c: i for i, c in enumerate(kids)}

        def near(c: str) -> np.ndarray:
            i = index[c]
            mask = np.zeros(len(p), bool)
            for x in range(clo[i, 0], chi[i, 0] + 1):
                for y in range(clo[i, 1], chi[i, 1] + 1):
                    k0 = (x * ncell[1] + y) * ncell[2]
                    a = np.searchsorted(skey, k0 + clo[i, 2], "left")
                    b = np.searchsorted(skey, k0 + chi[i, 2], "right")
                    sel = order[a:b]
                    q = p[sel]
                    inside = np.all((q >= lo[i]) & (q <= hi[i]), axis=1)
                    mask[sel[inside]] = True
            return mask

        return near, bound

    def _bounds_cached(self, nid: str) -> tuple[np.ndarray, np.ndarray]:
        key = ("bounds", nid)
        if key not in self._cache:
            self._cache[key] = self._node_bounds(nid)
        return self._cache[key]

    def _node_bounds(self, nid: str) -> tuple[np.ndarray, np.ndarray]:
        n = self.nodes[nid]
        t = n.get("transform")
        if t and n["kind"] not in SHAPES:
            lo, hi = self._node_bounds_local(nid)
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            w = _to_world(c, t)
            return w.min(0), w.max(0)
        return self._node_bounds_local(nid)

    def _node_bounds_local(self, nid: str) -> tuple[np.ndarray, np.ndarray]:
        n = self.nodes[nid]
        k = n["kind"]
        if k == "edge" and self.rim_geometry(n) is not None:
            plane, wall, centre, axis, rad, n0, p0 = self.rim_geometry(n)
            c = centre + ((p0 - centre) @ axis) * axis
            ext = rad + 3.0 * float(n["radius"])
            return c - ext, c + ext
        if k == "edge":
            E, d, n0, n1, s0, s1 = self.edge_geometry(n)
            r = 2.0 * float(n["radius"])
            a, b = E + s0 * d, E + s1 * d
            return np.minimum(a, b) - 1.5 * r, np.maximum(a, b) + 1.5 * r
        if k in SHAPES:
            w = _to_world(_local_corners(n), n.get("transform"))
            return w.min(0), w.max(0)
        if k in ("union",):
            bs = [self._node_bounds(c) for c in n["children"]]
            # only a smooth union can bulge past its parts (by at most radius / 4); round and chamfer
            # blends add material inside the corner between them
            r = 0.25 * float(n.get("radius", 0.0)) if n.get("blend", "sharp") == "smooth" else 0.0
            return np.min([b[0] for b in bs], 0) - r, np.max([b[1] for b in bs], 0) + r
        if k == "intersect":
            bs = [self._node_bounds(c) for c in n["children"]]
            return np.max([b[0] for b in bs], 0), np.min([b[1] for b in bs], 0)
        if k in ("subtract", "groove"):
            return self._node_bounds(n["children"][0])
        lo, hi = self._node_bounds(n["child"])
        if k == "shell":
            t = 0.5 * float(n["thickness"])
            return lo - t, hi + t
        if k == "offset":
            a = max(float(n["amount"]), 0.0)
            return lo - a, hi + a
        if k == "displace":
            a = abs(float(n["amplitude"]))
            return lo - a, hi + a
        if k == "mirror":
            ax = int(n.get("axis", 0))
            lo2, hi2 = lo.copy(), hi.copy()
            lo2[ax], hi2[ax] = min(lo[ax], -hi[ax]), max(hi[ax], -lo[ax])
            return lo2, hi2
        if k == "array":
            step = np.asarray(n["step"], np.float64) * (int(n["count"]) - 1)
            return np.minimum(lo, lo + step), np.maximum(hi, hi + step)
        if k == "radial":
            ax = int(n.get("axis", 2))
            others = [i for i in range(3) if i != ax]
            c = np.array([[x, y] for x in (lo[others[0]], hi[others[0]]) for y in (lo[others[1]], hi[others[1]])])
            r = float(np.linalg.norm(c, axis=1).max())
            lo2, hi2 = lo.copy(), hi.copy()
            for i in others:
                lo2[i], hi2[i] = -r, r
            return lo2, hi2
        raise RecipeError(k)


def children_of(n: dict) -> list[str]:
    if "children" in n:
        return list(n["children"])
    if "child" in n:
        return [n["child"]]
    return []


def check_node(node_id: str, n: dict, existing: dict) -> None:
    if not isinstance(node_id, str) or not node_id:
        raise RecipeError("node id must be a non-empty string")
    kind = n.get("kind")
    if kind not in KINDS:
        raise RecipeError(f"{node_id}: unknown kind {kind!r}; one of {sorted(KINDS)}")
    for c in children_of(n):
        if c not in existing:
            raise RecipeError(f"{node_id}: child {c!r} does not exist")
    req = {
        "box": ["size"], "sphere": ["radius"], "cylinder": ["radius", "height"], "torus": ["major", "minor"],
        "capsule": ["a", "b", "radius"], "cone": ["radius1", "radius2", "height"], "profile": ["points"],
        "cage": ["cage"], "union": ["children"], "intersect": ["children"], "subtract": ["children"],
        "groove": ["children", "depth", "width"], "shell": ["child", "thickness"], "offset": ["child", "amount"],
        "mirror": ["child"], "array": ["child", "count", "step"], "radial": ["child", "count"],
        "displace": ["child", "amplitude", "scale"], "halfspace": ["normal"], "edge": ["faces", "radius"],
    }[kind]  # fmt: skip
    missing = [r for r in req if r not in n]
    if missing:
        raise RecipeError(f"{node_id}: {kind} needs {missing}")
    if kind == "profile" and n.get("mode", "extrude") == "extrude" and "depth" not in n:
        raise RecipeError(f"{node_id}: extruded profile needs depth")
    if kind in BOOLEANS and n.get("blend", "sharp") not in ("sharp", "smooth", "round", "chamfer"):
        raise RecipeError(f"{node_id}: blend must be sharp, smooth, round or chamfer")
    _check_params(node_id, n)
    if kind == "edge":
        fs = n["faces"]
        if not (isinstance(fs, list) and len(fs) == 2 and all(isinstance(f, dict) for f in fs)):
            raise RecipeError(f"{node_id}: faces must be two {{shape, face}} references")
        for f in fs:
            if f.get("shape") not in existing:
                raise RecipeError(f"{node_id}: face shape {f.get('shape')!r} does not exist")
            if f.get("face") not in ("+x", "-x", "+y", "-y", "+z", "-z", "wall"):
                raise RecipeError(f"{node_id}: face must be one of +x -x +y -y +z -z, or wall (a cylinder's side)")
        try:
            probe = Recipe(nodes={**existing, node_id: n})
            if probe.rim_geometry(n) is None:
                probe.edge_geometry(n)
        except (RecipeError, KeyError, np.linalg.LinAlgError) as e:
            raise RecipeError(f"{node_id}: {e}") from e
        if n.get("mode", "round") not in ("round", "chamfer"):
            raise RecipeError(f"{node_id}: mode must be round or chamfer")
    if kind == "cage":
        c = Cage.from_dict(n["cage"])
        if c.open_edges():
            raise RecipeError(f"{node_id}: cage is not closed ({len(c.open_edges())} open edges)")


_POSITIVE = {"radius", "height", "major", "minor", "depth", "thickness", "scale", "width", "count"}
_NONNEG = {"round", "radius1", "radius2"}
_NUMBERS = _POSITIVE | _NONNEG | {"amount", "amplitude", "offset"}
_VEC3 = {"size", "a", "b", "step", "normal"}


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def _check_params(node_id: str, n: dict) -> None:
    kind = n["kind"]
    for k, v in n.items():
        if k in ("kind", "children", "child", "points", "cage", "transform", "blend", "pattern", "mode", "axis"):
            continue
        if k == "scale" and kind != "displace":
            continue
        if k in _NUMBERS:
            if not _num(v):
                raise RecipeError(f"{node_id}: {k} must be a number in metres, got {v!r}")
            if k in _POSITIVE and v <= 0:
                raise RecipeError(f"{node_id}: {k} must be positive, got {v!r}")
            if k in _NONNEG and v < 0:
                raise RecipeError(f"{node_id}: {k} must not be negative, got {v!r}")
        elif k in _VEC3:
            if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_num(x) for x in v)):
                raise RecipeError(f"{node_id}: {k} must be [x, y, z] numbers, got {v!r}")
            if k == "normal" and not np.linalg.norm(np.asarray(v, np.float64)) > 0:
                raise RecipeError(f"{node_id}: normal must not be zero")
            if k == "size" and min(v) <= 0:
                raise RecipeError(f"{node_id}: size must be positive, got {v!r}")
    if "axis" in n and n["axis"] not in (0, 1, 2):
        raise RecipeError(f"{node_id}: axis must be 0 (x), 1 (y) or 2 (z), got {n['axis']!r}")
    if kind in ("array", "radial") and (not isinstance(n["count"], int) or isinstance(n["count"], bool)):
        raise RecipeError(f"{node_id}: count must be a whole number, got {n['count']!r}")
    if kind == "displace" and n.get("pattern", "bumps") not in ("knurl", "ripples", "bumps"):
        raise RecipeError(f"{node_id}: pattern must be knurl, ripples or bumps")
    if kind == "profile":
        if n.get("mode", "extrude") not in ("extrude", "revolve"):
            raise RecipeError(f"{node_id}: mode must be extrude or revolve")
        pts = n["points"]
        if not (
            isinstance(pts, list)
            and len(pts) >= 3
            and all(isinstance(q, (list, tuple)) and len(q) == 2 and all(_num(x) for x in q) for q in pts)
        ):
            raise RecipeError(f"{node_id}: points must be at least three [x, y] pairs")
    t = n.get("transform")
    if t is not None:
        if not isinstance(t, dict) or set(t) - {"translate", "rotate", "scale"}:
            raise RecipeError(f"{node_id}: transform takes translate, rotate (degrees XYZ) and scale")
        for k in ("translate", "rotate"):
            if k in t and not (isinstance(t[k], (list, tuple)) and len(t[k]) == 3 and all(_num(x) for x in t[k])):
                raise RecipeError(f"{node_id}: transform.{k} must be [x, y, z] numbers")
        if "scale" in t and not (_num(t["scale"]) and t["scale"] > 0):
            raise RecipeError(f"{node_id}: transform.scale must be one positive number (uniform)")


def _to_local(p: np.ndarray, t: dict | None) -> tuple[np.ndarray, float]:
    if not t:
        return p, 1.0
    q = p - np.asarray(t.get("translate", (0, 0, 0)), np.float64)
    if "rotate" in t:
        q = q @ sdf.rotation_matrix(t["rotate"])  # inverse rotation: q @ R == R^T q
    s = float(t.get("scale", 1.0))
    return q / s, s


def _to_world(q: np.ndarray, t: dict | None) -> np.ndarray:
    if not t:
        return q
    p = q * float(t.get("scale", 1.0))
    if "rotate" in t:
        p = p @ sdf.rotation_matrix(t["rotate"]).T
    return p + np.asarray(t.get("translate", (0, 0, 0)), np.float64)


def _local_corners(n: dict) -> np.ndarray:
    k = n["kind"]
    if k == "box":
        h = 0.5 * np.asarray(n["size"], np.float64)
    elif k == "sphere":
        h = np.full(3, n["radius"])
    elif k == "cylinder":
        h = np.array([n["radius"], n["radius"], 0.5 * n["height"]])
    elif k == "torus":
        h = np.array([n["major"] + n["minor"]] * 2 + [n["minor"]])
    elif k == "cone":
        r = max(n["radius1"], n["radius2"])
        h = np.array([r, r, 0.5 * n["height"]])
    elif k == "capsule":
        a, b, r = np.asarray(n["a"]), np.asarray(n["b"]), n["radius"]
        lo, hi = np.minimum(a, b) - r, np.maximum(a, b) + r
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    elif k == "profile":
        v = np.asarray(n["points"], np.float64)
        if n.get("mode", "extrude") == "revolve":
            r = np.abs(v[:, 0]).max()
            lo, hi = np.array([-r, -r, v[:, 1].min()]), np.array([r, r, v[:, 1].max()])
        else:
            lo = np.array([v[:, 0].min(), v[:, 1].min(), -0.5 * n["depth"]])
            hi = np.array([v[:, 0].max(), v[:, 1].max(), 0.5 * n["depth"]])
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    elif k == "halfspace":  # unbounded: only meaningful under an intersect (or as a cutter)
        h = np.full(3, 1.0e3)
    elif k == "cage":
        v = np.asarray(n["cage"]["verts"], np.float64)
        lo, hi = v.min(0), v.max(0)
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    else:
        raise RecipeError(k)
    return np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])


def _pattern(name: str, q: np.ndarray) -> np.ndarray:
    """Procedural displacement patterns in units of the pattern scale, roughly in -1..1."""
    tau = 2 * np.pi
    if name == "knurl":  # diamond knurl: two crossed helical ridges
        a = np.abs(np.sin(tau * (q[:, 0] + q[:, 2]) * 0.5))
        b = np.abs(np.sin(tau * (q[:, 1] - q[:, 2]) * 0.5))
        return np.minimum(a, b) * 2 - 1
    if name == "ripples":
        return np.sin(tau * q[:, 2])
    if name == "bumps":
        return np.sin(tau * q[:, 0]) * np.sin(tau * q[:, 1]) * np.sin(tau * q[:, 2])
    raise RecipeError(f"unknown pattern {name!r}")
