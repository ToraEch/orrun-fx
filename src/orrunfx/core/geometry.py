# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry with attributes and groups: what a ``geometry`` wire carries.

The model follows the one every procedural FX tool uses (public docs of
Houdini, Blender geometry nodes): four element classes, each with named,
typed attributes stored as arrays.

* **point**: a position ``P`` plus any attributes (``pscale``, ``v``, ``Cd``, ``density``...).
* **vertex**: a corner of a primitive; it refers to a point. Two faces sharing a point have
  separate vertices, so per-corner data (UVs, split normals) lives here.
* **prim**: a polygon (closed) or polyline (open) made of vertices.
* **detail**: one set of values for the whole geometry (a global ``wind`` or ``frame``).

Groups are named subsets of points, vertices or prims, stored as boolean masks, so any
node can work on part of the geometry.

Attributes are NumPy arrays (one row per element), so nodes run vectorised on the CPU and
hand the same buffers to Warp kernels on the GPU without copying layouts. Attribute types:

=========  =========================  ==========================
type       NumPy array                example
=========  =========================  ==========================
float      float64, shape (n,) or     pscale, density; P, v, Cd
           (n, size) for size 2 to 4  are float with size 3
int        int64, (n,) or (n, size)   id, piece
string     object array of str, (n,)  name, material
=========  =========================  ==========================

A ``Geometry`` passed along a wire is never changed in place: a node calls ``copy()`` and
edits the copy (the cook cache shares upstream results between nodes).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

CLASSES = ("point", "vertex", "prim", "detail")
GROUP_CLASSES = ("point", "vertex", "prim")
TYPES = ("float", "int", "string")
NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
MAX_ELEMENTS = 50_000_000  # a guard against a typo asking for a billion points
CLASS_LABELS = {"point": "Points", "vertex": "Vertices", "prim": "Primitives", "detail": "Detail"}


class GeometryError(ValueError):
    """An attribute or group operation that cannot work; the message says why."""


@dataclass(frozen=True)
class AttribInfo:
    cls: str
    name: str
    type: str
    size: int

    def to_dict(self) -> dict:
        return {"class": self.cls, "name": self.name, "type": self.type, "size": self.size}


def check_name(name: str, what: str = "attribute") -> str:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise GeometryError(f"{what} name {name!r} must start with a letter or _, then letters, digits or _ "
                            "(at most 64 characters)")
    return name


def check_class(cls: str, allowed=CLASSES) -> str:
    if cls not in allowed:
        raise GeometryError(f"element class must be one of {', '.join(allowed)}; got {cls!r}")
    return cls


def _dtype(type_: str):
    return {"float": np.float64, "int": np.int64, "string": object}[type_]


def _info_of(cls: str, name: str, a: np.ndarray) -> AttribInfo:
    if a.dtype == object:
        return AttribInfo(cls, name, "string", 1)
    t = "int" if np.issubdtype(a.dtype, np.integer) else "float"
    return AttribInfo(cls, name, t, 1 if a.ndim == 1 else int(a.shape[1]))


def _blank(type_: str, size: int, n: int, default=None) -> np.ndarray:
    if type_ == "string":
        a = np.empty(n, dtype=object)
        a[:] = "" if default is None else str(default)
        return a
    shape = (n,) if size == 1 else (n, size)
    a = np.zeros(shape, dtype=_dtype(type_))
    if default is not None:
        a[...] = default
    return a


class Geometry:
    """Points, vertices, primitives and detail, each with attributes; plus point/vertex/prim groups."""

    def __init__(self):
        self.attribs: dict[str, dict[str, np.ndarray]] = {c: {} for c in CLASSES}
        self.attribs["point"]["P"] = np.zeros((0, 3))
        self.vertex_point = np.zeros(0, dtype=np.int64)  # vertex -> point it refers to
        self.prim_start = np.zeros(1, dtype=np.int64)  # prim i owns vertices prim_start[i]:prim_start[i+1]
        self.prim_closed = np.zeros(0, dtype=bool)  # polygon (closed) or polyline (open)
        self.groups: dict[str, dict[str, np.ndarray]] = {c: {} for c in GROUP_CLASSES}

    # -- sizes ----------------------------------------------------------------------------------
    @property
    def P(self) -> np.ndarray:
        return self.attribs["point"]["P"]

    def count(self, cls: str) -> int:
        check_class(cls)
        if cls == "point":
            return len(self.P)
        if cls == "vertex":
            return len(self.vertex_point)
        if cls == "prim":
            return len(self.prim_start) - 1
        return 1

    def counts(self) -> dict[str, int]:
        return {c: self.count(c) for c in CLASSES}

    # -- building -----------------------------------------------------------------------------------
    @classmethod
    def from_points(cls, P) -> Geometry:
        g = cls()
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        _check_size(len(P))
        g.attribs["point"]["P"] = P.copy()
        return g

    @classmethod
    def from_polys(cls, P, polys, closed: bool | list[bool] = True) -> Geometry:
        """Points and primitives; ``polys`` is a list of point-index lists (or an (n, k) array)."""
        g = cls.from_points(P)
        g.add_prims(polys, closed)
        return g

    def add_prims(self, polys, closed: bool | list[bool] = True) -> None:
        polys = [np.asarray(p, dtype=np.int64).ravel() for p in polys]
        n = self.count("point")
        for p in polys:
            if len(p) and (p.min() < 0 or p.max() >= n):
                raise GeometryError(f"a primitive refers to point {int(p.max() if p.max() >= n else p.min())}, "
                                    f"but there are {n} points")
        sizes = np.array([len(p) for p in polys], dtype=np.int64)
        start = self.prim_start[-1] + np.concatenate([[0], np.cumsum(sizes)])
        verts = np.concatenate(polys) if polys else np.zeros(0, dtype=np.int64)
        nv, npr = len(verts), len(polys)
        self.vertex_point = np.concatenate([self.vertex_point, verts])
        self.prim_start = np.concatenate([self.prim_start, start[1:]])
        flags = np.full(npr, closed, dtype=bool) if isinstance(closed, bool) else np.asarray(closed, dtype=bool)
        self.prim_closed = np.concatenate([self.prim_closed, flags])
        for c, k in (("vertex", nv), ("prim", npr)):
            for name, a in list(self.attribs[c].items()):
                info = _info_of(c, name, a)
                self.attribs[c][name] = np.concatenate([a, _blank(info.type, info.size, k)])
            for name, m in list(self.groups[c].items()):
                self.groups[c][name] = np.concatenate([m, np.zeros(k, dtype=bool)])

    def copy(self) -> Geometry:
        g = Geometry()
        g.attribs = {c: {k: v.copy() for k, v in d.items()} for c, d in self.attribs.items()}
        g.vertex_point = self.vertex_point.copy()
        g.prim_start = self.prim_start.copy()
        g.prim_closed = self.prim_closed.copy()
        g.groups = {c: {k: v.copy() for k, v in d.items()} for c, d in self.groups.items()}
        return g

    # -- attributes -------------------------------------------------------------------------------
    def has_attrib(self, cls: str, name: str) -> bool:
        return name in self.attribs[check_class(cls)]

    def attrib(self, cls: str, name: str) -> np.ndarray:
        check_class(cls)
        if name not in self.attribs[cls]:
            have = ", ".join(sorted(self.attribs[cls])) or "none"
            raise GeometryError(f"no {cls} attribute {name!r}; {cls} attributes are: {have}")
        return self.attribs[cls][name]

    def attrib_info(self, cls: str | None = None) -> list[AttribInfo]:
        classes = [check_class(cls)] if cls else CLASSES
        return [_info_of(c, k, v) for c in classes for k, v in self.attribs[c].items()]

    def add_attrib(self, cls: str, name: str, type: str = "float", size: int = 1, default=None) -> np.ndarray:
        """Create (or replace with a different type) an attribute filled with ``default``. Returns the array."""
        check_class(cls)
        check_name(name)
        if type not in TYPES:
            raise GeometryError(f"attribute type must be one of {', '.join(TYPES)}; got {type!r}")
        if not isinstance(size, int) or not 1 <= size <= 4 or (type == "string" and size != 1):
            raise GeometryError("attribute size is 1 to 4 (strings have size 1)")
        if cls == "point" and name == "P" and (type, size) != ("float", 3):
            raise GeometryError("P is the point position: a float with 3 values")
        old = self.attribs[cls].get(name)
        if old is not None and _info_of(cls, name, old) == AttribInfo(cls, name, type, size):
            if default is not None:
                old[...] = default
            return old
        a = _blank(type, size, self.count(cls), default)
        self.attribs[cls][name] = a
        return a

    def set_attrib(self, cls: str, name: str, values, type: str | None = None) -> np.ndarray:
        """Set an attribute from values with one row per element (or one value for all)."""
        check_class(cls)
        check_name(name)
        n = self.count(cls)
        if type == "string" or (type is None and _is_text(values)):
            a = np.empty(n, dtype=object)
            a[:] = [str(v) for v in values] if isinstance(values, (list, tuple, np.ndarray)) else str(values)
        else:
            arr = np.asarray(values, dtype=np.int64 if type == "int" else None)
            if arr.dtype.kind not in "biuf":
                raise GeometryError(f"values for {name!r} must be numbers or text")
            if type == "float" or (type is None and arr.dtype.kind == "f"):
                arr = arr.astype(np.float64)
            elif arr.dtype.kind in "biu":
                arr = arr.astype(np.int64)
            if arr.ndim == 0 or (arr.ndim == 1 and n != len(arr) and 2 <= len(arr) <= 4):
                arr = np.broadcast_to(arr, (n, *arr.shape)).copy()
            if arr.ndim > 2 or len(arr) != n or (arr.ndim == 2 and not 1 <= arr.shape[1] <= 4):
                raise GeometryError(f"{name!r} needs one value (or 2 to 4 values) per {cls}: {n} rows; "
                                    f"got shape {tuple(arr.shape)}")
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            if not np.all(np.isfinite(arr)):
                raise GeometryError(f"{name!r} has a NaN or infinite value")
            a = np.ascontiguousarray(arr)
        if cls == "point" and name == "P" and (a.dtype == object or a.ndim != 2 or a.shape[1] != 3):
            raise GeometryError("P is the point position: a float with 3 values")
        self.attribs[cls][name] = a
        return a

    def remove_attrib(self, cls: str, name: str) -> None:
        if cls == "point" and name == "P":
            raise GeometryError("P (the point position) cannot be removed")
        self.attrib(cls, name)
        del self.attribs[cls][name]

    def rename_attrib(self, cls: str, old: str, new: str) -> None:
        a = self.attrib(cls, old)
        if "P" in (old, new) and cls == "point":
            raise GeometryError("P (the point position) cannot be renamed")
        check_name(new)
        del self.attribs[cls][old]
        self.attribs[cls][new] = a

    def detail(self, name: str):
        v = self.attrib("detail", name)[0]
        return v.tolist() if isinstance(v, np.ndarray) else (v.item() if hasattr(v, "item") else v)

    def set_detail(self, name: str, value) -> None:
        if isinstance(value, (list, tuple)):
            self.set_attrib("detail", name, [list(value)])
        else:
            self.set_attrib("detail", name, [value])

    # -- groups -----------------------------------------------------------------------------------
    def group(self, cls: str, name: str) -> np.ndarray:
        check_class(cls, GROUP_CLASSES)
        if name not in self.groups[cls]:
            have = ", ".join(sorted(self.groups[cls])) or "none"
            raise GeometryError(f"no {cls} group {name!r}; {cls} groups are: {have}")
        return self.groups[cls][name]

    def set_group(self, cls: str, name: str, mask) -> np.ndarray:
        check_class(cls, GROUP_CLASSES)
        check_name(name, "group")
        m = np.asarray(mask, dtype=bool)
        if m.shape != (self.count(cls),):
            raise GeometryError(f"group {name!r} needs one true/false per {cls} ({self.count(cls)}); got {m.shape}")
        self.groups[cls][name] = m.copy()
        return self.groups[cls][name]

    def remove_group(self, cls: str, name: str) -> None:
        self.group(cls, name)
        del self.groups[cls][name]

    def select(self, cls: str, group: str | None) -> np.ndarray:
        """A boolean mask for ``group`` (all elements when it is empty). ``!name`` inverts a group and
        ``a b`` unions groups, as in Houdini group fields."""
        n = self.count(cls)
        if not group or not group.strip():
            return np.ones(n, dtype=bool)
        if cls == "detail":
            raise GeometryError("detail has no groups")
        out = np.zeros(n, dtype=bool)
        for word in group.split():
            neg = word.startswith("!")
            m = _pattern(word[1:] if neg else word, n) if (word.lstrip("!")[:1].isdigit()) else \
                self.group(cls, word[1:] if neg else word)  # fmt: skip
            out |= ~m if neg else m
        return out

    def group_info(self) -> list[dict]:
        return [{"class": c, "name": k, "count": int(m.sum())} for c in GROUP_CLASSES for k, m in self.groups[c].items()]

    # -- topology helpers ----------------------------------------------------------------------------
    def prim_points(self, i: int) -> np.ndarray:
        return self.vertex_point[self.prim_start[i]:self.prim_start[i + 1]]

    def vertex_prim(self) -> np.ndarray:
        """Which primitive owns each vertex."""
        sizes = np.diff(self.prim_start)
        return np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)

    def triangles(self) -> tuple[np.ndarray, np.ndarray]:
        """Fan triangles of every closed polygon with 3+ corners: (tri point indices (t, 3), prim of each)."""
        tris, owner = [], []
        sizes = np.diff(self.prim_start)
        for k in np.unique(sizes[(sizes >= 3) & self.prim_closed]) if len(sizes) else ():
            prims = np.nonzero((sizes == k) & self.prim_closed)[0]
            corners = self.vertex_point[self.prim_start[prims][:, None] + np.arange(k)]  # (m, k)
            for j in range(1, k - 1):
                tris.append(np.stack([corners[:, 0], corners[:, j], corners[:, j + 1]], axis=1))
                owner.append(prims)
        if not tris:
            return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
        return np.concatenate(tris), np.concatenate(owner)

    def bounds(self) -> tuple[list[float], list[float]] | None:
        if not len(self.P):
            return None
        return self.P.min(axis=0).tolist(), self.P.max(axis=0).tolist()

    # -- whole-geometry edits ---------------------------------------------------------------------------
    def delete(self, cls: str, mask, keep_points: bool = False) -> Geometry:
        """A copy without the elements in ``mask``. Deleting points removes the primitives that use them;
        deleting prims also removes points nothing uses any more unless ``keep_points``."""
        check_class(cls, ("point", "prim"))
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.count(cls),):
            raise GeometryError(f"delete needs one true/false per {cls}")
        if cls == "point":
            kill_pt = mask
            used_bad = kill_pt[self.vertex_point] if len(self.vertex_point) else np.zeros(0, dtype=bool)
            vp = self.vertex_prim()
            kill_prim = np.zeros(self.count("prim"), dtype=bool)
            np.logical_or.at(kill_prim, vp, used_bad)
        else:
            kill_prim = mask
            if keep_points:
                kill_pt = np.zeros(self.count("point"), dtype=bool)
            else:
                keep_v = ~kill_prim[self.vertex_prim()]
                used = np.zeros(self.count("point"), dtype=bool)
                used[self.vertex_point[keep_v]] = True
                was_used = np.zeros(self.count("point"), dtype=bool)
                was_used[self.vertex_point] = True
                kill_pt = was_used & ~used  # loose points (never in a prim) stay
        return self._subset(~kill_pt, ~kill_prim)

    def _subset(self, keep_pt: np.ndarray, keep_prim: np.ndarray) -> Geometry:
        g = Geometry()
        remap = np.cumsum(keep_pt) - 1
        keep_v = keep_prim[self.vertex_prim()] if len(self.vertex_point) else np.zeros(0, dtype=bool)
        g.attribs["point"] = {k: v[keep_pt] for k, v in self.attribs["point"].items()}
        g.attribs["vertex"] = {k: v[keep_v] for k, v in self.attribs["vertex"].items()}
        g.attribs["prim"] = {k: v[keep_prim] for k, v in self.attribs["prim"].items()}
        g.attribs["detail"] = {k: v.copy() for k, v in self.attribs["detail"].items()}
        g.vertex_point = remap[self.vertex_point[keep_v]]
        sizes = np.diff(self.prim_start)[keep_prim]
        g.prim_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        g.prim_closed = self.prim_closed[keep_prim]
        for c, keep in (("point", keep_pt), ("vertex", keep_v), ("prim", keep_prim)):
            g.groups[c] = {k: m[keep] for k, m in self.groups[c].items()}
        return g

    @staticmethod
    def merge(geos: list[Geometry]) -> Geometry:
        """All inputs in one geometry. An attribute missing on some inputs gets zeros or "" there; when two
        inputs disagree on an attribute's type, the first input's type wins and the merge says so."""
        geos = [g for g in geos if g is not None]
        if not geos:
            return Geometry()
        if len(geos) == 1:
            return geos[0].copy()
        out = Geometry()
        infos: dict[tuple[str, str], AttribInfo] = {}
        for g in geos:
            for i in g.attrib_info():
                prev = infos.setdefault((i.cls, i.name), i)
                if (prev.type, prev.size) != (i.type, i.size):
                    raise GeometryError(f"merge: {i.cls} attribute {i.name!r} is {prev.type}[{prev.size}] on one input "
                                        f"and {i.type}[{i.size}] on another; make them the same first")
        pt_off = 0
        vps, starts, closed = [], [np.zeros(1, dtype=np.int64)], []
        v_off = 0
        for g in geos:
            vps.append(g.vertex_point + pt_off)
            starts.append(g.prim_start[1:] + v_off)
            closed.append(g.prim_closed)
            pt_off += g.count("point")
            v_off += g.count("vertex")
        out.vertex_point = np.concatenate(vps)
        out.prim_start = np.concatenate(starts)
        out.prim_closed = np.concatenate(closed)
        for (c, name), i in infos.items():
            if c == "detail":
                src = next(g for g in geos if name in g.attribs["detail"])  # first input that has it wins
                out.attribs[c][name] = src.attribs[c][name].copy()
                continue
            out.attribs[c][name] = np.concatenate(
                [g.attribs[c][name] if name in g.attribs[c] else _blank(i.type, i.size, g.count(c)) for g in geos])
        for c in GROUP_CLASSES:
            names = {k for g in geos for k in g.groups[c]}
            for k in names:
                out.groups[c][k] = np.concatenate(
                    [g.groups[c][k] if k in g.groups[c] else np.zeros(g.count(c), dtype=bool) for g in geos])
        return out

    # -- reading out ------------------------------------------------------------------------------------
    def column_names(self, cls: str) -> list[tuple[str, str, int]]:
        """Spreadsheet columns: (header, attribute, component) with vectors split into name[0] ... or .x .y .z."""
        cols = []
        if cls == "vertex":
            cols.append(("Point", "", -1))
        if cls == "prim":
            cols += [("Vertices", "", -2), ("Closed", "", -3)]
        for i in self.attrib_info(cls):
            if i.size == 1:
                cols.append((i.name, i.name, 0))
            else:
                labels = "xyzw" if i.size in (2, 3) or i.name in ("P", "N", "v") else "0123"
                cols += [(f"{i.name}.{labels[k]}" if i.size <= 3 else f"{i.name}[{k}]", i.name, k)
                         for k in range(i.size)]
        return cols

    def rows(self, cls: str, start: int = 0, count: int = 100, group: str | None = None,
             attributes: list[str] | None = None) -> dict:
        """A page of the spreadsheet as plain JSON: element numbers, column headers and values."""
        check_class(cls)
        mask = self.select(cls, group) if cls != "detail" else np.ones(1, dtype=bool)
        idx = np.nonzero(mask)[0]
        page = idx[max(0, start):max(0, start) + max(0, count)]
        infos = [i for i in self.attrib_info(cls) if attributes is None or i.name in attributes]
        if attributes is not None:
            missing = sorted(set(attributes) - {i.name for i in infos})
            if missing:
                raise GeometryError(f"no {cls} attribute(s) {missing}; have {[i.name for i in self.attrib_info(cls)]}")
        cols: dict[str, list] = {}
        if cls == "vertex":
            cols["@point"] = self.vertex_point[page].tolist()
        if cls == "prim":
            cols["@vertices"] = [self.prim_points(int(i)).tolist() for i in page]
            cols["@closed"] = self.prim_closed[page].tolist()
        for i in infos:
            cols[i.name] = _plain_list(self.attribs[cls][i.name][page])
        groups = {k: m[page].tolist() for k, m in self.groups.get(cls, {}).items()}
        return {"class": cls, "total": len(idx), "start": int(start), "index": page.tolist(),
                "attributes": [i.to_dict() for i in infos], "columns": cols, "groups": groups}

    def summary(self) -> dict:
        b = self.bounds()
        return {"counts": self.counts(), "attributes": [i.to_dict() for i in self.attrib_info()],
                "groups": self.group_info(), "bounds": {"min": b[0], "max": b[1]} if b else None}

    def value_text(self, cls: str, name: str, row: int, comp: int) -> str:
        """One spreadsheet cell as text (component ``comp`` of a vector)."""
        if comp == -1:
            return str(int(self.vertex_point[row]))
        if comp == -2:
            return " ".join(str(int(p)) for p in self.prim_points(row))
        if comp == -3:
            return "yes" if self.prim_closed[row] else "no"
        a = self.attribs[cls][name]
        v = a[row] if a.ndim == 1 else a[row, comp]
        if a.dtype == object:
            return str(v)
        if np.issubdtype(a.dtype, np.integer):
            return str(int(v))
        return f"{float(v):.6g}"


def _plain_list(a: np.ndarray) -> list:
    return a.tolist()


def _is_text(values) -> bool:
    if isinstance(values, str):
        return True
    if isinstance(values, np.ndarray):
        return values.dtype == object or values.dtype.kind in "US"
    if isinstance(values, (list, tuple)) and values:
        return isinstance(values[0], str)
    return False


def _check_size(n: int) -> None:
    if n > MAX_ELEMENTS:
        raise GeometryError(f"{n:,} elements is past the {MAX_ELEMENTS:,} limit")


_RANGE = re.compile(r"^(\d+)(?:-(\d+))?(?::(\d+))?$")


def _pattern(word: str, n: int) -> np.ndarray:
    """Element numbers: ``5``, ``0-9`` (inclusive), ``0-99:2`` (every 2nd)."""
    m = _RANGE.match(word)
    if not m:
        raise GeometryError(f"{word!r} is not a group name or a number range like 0-9 or 0-99:2")
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) else a
    step = int(m.group(3) or 1)
    if step < 1:
        raise GeometryError("a range step must be 1 or more")
    out = np.zeros(n, dtype=bool)
    out[a:min(b, n - 1) + 1:step] = True
    return out


def pattern_mask(pattern: str, n: int) -> np.ndarray:
    """Union of number ranges separated by spaces, e.g. ``0-9 20 40-60:2``."""
    out = np.zeros(n, dtype=bool)
    for w in pattern.split():
        out |= _pattern(w, n)
    return out
