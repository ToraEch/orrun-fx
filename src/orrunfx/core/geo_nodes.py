# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry nodes: make points and polygons, give them attributes and groups, and turn them into
simulation objects (see core/geometry.py and docs/GEOMETRY.md).

Every node here is a pure function of its inputs and parameters, like the object nodes in
nodegraph.py, so cooking stays cached, repeatable and driveable by an agent.
"""

from __future__ import annotations

import math

import numpy as np

from ..scene.scene import RigidBox
from . import params as P
from .geometry import CLASSES, Geometry, GeometryError, pattern_mask
from .nodegraph import Bundle, GraphError, Socket, node
from .params import ParamSpec

GEO_IN = Socket("geometry", "geometry")
GEO_OUT = Socket("geometry", "geometry")
MAX_COPIES = 20_000  # rigid boxes one Copy to Points may make
MAX_SCATTER = 5_000_000

_V = dict(unit="m", soft_min=-2.0, soft_max=2.0, step=0.01, vector=True)
_ELEM = ParamSpec("Element", choices=("point", "prim"), help="Points or primitives (faces and lines)")
_ELEM_ALL = ParamSpec("Element", choices=CLASSES, help="Which elements get the attribute: point, vertex, "
                                                       "prim (faces and lines) or detail (one value for all)")
_GROUP = ParamSpec("Group", text=True, max_len=512,
                   help="Only these elements: a group name, numbers like 0-9 20 40-60:2, !name for the rest; "
                        "empty for all")
_NAME = ParamSpec("Name", text=True, max_len=64, help="Attribute name, e.g. pscale, v, Cd, density, name")
_SEED = ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True, help="Same seed, same result, on every machine")


def _need(inputs, ctx, name: str = "geometry") -> Geometry:
    g = inputs.get(name)
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    return g


def _int(v) -> int:
    return int(round(v))


# -- sources ------------------------------------------------------------------------------------
_PLANE = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}


@node("grid", "Grid", "geometry", "geometry", outputs=[GEO_OUT],
      params={"size": ParamSpec("Size", "m", 0.0, 10_000.0, 0.1, 10.0, 0.05, vector=True,
                                help="Width and depth (the third value is ignored)"),
              "rows": ParamSpec("Rows", "", 2, 4000, 2, 100, 1, 0, integer=True, help="Points along the first axis"),
              "columns": ParamSpec("Columns", "", 2, 4000, 2, 100, 1, 0, integer=True,
                                   help="Points along the second axis"),
              "center": ParamSpec("Center", **_V, help="Middle of the grid"),
              "plane": ParamSpec("Plane", choices=tuple(_PLANE), help="XY is the ground (Z is up)")},
      defaults={"size": (2.0, 2.0, 0.0), "rows": 10, "columns": 10, "center": (0.0, 0.0, 0.0), "plane": "XY"})
def _grid(ctx, inputs, p):
    """A flat grid of quads. Points get N (normal) and uv attributes."""
    r, c = _int(p["rows"]), _int(p["columns"])
    if min(p["size"][:2]) <= 0:
        raise GraphError(f"node {ctx.node_id!r}: the grid needs a width and depth above 0")
    if r * c > 16_000_000:
        raise GraphError(f"node {ctx.node_id!r}: {r} x {c} points is too many")
    u, v = np.meshgrid(np.linspace(0.0, 1.0, c), np.linspace(0.0, 1.0, r))
    a, b, n = _PLANE[p["plane"]]
    P_ = np.zeros((r * c, 3))
    P_[:, a] = (u.ravel() - 0.5) * p["size"][0]
    P_[:, b] = (v.ravel() - 0.5) * p["size"][1]
    P_ += np.asarray(p["center"])
    i = np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None, :]
    quads = np.stack([i, i + 1, i + c + 1, i + c], axis=-1).reshape(-1, 4)
    g = Geometry.from_polys(P_, quads)
    N = np.zeros(3)
    N[n] = 1.0
    g.set_attrib("point", "N", np.broadcast_to(N, (r * c, 3)))
    g.set_attrib("point", "uv", np.stack([u.ravel(), v.ravel()], axis=1))
    return {"geometry": g}


@node("box_mesh", "Box", "geometry", "geometry", outputs=[GEO_OUT],
      params={"size": ParamSpec("Size", "m", 0.001, 10_000.0, 0.01, 10.0, 0.01, vector=True, help="Full width, depth, height"),
              "center": ParamSpec("Center", **_V, help="Middle of the box")},
      defaults={"size": (1.0, 1.0, 1.0), "center": (0.0, 0.0, 0.0)})  # fmt: skip
def _box_mesh(ctx, inputs, p):
    """A box made of six quads (8 shared points)."""
    s, c = np.asarray(p["size"]) / 2.0, np.asarray(p["center"])
    corners = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], dtype=float) * s + c
    faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return {"geometry": Geometry.from_polys(corners, faces)}


@node("sphere_mesh", "Sphere", "geometry", "geometry", outputs=[GEO_OUT],
      params={"radius": ParamSpec("Radius", "m", 0.001, 10_000.0, 0.05, 5.0, 0.01),
              "rows": ParamSpec("Rings", "", 3, 1000, 3, 64, 1, 0, integer=True, help="Rings from pole to pole"),
              "columns": ParamSpec("Segments", "", 3, 2000, 3, 128, 1, 0, integer=True, help="Segments around"),
              "center": ParamSpec("Center", **_V)},
      defaults={"radius": 0.5, "rows": 12, "columns": 24, "center": (0.0, 0.0, 0.5)})  # fmt: skip
def _sphere_mesh(ctx, inputs, p):
    """A UV sphere: quads, with triangles at the poles. Points get N."""
    rings, segs, rad = _int(p["rows"]), _int(p["columns"]), p["radius"]
    th = np.linspace(0.0, math.pi, rings + 1)[1:-1]
    ph = np.linspace(0.0, 2 * math.pi, segs, endpoint=False)
    T, F = np.meshgrid(th, ph, indexing="ij")
    ring = np.stack([np.sin(T) * np.cos(F), np.sin(T) * np.sin(F), np.cos(T)], axis=-1).reshape(-1, 3)
    N = np.concatenate([[[0, 0, 1]], ring, [[0, 0, -1]]])
    polys = []
    top, bottom = 0, len(N) - 1
    for j in range(segs):
        polys.append([top, 1 + j, 1 + (j + 1) % segs])
    for i in range(rings - 2):
        for j in range(segs):
            a, b = 1 + i * segs + j, 1 + i * segs + (j + 1) % segs
            polys.append([a, a + segs, b + segs, b])
    base = 1 + (rings - 2) * segs
    for j in range(segs):
        polys.append([base + (j + 1) % segs, base + j, bottom])
    g = Geometry.from_polys(N * rad + np.asarray(p["center"]), polys)
    g.set_attrib("point", "N", N)
    return {"geometry": g}


@node("line", "Line", "geometry", "geometry", outputs=[GEO_OUT],
      params={"origin": ParamSpec("Origin", **_V),
              "direction": ParamSpec("Direction", **_V, help="Which way the line runs (any length)"),
              "length": ParamSpec("Length", "m", 0.0, 10_000.0, 0.0, 10.0, 0.01),
              "points": ParamSpec("Points", "", 2, 1_000_000, 2, 100, 1, 0, integer=True)},
      defaults={"origin": (0.0, 0.0, 0.0), "direction": (0.0, 0.0, 1.0), "length": 1.0, "points": 10})  # fmt: skip
def _line(ctx, inputs, p):
    """Points along a straight line, joined by one open polyline."""
    d = np.asarray(p["direction"], dtype=float)
    norm = np.linalg.norm(d)
    if norm == 0:
        raise GraphError(f"node {ctx.node_id!r}: direction cannot be (0, 0, 0)")
    n = _int(p["points"])
    t = np.linspace(0.0, p["length"], n)[:, None]
    g = Geometry.from_polys(np.asarray(p["origin"]) + t * d / norm, [np.arange(n)], closed=False)
    return {"geometry": g}


@node("objects_to_points", "Objects to Points", "geometry", "geometry", inputs=[Socket("objects", "objects")],
      outputs=[GEO_OUT])
def _objects_to_points(ctx, inputs, p):
    """One point per rigid box or fluid on the wire, with its settings as attributes (name, kind, density, v,
    scale = half size), so attribute and group nodes can read and change them. Copy to Points turns them back
    into objects."""
    b: Bundle | None = inputs["objects"]
    if b is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into 'objects'")
    return {"geometry": bundle_to_geometry(b)}


def bundle_to_geometry(b: Bundle) -> Geometry:
    """Objects on an ``objects`` wire as points with attributes (also what the spreadsheet shows for them)."""
    objs = [*b.rigid_boxes, *b.fluids]
    pos, scale, vel, dens, names, kinds, snd = [], [], [], [], [], [], []
    for o in b.rigid_boxes:
        pos.append(o.position), scale.append(o.half_extents), vel.append(o.velocity), dens.append(o.density)
        names.append(o.name), kinds.append("rigid_box"), snd.append(o.sound_material)
    for f in b.fluids:
        lo, hi = np.asarray(f.lo), np.asarray(f.hi)
        pos.append((lo + hi) / 2), scale.append((hi - lo) / 2), vel.append((0.0, 0.0, 0.0)), dens.append(f.density)
        names.append(f.name), kinds.append("fluid_block"), snd.append("")
    g = Geometry.from_points(np.asarray(pos, dtype=float).reshape(-1, 3))
    if objs:
        g.set_attrib("point", "scale", np.asarray(scale, dtype=float))
        g.set_attrib("point", "v", np.asarray(vel, dtype=float))
        g.set_attrib("point", "density", np.asarray(dens, dtype=float))
        g.set_attrib("point", "name", names, type="string")
        g.set_attrib("point", "kind", kinds, type="string")
        g.set_attrib("point", "sound_material", snd, type="string")
    return g


# -- attributes ---------------------------------------------------------------------------------
_ATYPES = ("float", "int", "vector", "string")


@node("attribute_create", "Attribute Create", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"element": _ELEM_ALL, "name": _NAME,
              "type": ParamSpec("Type", choices=_ATYPES, help="float, int (whole numbers), vector (x, y, z) or string"),
              "value": ParamSpec("Value", "", -1e9, 1e9, -10.0, 10.0, 0.01, 4, vector=True,
                                 help="The value (float and int use the first number)"),
              "text": ParamSpec("Text", text=True, max_len=256, help="The value of a string attribute"),
              "group": _GROUP},
      defaults={"element": "point", "name": "pscale", "type": "float", "value": (1.0, 0.0, 0.0), "text": "",
                "group": ""})  # fmt: skip
def _attribute_create(ctx, inputs, p):
    """Add an attribute (or overwrite one) with the same value on every element of a group."""
    g = _need(inputs, ctx).copy()
    cls, name, typ = p["element"], p["name"], p["type"]
    t, size = {"float": ("float", 1), "int": ("int", 1), "vector": ("float", 3), "string": ("string", 1)}[typ]
    existed = g.has_attrib(cls, name)
    a = g.add_attrib(cls, name, t, size)
    value = p["text"] if typ == "string" else (np.asarray(p["value"]) if size == 3 else
                                               (_int(p["value"][0]) if t == "int" else p["value"][0]))
    if cls == "detail":
        a[...] = value
    else:
        mask = g.select(cls, p["group"])
        a[mask] = value
        if not existed and typ == "float" and name in ("pscale", "density") and not mask.all():
            a[~mask] = 1.0 if name == "pscale" else 1000.0  # sensible values outside the group
    return {"geometry": g}


@node("attribute_randomize", "Attribute Randomize", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"element": _ELEM, "name": _NAME,
              "type": ParamSpec("Type", choices=("float", "vector"), help="One number or x, y, z"),
              "min": ParamSpec("Min", "", -1e9, 1e9, -10.0, 10.0, 0.01, 4, vector=True),
              "max": ParamSpec("Max", "", -1e9, 1e9, -10.0, 10.0, 0.01, 4, vector=True),
              "seed": _SEED, "group": _GROUP},
      defaults={"element": "point", "name": "pscale", "type": "float", "min": (0.5, 0.0, 0.0),
                "max": (1.5, 0.0, 0.0), "seed": 0, "group": ""})  # fmt: skip
def _attribute_randomize(ctx, inputs, p):
    """Random values between Min and Max. Each element draws from its number and the seed, so the same
    element gets the same value however many others there are."""
    g = _need(inputs, ctx).copy()
    cls, name = p["element"], p["name"]
    size = 3 if p["type"] == "vector" else 1
    mask = g.select(cls, p["group"])
    idx = np.nonzero(mask)[0]
    lo, hi = np.asarray(p["min"])[:size], np.asarray(p["max"])[:size]
    u = _hash_uniform(idx, p["seed"], size)
    a = g.add_attrib(cls, name, "float", size) if not g.has_attrib(cls, name) else g.attrib(cls, name)
    info = next(i for i in g.attrib_info(cls) if i.name == name)
    if (info.type, info.size) != ("float", size):
        raise GraphError(f"node {ctx.node_id!r}: {name!r} is {info.type}[{info.size}], not {p['type']}")
    vals = lo + u * (hi - lo)
    a[idx] = vals[:, 0] if size == 1 else vals
    return {"geometry": g}


def _hash_uniform(idx: np.ndarray, seed: int, size: int) -> np.ndarray:
    """Uniform [0, 1) numbers keyed by (seed, element number, component): stable and machine independent."""
    with np.errstate(over="ignore"):  # wrapping uint64 arithmetic is the point (splitmix64)
        x = (idx.astype(np.uint64)[:, None] * np.uint64(size) + np.arange(size, dtype=np.uint64)[None, :])
        x = x ^ np.uint64((int(seed) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


@node("attribute_delete", "Attribute Delete", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"element": _ELEM_ALL,
              "names": ParamSpec("Names", text=True, max_len=512, help="Space-separated names; * matches any text")},
      defaults={"element": "point", "names": ""})
def _attribute_delete(ctx, inputs, p):
    """Remove attributes by name (P always stays)."""
    import fnmatch

    g = _need(inputs, ctx).copy()
    for pat in p["names"].split():
        for name in [k for k in g.attribs[p["element"]] if fnmatch.fnmatchcase(k, pat)]:
            if (p["element"], name) != ("point", "P"):
                g.remove_attrib(p["element"], name)
    return {"geometry": g}


_PROMOTE_METHODS = ("average", "min", "max", "sum", "first")


@node("attribute_promote", "Attribute Promote", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"name": _NAME,
              "from": ParamSpec("From", choices=("point", "prim", "detail")),
              "to": ParamSpec("To", choices=("point", "prim", "detail")),
              "method": ParamSpec("Method", choices=_PROMOTE_METHODS, help="How many values become one"),
              "keep": ParamSpec("Keep original", toggle=True, help="Keep the attribute on its old element too")},
      defaults={"name": "density", "from": "point", "to": "detail", "method": "average", "keep": False})  # fmt: skip
def _attribute_promote(ctx, inputs, p):
    """Move an attribute to another element: points to their primitives, primitives to their points, either
    to detail (one value) or detail to every element."""
    g = _need(inputs, ctx).copy()
    src, dst, name = p["from"], p["to"], p["name"]
    if src == dst:
        raise GraphError(f"node {ctx.node_id!r}: From and To are both {src}")
    a = g.attrib(src, name)
    if a.dtype == object and p["method"] not in ("first",):
        raise GraphError(f"node {ctx.node_id!r}: a string attribute can only be promoted with method 'first'")
    if src == "detail":
        out = np.repeat(a[:1], g.count(dst), axis=0)
    elif dst == "detail":
        out = _reduce(a, p["method"], np.zeros(len(a), dtype=np.int64), 1)
    else:
        vp = g.vertex_prim()
        if src == "point":  # each prim reduces the points of its vertices
            out = _reduce(a[g.vertex_point], p["method"], vp, g.count("prim"))
        else:  # each point reduces the prims that use it
            out = _reduce(a[vp], p["method"], g.vertex_point, g.count("point"))
    g.attribs[dst][name] = out
    if not p["keep"] and (src, name) != ("point", "P"):
        g.remove_attrib(src, name)
    return {"geometry": g}


def _reduce(values: np.ndarray, method: str, owner: np.ndarray, n: int) -> np.ndarray:
    shape = (n, *values.shape[1:])
    if values.dtype == object:
        out = np.empty(n, dtype=object)
        out[:] = ""
        first = np.full(n, -1)
        for i in range(len(owner) - 1, -1, -1):
            first[owner[i]] = i
        ok = first >= 0
        out[ok] = values[first[ok]]
        return out
    vals = values.astype(np.float64)
    if method in ("average", "sum"):
        out = np.zeros(shape)
        np.add.at(out, owner, vals)
        if method == "average":
            cnt = np.bincount(owner, minlength=n).astype(float)
            out /= np.maximum(cnt, 1).reshape(-1, *([1] * (vals.ndim - 1)))
    elif method in ("min", "max"):
        out = np.full(shape, np.inf if method == "min" else -np.inf)
        (np.minimum if method == "min" else np.maximum).at(out, owner, vals)
        out[~np.isfinite(out)] = 0.0
    else:
        out = np.zeros(shape)
        first = np.full(n, -1)
        for i in range(len(owner) - 1, -1, -1):
            first[owner[i]] = i
        ok = first >= 0
        out[ok] = vals[first[ok]]
    return out.astype(values.dtype) if np.issubdtype(values.dtype, np.integer) and method != "average" else out


# -- groups -------------------------------------------------------------------------------------
_GROUP_MODES = ("all", "bounding box", "numbers", "random", "attribute")
_COMBINE = ("replace", "union", "intersect", "subtract")
_COMPARE = (">", ">=", "<", "<=", "==", "!=")


@node("group_create", "Group Create", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"element": ParamSpec("Element", choices=("point", "vertex", "prim")),
              "name": ParamSpec("Group name", text=True, max_len=64),
              "mode": ParamSpec("Select by", choices=_GROUP_MODES,
                                help="all; inside a bounding box (a prim by its centre); numbers like 0-9 20; a random "
                                     "fraction; or an attribute compared to a value"),
              "lo": ParamSpec("Box min", **_V), "hi": ParamSpec("Box max", **_V),
              "numbers": ParamSpec("Numbers", text=True, max_len=1024, help="e.g. 0-9 20 40-60:2"),
              "fraction": ParamSpec("Fraction", "", 0.0, 1.0, 0.0, 1.0, 0.01, 3, help="Share picked at random"),
              "seed": _SEED,
              "attribute": ParamSpec("Attribute", text=True, max_len=64, help="Compared component 0 of a vector"),
              "compare": ParamSpec("Compare", choices=_COMPARE),
              "value": ParamSpec("Value", "", -1e12, 1e12, -10.0, 10.0, 0.01, 4),
              "combine": ParamSpec("With existing", choices=_COMBINE, help="When the group already exists")},
      defaults={"element": "point", "name": "group1", "mode": "bounding box", "lo": (-0.5, -0.5, -0.5),
                "hi": (0.5, 0.5, 0.5), "numbers": "0-9", "fraction": 0.5, "seed": 0, "attribute": "pscale",
                "compare": ">", "value": 1.0, "combine": "replace"})  # fmt: skip
def _group_create(ctx, inputs, p):
    """Make a named group of points, vertices or prims that later nodes can work on."""
    g = _need(inputs, ctx).copy()
    cls, n, mode = p["element"], g.count(p["element"]), p["mode"]
    if mode == "all":
        m = np.ones(n, dtype=bool)
    elif mode == "bounding box":
        pts = _element_positions(g, cls)
        m = np.all((pts >= np.asarray(p["lo"])) & (pts <= np.asarray(p["hi"])), axis=1)
    elif mode == "numbers":
        m = pattern_mask(p["numbers"], n)
    elif mode == "random":
        m = _hash_uniform(np.arange(n), p["seed"], 1)[:, 0] < p["fraction"]
    else:
        a = g.attrib(cls, p["attribute"])
        if a.dtype == object:
            raise GraphError(f"node {ctx.node_id!r}: compare a number attribute, not the string {p['attribute']!r}")
        v = a if a.ndim == 1 else a[:, 0]
        m = {">": v > p["value"], ">=": v >= p["value"], "<": v < p["value"], "<=": v <= p["value"],
             "==": v == p["value"], "!=": v != p["value"]}[p["compare"]]  # fmt: skip
    old = g.groups[cls].get(p["name"])
    if old is not None and p["combine"] != "replace":
        m = {"union": old | m, "intersect": old & m, "subtract": old & ~m}[p["combine"]]
    g.set_group(cls, p["name"], m)
    return {"geometry": g}


def _element_positions(g: Geometry, cls: str) -> np.ndarray:
    if cls == "point":
        return g.P
    if cls == "vertex":
        return g.P[g.vertex_point]
    sizes = np.diff(g.prim_start)
    out = np.zeros((g.count("prim"), 3))
    np.add.at(out, g.vertex_prim(), g.P[g.vertex_point])
    return out / np.maximum(sizes, 1)[:, None]


@node("blast", "Blast", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"element": _ELEM, "group": _GROUP,
              "keep": ParamSpec("Keep instead", toggle=True, help="Keep the group and delete everything else")},
      defaults={"element": "point", "group": "", "keep": False})
def _blast(ctx, inputs, p):
    """Delete the elements in a group (or everything else). Deleting points also deletes faces that use them."""
    g = _need(inputs, ctx)
    m = g.select(p["element"], p["group"])
    return {"geometry": g.delete(p["element"], ~m if p["keep"] else m)}


@node("transform_geometry", "Transform Geometry", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"translate": ParamSpec("Move", **_V),
              "rotate": ParamSpec("Rotate", "°", -36000.0, 36000.0, -180.0, 180.0, 1.0, 2, vector=True,
                                  help="Degrees about X, then Y, then Z"),
              "scale": ParamSpec("Scale", "", -1e4, 1e4, 0.0, 4.0, 0.01, 3, vector=True),
              "pivot": ParamSpec("Pivot", **_V, help="Rotate and scale about this point"),
              "group": _GROUP},
      defaults={"translate": (0.0, 0.0, 0.0), "rotate": (0.0, 0.0, 0.0), "scale": (1.0, 1.0, 1.0),
                "pivot": (0.0, 0.0, 0.0), "group": ""})  # fmt: skip
def _transform_geometry(ctx, inputs, p):
    """Move, rotate and scale points (all, or a point group). N and v turn with them."""
    g = _need(inputs, ctx).copy()
    m = g.select("point", p["group"])
    R = _rotation(p["rotate"])
    S = np.diag(p["scale"])
    M = R @ S
    piv = np.asarray(p["pivot"])
    P_ = g.P.copy()
    P_[m] = (P_[m] - piv) @ M.T + piv + np.asarray(p["translate"])
    g.attribs["point"]["P"] = P_
    for vec in ("v", "N"):
        if g.has_attrib("point", vec) and g.attrib("point", vec).shape[1:] == (3,):
            a = g.attrib("point", vec).copy()
            a[m] = a[m] @ R.T
            if vec == "N":
                inv = np.where(np.asarray(p["scale"]) == 0, 0.0, 1.0 / np.where(np.asarray(p["scale"]) == 0, 1, p["scale"]))
                a[m] = a[m] @ np.diag(inv)
                ln = np.linalg.norm(a[m], axis=1, keepdims=True)
                a[m] = np.where(ln > 0, a[m] / np.where(ln > 0, ln, 1), a[m])
            g.attribs["point"][vec] = a
    return {"geometry": g}


def _rotation(deg) -> np.ndarray:
    x, y, z = (math.radians(d) for d in deg)
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


@node("merge_geometry", "Merge Geometry", "attribute", "attribute", inputs=[Socket("geometry", "geometry", multi=True)],
      outputs=[GEO_OUT])
def _merge_geometry(ctx, inputs, p):
    """Join any number of geometry streams. Attributes missing on some inputs are filled with zeros."""
    try:
        return {"geometry": Geometry.merge(inputs["geometry"])}
    except GeometryError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


@node("scatter", "Scatter", "attribute", "attribute", inputs=[GEO_IN], outputs=[GEO_OUT],
      params={"count": ParamSpec("Count", "", 0, MAX_SCATTER, 0, 10_000, 1, 0, integer=True, help="Points to make"),
              "seed": _SEED, "group": ParamSpec("Prim group", text=True, max_len=512,
                                                help="Only scatter on these faces; empty for all")},
      defaults={"count": 100, "seed": 0, "group": ""})
def _scatter(ctx, inputs, p):
    """Random points on the faces, evenly spread by area. Each point records the face it came from
    (sourceprim) and the face's normal (N)."""
    g = _need(inputs, ctx)
    tris, owner = g.triangles()
    keep = g.select("prim", p["group"])[owner] if len(owner) else np.zeros(0, dtype=bool)
    tris, owner = tris[keep], owner[keep]
    n = _int(p["count"])
    if not len(tris):
        if n:
            raise GraphError(f"node {ctx.node_id!r}: nothing to scatter on (no closed faces in the input)")
        return {"geometry": Geometry()}
    a, b, c = g.P[tris[:, 0]], g.P[tris[:, 1]], g.P[tris[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1) / 2
    if area.sum() <= 0:
        raise GraphError(f"node {ctx.node_id!r}: the faces have no area")
    rng = np.random.Generator(np.random.PCG64(p["seed"]))
    pick = rng.choice(len(tris), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], axis=1)
    pts = w[:, :1] * a[pick] + w[:, 1:2] * b[pick] + w[:, 2:] * c[pick]
    out = Geometry.from_points(pts)
    ln = np.linalg.norm(cross[pick], axis=1, keepdims=True)
    out.set_attrib("point", "N", cross[pick] / np.where(ln > 0, ln, 1))
    out.set_attrib("point", "sourceprim", owner[pick].astype(np.int64), type="int")
    return {"geometry": out}


# -- back to objects ------------------------------------------------------------------------------------
@node("copy_to_points", "Copy to Points", "attribute", "geometry", inputs=[GEO_IN], outputs=[Socket("objects", "objects")],
      params={"half_extents": ParamSpec("Half size", "m", 0.005, 50.0, 0.01, 0.5, 0.005, vector=True,
                                        help="Size of each box before pscale and scale"),
              "density": P.SPECS["rigid_box"]["density"],
              "sound_material": P.SPECS["rigid_box"]["sound_material"],
              "group": ParamSpec("Point group", text=True, max_len=512, help="Only these points; empty for all")},
      defaults={"half_extents": (0.05, 0.05, 0.05), "density": 800.0, "sound_material": "auto", "group": ""})
def _copy_to_points(ctx, inputs, p):
    """A rigid box on every point, ready for a Rigid Solver. Point attributes override the node: pscale
    (uniform size) and scale (x, y, z) multiply the size; density, v (velocity), name and sound_material are
    used as they are. Boxes are named after the point's name attribute, or node.0000, node.0001..."""
    g = _need(inputs, ctx)
    idx = np.nonzero(g.select("point", p["group"]))[0]
    if len(idx) > MAX_COPIES:
        raise GraphError(f"node {ctx.node_id!r}: {len(idx):,} points would make too many rigid boxes "
                         f"(the limit is {MAX_COPIES:,}); scatter fewer points or use a group")
    he = np.broadcast_to(np.asarray(p["half_extents"], dtype=float), (len(idx), 3)).copy()

    def attr(name, size):
        if not g.has_attrib("point", name):
            return None
        a = g.attrib("point", name)
        if a.dtype == object or (a.ndim == 1) != (size == 1) or (size > 1 and a.shape[1] != size):
            raise GraphError(f"node {ctx.node_id!r}: point attribute {name!r} should be a "
                             f"{'number' if size == 1 else 'vector'}")
        return a[idx].astype(float)

    for name, size in (("pscale", 1), ("scale", 3)):
        a = attr(name, size)
        if a is not None:
            he *= a[:, None] if size == 1 else a
    dens = attr("density", 1)
    vel = attr("v", 3)
    names = g.attrib("point", "name")[idx] if g.has_attrib("point", "name") else None
    sounds = g.attrib("point", "sound_material")[idx] if g.has_attrib("point", "sound_material") else None
    he = np.clip(np.abs(he), 0.005, 50.0)
    boxes, seen, makers = [], set(), []
    spec = P.SPECS["rigid_box"]
    for j, i in enumerate(idx):
        nm = str(names[j]) if names is not None and str(names[j]) else f"{ctx.node_id}.{int(i):04d}"
        if nm in seen:
            raise GraphError(f"node {ctx.node_id!r}: two points are named {nm!r}; names must be unique")
        seen.add(nm)
        d = float(dens[j]) if dens is not None else p["density"]
        snd = str(sounds[j]) if sounds is not None and str(sounds[j]) else p["sound_material"]
        values = {"position": tuple(map(float, g.P[i])), "half_extents": tuple(map(float, he[j])),
                  "density": d, "velocity": tuple(map(float, vel[j])) if vel is not None else (0.0, 0.0, 0.0),
                  "sound_material": snd if snd in spec["sound_material"].choices else "auto"}
        for k, v in values.items():
            try:
                spec[k].check(k, v)
            except ValueError as e:
                raise GraphError(f"node {ctx.node_id!r}: point {int(i)}: {e}") from None
        boxes.append(RigidBox(nm, values["position"], values["half_extents"], d, values["velocity"],
                              sound_material=values["sound_material"]))
        makers.append((nm, ctx.node_id))
    return {"objects": Bundle(rigid_boxes=tuple(boxes), makers=tuple(makers))}
