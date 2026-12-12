# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit what you see: gestures on the surface that become exact, editable recipe operations.

Published direct-manipulation work on procedural implicits (Riso et al. 2024, ImplicitDrag 2026)
only re-solves the parameters a model already has, and can not drag sharp edges. Gestures here also
change the structure of the recipe, and work on sharp edges:

- ``pull``: move the face under a pixel along its normal. Resizes the shape that owns the face
  (box side, cylinder cap or wall, sphere, ...), keeping the opposite face still. Works on cutters
  too: pulling the floor of a pocket makes the pocket shallower.
- ``bevel``: round or chamfer the edge under a pixel. Where two shapes meet (the rim of a drilled
  hole) the seam is split out of its boolean and given the blend, so only that cutter's seams change.
  Where one shape's two faces meet in a straight edge, a local edge cutter is added, so only that one
  edge changes and every other edge stays sharp.
- ``cut``: cut a slot of a given width and depth along a stroke of pixels.

Each gesture is one undo step, writes ordinary nodes (tagged ``"gesture"``), and returns what it
changed, so the result stays editable with ``model_set`` like anything typed by hand.
"""

from __future__ import annotations

import copy

import numpy as np

from . import sdf
from .recipe import BOOLEANS, Recipe, RecipeError, children_of
from .view import pick_pixel

# ---------------------------------------------------------------- tree helpers


def _path(r: Recipe, target: str) -> list[str]:
    """Node ids from the root down to ``target``."""

    def walk(nid, acc):
        acc = acc + [nid]
        if nid == target:
            return acc
        for c in children_of(r.nodes[nid]):
            got = walk(c, acc)
            if got:
                return got
        return None

    got = walk(r.root, [])
    if not got:
        raise RecipeError(f"{target!r} is not part of the model")
    return got


def _polarity_and_offset(r: Recipe, path: list[str]) -> tuple[int, np.ndarray]:
    """+1 if the shape adds material to the result, -1 if it cuts; and the translation of every
    operation above it. Operations that rotate, scale, mirror or repeat are refused for now."""
    pol, off = 1, np.zeros(3)
    for parent, child in zip(path[:-1], path[1:], strict=True):
        n = r.nodes[parent]
        k = n["kind"]
        t = n.get("transform") or {}
        if "rotate" in t or "scale" in t:
            raise RecipeError(f"gesture through {parent!r} ({k} with rotate/scale) is not supported yet")
        off = off + np.asarray(t.get("translate", (0, 0, 0)), np.float64)
        if k in ("mirror", "array", "radial", "shell", "displace", "groove"):
            raise RecipeError(f"gesture through {parent!r} ({k}) is not supported yet; edit it with model_set")
        if k == "subtract" and n["children"].index(child) > 0:
            pol = -pol
    return pol, off


def _shape_normal(r: Recipe, shape: str, p: np.ndarray, off: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Outward normal of the shape's own field at world point p (the shape's own transform included)."""
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
    q = p - off
    d = r.evaluate(q[None] + eps * k, shape)[0]
    g = (d[:, None] * k).sum(0)
    return g / max(np.linalg.norm(g), 1e-12)


def _euler_xyz(R: np.ndarray) -> list[float]:
    """Degrees (X, Y, Z) with ``sdf.rotation_matrix`` == R."""
    y = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    if abs(np.cos(y)) > 1e-9:
        x = np.arctan2(R[2, 1], R[2, 2])
        z = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put everything in x
        x = np.arctan2(-R[1, 2], R[1, 1])
        z = 0.0
    return [float(np.degrees(a)) for a in (x, y, z)]


def _new_id(r: Recipe, base: str) -> str:
    i = 1
    while f"{base}{i}" in r.nodes:
        i += 1
    return f"{base}{i}"


class _Edit:
    """One undo step for a gesture: snapshot, mutate nodes directly, then validate (or roll back)."""

    def __init__(self, r: Recipe, verb: str, args: dict):
        self.r = r
        r._snapshot(verb, args)
        self.added, self.changed = [], []

    def add(self, nid: str, node: dict) -> str:
        self.r.nodes[nid] = node
        self.added.append(nid)
        return nid

    def change(self, nid: str, node: dict) -> None:
        self.r.nodes[nid] = node
        self.changed.append(nid)

    def done(self, **info) -> dict:
        self.r._cache.clear()
        self.r._trial()
        return {"added": self.added, "changed": self.changed, "root": self.r.root, **info}


# ---------------------------------------------------------------- pull


def pull(
    r: Recipe, x: float, y: float, distance: float, view="three_quarter", size: int = 512, zoom=1.0, frame=None
) -> dict:
    """Move the face under pixel (x, y) by ``distance`` metres along its outward normal (negative
    pushes it in). The owning shape grows or shrinks; its opposite side stays where it was."""
    hit = pick_pixel(r, x, y, view=view, size=size, zoom=zoom, frame=frame)
    if not hit["hit"]:
        raise RecipeError("nothing under that pixel")
    shape = hit["shape"]
    path = _path(r, shape)
    pol, off = _polarity_and_offset(r, path)
    p = np.asarray(hit["point"], np.float64)
    n = copy.deepcopy(r.nodes[shape])
    k = n["kind"]
    t = dict(n.get("transform") or {})
    R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
    s = float(t.get("scale", 1.0))
    ns = _shape_normal(r, shape, p, off)  # the shape's own outward normal
    loc = R.T @ ns
    delta = pol * float(distance) / s  # how far the shape's own face moves outward, in its units
    ax = int(np.argmax(np.abs(loc)))
    sgn = float(np.sign(loc[ax]))
    face = "side"
    if k == "box":
        size_ = list(map(float, n["size"]))
        if size_[ax] + delta <= 0:
            raise RecipeError("that would close the box completely")
        size_[ax] += delta
        n["size"] = size_
        shift = np.zeros(3)
        shift[ax] = 0.5 * delta * sgn
        face = "+-"[sgn < 0] + "xyz"[ax]
    elif k == "cylinder" or k == "cone":
        if abs(loc[2]) > 0.7:  # cap
            if float(n["height"]) + delta <= 0:
                raise RecipeError("that would close the cylinder completely")
            n["height"] = float(n["height"]) + delta
            shift = np.array([0.0, 0.0, 0.5 * delta * np.sign(loc[2])])
            face = "+z cap" if loc[2] > 0 else "-z cap"
        elif k == "cylinder":
            if float(n["radius"]) + delta <= 0:
                raise RecipeError("radius would go below zero")
            n["radius"] = float(n["radius"]) + delta
            shift = np.zeros(3)
            face = "wall"
        else:
            raise RecipeError("pulling a cone's side is not supported; change radius1/radius2 with model_set")
    elif k in ("sphere", "capsule"):
        if float(n["radius"]) + delta <= 0:
            raise RecipeError("radius would go below zero")
        n["radius"] = float(n["radius"]) + delta
        shift = np.zeros(3)
        face = "surface"
    elif k == "torus":
        n["minor"] = float(n["minor"]) + delta
        shift = np.zeros(3)
        face = "tube"
    elif k == "profile" and n.get("mode", "extrude") == "extrude" and abs(loc[2]) > 0.7:
        n["depth"] = float(n["depth"]) + delta
        shift = np.array([0.0, 0.0, 0.5 * delta * np.sign(loc[2])])
        face = "+z cap" if loc[2] > 0 else "-z cap"
    else:
        raise RecipeError(f"pulling this part of a {k} is not supported yet; use model_set or the cage verbs")
    if np.any(shift):
        tr = np.asarray(t.get("translate", (0, 0, 0)), np.float64) + s * (R @ shift)
        t["translate"] = [float(v) for v in tr]
        n["transform"] = t
    n["gesture"] = "pull"
    e = _Edit(r, "pull", {"shape": shape, "distance": distance})
    e.change(shape, n)
    return e.done(shape=shape, face=face, cutter=pol < 0)


# ---------------------------------------------------------------- edge analysis


def _project(r: Recipe, p: np.ndarray, iters: int = 6) -> np.ndarray:
    for _ in range(iters):
        p = p - r.distance(p)[:, None] * r.gradient(p)
    return p


def edge_at(r: Recipe, p: np.ndarray, reach: float) -> dict:
    """What meets near surface point p, from converged surface samples within ``reach``: the shapes
    that own the surface there (two of them = a boolean seam) and the two largest groups of equal
    normals with their centroids (the two faces of a straight edge). Raises if nothing sharp is there."""
    rng = np.random.default_rng(0)
    q = p + rng.normal(size=(800, 3)) * reach * 0.5
    q = _project(r, q)
    keep = (np.linalg.norm(q - p, axis=1) < reach) & (np.abs(r.distance(q)) < 1e-3 * reach)
    q = q[keep]
    if len(q) < 20:
        raise RecipeError("could not sample the surface there")
    q = q[np.argsort(np.linalg.norm(q - p, axis=1))]
    # raw finite-difference gradient: on a crease it is shorter than 1 and points between the faces,
    # so those samples are dropped before grouping normals
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
    eps = 1e-3 * reach
    dk = r.distance((q[None] + eps * k[:, None]).reshape(-1, 3)).reshape(4, len(q))
    g = np.einsum("kn,kj->nj", dk, k) / (4 * eps)
    clean = np.linalg.norm(g, axis=1) > 0.98
    q = q[clean]
    if len(q) < 20:
        raise RecipeError("could not sample the surface there")
    nrm = r.gradient(q)
    owners = r.evaluate(q)[1]
    ids = r.shape_ids()
    near = np.linalg.norm(q - p, axis=1) < 0.5 * reach
    cnt = np.bincount(owners[near], minlength=len(ids))
    order = np.argsort(cnt)[::-1]
    out = {"owners": [ids[i] for i in order if cnt[i] >= max(5, 0.05 * near.sum())]}
    # greedy grouping of equal normals (planar faces give identical normals)
    reps, lab = [], np.empty(len(q), int)
    for i, n in enumerate(nrm):
        for j, c in enumerate(reps):
            if n @ c > np.cos(np.radians(4)):
                lab[i] = j
                break
        else:
            reps.append(n)
            lab[i] = len(reps) - 1
    sizes = np.bincount(lab)
    groups = [j for j in np.argsort(sizes)[::-1][:6] if sizes[j] >= 8]
    best = None  # the pair of flat faces whose meeting line passes closest to the clicked point
    for i, a in enumerate(groups):
        for b in groups[i + 1 :]:
            na, nb = reps[a], reps[b]
            dl = np.cross(na, nb)
            if np.linalg.norm(dl) < np.sin(np.radians(20)):  # nearly parallel (or opposite) faces never meet
                continue
            ca, cb = q[lab == a].mean(0), q[lab == b].mean(0)
            dl /= np.linalg.norm(dl)
            E = np.linalg.solve(np.stack([na, nb, dl]), np.array([na @ ca, nb @ cb, dl @ p]))
            miss = np.linalg.norm(E - p)
            if miss < 0.5 * reach and (best is None or miss < best[0]):
                best = (miss, a, b)
    out["planar"] = best is not None
    if groups:
        j = groups[0]
        out["plane"] = (nrm[lab == j].mean(0) / np.linalg.norm(nrm[lab == j].mean(0)), q[lab == j].mean(0),
                        ids[int(np.bincount(owners[lab == j]).argmax())])  # fmt: skip
    out["all_owners"] = sorted({ids[i] for i in owners})
    out["point"] = p
    if best is not None:
        for k, j in enumerate(best[1:]):
            m = lab == j
            out[f"n{k}"] = nrm[m].mean(0) / np.linalg.norm(nrm[m].mean(0))
            out[f"c{k}"] = q[m].mean(0)
            out[f"owner{k}"] = ids[int(np.bincount(owners[m]).argmax())]
        out["convex"] = bool((out["c0"] - out["c1"]) @ out["n1"] < 0)
    if len(out["owners"]) < 2 and not out["planar"] and "plane" not in out:
        raise RecipeError("no sharp edge there: click on or right next to an edge")
    return out


# ---------------------------------------------------------------- bevel


def bevel(
    r: Recipe, x: float, y: float, radius: float, mode: str = "round", view="three_quarter", size: int = 512,
    zoom: float = 1.0, frame=None,
) -> dict:  # fmt: skip
    """Round (``mode="round"``) or chamfer the edge under pixel (x, y) by ``radius`` metres."""
    if mode not in ("round", "chamfer"):
        raise RecipeError("mode must be round or chamfer")
    if not radius > 0:
        raise RecipeError("radius must be positive")
    hit = pick_pixel(r, x, y, view=view, size=size, zoom=zoom, frame=frame)
    if not hit["hit"]:
        raise RecipeError("nothing under that pixel")
    lo, hi = r.bounds()
    reach = max(3.0 * radius, 0.01 * float(np.max(hi - lo)))
    e = edge_at(r, np.asarray(hit["point"], np.float64), reach)
    rim = _rim_refs(r, e, reach)
    if rim is not None:  # a circular edge where a flat face meets a cylinder: follows both from now on
        return _bevel_rim(r, rim, e, radius, mode)
    if e["planar"]:
        try:  # a straight edge between two flat faces: bevel that edge alone, whatever made it
            return _bevel_edge(r, e, radius, mode)
        except RecipeError:
            if len(e["owners"]) < 2:
                raise
    if len(e["owners"]) >= 2:
        return _bevel_seam(r, e["owners"][0], e["owners"][1], radius, mode)
    raise RecipeError("no sharp edge there: click on or right next to an edge")


def _rim_refs(r: Recipe, e: dict, reach: float) -> list[dict] | None:
    if "plane" not in e:
        return None
    n_pl, c_pl, owner_pl = e["plane"]
    p = e["point"]
    for cyl in e["all_owners"]:
        c = r.nodes[cyl]
        if c["kind"] != "cylinder":
            continue
        try:
            pol, off = _polarity_and_offset(r, _path(r, cyl))
        except RecipeError:
            continue
        t = c.get("transform") or {}
        R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
        s = float(t.get("scale", 1.0))
        centre = np.asarray(t.get("translate", (0, 0, 0)), np.float64) + off
        axis = R[:, 2]
        if abs(axis @ n_pl) < 0.999:
            continue
        q = p - centre
        rho = np.linalg.norm(q - (q @ axis) * axis)
        if abs(rho - float(c["radius"]) * s) > reach:
            continue
        wall = {"shape": cyl, "face": "wall"}
        if np.any(off):
            wall["offset"] = [float(v) for v in off]
        if pol < 0:
            wall["inside"] = True
        if owner_pl == cyl:
            plane = {"shape": cyl, "face": "+z" if pol * (n_pl @ axis) > 0 else "-z"}
            if np.any(off):
                plane["offset"] = wall["offset"]
            if pol < 0:
                plane["inside"] = True
        else:
            refs = _face_refs(r, {"owner0": owner_pl, "n0": n_pl, "c0": c_pl, "owner1": owner_pl, "n1": n_pl,
                                  "c1": c_pl})  # fmt: skip
            if refs is None:
                continue
            plane = refs[0]
        nrm, pt, *_ = r.face_plane(plane)
        if nrm @ n_pl < 0.999 or abs((c_pl - pt) @ nrm) > 1e-4:
            continue
        return [plane, wall]
    return None


def _bevel_rim(r: Recipe, refs: list[dict], e: dict, radius: float, mode: str) -> dict:
    # convex if only the quadrant behind both faces is solid; concave (a fillet) if the quadrant
    # in front of the flat face but behind the wall is solid too
    plane, wall = refs
    probe = {"kind": "edge", "faces": refs, "radius": float(radius), "mode": mode, "convex": True}
    _, _, centre, axis, rad, n0, p0 = r.rim_geometry(probe)
    p = e["point"]
    q = p - centre
    radial = q - (q @ axis) * axis
    radial /= max(np.linalg.norm(radial), 1e-12)
    rim_pt = centre + ((p0 - centre) @ axis) * axis + rad * radial
    wall_out = -radial if wall.get("inside") else radial
    probe_pt = rim_pt + 0.5 * radius * (n0 - wall_out)
    convex = bool(r.distance(probe_pt[None])[0] > 0)
    probe["convex"] = convex
    ed = _Edit(r, "bevel", {"faces": refs, "radius": radius, "mode": mode})
    base = _new_id(r, "bevel" if convex else "fillet")
    ed.add(base, {**probe, "gesture": "bevel"})
    if convex:
        _attach_cutter(r, ed, base)
    else:
        nid = ed.add(_new_id(r, "fillets"), {"kind": "union", "children": [r.root, base]})
        r.root = nid
    return ed.done(edge="rim", node=base, faces=refs, convex=convex, follows_edits=True)


def _bevel_seam(r: Recipe, a: str, b: str, radius: float, mode: str) -> dict:
    """Two shapes meet at the edge: give their boolean seam the blend, splitting the cutter (or the
    second part) out of its operation so no other seam changes."""
    pa, pb = _path(r, a), _path(r, b)
    i = 0
    while i < min(len(pa), len(pb)) and pa[i] == pb[i]:
        i += 1
    lca = pa[i - 1]
    n = r.nodes[lca]
    if n["kind"] not in BOOLEANS:
        raise RecipeError(f"the edge is made by {lca!r} ({n['kind']}); bevel it with model_set")
    ca, cb = pa[i], pb[i]
    kids = list(n["children"])
    if n["kind"] == "subtract":
        if kids[0] not in (ca, cb):
            raise RecipeError("the edge is where two cutters meet; bevel one cutter's own edge instead")
        split = cb if kids[0] == ca else ca
    else:
        split = cb if kids.index(cb) > kids.index(ca) else ca
    ed = _Edit(r, "bevel", {"seam": [a, b], "radius": radius, "mode": mode})
    rest = [c for c in kids if c != split]
    if len(rest) == 1 and n.get("blend", "sharp") == "sharp":
        base = rest[0]
    else:
        base = ed.add(_new_id(r, f"{lca}_rest"), {"kind": n["kind"], "children": rest, "blend": n.get("blend", "sharp"),
                                                  **({"radius": n["radius"]} if "radius" in n else {})})  # fmt: skip
    new = {k: v for k, v in n.items() if k not in ("children", "blend", "radius")}
    new.update({"children": [base, split], "blend": mode, "radius": float(radius), "gesture": "bevel"})
    ed.change(lca, new)
    return ed.done(edge="seam", node=lca, shapes=[a, b], convex=None)


def _bevel_edge(r: Recipe, e: dict, radius: float, mode: str) -> dict:
    """One shape's two faces meet in a straight edge: cut a sliver along that edge only."""
    n0, n1 = e["n0"], e["n1"]
    d = np.cross(n0, n1)
    d /= np.linalg.norm(d)
    # a point on the edge line: on both face planes, nearest the two face centroids
    A = np.stack([n0, n1, d])
    b = np.array([n0 @ e["c0"], n1 @ e["c1"], d @ (0.5 * (e["c0"] + e["c1"]))])
    E = np.linalg.solve(A, b)
    convex = e["convex"]
    # how far the edge runs: both faces must stay on their planes next to it
    # directions along each face, away from the edge (towards that face's own samples)
    t0 = np.cross(d, n0)
    t0 *= np.sign(t0 @ (e["c0"] - E)) or 1.0
    t1 = np.cross(d, n1)
    t1 *= np.sign(t1 @ (e["c1"] - E)) or 1.0
    h = 2.5 * radius
    lo, hi = r.bounds()
    step = max(radius, 0.002 * float(np.max(hi - lo)))
    reach = float(np.linalg.norm(hi - lo))
    tol = 0.05 * radius

    def on_edge(s):
        x0 = E + s * d + h * t0
        x1 = E + s * d + h * t1
        ok = np.abs(r.distance(np.stack([x0, x1]))) < tol
        g = r.gradient(np.stack([x0, x1]))
        return bool(ok.all() and g[0] @ n0 > 0.999 and g[1] @ n1 > 0.999)

    ends = []
    for sgn in (-1.0, 1.0):
        s = 0.0
        while abs(s) < reach and on_edge(s + sgn * step):
            s += sgn * step
        lo_s, hi_s = s, s + sgn * step  # refine the end by bisection
        for _ in range(20):
            m = 0.5 * (lo_s + hi_s)
            lo_s, hi_s = (m, hi_s) if on_edge(m) else (lo_s, m)
        ends.append(lo_s)
    s0, s1 = ends
    if s1 - s0 < 2 * radius:
        raise RecipeError("that edge is too short for this radius")
    refs = _face_refs(r, e)
    if refs is not None:  # both faces are box faces or cylinder caps: the edge follows them from now on
        ed = _Edit(r, "bevel", {"faces": refs, "radius": radius, "mode": mode})
        base = _new_id(r, "bevel" if convex else "fillet")
        node = {"kind": "edge", "faces": refs, "radius": float(radius), "mode": mode, "convex": bool(convex),
                "gesture": "bevel"}  # fmt: skip
        ed.add(base, node)
        E2, d2, *_, a, b = r.edge_geometry(node)
        if b - a < 2 * radius:
            r.undo()
            raise RecipeError("that edge is too short for this radius")
        if convex:
            _attach_cutter(r, ed, base)
        else:
            nid = ed.add(_new_id(r, "fillets"), {"kind": "union", "children": [r.root, base]})
            r.root = nid
        return ed.done(edge="single", node=base, faces=refs, length_m=float(b - a), convex=bool(convex),
                       follows_edits=True)  # fmt: skip
    ed = _Edit(r, "bevel", {"edge": [E.tolist(), d.tolist()], "radius": radius, "mode": mode})
    base = _new_id(r, "bevel" if convex else "fillet")
    f0 = ed.add(f"{base}_face0", {"kind": "halfspace", "normal": [float(v) for v in n0], "offset": float(n0 @ E)})
    f1 = ed.add(f"{base}_face1", {"kind": "halfspace", "normal": [float(v) for v in n1], "offset": float(n1 @ E)})
    bis = (n0 + n1) / np.linalg.norm(n0 + n1)
    if convex:  # remove the sliver between the sharp corner and its rounded (or chamfered) version
        sharp = ed.add(f"{base}_wedge", {"kind": "intersect", "children": [f0, f1]})
        soft = ed.add(f"{base}_soft", {"kind": "intersect", "children": [f0, f1], "blend": mode,
                                       "radius": float(radius)})  # fmt: skip
        sliver = ed.add(f"{base}_sliver", {"kind": "subtract", "children": [sharp, soft]})
        inward = -bis
    else:  # inside corner: add the fillet between the two faces
        sharp = ed.add(f"{base}_corner", {"kind": "union", "children": [f0, f1]})
        soft = ed.add(f"{base}_soft", {"kind": "union", "children": [f0, f1], "blend": mode, "radius": float(radius)})
        sliver = ed.add(f"{base}_sliver", {"kind": "subtract", "children": [soft, sharp]})
        inward = bis
    # keep it to a box along the edge, so no other edge or face is touched
    R = np.stack([d, inward, np.cross(d, inward)], 1)
    centre = E + 0.5 * (s0 + s1) * d
    box = ed.add(f"{base}_extent", {
        "kind": "box", "size": [float(s1 - s0), 4.0 * radius, 4.0 * radius],
        "transform": {"translate": [float(v) for v in centre], "rotate": _euler_xyz(R)},
    })  # fmt: skip
    meta = {"point": [float(v) for v in E], "direction": [float(v) for v in d], "length": float(s1 - s0)}
    part = ed.add(base, {"kind": "intersect", "children": [sliver, box], "gesture": "bevel", "edge": meta})
    if convex:
        _attach_cutter(r, ed, part)
    else:
        nid = ed.add(_new_id(r, "fillets"), {"kind": "union", "children": [r.root, part]})
        r.root = nid
    return ed.done(edge="single", node=base, shape=e["owner0"], length_m=float(s1 - s0), convex=bool(convex),
                   follows_edits=False)  # fmt: skip


def _face_refs(r: Recipe, e: dict) -> list[dict] | None:
    """Name the two faces as {shape, face} (box faces or cylinder caps) if that is what they are."""
    refs = []
    for j in (0, 1):
        shape = e[f"owner{j}"]
        n = r.nodes[shape]
        try:
            pol, off = _polarity_and_offset(r, _path(r, shape))
        except RecipeError:
            return None
        t = n.get("transform") or {}
        R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
        loc = R.T @ (pol * e[f"n{j}"])  # the shape's own outward normal, in its frame
        ax = int(np.argmax(np.abs(loc)))
        if abs(loc[ax]) < np.cos(np.radians(2)) or not (n["kind"] == "box" or (n["kind"] == "cylinder" and ax == 2)):
            return None
        ref = {"shape": shape, "face": ("+" if loc[ax] > 0 else "-") + "xyz"[ax]}
        if np.any(off):
            ref["offset"] = [float(v) for v in off]
        if pol < 0:
            ref["inside"] = True
        nrm, pt, *_ = r.face_plane(ref)
        if abs((e[f"c{j}"] - pt) @ nrm) > 1e-4 or nrm @ e[f"n{j}"] < 0.999:  # samples must lie on that face
            return None
        refs.append(ref)
    return refs


def _attach_cutter(r: Recipe, ed: _Edit, cutter: str) -> None:
    root = r.nodes[r.root]
    if root["kind"] == "subtract" and root.get("blend", "sharp") == "sharp" and not root.get("transform"):
        new = copy.deepcopy(root)
        new["children"] = new["children"] + [cutter]
        ed.change(r.root, new)
    else:
        nid = ed.add(_new_id(r, "cuts"), {"kind": "subtract", "children": [r.root, cutter]})
        r.root = nid


# ---------------------------------------------------------------- cut


def cut(
    r: Recipe, stroke: list, width: float, depth: float, view="three_quarter", size: int = 512, zoom: float = 1.0,
    frame=None,
) -> dict:  # fmt: skip
    """Cut a slot ``width`` wide and ``depth`` deep along a stroke of pixels [[x, y], ...] (two or
    more). Walls are sharp and the ends are round; bevel the rim afterwards with ``bevel``. One pixel
    drills a round hole of diameter ``width``, straight into the surface."""
    if not (width > 0 and depth > 0):
        raise RecipeError("width and depth must be positive")
    pts, nrm = [], []
    for x, y in stroke:
        hit = pick_pixel(r, x, y, view=view, size=size, zoom=zoom, frame=frame)
        if hit["hit"]:
            pts.append(hit["point"])
            nrm.append(hit["normal"])
    if len(pts) < 1 or (len(stroke) > 1 and len(pts) < 2):
        raise RecipeError("the stroke must cross the model at two or more pixels (or give one pixel to drill)")
    P = np.asarray(pts, np.float64)
    N = np.asarray(nrm, np.float64)
    # drop points closer than a quarter width, so short jitter does not make slivers
    keep = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[keep[-1]]) > 0.25 * width:
            keep.append(i)
    P, N = P[keep], N[keep]
    if len(P) < 2 and len(stroke) > 1:
        raise RecipeError("the stroke is shorter than the slot width")
    ed = _Edit(r, "cut", {"points": P.tolist(), "width": width, "depth": depth})
    base = _new_id(r, "cut")
    parts = []
    for i in range(len(P)):
        n = N[i] / np.linalg.norm(N[i])
        a = np.cross([0.0, 0.0, 1.0], n) if abs(n[2]) < 0.99 else np.cross([1.0, 0.0, 0.0], n)
        a /= np.linalg.norm(a)
        R = np.stack([a, np.cross(n, a), n], 1)
        parts.append(ed.add(f"{base}_end{i}", {
            "kind": "cylinder", "radius": 0.5 * width, "height": 2.0 * depth,
            "transform": {"translate": [float(v) for v in P[i]], "rotate": _euler_xyz(R)},
        }))  # fmt: skip
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        dvec = b - a
        length = float(np.linalg.norm(dvec))
        dvec /= length
        n = N[i] + N[i + 1]
        n -= (n @ dvec) * dvec
        n /= np.linalg.norm(n)
        R = np.stack([dvec, np.cross(n, dvec), n], 1)
        parts.append(ed.add(f"{base}_seg{i}", {
            "kind": "box", "size": [length, float(width), 2.0 * depth],
            "transform": {"translate": [float(v) for v in 0.5 * (a + b)], "rotate": _euler_xyz(R)},
        }))  # fmt: skip
    cutter = ed.add(base, {"kind": "union", "children": parts, "gesture": "cut", "width": float(width),
                           "depth": float(depth)})  # fmt: skip
    _attach_cutter(r, ed, cutter)
    return ed.done(node=base, points=len(P), length_m=float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))))


# ---------------------------------------------------------------- loop cut


def loopcut(
    r: Recipe, stroke: list, fraction: float | None = None, view="three_quarter", size: int = 512, zoom=1.0,
    frame=None,
) -> dict:  # fmt: skip
    """Split the box under a short stroke into two boxes along the line the stroke draws, so each half
    can be pulled on its own (a polygon loop cut). The cut is square to the box: the box axis lying in
    the face that is most across the stroke. ``fraction`` (0..1 along that axis) places it exactly
    instead of where the stroke crossed."""
    if len(stroke) != 2:
        raise RecipeError("stroke must be two pixels: [[x0, y0], [x1, y1]]")
    hits = [pick_pixel(r, x, y, view=view, size=size, zoom=zoom, frame=frame) for x, y in stroke]
    if not all(h["hit"] for h in hits):
        raise RecipeError("the stroke must start and end on the model")
    shape = hits[0]["shape"]
    if hits[1]["shape"] != shape:
        raise RecipeError("the stroke must stay on one shape's face")
    n = r.nodes[shape]
    if n["kind"] != "box":
        raise RecipeError(f"loop cut works on boxes for now; {shape} is a {n['kind']}")
    if float(n.get("round", 0.0)) > 0:
        raise RecipeError("loop cut needs a sharp box (round 0): a rounded box would show a seam")
    users = [i for i, m in r.nodes.items() if m["kind"] == "edge" and any(f["shape"] == shape for f in m["faces"])]
    if users:
        raise RecipeError(f"{shape} has bevels that follow its faces ({', '.join(users)}); remove them first")
    pol, off = _polarity_and_offset(r, _path(r, shape))
    t = dict(n.get("transform") or {})
    R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
    s = float(t.get("scale", 1.0))
    tr = np.asarray(t.get("translate", (0, 0, 0)), np.float64) + off
    a, b = (R.T @ (np.asarray(h["point"], np.float64) - tr) / s for h in hits)
    p = np.asarray(hits[0]["point"], np.float64)
    face_ax = int(np.argmax(np.abs(R.T @ _shape_normal(r, shape, p, off))))
    size_ = np.asarray(n["size"], np.float64)
    in_face = [i for i in range(3) if i != face_ax]
    d = b - a
    if np.linalg.norm(d[in_face]) < 1e-3 * float(size_.max()):
        raise RecipeError("draw the stroke across the face, not a single click")
    ax = min(in_face, key=lambda i: abs(d[i]))
    if fraction is None:
        c = 0.5 * (a[ax] + b[ax])
    else:
        if not 0 < float(fraction) < 1:
            raise RecipeError("fraction must be between 0 and 1")
        c = (float(fraction) - 0.5) * size_[ax]
    half = 0.5 * size_[ax]
    if not -half + 1e-4 * half < c < half - 1e-4 * half:
        raise RecipeError("the cut must fall inside the box")
    ed = _Edit(r, "loopcut", {"shape": shape, "axis": "xyz"[ax], "at": float(c)})
    parts = []
    for lo, hi, tag in ((-half, c, "a"), (c, half, "b")):
        sz = size_.copy()
        sz[ax] = hi - lo
        o = np.zeros(3)
        o[ax] = 0.5 * (lo + hi)
        ct = {**t, "translate": [round(float(v), 9) for v in np.asarray(t.get("translate", (0, 0, 0))) + R @ (s * o)]}
        part = {k: v for k, v in n.items() if k not in ("size", "transform")}
        nid = ed.add(_new_id(r, f"{shape}_{tag}"), {**part, "size": [round(float(v), 9) for v in sz], "transform": ct})
        parts.append(nid)
    ed.change(shape, {"kind": "union", "children": parts, "gesture": "loopcut"})
    return ed.done(shape=shape, parts=parts, axis="xyz"[ax], at_fraction=float(c / size_[ax] + 0.5))
