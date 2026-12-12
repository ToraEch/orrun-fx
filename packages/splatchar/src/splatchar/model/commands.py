# SPDX-License-Identifier: GPL-3.0-or-later
"""Field modeling commands: the same door for people (CLI, Blender later) and agents (MCP).

A model is a ``.splatmodel.json`` recipe file. Every edit command loads it, changes it,
saves it and keeps the edit in the history, so ``model_undo`` always works.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..commands import command
from .cage import Cage
from .recipe import SHAPES, Recipe, RecipeError

NODE_REFERENCE = """Units metres, angles degrees. Every node may have transform {translate: [x,y,z], rotate: [rx,ry,rz]
(applied X, then Y, then Z), scale: one positive number}. On an operation the transform moves the whole result.
Shapes (centred at the origin before the transform):
  box {size: [x,y,z], round}            sphere {radius}
  cylinder {radius, height, round}  along Z     cone {radius1 (bottom, -Z), radius2 (top, +Z), height}  along Z
  torus {major, minor}  ring in the XY plane around Z     capsule {a: [x,y,z], b: [x,y,z], radius}
  profile {points: [[x,y],...] closed polygon, any winding, concave ok; mode: extrude {depth} along Z centred, round
          | revolve: points are [r, z], revolved around Z}
  cage {cage: {verts, faces, creases}, levels}  use model_cage_new and model_cage_edit
  halfspace {normal: [x,y,z], offset}  everything below the plane dot(p, normal) = offset; use under intersect
  edge {faces: [{shape, face: +x|-x|+y|-y|+z|-z|wall, offset, inside}, ...2], radius, mode: round|chamfer, convex}
          a bevel (convex, subtract it) or fillet (concave, union it) that follows two faces; model_bevel writes it
Operations:
  union | intersect {children: [...], blend: sharp|smooth|round|chamfer, radius}
  subtract {children: [base, cutter, ...], blend, radius}   blends shape only the seams between children
  groove {children: [base, guide], depth, width}  cuts a channel along the guide's surface
  shell {child, thickness}  hollow, centred on the surface (half the thickness each side); cut it open with subtract
  offset {child, amount}  grow (+) or shrink (-)
  mirror {child, axis: 0|1|2}  mirrors the positive side onto the negative side
  array {child, count, step: [x,y,z]}  copies at i*step     radial {child, count, axis: 0|1|2}  copies around the axis
  displace {child, pattern: knurl|ripples|bumps, amplitude, scale}
An operation added on top of the current root becomes the new root (or pass make_root).
Gestures edit what you see instead of the tree: model_pull (move a face), model_bevel (round or chamfer the edge
under a pixel: straight edges and circular rims follow later edits), model_cut (cut a slot along pixels),
model_loopcut (split a box in two so each half pulls on its own). Each writes ordinary nodes, is one undo step,
and says what it changed, so every gesture stays editable afterwards with model_set."""


def _load(path: str) -> Recipe:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no model at {path}; call model_new first")
    return Recipe.load(p)


def _summary(r: Recipe) -> dict:
    out = {"root": r.root, "nodes": len(r.nodes), "shapes": len(r.shape_ids()), "edits": len(r.history)}
    if r.root:
        lo, hi = r.bounds()
        out["bounds_m"] = [lo.round(5).tolist(), hi.round(5).tolist()]
    return out


@command
def model_new(path: str, name: str = "model") -> dict:
    """Start an empty field model (a recipe file, .splatmodel.json)."""
    r = Recipe(name=name)
    r.save(path)
    return {"path": str(path), **_summary(r)}


@command
def model_add(path: str, id: str, node: dict, make_root: bool | None = None) -> dict:
    """Add a node: a shape (box, sphere, cylinder, torus, capsule, cone, profile, cage) or an operation
    (union, subtract, intersect with blend sharp|smooth|round|chamfer and radius; groove, shell, offset,
    mirror, array, radial, displace). Units are metres; rotations are degrees XYZ. An operation that
    uses the current root becomes the new root. Parameters and axis conventions: model_info's node_reference."""
    r = _load(path)
    r.add(id, node, make_root)
    r.save(path)
    return {"added": id, **_summary(r)}


@command
def model_set(path: str, id: str, changes: dict) -> dict:
    """Change parameters of a node (for example a fillet radius, a size or a transform)."""
    r = _load(path)
    r.set(id, changes)
    r.save(path)
    return {"changed": id, **_summary(r)}


@command
def model_remove(path: str, id: str) -> dict:
    """Remove a node that nothing uses."""
    r = _load(path)
    r.remove(id)
    r.save(path)
    return {"removed": id, **_summary(r)}


@command
def model_set_root(path: str, id: str) -> dict:
    """Choose which node is the finished model."""
    r = _load(path)
    r.set_root(id)
    r.save(path)
    return _summary(r)


@command
def model_undo(path: str) -> dict:
    """Undo the last edit."""
    r = _load(path)
    verb = r.undo()
    r.save(path)
    return {"undone": verb, **_summary(r)}


@command
def model_info(path: str) -> dict:
    """List the model's nodes (id, kind, children) and its root and bounds."""
    r = _load(path)
    nodes = []
    for k, n in r.nodes.items():
        e = {"id": k, "kind": n["kind"]}
        if "children" in n:
            e["children"] = n["children"]
        if "child" in n:
            e["child"] = n["child"]
        if n["kind"] == "cage":
            e["cage_faces"] = len(n["cage"]["faces"])
        nodes.append(e)
    return {**_summary(r), "node_count": len(nodes), "nodes": nodes, "node_reference": NODE_REFERENCE}


# ---------------------------------------------------------------- cages


@command
def model_cage_new(path: str, id: str, size: list | None = None, center: list | None = None, levels: int = 2) -> dict:
    """Add a box cage (8 corners, 6 quads) to box-model from. Faces: 0 bottom (-z), 1 top (+z),
    2 front (-y), 3 back (+y), 4 left (-x), 5 right (+x)."""
    c = Cage.cube(size or (0.1, 0.1, 0.1), center or (0, 0, 0))
    return model_add(path, id, {"kind": "cage", "cage": c.to_dict(), "levels": levels})


@command
def model_cage_faces(path: str, id: str) -> dict:
    """Faces of a cage (vertex indices, centre, outward normal) and every vertex position, so you can
    choose faces to extrude and vertices to move or scale."""
    r = _load(path)
    c = Cage.from_dict(r.nodes[id]["cage"]).oriented()
    return {
        "faces": [
            {
                "face": i,
                "verts": [int(v) for v in f],
                "center": c.verts[f].mean(0).round(5).tolist(),
                "normal": c.face_normal(i).round(4).tolist(),
            }
            for i, f in enumerate(c.faces)
        ],
        "verts": c.verts.round(6).tolist(),
        "creases": sorted([list(e) for e in c.creases]),
    }


@command
def model_cage_edit(
    path: str,
    id: str,
    op: str,
    faces: list | None = None,
    verts: list | None = None,
    edges: list | None = None,
    distance: float = 0.0,
    amount: float = 0.25,
    delta: list | None = None,
    factor: list | float | None = None,
    axis: int = 0,
    levels: int | None = None,
) -> dict:
    """Polygon verbs on a cage: extrude (faces, distance), inset (faces, amount 0..1), move (verts, delta),
    scale (verts, factor), mirror (axis), crease (edges as vertex pairs), crease_faces (faces: harden
    every edge of those faces). Face and vertex numbers come from model_cage_faces."""
    r = _load(path)
    n = r.nodes[id]
    if n["kind"] != "cage":
        raise RecipeError(f"{id} is a {n['kind']}, not a cage")
    c = Cage.from_dict(n["cage"]).oriented()
    if op == "extrude":
        c = c.extrude(faces or [], distance)
    elif op == "inset":
        c = c.inset(faces or [], amount)
    elif op == "move":
        c = c.move(verts or [], delta or [0, 0, 0])
    elif op == "scale":
        c = c.scale(verts or [], factor if factor is not None else 1.0)
    elif op == "mirror":
        c = c.mirror(axis)
    elif op == "crease":
        c = c.crease(edges or [])
    elif op == "crease_faces":
        c = c.crease_faces(faces or [])
    else:
        raise RecipeError(f"unknown cage op {op!r}")
    ch = {"cage": c.to_dict()}
    if levels is not None:
        ch["levels"] = int(levels)
    r.set(id, ch)
    r.save(path)
    return {"op": op, "cage_faces": len(c.faces), "cage_verts": len(c.verts), **_summary(r)}


# ---------------------------------------------------------------- look, pick, check


@command
def model_render(
    path: str,
    out: str,
    view: str = "three_quarter",
    size: int = 512,
    zoom: float = 1.0,
    by_shape: bool = False,
    supersample: int = 1,
    gpu: bool = False,
    frame: list | None = None,
) -> dict:
    """Render the exact field to a PNG (sphere tracing; true sharp edges). by_shape tints each shape.
    Views: front, back, left, right, top, bottom, three_quarter. supersample=2 anti-aliases fine detail.
    gpu=True traces with Warp (primitives and operations only; cages and profiles stay on the CPU).
    Returns the frame the view was fitted to: pass it to model_pick and the gestures so pixels from this
    image stay valid after edits change the model's size (or pass it back here to keep the camera still)."""
    from .view import frame_of, render

    t = time.time()
    r = _load(path)
    lo, hi = frame_of(r, frame)
    fr = [[float(v) for v in lo], [float(v) for v in hi]]
    render(r, out, view=view, size=size, zoom=zoom, by_shape=by_shape, supersample=supersample, gpu=gpu, frame=fr)
    return {"image": str(out), "frame": fr, "seconds": round(time.time() - t, 2)}


@command
def model_pick(
    path: str, x: float, y: float, view: str = "three_quarter", size: int = 512, zoom: float = 1.0,
    frame: list | None = None,
) -> dict:  # fmt: skip
    """What is under pixel (x, y) of a model_render with the same view, size, zoom and frame: the shape id
    (cage, primitive or cutter) to edit, and the point and normal hit."""
    from .view import pick_pixel

    return pick_pixel(_load(path), x, y, view=view, size=size, zoom=zoom, frame=frame)


@command
def model_check(path: str, voxel: float = 0.0, min_wall: float = 0.0005) -> dict:
    """Check the model: it must have a root, be one closed solid of plausible size, and have no walls
    thinner than min_wall metres. Returns issues an agent can act on."""
    from .contour import contour

    r = _load(path)
    issues = []
    if r.root is None:
        return {"ok": False, "issues": [{"code": "empty", "message": "add a shape"}]}
    lo, hi = r.bounds()
    ext = float(np.max(hi - lo))
    voxel = voxel or ext / 120.0
    v, f = contour(r.distance, r.gradient, lo, hi, voxel)
    if len(f) == 0:
        return {
            "ok": False,
            "issues": [{"code": "no_surface", "message": "the model has no surface inside its bounds"}],
        }
    p = v[f]
    volume = float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)
    comps = _components(len(v), f)
    # wall thickness is measured below; pieces are reported after it so thin walls get the right advice
    piece_issue = {"code": "pieces", "message": f"{comps} separate pieces; union them or check cutters"}
    if ext > 50 or ext < 1e-3:
        issues.append({"code": "scale", "message": f"largest extent {ext:.4g} m looks wrong (metres expected)"})
    # wall thickness: from surface samples, march inward until leaving the solid
    rng = np.random.default_rng(0)
    idx = rng.choice(len(f), size=min(4000, len(f)), replace=False)
    x = p[idx].mean(1)
    n = r.gradient(x)
    depth = np.zeros(len(x))
    alive = np.ones(len(x), bool)
    step = voxel * 0.25
    for _ in range(int(ext / step) + 2):
        depth[alive] += step
        inside = r.distance(x - (depth + 0.0)[:, None] * n) < 0
        alive &= inside
        if not alive.any():
            break
    thin = depth < min_wall
    if thin.mean() > 0.01:
        issues.append(
            {
                "code": "thin_walls",
                "message": f"{thin.mean():.1%} of the surface is thinner than {min_wall * 1000:.2g} mm",
            }
        )
    wall_p1 = float(np.percentile(depth, 1))
    export_voxel = ext / 200.0  # model_export_mesh / model_to_splats default
    under = wall_p1 < 2.0 * export_voxel
    if under:
        issues.append(
            {
                "code": "under_resolved",
                "message": f"thinnest walls (~{wall_p1 * 1000:.2g} mm) are under 2 default export voxels "
                f"({export_voxel * 1000:.2g} mm); "
                "export meshes and splats at voxel/spacing <= half the wall, or thicken the wall",
            }
        )
    if comps > 1:
        if under:
            piece_issue["message"] = f"{comps} separate pieces at this voxel, likely from walls thinner than the voxel"
        issues.append(piece_issue)
    owners = np.bincount(r.evaluate(x)[1], minlength=len(r.shape_ids()))
    unused = [s for s, c in zip(r.shape_ids(), owners, strict=True) if c == 0]
    return {
        "ok": not issues,
        "issues": issues,
        "volume_m3": volume,
        "pieces": comps,
        "wall_p1_mm": wall_p1 * 1000,
        "voxel_mm": voxel * 1000,
        "shapes_not_visible": unused,
        **_summary(r),
    }


def _components(nv: int, f: np.ndarray) -> int:
    parent = np.arange(nv)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in f:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    used = np.unique(f)
    return len({find(int(i)) for i in used})


# ---------------------------------------------------------------- exports


@command
def model_export_mesh(path: str, out: str, voxel: float = 0.0, sharp: bool = True, gpu: bool = False) -> dict:
    """Export a closed triangle mesh (OBJ) at any resolution. sharp=True keeps hard edges (dual
    contouring); sharp=False is the rounded surface-nets baseline. gpu=True runs the whole dual contouring
    in Warp (primitives and operations only; cages, profiles and edge nodes stay on the CPU)."""
    from .contour import contour

    r = _load(path)
    lo, hi = r.bounds()
    voxel = voxel or float(np.max(hi - lo)) / 200.0
    t = time.time()
    if gpu:
        from .gpu import GpuField, contour_gpu

        v, f = contour_gpu(GpuField(r), lo, hi, voxel, mode="sharp" if sharp else "smooth")
    else:
        v, f = contour(r.distance, r.gradient, lo, hi, voxel, mode="sharp" if sharp else "smooth")
    write_obj(out, v, f)
    return {
        "mesh": str(out),
        "vertices": len(v),
        "triangles": len(f),
        "voxel_m": voxel,
        "max_surface_error_m": float(np.abs(r.distance(v)).max()) if len(v) else 0.0,
        "seconds": round(time.time() - t, 2),
    }


@command
def model_to_splats(path: str, out: str, spacing: float = 0.0, crease: bool = True, crease_angle: float = 30.0) -> dict:
    """Seed 2D surfels on the exact surface and write a 3DGS PLY. crease=True keeps edges sharp (thin
    edge rows, footprints fitted inside the solid). Returns overhang and hole measures."""
    from .seed import quality, seed

    r = _load(path)
    lo, hi = r.bounds()
    ext = float(np.max(hi - lo))
    spacing = spacing or ext / 100.0
    t = time.time()
    s = seed(r, spacing, crease=crease, crease_angle=crease_angle)
    q = quality(r, s, spacing, n_check=60_000)
    color = np.asarray(r.material.get("albedo", (0.6, 0.6, 0.62)), np.float64)
    write_ply(out, s, color)
    px = ext / 1080.0
    return {
        "splats": str(out),
        "spacing_m": spacing,
        **q,
        "overhang_p99_px_at_1080": q["overhang_p99_m"] / px,
        "seconds": round(time.time() - t, 2),
    }


def write_obj(path, v: np.ndarray, f: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fh.write("# splatchar field model export\n")
        np.savetxt(fh, v, fmt="v %.7f %.7f %.7f")
        np.savetxt(fh, f + 1, fmt="f %d %d %d")
    return path


def write_ply(path, s, albedo) -> Path:
    """Standard 3DGS binary PLY. Surfels get a tiny third scale (2D Gaussians stored in 3DGS form)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(s)
    c0 = 0.28209479177387814
    sh = np.broadcast_to((np.asarray(albedo, np.float64) - 0.5) / c0, (n, 3))
    z = np.full((n, 1), 1e-7)
    scale = np.log(np.concatenate([np.maximum(s.scale, 1e-9), z], 1))
    op = np.clip(s.opacity, 1e-6, 1 - 1e-6)
    logit = np.log(op / (1 - op))
    data = np.concatenate([s.center, np.zeros((n, 3)), sh, logit[:, None], scale, s.quaternions()], 1).astype("<f4")
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]  # fmt: skip
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
    header += "".join(f"property float {k}\n" for k in names) + "end_header\n"
    with path.open("wb") as fh:
        fh.write(header.encode())
        fh.write(data.tobytes())
    return path


__all__ = [k for k in dir() if k.startswith("model_")] + ["SHAPES"]


@command
def model_pull(
    path: str, x: float, y: float, distance: float, view: str = "three_quarter", size: int = 512, zoom: float = 1.0,
    frame: list | None = None,
) -> dict:  # fmt: skip
    """Gesture: move the face under pixel (x, y) of a model_render (same view, size, zoom) by distance metres
    along its outward normal (negative pushes in). Resizes the shape that owns the face, cutters included."""
    from .gesture import pull

    r = _load(path)
    out = pull(r, x, y, distance, view=view, size=size, zoom=zoom, frame=frame)
    r.save(path)
    return {**out, **_summary(r)}


@command
def model_bevel(
    path: str, x: float, y: float, radius: float, mode: str = "round", view: str = "three_quarter",
    size: int = 512, zoom: float = 1.0, frame: list | None = None,
) -> dict:  # fmt: skip
    """Gesture: round (mode=round) or chamfer the sharp edge under pixel (x, y) by radius metres. Click on or
    right next to the edge. A seam between two shapes (a drilled hole's rim) gets the blend for that cutter;
    a straight edge of one shape is bevelled alone, other edges stay sharp."""
    from .gesture import bevel

    r = _load(path)
    out = bevel(r, x, y, radius, mode=mode, view=view, size=size, zoom=zoom, frame=frame)
    r.save(path)
    return {**out, **_summary(r)}


@command
def model_cut(
    path: str, stroke: list, width: float, depth: float, view: str = "three_quarter", size: int = 512,
    zoom: float = 1.0, frame: list | None = None,
) -> dict:  # fmt: skip
    """Gesture: cut a slot width metres wide and depth deep along a stroke of pixels [[x, y], ...] drawn on a
    model_render (same view, size, zoom). Sharp walls, round ends; bevel the rim afterwards with model_bevel.
    A single pixel [[x, y]] drills a round hole of diameter width, depth deep, along the surface normal."""
    from .gesture import cut

    r = _load(path)
    out = cut(r, stroke, width, depth, view=view, size=size, zoom=zoom, frame=frame)
    r.save(path)
    return {**out, **_summary(r)}


@command
def model_loopcut(
    path: str, stroke: list, fraction: float | None = None, view: str = "three_quarter", size: int = 512,
    zoom: float = 1.0, frame: list | None = None,
) -> dict:  # fmt: skip
    """Gesture: split the box under a short stroke [[x0, y0], [x1, y1]] into two boxes along the line it draws,
    so each half can be pulled on its own (a polygon loop cut). The cut is square to the box; pass fraction
    (0..1 along the cut axis) to place it exactly. The box's id becomes a union of the two halves."""
    from .gesture import loopcut

    r = _load(path)
    out = loopcut(r, stroke, fraction=fraction, view=view, size=size, zoom=zoom, frame=frame)
    r.save(path)
    return {**out, **_summary(r)}
