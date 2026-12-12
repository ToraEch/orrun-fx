# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint scenes per object, conversion between Blender point clouds and the engine,
and the viewport display.

The splats are a Blender 5.3 point cloud of type ``GAUSSIAN_SPLAT`` (attributes
``position``, ``scale``, ``rotation``, ``radiance:base`` = degree-0 SH colour plus
opacity in w). The painter keeps its own state (base material, bakes, layer stack)
in a ``PaintScene`` per object, saved to the object's project file
(``obj["splatpaint_project"]``) when the .blend is saved.
"""

from __future__ import annotations

import os

import bpy
import numpy as np

from .engine import colors as C
from .engine import layers as L
from .engine import scene as S

_SCENES: dict[int, S.PaintScene] = {}
_CACHES: dict[int, dict] = {}
_UNDO: dict[int, list] = {}
PROJECT_KEY = "splatpaint_project"
SH_C0 = S.SH_C0


def _key(obj) -> int:
    return obj.data.as_pointer()


def has_splats(obj) -> bool:
    return obj is not None and obj.type == "POINTCLOUD"


def get_scene(obj, create: bool = False) -> S.PaintScene | None:
    if not has_splats(obj):
        return None
    k = _key(obj)
    if k in _SCENES:
        return _SCENES[k]
    path = obj.get(PROJECT_KEY, "")
    if path and os.path.exists(bpy.path.abspath(path)):
        sc = S.PaintScene.load(bpy.path.abspath(path))
        if len(sc) != len(obj.data.points):
            raise ValueError(f"project {path} has {len(sc)} splats but the object has {len(obj.data.points)}")
    elif create:
        sc = scene_from_pointcloud(obj)
    else:
        return None
    _SCENES[k] = sc
    return sc


def set_scene(obj, sc: S.PaintScene):
    _SCENES[_key(obj)] = sc
    _CACHES.pop(_key(obj), None)


def cache(obj) -> dict:
    return _CACHES.setdefault(_key(obj), {})


def clear_cache(obj):
    _CACHES.pop(_key(obj), None)


def forget_all():
    _SCENES.clear()
    _CACHES.clear()
    _UNDO.clear()


def all_scenes():
    for obj in bpy.data.objects:
        if has_splats(obj) and _key(obj) in _SCENES:
            yield obj, _SCENES[_key(obj)]


# ---------------------------------------------------------------- attributes
_WIDTH = {"FLOAT": 1, "FLOAT_VECTOR": 3, "QUATERNION": 4, "FLOAT4": 4, "FLOAT_COLOR": 4, "FLOAT2": 2}
_KEY = {
    "FLOAT": "value",
    "QUATERNION": "value",
    "FLOAT_VECTOR": "vector",
    "FLOAT4": "vector",
    "FLOAT2": "vector",
    "FLOAT_COLOR": "color",
}


def read_attr(pc, name: str) -> np.ndarray | None:
    a = pc.attributes.get(name)
    if a is None:
        return None
    w = _WIDTH.get(a.data_type, 1)
    arr = np.zeros(len(a.data) * w, np.float32)
    a.data.foreach_get(_KEY.get(a.data_type, "value"), arr)
    return arr.reshape(-1, w) if w > 1 else arr


def write_attr(pc, name: str, values: np.ndarray, data_type: str):
    a = pc.attributes.get(name)
    if a is not None and a.data_type != data_type:
        pc.attributes.remove(a)
        a = None
    if a is None:
        a = pc.attributes.new(name, data_type, "POINT")
    a.data.foreach_set(_KEY[data_type], np.ascontiguousarray(values, np.float32).ravel())


def scene_from_pointcloud(obj) -> S.PaintScene:
    """A paint scene from any splat point cloud (Blender's own PLY/SPZ/USD import included)."""
    from .engine import bake as B

    pc = obj.data
    n = len(pc.points)
    pos = read_attr(pc, "position")
    scl = read_attr(pc, "scale")
    rot = read_attr(pc, "rotation")
    rad = read_attr(pc, "radiance:base")
    if scl is None:
        r = read_attr(pc, "radius")
        scl = np.repeat((np.full(n, 0.005) if r is None else r)[:, None], 3, 1)
    if rot is None:
        rot = np.tile([1.0, 0, 0, 0], (n, 1))
    if rad is not None:
        srgb = np.clip(rad[:, :3] * SH_C0 + 0.5, 0, 1)
        opacity = rad[:, 3] if rad.shape[1] > 3 else np.ones(n)
    else:
        col = read_attr(pc, "Col") if pc.attributes.get("Col") else None
        srgb = np.full((n, 3), 0.5) if col is None else C.linear_to_srgb(col[:, :3])
        opacity = np.ones(n)
    op = read_attr(pc, "opacity")
    if op is not None:
        opacity = op
    base = {"albedo": C.srgb_to_acescg(srgb)}
    for ch in ("roughness", "specular"):
        v = read_attr(pc, ch)
        if v is not None:
            base[ch] = v
    rot = B.orient_normals(pos, rot, scl)
    sc = S.PaintScene(pos, rot, scl, opacity, base=base, meta={"kind": "blender", "name": obj.name})
    return sc


def build_object(sc: S.PaintScene, name: str, collection=None):
    """A new GAUSSIAN_SPLAT point cloud object showing the scene."""
    pc = bpy.data.pointclouds.new(name)
    pc.resize(len(sc))
    if "GAUSSIAN_SPLAT" in pc.bl_rna.properties["type"].enum_items.keys():
        pc.type = "GAUSSIAN_SPLAT"
    write_attr(pc, "position", sc.draw_positions, "FLOAT_VECTOR")
    write_attr(pc, "scale", np.maximum(sc.scales, 1e-7), "FLOAT_VECTOR")
    write_attr(pc, "rotation", sc.draw_rotations, "QUATERNION")
    write_attr(pc, "radius", sc.radius, "FLOAT")
    obj = bpy.data.objects.new(name, pc)
    (collection or bpy.context.scene.collection).objects.link(obj)
    set_scene(obj, sc)
    return obj


# ---------------------------------------------------------------- display
def _grey(v):
    v = np.clip(np.asarray(v, np.float64), 0, 1)
    return np.repeat(v[:, None], 3, 1)


def display_colors(obj, sc: S.PaintScene, mode: str, active: int, view=None, settings=None) -> np.ndarray:
    """sRGB display colour (N, 3) of a channel, bake or mask; LIT shades the material toward
    the viewer with the shared skin model."""
    ch = L.evaluate(sc, cache=cache(obj))
    if mode == "LIT":
        from .engine import shade as SH

        lt_name = getattr(settings, "lighting", "studio") if settings is not None else "studio"
        rot = getattr(settings, "light_rotate", 0.0) if settings is not None else 0.0
        exposure = getattr(settings, "exposure", 1.0) if settings is not None else 1.0
        origin, forward = (None, (0.0, 1.0, 0.0)) if view is None else view
        rad = SH.lit_radiance(sc, ch, SH.lighting(lt_name, rot), view_origin=origin, view_forward=forward)
        return SH.tonemap_srgb(rad, exposure)
    if mode == "ALBEDO":
        return C.acescg_to_srgb(ch["albedo"])
    if mode in ("ROUGHNESS", "SPECULAR"):
        return _grey(ch[mode.lower()])
    if mode == "NORMAL":
        return np.clip(ch["normal"] * 0.5 + 0.5, 0, 1)
    if mode == "CURVATURE":
        return _grey(0.5 + 0.5 * L.ensure_bake(sc, "curvature"))
    if mode == "AO":
        return _grey(L.ensure_bake(sc, "ao"))
    if mode == "MASK":
        if 0 <= active < len(sc.layers):
            m = L.layer_mask(sc, sc.layers[active], cache(obj))
            # mask over a dim albedo, so you can see where you are
            base = 0.35 * C.acescg_to_srgb(ch["albedo"])
            return base + m[:, None] * (np.array([1.0, 0.25, 0.1]) - base)
        return C.acescg_to_srgb(ch["albedo"])
    return C.acescg_to_srgb(ch["albedo"])


_LAST_VIEW: dict[int, tuple] = {}


def object_view(obj, view_world) -> tuple | None:
    """(origin, forward) of a world-space view, in the object's local space."""
    if view_world is None:
        return None
    origin, forward, ortho = view_world
    M = np.array(obj.matrix_world, np.float64)
    Minv = np.linalg.inv(M)
    f = Minv[:3, :3] @ np.asarray(forward, np.float64)
    f /= max(np.linalg.norm(f), 1e-12)
    o = (Minv @ np.append(np.asarray(origin, np.float64), 1.0))[:3]
    return (None, f) if ortho else (o, f)


def refresh(obj, context=None, view_world=None):
    """Re-evaluate the stack and write the display into the native splat attributes:
    colour into ``radiance:base``, and the posed placement when a pose is set.

    view_world = (origin, forward, ortho) of the viewer in world space: LIT shades toward it
    and, with back-face culling on, splats facing away from it get zero opacity (Blender
    blends splats without a depth pre-pass, so the far side of thin parts would show)."""
    sc = get_scene(obj)
    if sc is None:
        return
    ctx = context or bpy.context
    settings = ctx.scene.splatpaint
    if view_world is None:
        view_world = _LAST_VIEW.get(_key(obj))
    else:
        _LAST_VIEW[_key(obj)] = view_world
    view = object_view(obj, view_world)
    srgb = display_colors(obj, sc, settings.display, obj.splatpaint_active, view, settings)
    opacity = sc.opacity
    if settings.cull_backfaces and view is not None:
        from .engine import shade as SH

        opacity = SH.facing_opacity(sc, opacity, view_origin=view[0], view_forward=view[1])
    rad = np.empty((len(sc), 4), np.float32)
    rad[:, :3] = (np.clip(srgb, 0, 1) - 0.5) / SH_C0
    rad[:, 3] = opacity
    pc = obj.data
    write_attr(pc, "radiance:base", rad, "FLOAT4")
    if sc.is_posed or obj.get("splatpaint_posed", False):
        write_attr(pc, "position", sc.draw_positions, "FLOAT_VECTOR")
        write_attr(pc, "rotation", sc.draw_rotations, "QUATERNION")
        obj["splatpaint_posed"] = sc.is_posed
    # a plain colour attribute too, for POINTS display and Geometry Nodes
    rgba = np.concatenate([C.srgb_to_linear(srgb), np.ones((len(sc), 1))], 1)
    write_attr(pc, "splatpaint_display", rgba, "FLOAT_COLOR")
    pc.update_tag()
    for area in getattr(getattr(ctx, "screen", None), "areas", []) or []:
        if area.type == "VIEW_3D":
            area.tag_redraw()


def needs_view(settings) -> bool:
    return settings.display == "LIT" or settings.cull_backfaces


def viewport_view(context=None) -> tuple | None:
    """(origin, forward, ortho) of the first 3D view, world space (works from timers too)."""
    screens = [getattr(context, "screen", None)] if context is not None else []
    screens += [w.screen for w in bpy.context.window_manager.windows] if bpy.context.window_manager else []
    for screen in screens:
        for area in getattr(screen, "areas", []) or []:
            if area.type == "VIEW_3D":
                r3d = area.spaces.active.region_3d
                vinv = np.array(r3d.view_matrix.inverted(), np.float64)
                return (vinv[:3, 3].copy(), -vinv[:3, 2], not r3d.is_perspective)
    return None


def camera_view(scene) -> tuple | None:
    cam = scene.camera
    if cam is None:
        return None
    M = np.array(cam.matrix_world, np.float64)
    ortho = cam.type == "CAMERA" and cam.data.type == "ORTHO"
    return (M[:3, 3].copy(), -M[:3, 2] / max(np.linalg.norm(M[:3, 2]), 1e-12), ortho)


def rebuild_geometry(obj, sc: S.PaintScene):
    """Resize the point cloud and rewrite every attribute (after re-seeding a field model)."""
    pc = obj.data
    if len(pc.points) != len(sc):
        pc.resize(len(sc))
    write_attr(pc, "position", sc.draw_positions, "FLOAT_VECTOR")
    write_attr(pc, "scale", np.maximum(sc.scales, 1e-7), "FLOAT_VECTOR")
    write_attr(pc, "rotation", sc.draw_rotations, "QUATERNION")
    write_attr(pc, "radius", sc.radius, "FLOAT")
    set_scene(obj, sc)


# ---------------------------------------------------------------- undo of strokes
def push_undo(obj, layer_index: int):
    sc = get_scene(obj)
    lay = sc.layers[layer_index]
    snap = (
        layer_index,
        {k: v.copy() for k, v in lay.painted.items()},
        {k: v.copy() for k, v in lay.alpha.items()},
        [None if m.values is None else m.values.copy() for m in lay.masks],
        len(lay.masks),
    )
    stack = _UNDO.setdefault(_key(obj), [])
    stack.append(snap)
    del stack[:-20]


def pop_undo(obj) -> bool:
    stack = _UNDO.get(_key(obj), [])
    sc = get_scene(obj)
    if not stack or sc is None:
        return False
    i, painted, alpha, mvals, nmasks = stack.pop()
    if i >= len(sc.layers):
        return False
    lay = sc.layers[i]
    lay.painted, lay.alpha = painted, alpha
    del lay.masks[nmasks:]
    for m, v in zip(lay.masks, mvals, strict=False):
        m.values = v
    return True


# ---------------------------------------------------------------- saving
def default_project_path(obj) -> str:
    if bpy.data.filepath:
        return f"//{bpy.path.clean_name(obj.name)}.splatpaint.npz"
    return ""


def save(obj, path: str = "") -> str:
    sc = get_scene(obj)
    if sc is None:
        return ""
    path = path or obj.get(PROJECT_KEY, "") or default_project_path(obj)
    if not path:
        return ""
    sc.save(bpy.path.abspath(path))
    obj[PROJECT_KEY] = path
    return path
