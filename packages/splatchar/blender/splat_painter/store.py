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
    write_attr(pc, "position", sc.positions, "FLOAT_VECTOR")
    write_attr(pc, "scale", np.maximum(sc.scales, 1e-7), "FLOAT_VECTOR")
    write_attr(pc, "rotation", sc.rotations, "QUATERNION")
    write_attr(pc, "radius", sc.radius, "FLOAT")
    obj = bpy.data.objects.new(name, pc)
    (collection or bpy.context.scene.collection).objects.link(obj)
    set_scene(obj, sc)
    return obj


# ---------------------------------------------------------------- display
def _grey(v):
    v = np.clip(np.asarray(v, np.float64), 0, 1)
    return np.repeat(v[:, None], 3, 1)


def display_colors(obj, sc: S.PaintScene, mode: str, active: int) -> np.ndarray:
    """sRGB display colour (N, 3) of a channel, bake or mask."""
    ch = L.evaluate(sc, cache=cache(obj))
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


def refresh(obj, context=None):
    """Re-evaluate the stack and write the display colour into ``radiance:base``."""
    sc = get_scene(obj)
    if sc is None:
        return
    settings = (context or bpy.context).scene.splatpaint
    srgb = display_colors(obj, sc, settings.display, obj.splatpaint_active)
    rad = np.empty((len(sc), 4), np.float32)
    rad[:, :3] = (np.clip(srgb, 0, 1) - 0.5) / SH_C0
    rad[:, 3] = sc.opacity
    pc = obj.data
    write_attr(pc, "radiance:base", rad, "FLOAT4")
    # a plain colour attribute too, for POINTS display and Geometry Nodes
    rgba = np.concatenate([C.srgb_to_linear(srgb), np.ones((len(sc), 1))], 1)
    write_attr(pc, "splatpaint_display", rgba, "FLOAT_COLOR")
    pc.update_tag()
    for area in getattr((context or bpy.context).screen, "areas", []) or []:
        if area.type == "VIEW_3D":
            area.tag_redraw()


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
