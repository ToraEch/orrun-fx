# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender properties: brush and display settings, and a mirror of the layer stack
for the UI. The engine's ``PaintScene`` is the truth; each mirrored property
writes back only its own field when edited."""

from __future__ import annotations

import json
import re

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import store
from .engine import colors as C
from .engine import layers as L
from .engine import smart as SM

_SYNCING = False

DISPLAY_ITEMS = [
    ("LIT", "Lit", "The painted material shaded with the skin model under the chosen lighting"),
    ("ALBEDO", "Albedo", "Final albedo after all layers"),
    ("ROUGHNESS", "Roughness", "Final roughness"),
    ("SPECULAR", "Specular", "Final specular"),
    ("NORMAL", "Normal", "Final shading normal (world space, 0.5 + n / 2)"),
    ("MASK", "Layer mask", "The active layer's mask over a dim albedo"),
    ("CURVATURE", "Curvature", "Curvature bake: bright on convex edges, dark in creases"),
    ("AO", "Ambient occlusion", "Ambient occlusion bake"),
]
BRUSH_MODES = [
    ("COLOR", "Colour", "Paint albedo with the brush colour"),
    ("VALUE", "Value", "Paint roughness or specular with the brush value"),
    ("STENCIL", "Stencil", "Paint the stencil image's colour, laid over the viewport"),
    ("ERASE", "Erase", "Erase paint from the active paint layer's channel"),
    ("MASK_REVEAL", "Mask reveal", "Paint the active layer's mask white (show the layer)"),
    ("MASK_HIDE", "Mask hide", "Paint the active layer's mask black (hide the layer)"),
]
CHANNELS = [("albedo", "Albedo", ""), ("roughness", "Roughness", ""), ("specular", "Specular", "")]
MASK_KINDS = [(k, k.capitalize(), "") for k in L.MASK_KINDS]
MASK_OPS = [(k, k.capitalize(), "") for k in L.MASK_OPS]
BLENDS = [(k, k.capitalize(), "") for k in L.BLEND_MODES if k != "detail"]


def _smart_items(self, context):
    return [(k, k.replace("_", " ").capitalize(), v[0]) for k, v in SM.SMART_MATERIALS.items()]


def _refresh(self, context):
    obj = context.active_object
    if obj is not None and store.get_scene(obj) is not None:
        store.refresh(obj, context)


def _owner(item):
    """(object, scene, layer index, mask index or None) of a mirrored item."""
    obj = item.id_data
    m = re.findall(r"\[(\d+)\]", item.path_from_id())
    li = int(m[0])
    mi = int(m[1]) if len(m) > 1 else None
    return obj, store.get_scene(obj), li, mi


def _push_layer(field):
    def update(self, context):
        if _SYNCING:
            return
        obj, sc, li, _ = _owner(self)
        if sc is None or li >= len(sc.layers):
            return
        lay = sc.layers[li]
        if field in ("name", "enabled", "opacity"):
            setattr(lay, field, getattr(self, field))
        elif field.startswith("use_") or field in ("albedo", "roughness", "specular"):
            ch = field.removeprefix("use_")
            if lay.kind != "fill":
                return
            if getattr(self, "use_" + ch):
                val = getattr(self, ch)
                v = [float(x) for x in C.rec709_to_acescg([list(val)])[0]] if ch == "albedo" else float(val)
                if field.startswith("use_") and ch in lay.channels:
                    pass  # turning on keeps a procedural source
                else:
                    lay.channels[ch] = {"value": v}
            else:
                lay.channels.pop(ch, None)
            sync_layer_summary(self, lay)
        elif field == "albedo_blend":
            lay.blend["albedo"] = self.albedo_blend
        store.refresh(obj, context)

    return update


def _push_mask(field):
    def update(self, context):
        if _SYNCING:
            return
        obj, sc, li, mi = _owner(self)
        if sc is None or li >= len(sc.layers) or mi >= len(sc.layers[li].masks):
            return
        mk = sc.layers[li].masks[mi]
        if field == "params":
            try:
                mk.params = json.loads(self.params or "{}")
            except json.JSONDecodeError:
                return
        else:
            setattr(mk, field, getattr(self, field))
        store.clear_cache(obj)
        store.refresh(obj, context)

    return update


class SplatPaintMask(bpy.types.PropertyGroup):
    kind: StringProperty(name="Kind")
    enabled: BoolProperty(name="Enabled", default=True, update=_push_mask("enabled"))
    op: EnumProperty(name="Combine", items=MASK_OPS, default="multiply", update=_push_mask("op"))
    lo: FloatProperty(name="Low", default=0.0, min=-1, max=2, update=_push_mask("lo"))
    hi: FloatProperty(name="High", default=1.0, min=-1, max=2, update=_push_mask("hi"))
    contrast: FloatProperty(name="Contrast", default=0.0, min=0, max=1, update=_push_mask("contrast"))
    invert: BoolProperty(name="Invert", default=False, update=_push_mask("invert"))
    opacity: FloatProperty(name="Opacity", default=1.0, min=0, max=1, update=_push_mask("opacity"))
    params: StringProperty(name="Parameters", description="Generator parameters as JSON", update=_push_mask("params"))


class SplatPaintLayer(bpy.types.PropertyGroup):
    name: StringProperty(name="Name", update=_push_layer("name"))
    kind: StringProperty(name="Kind")
    enabled: BoolProperty(name="Visible", default=True, update=_push_layer("enabled"))
    opacity: FloatProperty(name="Opacity", default=1.0, min=0, max=1, update=_push_layer("opacity"))
    use_albedo: BoolProperty(name="Albedo", update=_push_layer("use_albedo"))
    albedo: FloatVectorProperty(
        name="Albedo", subtype="COLOR", size=3, min=0, max=1, default=(0.5, 0.5, 0.5), update=_push_layer("albedo")
    )
    albedo_blend: EnumProperty(name="Blend", items=BLENDS, default="normal", update=_push_layer("albedo_blend"))
    use_roughness: BoolProperty(name="Roughness", update=_push_layer("use_roughness"))
    roughness: FloatProperty(name="Roughness", min=0, max=1, default=0.5, update=_push_layer("roughness"))
    use_specular: BoolProperty(name="Specular", update=_push_layer("use_specular"))
    specular: FloatProperty(name="Specular", min=0, max=1, default=0.5, update=_push_layer("specular"))
    summary: StringProperty(name="Sources")
    masks: CollectionProperty(type=SplatPaintMask)


class SplatPaintSettings(bpy.types.PropertyGroup):
    display: EnumProperty(name="Show", items=DISPLAY_ITEMS, default="LIT", update=_refresh)
    lighting: EnumProperty(
        name="Lighting",
        items=[(k, k.capitalize(), "") for k in ("studio", "sunset", "overcast", "flat")],
        default="studio",
        update=_refresh,
    )
    light_rotate: FloatProperty(name="Turn light", default=0.0, min=-360, max=360, update=_refresh)
    exposure: FloatProperty(name="Exposure", default=1.0, min=0.05, max=16, update=_refresh)
    cull_backfaces: BoolProperty(
        name="Hide back faces",
        default=True,
        description="Fade out splats facing away from the view, so thin parts never show their far side",
        update=_refresh,
    )
    pose_json: StringProperty(
        name="Pose", default='{"lowerarm01.L": [0, -90, 0]}', description="{joint: [x, y, z] degrees}; empty = rest"
    )
    model_spacing: FloatProperty(
        name="Surfel spacing",
        default=0.0,
        min=0.0,
        unit="LENGTH",
        description="0 = automatic (a 150th of the model's size)",
    )
    brush_mode: EnumProperty(name="Mode", items=BRUSH_MODES, default="COLOR")
    brush_channel: EnumProperty(name="Channel", items=CHANNELS, default="albedo")
    brush_color: FloatVectorProperty(name="Colour", subtype="COLOR", size=3, min=0, max=1, default=(0.6, 0.1, 0.08))
    brush_value: FloatProperty(name="Value", min=0, max=1, default=0.3)
    brush_radius: IntProperty(name="Radius", min=2, max=1000, default=40, subtype="PIXEL")
    brush_strength: FloatProperty(name="Strength", min=0, max=1, default=0.8)
    brush_hardness: FloatProperty(name="Hardness", min=0, max=1, default=0.5)
    stencil_image: PointerProperty(name="Image", type=bpy.types.Image)
    project_channel: EnumProperty(name="Into", items=CHANNELS, default="albedo")
    smart_material: EnumProperty(name="Smart material", items=_smart_items)
    mask_kind: EnumProperty(name="Mask", items=MASK_KINDS, default="curvature")
    edge_width: FloatProperty(name="Edge width", min=0.0005, max=0.5, default=0.01, unit="LENGTH")
    ao_distance: FloatProperty(
        name="AO distance",
        min=0.0,
        max=10,
        default=0.0,
        unit="LENGTH",
        description="Ray length; 0 = a fifth of the object's size",
    )
    ao_rays: IntProperty(name="AO rays", min=4, max=256, default=24)


# ---------------------------------------------------------------- sync engine -> UI
def sync_layer_summary(item, lay):
    if lay.kind == "paint":
        item.summary = "painted: " + (", ".join(lay.painted) or "nothing yet")
    else:
        parts = [f"{ch}: {next(iter(src))}" for ch, src in lay.channels.items()]
        item.summary = ", ".join(parts)


def sync_ui(obj):
    """Rebuild the object's layer mirror from its paint scene."""
    global _SYNCING
    sc = store.get_scene(obj)
    _SYNCING = True
    try:
        coll = obj.splatpaint_layers
        coll.clear()
        if sc is None:
            return
        for lay in sc.layers:
            it = coll.add()
            it.name, it.kind, it.enabled, it.opacity = lay.name, lay.kind, lay.enabled, float(lay.opacity)
            for ch in ("albedo", "roughness", "specular"):
                src = lay.channels.get(ch) if lay.kind == "fill" else None
                setattr(it, "use_" + ch, src is not None)
                if src is not None and "value" in src:
                    v = src["value"]
                    if ch == "albedo":
                        it.albedo = [min(max(x, 0.0), 1.0) for x in C.acescg_to_rec709([v])[0]]
                    else:
                        setattr(it, ch, float(v))
            it.albedo_blend = (
                lay.blend.get("albedo", "normal") if lay.blend.get("albedo", "normal") != "detail" else "normal"
            )
            sync_layer_summary(it, lay)
            for mk in lay.masks:
                m = it.masks.add()
                m.kind, m.enabled, m.op = mk.kind, mk.enabled, mk.op
                m.lo, m.hi, m.contrast, m.invert, m.opacity = mk.lo, mk.hi, mk.contrast, mk.invert, mk.opacity
                m.params = json.dumps(mk.params)
        obj.splatpaint_active = min(max(obj.splatpaint_active, 0), max(len(sc.layers) - 1, 0))
    finally:
        _SYNCING = False


class SplatPaintPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    splatchar_command: StringProperty(
        name="splatchar command",
        default="splatchar",
        description="The splatchar CLI (a Python environment with splatchar installed). Posing characters, "
        "painting field models and re-seeding after remodeling run through it",
    )

    def draw(self, context):
        self.layout.prop(self, "splatchar_command")


CLASSES = (SplatPaintMask, SplatPaintLayer, SplatPaintSettings, SplatPaintPreferences)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.splatpaint = PointerProperty(type=SplatPaintSettings)
    bpy.types.Object.splatpaint_layers = CollectionProperty(type=SplatPaintLayer)
    bpy.types.Object.splatpaint_active = IntProperty(name="Active layer", default=0, update=_refresh)


def unregister():
    del bpy.types.Object.splatpaint_active
    del bpy.types.Object.splatpaint_layers
    del bpy.types.Scene.splatpaint
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
