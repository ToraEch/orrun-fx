# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators (``bpy.ops.splatpaint.*``). An agent can call these through a Blender
MCP server exactly as an artist clicks them."""

from __future__ import annotations

import os

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import props, store
from .engine import bake as B
from .engine import brush as BR
from .engine import colors as C
from .engine import demo as D
from .engine import layers as L
from .engine import scene as S
from .engine import smart as SM


def _active(context):
    obj = context.active_object
    return obj if store.has_splats(obj) else None


class _NeedsScene:
    @classmethod
    def poll(cls, context):
        obj = _active(context)
        return obj is not None and store.get_scene(obj) is not None


def _after_edit(obj, context, clear=False):
    if clear:
        store.clear_cache(obj)
    props.sync_ui(obj)
    store.refresh(obj, context)


# ---------------------------------------------------------------- objects and files
class SPLATPAINT_OT_make_paintable(bpy.types.Operator):
    """Start painting the active splat point cloud (reads its colour, scale and rotation)"""

    bl_idname = "splatpaint.make_paintable"
    bl_label = "Make Paintable"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return _active(context) is not None

    def execute(self, context):
        obj = _active(context)
        store.get_scene(obj, create=True)
        _after_edit(obj, context)
        return {"FINISHED"}


class SPLATPAINT_OT_open(bpy.types.Operator, ImportHelper):
    """Open a splat paint project (.splatpaint.npz) or a 3DGS .ply as a paintable splat object"""

    bl_idname = "splatpaint.open"
    bl_label = "Open Splats"
    bl_options = {"REGISTER"}
    filter_glob: StringProperty(default="*.npz;*.ply", options={"HIDDEN"})

    def execute(self, context):
        path = self.filepath
        if path.lower().endswith(".ply"):
            sc = S.PaintScene.from_ply(path)
        else:
            sc = S.PaintScene.load(path)
        name = sc.meta.get("name") or os.path.basename(path).split(".")[0]
        obj = store.build_object(sc, name)
        if path.lower().endswith(".npz"):
            obj[store.PROJECT_KEY] = path
        _select(context, obj)
        _after_edit(obj, context)
        self.report({"INFO"}, f"{len(sc)} splats")
        return {"FINISHED"}


def _select(context, obj):
    for o in context.view_layer.objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


class SPLATPAINT_OT_add_demo_prop(bpy.types.Operator):
    """Add a blocky gun-like prop made of surfels, to try smart materials on"""

    bl_idname = "splatpaint.add_demo_prop"
    bl_label = "Add Demo Prop"
    bl_options = {"REGISTER"}
    spacing: bpy.props.FloatProperty(name="Spacing", default=0.002, min=0.0005, max=0.02, unit="LENGTH")

    def execute(self, context):
        sc = D.demo_prop(self.spacing)
        obj = store.build_object(sc, "DemoProp")
        _select(context, obj)
        _after_edit(obj, context)
        return {"FINISHED"}


class SPLATPAINT_OT_save(_NeedsScene, bpy.types.Operator, ExportHelper):
    """Save the paint project (base material, bakes, layers and paint)"""

    bl_idname = "splatpaint.save"
    bl_label = "Save Paint Project"
    filename_ext = ".npz"
    filter_glob: StringProperty(default="*.npz", options={"HIDDEN"})

    def invoke(self, context, event):
        obj = _active(context)
        self.filepath = bpy.path.abspath(obj.get(store.PROJECT_KEY, "")) or f"{obj.name}.splatpaint.npz"
        return super().invoke(context, event)

    def execute(self, context):
        store.save(_active(context), self.filepath)
        return {"FINISHED"}


class SPLATPAINT_OT_export_ply(_NeedsScene, bpy.types.Operator, ExportHelper):
    """Export the painted splats as a 3DGS PLY (albedo as colour, plus roughness, specular, normal)"""

    bl_idname = "splatpaint.export_ply"
    bl_label = "Export PLY"
    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply", options={"HIDDEN"})

    def execute(self, context):
        obj = _active(context)
        sc = store.get_scene(obj)
        sc.to_ply(self.filepath, L.evaluate(sc, cache=store.cache(obj)))
        return {"FINISHED"}


# ---------------------------------------------------------------- bakes
class SPLATPAINT_OT_bake(_NeedsScene, bpy.types.Operator):
    """Bake curvature and ambient occlusion from the splats"""

    bl_idname = "splatpaint.bake"
    bl_label = "Bake"
    bl_options = {"REGISTER"}
    curvature: BoolProperty(name="Curvature", default=True)
    ao: BoolProperty(name="Ambient occlusion", default=True)

    def execute(self, context):
        obj = _active(context)
        sc = store.get_scene(obj)
        st = context.scene.splatpaint
        if self.curvature:
            sc.bakes["curvature"] = B.bake_curvature(
                sc.positions, sc.normals, sc.opacity, edge_width=st.edge_width, radius=sc.radius
            )
        if self.ao:
            sc.bakes["ao"] = B.bake_ao(
                sc.positions, sc.normals, radius=sc.radius, distance=st.ao_distance or None, rays=st.ao_rays
            )
        _after_edit(obj, context, clear=True)
        return {"FINISHED"}


# ---------------------------------------------------------------- layers
class SPLATPAINT_OT_layer_add(_NeedsScene, bpy.types.Operator):
    """Add a layer above the active one"""

    bl_idname = "splatpaint.layer_add"
    bl_label = "Add Layer"
    bl_options = {"REGISTER"}
    kind: EnumProperty(items=[("fill", "Fill", "Constant or procedural channels"), ("paint", "Paint", "Brush strokes")])

    def execute(self, context):
        obj = _active(context)
        sc = store.get_scene(obj)
        if self.kind == "fill":
            lay = L.Layer("Fill", "fill", channels={"albedo": {"value": [0.5, 0.5, 0.5]}})
        else:
            lay = L.Layer("Paint", "paint")
        at = min(obj.splatpaint_active + 1, len(sc.layers)) if sc.layers else 0
        sc.layers.insert(at, lay)
        obj.splatpaint_active = at
        _after_edit(obj, context)
        return {"FINISHED"}


class SPLATPAINT_OT_layer_remove(_NeedsScene, bpy.types.Operator):
    """Delete the active layer"""

    bl_idname = "splatpaint.layer_remove"
    bl_label = "Remove Layer"
    bl_options = {"REGISTER"}

    def execute(self, context):
        obj = _active(context)
        sc = store.get_scene(obj)
        if sc.layers:
            sc.layers.pop(obj.splatpaint_active)
            obj.splatpaint_active = max(obj.splatpaint_active - 1, 0)
        _after_edit(obj, context)
        return {"FINISHED"}


class SPLATPAINT_OT_layer_move(_NeedsScene, bpy.types.Operator):
    """Move the active layer up or down the stack"""

    bl_idname = "splatpaint.layer_move"
    bl_label = "Move Layer"
    bl_options = {"REGISTER"}
    direction: EnumProperty(items=[("UP", "Up", ""), ("DOWN", "Down", "")])

    def execute(self, context):
        obj = _active(context)
        sc = store.get_scene(obj)
        i = obj.splatpaint_active
        j = i + (1 if self.direction == "UP" else -1)
        if 0 <= i < len(sc.layers) and 0 <= j < len(sc.layers):
            sc.layers[i], sc.layers[j] = sc.layers[j], sc.layers[i]
            obj.splatpaint_active = j
        _after_edit(obj, context)
        return {"FINISHED"}


class SPLATPAINT_OT_smart_material(_NeedsScene, bpy.types.Operator):
    """Add a smart material's layers on top of the stack"""

    bl_idname = "splatpaint.smart_material"
    bl_label = "Add Smart Material"
    bl_options = {"REGISTER"}
    name: StringProperty(name="Smart material", description="Built-in name or a .json path; empty = the panel's choice")

    def execute(self, context):
        obj = _active(context)
        sc = store.get_scene(obj)
        new = SM.smart_material_layers(self.name or context.scene.splatpaint.smart_material)
        sc.layers.extend(new)
        obj.splatpaint_active = len(sc.layers) - 1
        _after_edit(obj, context)
        return {"FINISHED"}


class SPLATPAINT_OT_save_smart_material(_NeedsScene, bpy.types.Operator, ExportHelper):
    """Save the fill layers and their generator masks as a reusable smart material"""

    bl_idname = "splatpaint.save_smart_material"
    bl_label = "Save Smart Material"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        SM.save_smart_material(store.get_scene(_active(context)).layers, self.filepath)
        return {"FINISHED"}


class SPLATPAINT_OT_mask_add(_NeedsScene, bpy.types.Operator):
    """Add a mask to the active layer"""

    bl_idname = "splatpaint.mask_add"
    bl_label = "Add Mask"
    bl_options = {"REGISTER"}
    kind: StringProperty(name="Kind", description="Empty = the panel's choice")

    def execute(self, context):
        obj = _active(context)
        sc = store.get_scene(obj)
        if not sc.layers:
            return {"CANCELLED"}
        kind = self.kind or context.scene.splatpaint.mask_kind
        defaults = {
            "noise": {"scale": 0.02, "octaves": 4, "seed": 0},
            "curvature": {"side": "convex"},
            "facing": {"direction": [0, 0, 1], "power": 2.0},
            "height": {"axis": [0, 0, 1]},
            "region": {"center": list(map(float, sc.positions.mean(0))), "radius": 0.05, "falloff": 0.01},
            "constant": {"value": 1.0},
            "bake": {"name": "ao"},
            "part": {"parts": list(sc.meta.get("parts", []))[:1]},
        }
        sc.layers[obj.splatpaint_active].masks.append(L.Mask(kind, defaults.get(kind, {})))
        _after_edit(obj, context)
        return {"FINISHED"}


class SPLATPAINT_OT_mask_remove(_NeedsScene, bpy.types.Operator):
    """Remove a mask from the active layer"""

    bl_idname = "splatpaint.mask_remove"
    bl_label = "Remove Mask"
    bl_options = {"REGISTER"}
    index: IntProperty()

    def execute(self, context):
        obj = _active(context)
        sc = store.get_scene(obj)
        masks = sc.layers[obj.splatpaint_active].masks
        if 0 <= self.index < len(masks):
            masks.pop(self.index)
        _after_edit(obj, context)
        return {"FINISHED"}


class SPLATPAINT_OT_resync(_NeedsScene, bpy.types.Operator):
    """Rebuild the layer panel from the paint project (after Blender undo, for example)"""

    bl_idname = "splatpaint.resync"
    bl_label = "Resync"

    def execute(self, context):
        _after_edit(_active(context), context, clear=True)
        return {"FINISHED"}


class SPLATPAINT_OT_undo_stroke(_NeedsScene, bpy.types.Operator):
    """Undo the last brush stroke"""

    bl_idname = "splatpaint.undo_stroke"
    bl_label = "Undo Stroke"

    def execute(self, context):
        obj = _active(context)
        if not store.pop_undo(obj):
            return {"CANCELLED"}
        _after_edit(obj, context)
        return {"FINISHED"}


# ---------------------------------------------------------------- views and images
def view_cam(context, obj) -> BR.ViewCam:
    """The 3D view under the cursor as an engine camera, in the object's local space."""
    region, rv3d = context.region, context.region_data
    M = np.array(obj.matrix_world, np.float64)
    Minv = np.linalg.inv(M)
    clip = np.array(rv3d.perspective_matrix, np.float64) @ M
    vinv = np.array(rv3d.view_matrix.inverted(), np.float64)
    origin = (Minv @ np.append(vinv[:3, 3], 1.0))[:3]
    fwd = Minv[:3, :3] @ -vinv[:3, 2]
    return BR.ViewCam(clip, region.width, region.height, origin, fwd, ortho=not rv3d.is_perspective)


def image_array(img, channel: str = "albedo") -> tuple[np.ndarray, np.ndarray]:
    """(values (H, W, 3), alpha (H, W)) with row 0 at the top. Albedo becomes linear ACEScg."""
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = np.flipud(px.reshape(h, w, 4)).astype(np.float64)
    rgb, alpha = px[..., :3], px[..., 3]
    if channel == "albedo":
        cs = img.colorspace_settings.name.lower()
        if "srgb" in cs and not img.is_float:
            rgb = C.srgb_to_acescg(rgb)
        elif "acescg" in cs:
            pass
        else:
            rgb = C.rec709_to_acescg(rgb)
    return rgb, alpha


def paint_layer_for(sc, obj, mode: str) -> int:
    """Index of the layer a brush mode writes to, adding a paint layer when needed."""
    i = obj.splatpaint_active
    if mode.startswith("MASK"):
        if not sc.layers:
            raise ValueError("add a layer to mask first")
        return i
    if sc.layers and 0 <= i < len(sc.layers) and sc.layers[i].kind == "paint":
        return i
    at = min(i + 1, len(sc.layers)) if sc.layers else 0
    sc.layers.insert(at, L.Layer("Paint", "paint"))
    obj.splatpaint_active = at
    return at


class SPLATPAINT_OT_project_image(_NeedsScene, bpy.types.Operator):
    """Project the chosen image through the current view onto the visible splats (concept painting)"""

    bl_idname = "splatpaint.project_image"
    bl_label = "Project From View"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.region_data is not None and context.scene.splatpaint.stencil_image

    def execute(self, context):
        obj = _active(context)
        sc = store.get_scene(obj)
        st = context.scene.splatpaint
        rgb, alpha = image_array(st.stencil_image, st.project_channel)
        cam = view_cam(context, obj)
        # fit the image to the viewport's aspect by sampling over the whole region
        name = "Projected"
        lay = next((x for x in reversed(sc.layers) if x.kind == "paint" and x.name == name), None)
        if lay is None:
            lay = L.Layer(name, "paint")
            sc.layers.append(lay)
        n = BR.project_image(sc, cam, rgb, lay, st.project_channel, alpha=alpha)
        obj.splatpaint_active = sc.layers.index(lay)
        _after_edit(obj, context)
        self.report({"INFO"}, f"projected onto {n} splats")
        return {"FINISHED"}


# ---------------------------------------------------------------- through the splatchar sidecar
def _project_path(obj) -> str:
    path = obj.get(store.PROJECT_KEY, "")
    if not path:
        path = os.path.join(bpy.app.tempdir or "/tmp", f"{bpy.path.clean_name(obj.name)}.splatpaint.npz")
    return store.save(obj, path) and bpy.path.abspath(obj[store.PROJECT_KEY])


def _reload(obj, context, rebuild: bool = False):
    sc = S.PaintScene.load(bpy.path.abspath(obj[store.PROJECT_KEY]))
    if rebuild:
        store.rebuild_geometry(obj, sc)
    else:
        store.set_scene(obj, sc)
    _after_edit(obj, context, clear=True)
    return sc


class SPLATPAINT_OT_pose(_NeedsScene, bpy.types.Operator):
    """Pose the character (flesh solver for field-riding skin) and paint it in that pose; strokes
    still land on the rest-pose splats. Runs splatchar paint_pose; empty pose = back to rest"""

    bl_idname = "splatpaint.pose"
    bl_label = "Pose Character"
    bl_options = {"REGISTER"}
    pose: StringProperty(name="Pose", description="JSON {joint: [x, y, z] degrees}; empty = the panel's")
    rest: BoolProperty(name="Back to rest", default=False)

    def execute(self, context):
        from . import sidecar

        obj = _active(context)
        path = _project_path(obj)
        pose = "" if self.rest else (self.pose or context.scene.splatpaint.pose_json)
        try:
            r = sidecar.run("paint_pose", project=path, pose=pose)
        except sidecar.SidecarError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        _reload(obj, context)
        self.report({"INFO"}, "posed" if r.get("posed") else "rest pose")
        return {"FINISHED"}


class SPLATPAINT_OT_open_model(bpy.types.Operator, ImportHelper):
    """Paint a field model (.splatmodel.json): seeds surfels on the exact surface, with exact
    curvature and a part mask per shape. Runs splatchar paint_new"""

    bl_idname = "splatpaint.open_model"
    bl_label = "Paint Field Model"
    bl_options = {"REGISTER"}
    filter_glob: StringProperty(default="*.splatmodel.json", options={"HIDDEN"})

    def execute(self, context):
        from . import sidecar

        src = self.filepath
        out = src.removesuffix(".splatmodel.json") + ".splatpaint.npz"
        try:
            sidecar.run("paint_new", source=src, out=out, spacing=context.scene.splatpaint.model_spacing)
        except sidecar.SidecarError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        sc = S.PaintScene.load(out)
        obj = store.build_object(sc, sc.meta.get("name") or "FieldModel")
        obj[store.PROJECT_KEY] = out
        _select(context, obj)
        _after_edit(obj, context)
        self.report({"INFO"}, f"{len(sc)} surfels, parts: {', '.join(sc.meta.get('parts', []))}")
        return {"FINISHED"}


class SPLATPAINT_OT_remodel(_NeedsScene, bpy.types.Operator):
    """The field model changed: re-seed its surfels and carry the paint over (strokes follow the
    nearest surface). Runs splatchar paint_remodel"""

    bl_idname = "splatpaint.remodel"
    bl_label = "Update From Model"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        obj = _active(context)
        sc = store.get_scene(obj) if obj else None
        return sc is not None and sc.meta.get("kind") == "model"

    def execute(self, context):
        from . import sidecar

        obj = _active(context)
        path = _project_path(obj)
        try:
            r = sidecar.run("paint_remodel", project=path)
        except sidecar.SidecarError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        _reload(obj, context, rebuild=True)
        self.report({"INFO"}, f"{r['splats']} surfels; paint carried to {r['carried']}, {r['new_unpainted']} new")
        return {"FINISHED"}


CLASSES = (
    SPLATPAINT_OT_pose,
    SPLATPAINT_OT_open_model,
    SPLATPAINT_OT_remodel,
    SPLATPAINT_OT_make_paintable,
    SPLATPAINT_OT_open,
    SPLATPAINT_OT_add_demo_prop,
    SPLATPAINT_OT_save,
    SPLATPAINT_OT_export_ply,
    SPLATPAINT_OT_bake,
    SPLATPAINT_OT_layer_add,
    SPLATPAINT_OT_layer_remove,
    SPLATPAINT_OT_layer_move,
    SPLATPAINT_OT_smart_material,
    SPLATPAINT_OT_save_smart_material,
    SPLATPAINT_OT_mask_add,
    SPLATPAINT_OT_mask_remove,
    SPLATPAINT_OT_resync,
    SPLATPAINT_OT_undo_stroke,
    SPLATPAINT_OT_project_image,
)
