# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar panels in the 3D view, tab "Splat Paint"."""

from __future__ import annotations

import bpy

from . import store


def _obj(context):
    obj = context.active_object
    return obj if store.has_splats(obj) else None


def _painting(context):
    obj = _obj(context)
    return obj is not None and store.get_scene(obj) is not None


class SPLATPAINT_UL_layers(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "enabled", text="", icon="HIDE_OFF" if item.enabled else "HIDE_ON", emboss=False)
        row.label(text="", icon="BRUSH_DATA" if item.kind == "paint" else "NODE_TEXTURE")
        row.prop(item, "name", text="", emboss=False)
        row.prop(item, "opacity", text="", slider=True)

    def filter_items(self, context, data, propname):
        # top of the stack first, as in Substance and Photoshop
        items = getattr(data, propname)
        return [self.bitflag_filter_item] * len(items), list(reversed(range(len(items))))


class _Panel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Splat Paint"


class SPLATPAINT_PT_main(_Panel, bpy.types.Panel):
    bl_label = "Splat Paint"

    def draw(self, context):
        layout = self.layout
        st = context.scene.splatpaint
        obj = _obj(context)
        row = layout.row(align=True)
        row.operator("splatpaint.open", icon="FILE_FOLDER")
        row.operator("splatpaint.open_model", text="Field Model", icon="MOD_REMESH")
        row.operator("splatpaint.add_demo_prop", text="Demo", icon="MESH_CUBE")
        if obj is None:
            layout.label(text="Select a splat point cloud", icon="INFO")
            return
        if store.get_scene(obj) is None:
            layout.operator("splatpaint.make_paintable", icon="BRUSH_DATA")
            return
        layout.label(text=f"{len(obj.data.points):,} splats", icon="POINTCLOUD_DATA")
        layout.prop(st, "display")
        if st.display == "LIT":
            row = layout.row(align=True)
            row.prop(st, "lighting", text="")
            row.prop(st, "light_rotate", text="Turn")
            layout.prop(st, "exposure")
        layout.prop(st, "cull_backfaces")
        row = layout.row(align=True)
        row.operator("splatpaint.save", icon="FILE_TICK")
        row.operator("splatpaint.export_ply", icon="EXPORT")
        layout.operator("splatpaint.resync", icon="FILE_REFRESH")


class SPLATPAINT_PT_layers(_Panel, bpy.types.Panel):
    bl_label = "Layers"
    bl_parent_id = "SPLATPAINT_PT_main"

    @classmethod
    def poll(cls, context):
        return _painting(context)

    def draw(self, context):
        layout = self.layout
        obj = _obj(context)
        st = context.scene.splatpaint
        row = layout.row()
        row.template_list("SPLATPAINT_UL_layers", "", obj, "splatpaint_layers", obj, "splatpaint_active", rows=6)
        col = row.column(align=True)
        col.operator("splatpaint.layer_add", text="", icon="NODE_TEXTURE").kind = "fill"
        col.operator("splatpaint.layer_add", text="", icon="BRUSH_DATA").kind = "paint"
        col.operator("splatpaint.layer_remove", text="", icon="REMOVE")
        col.separator()
        col.operator("splatpaint.layer_move", text="", icon="TRIA_UP").direction = "UP"
        col.operator("splatpaint.layer_move", text="", icon="TRIA_DOWN").direction = "DOWN"
        row = layout.row(align=True)
        row.prop(st, "smart_material", text="")
        row.operator("splatpaint.smart_material", text="Add", icon="MATERIAL").name = ""
        layout.operator("splatpaint.save_smart_material", icon="FILE_NEW")


class SPLATPAINT_PT_layer(_Panel, bpy.types.Panel):
    bl_label = "Active Layer"
    bl_parent_id = "SPLATPAINT_PT_main"

    @classmethod
    def poll(cls, context):
        obj = _obj(context)
        return _painting(context) and 0 <= obj.splatpaint_active < len(obj.splatpaint_layers)

    def draw(self, context):
        layout = self.layout
        obj = _obj(context)
        st = context.scene.splatpaint
        it = obj.splatpaint_layers[obj.splatpaint_active]
        layout.label(text=it.summary or "empty", icon="INFO")
        if it.kind == "fill":
            col = layout.column(align=True)
            for ch in ("albedo", "roughness", "specular"):
                row = col.row(align=True)
                row.prop(it, "use_" + ch, text="")
                sub = row.row(align=True)
                sub.active = getattr(it, "use_" + ch)
                sub.prop(it, ch)
            layout.prop(it, "albedo_blend")
            layout.label(text="Editing a value replaces a procedural source", icon="QUESTION")
        box = layout.box()
        row = box.row(align=True)
        row.label(text="Masks")
        row.prop(st, "mask_kind", text="")
        row.operator("splatpaint.mask_add", text="", icon="ADD").kind = ""
        for i, m in enumerate(it.masks):
            mb = box.box()
            row = mb.row(align=True)
            row.prop(m, "enabled", text="")
            row.label(text=m.kind.capitalize())
            row.prop(m, "op", text="")
            row.prop(m, "invert", text="", icon="ARROW_LEFTRIGHT")
            row.operator("splatpaint.mask_remove", text="", icon="X").index = i
            row = mb.row(align=True)
            row.prop(m, "lo")
            row.prop(m, "hi")
            row = mb.row(align=True)
            row.prop(m, "contrast", slider=True)
            row.prop(m, "opacity", slider=True)
            if m.kind != "paint":
                mb.prop(m, "params", text="")


class SPLATPAINT_PT_brush(_Panel, bpy.types.Panel):
    bl_label = "Brush"
    bl_parent_id = "SPLATPAINT_PT_main"

    @classmethod
    def poll(cls, context):
        return _obj(context) is not None

    def draw(self, context):
        layout = self.layout
        st = context.scene.splatpaint
        layout.prop(st, "brush_mode")
        if st.brush_mode == "COLOR":
            layout.prop(st, "brush_color")
        elif st.brush_mode in ("VALUE", "ERASE"):
            layout.prop(st, "brush_channel")
            if st.brush_mode == "VALUE":
                layout.prop(st, "brush_value", slider=True)
        elif st.brush_mode == "STENCIL":
            layout.template_ID(st, "stencil_image", open="image.open")
        col = layout.column(align=True)
        col.prop(st, "brush_radius")
        col.prop(st, "brush_strength", slider=True)
        col.prop(st, "brush_hardness", slider=True)
        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("splatpaint.paint", icon="BRUSH_DATA")
        row.operator("splatpaint.undo_stroke", text="", icon="LOOP_BACK")


class SPLATPAINT_PT_bake(_Panel, bpy.types.Panel):
    bl_label = "Bake"
    bl_parent_id = "SPLATPAINT_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _painting(context)

    def draw(self, context):
        layout = self.layout
        st = context.scene.splatpaint
        sc = store.get_scene(_obj(context))
        layout.label(text="Baked: " + (", ".join(sorted(sc.bakes)) or "nothing"))
        layout.prop(st, "edge_width")
        row = layout.row(align=True)
        row.prop(st, "ao_distance")
        row.prop(st, "ao_rays")
        layout.operator("splatpaint.bake", icon="RENDER_STILL")


class SPLATPAINT_PT_pose(_Panel, bpy.types.Panel):
    bl_label = "Pose"
    bl_parent_id = "SPLATPAINT_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        sc = store.get_scene(_obj(context)) if _obj(context) else None
        return sc is not None and sc.meta.get("kind") == "package"

    def draw(self, context):
        layout = self.layout
        st = context.scene.splatpaint
        sc = store.get_scene(_obj(context))
        layout.label(text="Posed: " + (str(sc.meta.get("pose")) if sc.is_posed else "rest"))
        layout.prop(st, "pose_json", text="")
        row = layout.row(align=True)
        row.operator("splatpaint.pose", icon="ARMATURE_DATA").rest = False
        row.operator("splatpaint.pose", text="Rest", icon="LOOP_BACK").rest = True
        layout.label(text="Strokes land on the rest-pose skin", icon="INFO")


class SPLATPAINT_PT_model(_Panel, bpy.types.Panel):
    bl_label = "Field Model"
    bl_parent_id = "SPLATPAINT_PT_main"

    @classmethod
    def poll(cls, context):
        sc = store.get_scene(_obj(context)) if _obj(context) else None
        return sc is not None and sc.meta.get("kind") == "model"

    def draw(self, context):
        layout = self.layout
        st = context.scene.splatpaint
        sc = store.get_scene(_obj(context))
        layout.label(text="Parts: " + ", ".join(sc.meta.get("parts", [])))
        layout.prop(st, "model_spacing")
        layout.operator("splatpaint.remodel", icon="FILE_REFRESH")
        layout.label(text="Add a Part mask to paint one shape", icon="INFO")


class SPLATPAINT_PT_project(_Panel, bpy.types.Panel):
    bl_label = "Project Image"
    bl_parent_id = "SPLATPAINT_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _painting(context)

    def draw(self, context):
        layout = self.layout
        st = context.scene.splatpaint
        layout.template_ID(st, "stencil_image", open="image.open")
        layout.prop(st, "project_channel")
        layout.operator("splatpaint.project_image", icon="IMAGE_PLANE")
        layout.label(text="Projects through the current view onto visible splats")


CLASSES = (
    SPLATPAINT_UL_layers,
    SPLATPAINT_PT_main,
    SPLATPAINT_PT_layers,
    SPLATPAINT_PT_layer,
    SPLATPAINT_PT_brush,
    SPLATPAINT_PT_bake,
    SPLATPAINT_PT_pose,
    SPLATPAINT_PT_model,
    SPLATPAINT_PT_project,
)
