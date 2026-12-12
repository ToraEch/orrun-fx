# SPDX-License-Identifier: GPL-3.0-or-later
"""The brush: a modal operator in the 3D view (Python add-ons cannot add Sculpt Mode
brushes, so this is how custom brushes work in Blender).

Left mouse paints, [ and ] change the radius, Ctrl+Z undoes a stroke, the middle
mouse and wheel navigate, Esc or right mouse finishes. The dab itself is
``apply_dab``, a plain function so it can be tested without a viewport.
"""

from __future__ import annotations

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import ops, props, store
from .engine import brush as BR
from .engine import colors as C


def apply_dab(obj, sc, cam: BR.ViewCam, visible: np.ndarray, px, settings, layer_index: int, stencil=None) -> int:
    """One dab at region pixel px (bottom-left origin). Returns the splats touched."""
    idx, w = BR.brush_weights(
        sc, cam, px, settings.brush_radius, settings.brush_strength, settings.brush_hardness, visible=visible
    )
    if len(idx) == 0:
        return 0
    lay = sc.layers[layer_index]
    mode = settings.brush_mode
    if mode in ("MASK_REVEAL", "MASK_HIDE"):
        BR.paint_mask_dab(lay.paint_mask(), len(sc), idx, w, erase=mode == "MASK_HIDE")
    elif mode == "ERASE":
        BR.paint_dab(lay, sc, settings.brush_channel, 0.0, idx, w, erase=True)
    elif mode == "STENCIL":
        if stencil is None:
            return 0
        rgb, alpha = stencil
        vals = BR.stencil_values(sc, cam, rgb, idx)
        a = BR.stencil_values(sc, cam, alpha[..., None], idx)[:, 0]
        BR.paint_dab(lay, sc, "albedo", vals, idx, w * a)
    elif mode == "COLOR":
        BR.paint_dab(lay, sc, "albedo", C.rec709_to_acescg(list(settings.brush_color)), idx, w)
    else:  # VALUE
        ch = settings.brush_channel if settings.brush_channel != "albedo" else "roughness"
        BR.paint_dab(lay, sc, ch, float(settings.brush_value), idx, w)
    return int(len(idx))


def _draw_circle(op, context):
    st = context.scene.splatpaint
    x, y = op.mouse
    r = st.brush_radius
    a = np.linspace(0, 2 * np.pi, 48)
    pts = [(x + r * np.cos(t), y + r * np.sin(t)) for t in a]
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINE_LOOP", {"pos": pts})
    gpu.state.blend_set("ALPHA")
    shader.uniform_float("color", (1.0, 1.0, 1.0, 0.8))
    batch.draw(shader)
    gpu.state.blend_set("NONE")


class SPLATPAINT_OT_paint(bpy.types.Operator):
    """Paint on the splats with the brush settings (LMB paint, [ ] radius, Ctrl+Z undo, Esc finish)"""

    bl_idname = "splatpaint.paint"
    bl_label = "Paint Splats"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D" and ops._active(context) is not None

    def invoke(self, context, event):
        obj = ops._active(context)
        self.sc = store.get_scene(obj, create=True)
        self.obj = obj
        self.mouse = (event.mouse_region_x, event.mouse_region_y)
        self.stroking = False
        self.last = None
        self.stencil = None
        st = context.scene.splatpaint
        if st.brush_mode == "STENCIL":
            if st.stencil_image is None:
                self.report({"WARNING"}, "choose a stencil image first")
                return {"CANCELLED"}
            self.stencil = ops.image_array(st.stencil_image, "albedo")
        try:
            self.layer = ops.paint_layer_for(self.sc, obj, st.brush_mode)
        except ValueError as e:
            self.report({"WARNING"}, str(e))
            return {"CANCELLED"}
        props.sync_ui(obj)
        self._handle = bpy.types.SpaceView3D.draw_handler_add(_draw_circle, (self, context), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set("LMB paint · [ ] radius · Ctrl+Z undo stroke · Esc/RMB finish")
        return {"RUNNING_MODAL"}

    def _finish(self, context):
        bpy.types.SpaceView3D.draw_handler_remove(self._handle, "WINDOW")
        context.workspace.status_text_set(None)
        context.area.tag_redraw()

    def _dab_to(self, context, p):
        st = context.scene.splatpaint
        step = max(st.brush_radius / 4, 1.0)
        a = np.asarray(self.last if self.last is not None else p, np.float64)
        b = np.asarray(p, np.float64)
        k = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1) if self.last is not None else 1
        for i in range(1, k + 1):
            q = a + (b - a) * (i / k)
            apply_dab(self.obj, self.sc, self.cam, self.vis, q, st, self.layer, self.stencil)
        self.last = p
        store.refresh(self.obj, context)

    def modal(self, context, event):
        context.area.tag_redraw()
        st = context.scene.splatpaint
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if event.type == "MOUSEMOVE":
            self.mouse = (event.mouse_region_x, event.mouse_region_y)
            if self.stroking:
                self._dab_to(context, self.mouse)
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                self.cam = ops.view_cam(context, self.obj)
                self.vis = BR.visible_splats(self.sc, self.cam)
                store.push_undo(self.obj, self.layer)
                self.stroking, self.last = True, None
                self._dab_to(context, self.mouse)
            elif event.value == "RELEASE":
                self.stroking = False
                props.sync_ui(self.obj)
            return {"RUNNING_MODAL"}
        if event.type == "LEFT_BRACKET" and event.value == "PRESS":
            st.brush_radius = max(int(st.brush_radius / 1.2), 2)
            return {"RUNNING_MODAL"}
        if event.type == "RIGHT_BRACKET" and event.value == "PRESS":
            st.brush_radius = int(st.brush_radius * 1.2) + 1
            return {"RUNNING_MODAL"}
        if event.type == "Z" and event.ctrl and event.value == "PRESS":
            if store.pop_undo(self.obj):
                store.refresh(self.obj, context)
            return {"RUNNING_MODAL"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._finish(context)
            props.sync_ui(self.obj)
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


CLASSES = (SPLATPAINT_OT_paint,)
