# SPDX-License-Identifier: GPL-3.0-or-later
"""Splat Painter: Substance-style layered PBR painting straight onto Gaussian splats.

Splats have no UVs, so paint goes into per-splat channels (albedo, roughness,
specular, normal) through fill and paint layers, mask stacks with curvature, AO,
noise and direction generators, smart materials, a screen-space brush, a stencil
and project-from-view. Works on Blender 5.3's native splat point clouds, on 3DGS
PLY files and on splatchar character paint projects. See docs/painter.md.
"""

bl_info = {
    "name": "Splat Painter",
    "author": "splatchar project",
    "version": (0, 1, 0),
    "blender": (5, 3, 0),
    "location": "3D View > Sidebar > Splat Paint",
    "description": "Layered PBR painting on Gaussian splats, no UVs",
    "category": "Paint",
}

import bpy  # noqa: E402
from bpy.app.handlers import persistent  # noqa: E402

from . import ops, paint_tool, props, store, ui  # noqa: E402


@persistent
def _save_pre(*_):
    for obj, _sc in list(store.all_scenes()):
        store.save(obj)


@persistent
def _load_post(*_):
    store.forget_all()


@persistent
def _render_pre(scene, *_):
    """Renders see the paint from the render camera: lit toward it, back faces culled for it."""
    if not store.needs_view(scene.splatpaint):
        return
    view = store.camera_view(scene)
    for obj, _sc in list(store.all_scenes()):
        store.refresh(obj, view_world=view)


_LAST = {"view": None}


def _view_tick():
    """Follow the viewport: re-shade (Lit) and re-cull when the view moves."""
    try:
        st = bpy.context.scene.splatpaint
    except AttributeError:
        return 0.5
    if not store.needs_view(st):
        return 0.5
    view = store.viewport_view()
    if view is None:
        return 0.5
    key = tuple(round(float(x), 4) for x in (*view[0], *view[1])) + (view[2],)
    if key != _LAST["view"]:
        _LAST["view"] = key
        for obj, _sc in list(store.all_scenes()):
            store.refresh(obj, view_world=view)
    return 0.2


def register():
    props.register()
    for c in ops.CLASSES + paint_tool.CLASSES + ui.CLASSES:
        bpy.utils.register_class(c)
    bpy.app.handlers.save_pre.append(_save_pre)
    bpy.app.handlers.load_post.append(_load_post)
    bpy.app.handlers.render_pre.append(_render_pre)
    if not bpy.app.background:
        bpy.app.timers.register(_view_tick, first_interval=0.5, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_view_tick):
        bpy.app.timers.unregister(_view_tick)
    for h, f in (
        (bpy.app.handlers.save_pre, _save_pre),
        (bpy.app.handlers.load_post, _load_post),
        (bpy.app.handlers.render_pre, _render_pre),
    ):
        if f in h:
            h.remove(f)
    for c in reversed(ops.CLASSES + paint_tool.CLASSES + ui.CLASSES):
        bpy.utils.unregister_class(c)
    props.unregister()
    store.forget_all()
