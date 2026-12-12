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


def register():
    props.register()
    for c in ops.CLASSES + paint_tool.CLASSES + ui.CLASSES:
        bpy.utils.register_class(c)
    bpy.app.handlers.save_pre.append(_save_pre)
    bpy.app.handlers.load_post.append(_load_post)


def unregister():
    for h, f in ((bpy.app.handlers.save_pre, _save_pre), (bpy.app.handlers.load_post, _load_post)):
        if f in h:
            h.remove(f)
    for c in reversed(ops.CLASSES + paint_tool.CLASSES + ui.CLASSES):
        bpy.utils.unregister_class(c)
    props.unregister()
    store.forget_all()
