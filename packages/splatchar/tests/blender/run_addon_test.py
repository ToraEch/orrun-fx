# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless test of the Splat Painter add-on in Blender 5.3 (the ``bpy`` wheel).

    python scripts/build_blender_addon.py --dir-only --out-dir /tmp/sp
    python tests/blender/run_addon_test.py /tmp/sp [--render out.png]

Runs every operator that needs no viewport, a brush stroke through ``apply_dab``
with a camera made by hand, save/reload of the project and PLY round trip.
Exits non-zero on failure. With --render it renders the painted demo prop with
Cycles (CPU) through Blender's native splat drawing.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np


def check(cond, msg):
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)
    print("ok:", msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("addon_parent")
    ap.add_argument("--render", default="")
    ap.add_argument("--samples", type=int, default=16)
    a = ap.parse_args()
    sys.path.insert(0, a.addon_parent)

    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    import splat_painter

    splat_painter.register()
    from splat_painter import ops, paint_tool, store
    from splat_painter.engine import brush as BR

    check(bpy.app.version >= (5, 3, 0), f"Blender {bpy.app.version_string}")
    tmp = Path(tempfile.mkdtemp())
    scn = bpy.context.scene
    st = scn.splatpaint

    # demo prop -> native splat point cloud
    check(bpy.ops.splatpaint.add_demo_prop(spacing=0.003) == {"FINISHED"}, "add demo prop")
    obj = bpy.context.active_object
    check(obj.type == "POINTCLOUD" and obj.data.type == "GAUSSIAN_SPLAT", "object is a GAUSSIAN_SPLAT point cloud")
    sc = store.get_scene(obj)
    n = len(sc)
    check(n == len(obj.data.points) > 5000, f"{n} splats")
    names = {at.name for at in obj.data.attributes}
    check({"position", "scale", "rotation", "radiance:base"} <= names, "native splat attributes written")

    # bakes, smart material, masks
    st.edge_width = 0.006
    check(bpy.ops.splatpaint.bake() == {"FINISHED"}, "bake curvature and AO")
    check(set(sc.bakes) == {"curvature", "ao"}, "bakes stored")
    check(bpy.ops.splatpaint.smart_material(name="painted_metal_worn") == {"FINISHED"}, "smart material")
    check(len(obj.splatpaint_layers) == len(sc.layers) == 4, "layer mirror matches the stack")
    rad0 = store.read_attr(obj.data, "radiance:base").copy()
    check(np.ptp(rad0[:, :3]) > 0.1, "display shows varied colour")

    obj.splatpaint_active = 1  # Paint layer of the smart material
    check(bpy.ops.splatpaint.mask_add(kind="noise") == {"FINISHED"}, "add noise mask")
    it = obj.splatpaint_layers[1]
    check(it.masks[-1].kind == "noise", "mask mirrored in the UI")
    it.masks[-1].lo = 0.4  # UI edit writes back to the engine
    check(abs(sc.layers[1].masks[-1].lo - 0.4) < 1e-6, "mask edit writes back")
    it.opacity = 0.5
    check(abs(sc.layers[1].opacity - 0.5) < 1e-6, "layer opacity writes back")
    bpy.ops.splatpaint.mask_remove(index=len(it.masks) - 1)
    it.opacity = 1.0

    # fill layer with UI-edited values
    check(bpy.ops.splatpaint.layer_add(kind="fill") == {"FINISHED"}, "add fill layer")
    fi = obj.splatpaint_active
    obj.splatpaint_layers[fi].use_roughness = True
    obj.splatpaint_layers[fi].roughness = 0.9
    check(
        sc.layers[fi].channels["roughness"] == {"value": 0.9}
        or abs(sc.layers[fi].channels["roughness"]["value"] - 0.9) < 1e-6,
        "fill value edit writes back",
    )
    bpy.ops.splatpaint.layer_remove()

    # brush stroke through apply_dab with a hand-made front camera
    from splat_painter.engine import colors as C

    center = sc.positions.mean(0)
    eye = center + np.array([0.0, -1.0, 0.0])
    f = 800.0
    K = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1]])
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # OpenCV: x right, y down (-Z), z forward (+Y)
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ eye
    cam = BR.ViewCam.from_opencv(K, w2c, 640, 480)
    vis = BR.visible_splats(sc, cam)
    check(0 < vis.sum() < n * 0.7, f"visible splats from the front: {vis.sum()}")
    st.brush_mode, st.brush_color, st.brush_radius = "COLOR", (0.8, 0.05, 0.02), 30
    obj.splatpaint_active = len(sc.layers) - 1  # paint on top of the smart material
    li = ops.paint_layer_for(sc, obj, "COLOR")
    check(li == len(sc.layers) - 1 and sc.layers[li].kind == "paint", "brush added a paint layer on top")
    store.push_undo(obj, li)
    touched = sum(paint_tool.apply_dab(obj, sc, cam, vis, (x, 240), st, li) for x in range(250, 400, 8))
    check(touched > 50, f"stroke touched {touched} splat-dabs")
    lay = sc.layers[li]
    painted = lay.alpha["albedo"] > 0.5
    check(painted.sum() > 20, f"{painted.sum()} splats painted")
    check(not (painted & ~vis).any(), "hidden splats were not painted")
    store.refresh(obj)
    from splat_painter.engine import layers as L

    alb = L.evaluate(sc)["albedo"]
    red = C.rec709_to_acescg([[0.8, 0.05, 0.02]])[0]
    check(
        np.abs(alb[painted & (lay.alpha["albedo"] > 0.99)] - red).max() < 0.05, "painted splats carry the brush colour"
    )
    check(store.pop_undo(obj) and not sc.layers[li].alpha.get("albedo", np.zeros(1)).any(), "undo stroke")
    for x in range(250, 400, 8):
        paint_tool.apply_dab(obj, sc, cam, vis, (x, 240), st, li)

    # mask painting on the edge-wear layer
    st.brush_mode = "MASK_HIDE"
    paint_tool.apply_dab(obj, sc, cam, vis, (320, 300), st, 2)
    check(any(m.kind == "paint" for m in sc.layers[2].masks), "mask brush added a paint mask")

    # stencil brush
    img = bpy.data.images.new("stencil", 64, 64, alpha=True)
    pix = np.zeros((64, 64, 4), np.float32)
    pix[..., 1] = 1.0
    pix[..., 3] = 1.0
    img.pixels.foreach_set(pix.ravel())
    st.brush_mode = "STENCIL"
    stencil = ops.image_array(img, "albedo")
    paint_tool.apply_dab(obj, sc, cam, vis, (300, 250), st, li, stencil)
    check(L.evaluate(sc)["albedo"][:, 1].max() > 0.5, "stencil painted green")

    # project from view (engine path the operator uses)
    proj = BR.project_image(
        sc, cam, np.dstack([np.linspace(0, 1, 640)[None, :].repeat(480, 0)] * 3), L.Layer("P", "paint"), "albedo"
    )
    check(proj > 100, f"project from view painted {proj} splats")

    # save, forget, reload
    path = tmp / "prop.splatpaint.npz"
    check(store.save(obj, str(path)) and path.exists(), "save project")
    before = L.evaluate(sc)["albedo"]
    store.forget_all()
    sc2 = store.get_scene(obj)
    check(sc2 is not None and len(sc2.layers) == len(sc.layers), "project reloads from the object's path")
    check(np.abs(L.evaluate(sc2)["albedo"] - before).max() < 1e-3, "reloaded paint matches")

    # export PLY, re-open it with our reader and with Blender's own importer
    ply = tmp / "prop.ply"
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    check(bpy.ops.splatpaint.export_ply(filepath=str(ply)) == {"FINISHED"} and ply.exists(), "export PLY")
    check(bpy.ops.splatpaint.open(filepath=str(ply)) == {"FINISHED"}, "open PLY")
    bpy.ops.wm.ply_import(filepath=str(ply))
    native = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = native
    check(bpy.ops.splatpaint.make_paintable() == {"FINISHED"}, "make Blender's own PLY import paintable")
    sc3 = store.get_scene(native)
    check(
        np.abs(C.acescg_to_srgb(sc3.base["albedo"]) - C.acescg_to_srgb(before)).max() < 0.02,
        "colour survives the PLY round trip",
    )

    if a.render:
        for o in list(bpy.data.objects):
            if o is not obj:
                bpy.data.objects.remove(o)
        bpy.context.view_layer.objects.active = obj
        st.display = "ALBEDO"
        store.refresh(obj)
        cam_data = bpy.data.cameras.new("cam")
        cam_obj = bpy.data.objects.new("cam", cam_data)
        scn.collection.objects.link(cam_obj)
        scn.camera = cam_obj
        import mathutils

        target = mathutils.Vector(center.tolist())
        cam_obj.location = target + mathutils.Vector((0.45, -0.75, 0.25))
        cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
        cam_data.lens = 50
        world = bpy.data.worlds.new("w")
        world.color = (0.05, 0.05, 0.06)
        scn.world = world
        scn.render.engine = "CYCLES"
        scn.cycles.device = "CPU"
        scn.cycles.samples = a.samples
        scn.render.resolution_x, scn.render.resolution_y = 960, 540
        scn.view_settings.view_transform = "Standard"
        scn.render.filepath = a.render
        bpy.ops.render.render(write_still=True)
        check(Path(a.render).exists(), f"rendered {a.render}")

    splat_painter.unregister()
    print("ALL OK")


if __name__ == "__main__":
    main()
