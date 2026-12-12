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
import time
from pathlib import Path

import numpy as np


def check(cond, msg):
    if not cond:
        print("FAIL:", msg)
        sys.exit(1)
    print("ok:", msg)


def front_cam(center, dist=1.0, f=800.0, w=640, h=480):
    from splat_painter.engine import brush as BR

    eye = np.asarray(center) + np.array([0.0, -dist, 0.0])
    R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ eye
    return BR.ViewCam.from_opencv([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], w2c, w, h)


def make_sheet_arm(tmp, n=12000):
    """A stub arm whose skin surfels ride the simulated skin sheet (format v0.2)."""
    from splatchar.muscles import triangles
    from splatchar.package import publish
    from splatchar.sheet import _vertex_normals, bind_to_sheet, seed_sheet
    from splatchar.stub import stub_arm
    from splatchar.surfels import sample_surface

    ch = stub_arm(rings=30, segments=20, splats=False)
    tris, pts = triangles(ch.body), ch.body.points
    sheet = seed_sheet(pts, tris, 0.007, ch.body.joint_indices, ch.body.joint_weights)
    ti, bary = sample_surface(pts, tris, n, np.random.default_rng(4))
    pos = np.einsum("nk,nki->ni", bary, pts[tris[ti]])
    vn = _vertex_normals(pts, tris)
    nrm = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    e = pts[tris]
    area = 0.5 * np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1).sum()
    sig = 1.1 * np.sqrt(area / n)
    scales = np.tile([sig, sig, 0.0], (n, 1))
    albedo = np.tile([0.42, 0.30, 0.24], (n, 1))
    s = bind_to_sheet(sheet, pos, nrm, scales, np.ones(n), albedo, roughness=np.full(n, 0.45), specular=np.full(n, 0.5))
    ch.splats, ch.sheet = s, sheet
    return str(publish(ch, tmp / "chars", note="sheet arm").path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("addon_parent")
    ap.add_argument("--render", default="")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--splatchar", default="", help="splatchar CLI for the sidecar checks")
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

    # ---------------------------------------------------------------- phase 2: lit, culling
    bpy.context.view_layer.objects.active = obj
    st.display = "LIT"
    eye = sc2.positions.mean(0) + np.array([0.0, -1.0, 0.2])
    fwd = -(eye - sc2.positions.mean(0)) / np.linalg.norm(eye - sc2.positions.mean(0))
    st.lighting = "studio"
    store.refresh(obj, view_world=(eye, fwd, False))
    lit_studio = store.read_attr(obj.data, "radiance:base").copy()
    st.lighting = "sunset"
    store.refresh(obj, view_world=(eye, fwd, False))
    lit_sunset = store.read_attr(obj.data, "radiance:base").copy()
    check(np.abs(lit_studio[:, :3] - lit_sunset[:, :3]).mean() > 0.05, "lit display follows the lighting")
    nv = np.einsum(
        "ni,ni->n", sc2.normals, (eye - sc2.positions) / np.linalg.norm(eye - sc2.positions, axis=1, keepdims=True)
    )
    check(lit_sunset[nv < -0.5, 3].max() == 0 and lit_sunset[nv > 0.2, 3].min() > 0.5, "back faces culled for the view")
    st.cull_backfaces = False
    store.refresh(obj, view_world=(eye, fwd, False))
    check(store.read_attr(obj.data, "radiance:base")[nv < -0.5, 3].min() > 0.5, "culling can be turned off")
    st.cull_backfaces = True
    st.lighting = "studio"

    # ---------------------------------------------------------------- phase 2: through the splatchar sidecar
    from splat_painter import sidecar

    if a.splatchar:
        import os

        os.environ["SPLATCHAR_COMMAND"] = a.splatchar
        # field model: a flanged pipe with bolts, painted with part masks, then remodeled
        recipe = str(tmp / "pipe.splatmodel.json")
        sidecar.run("model_new", path=recipe, name="pipe")
        sidecar.run("model_add", path=recipe, id="tube", node={"kind": "cylinder", "radius": 0.05, "height": 0.4})
        sidecar.run("model_add", path=recipe, id="flange", node={"kind": "cylinder", "radius": 0.09, "height": 0.02,
                    "round": 0.002, "transform": {"translate": [0, 0, 0.19]}})  # fmt: skip
        sidecar.run("model_add", path=recipe, id="bolt", node={"kind": "cylinder", "radius": 0.008, "height": 0.012,
                    "transform": {"translate": [0.07, 0, 0.205]}})  # fmt: skip
        sidecar.run(
            "model_add", path=recipe, id="bolts", node={"kind": "radial", "child": "bolt", "count": 6, "axis": 2}
        )
        sidecar.run("model_add", path=recipe, id="all", node={"kind": "union", "children": ["tube", "flange", "bolts"]})
        st.model_spacing = 0.006
        check(bpy.ops.splatpaint.open_model(filepath=recipe) == {"FINISHED"}, "paint a field model (sidecar)")
        pobj = bpy.context.active_object
        psc = store.get_scene(pobj)
        check(
            set(psc.meta["parts"]) >= {"tube", "flange", "bolt"} and "part" in psc.bakes,
            f"{len(psc)} surfels with parts",
        )
        bpy.ops.splatpaint.smart_material(name="painted_metal_worn")
        bpy.ops.splatpaint.layer_add(kind="fill")
        pobj.splatpaint_layers[pobj.splatpaint_active].use_albedo = True
        pobj.splatpaint_layers[pobj.splatpaint_active].albedo = (0.8, 0.6, 0.2)
        bpy.ops.splatpaint.mask_add(kind="part")
        pobj.splatpaint_layers[pobj.splatpaint_active].masks[0].params = '{"parts": ["bolt"]}'
        m = L.layer_mask(psc, psc.layers[pobj.splatpaint_active])
        bolt = np.round(psc.bakes["part"]).astype(int) == psc.meta["parts"].index("bolt")
        check(m[bolt].min() == 1 and m[~bolt].max() == 0, "part mask paints only the bolts")
        psc = store.get_scene(pobj)
        pcam = front_cam(psc.positions.mean(0), 0.6)
        pvis = BR.visible_splats(psc, pcam)
        check(0 < pvis.sum() < 0.7 * len(psc), f"{pvis.sum()} surfels visible")
        st.brush_mode = "COLOR"
        pobj.splatpaint_active = len(psc.layers) - 1
        pli = ops.paint_layer_for(psc, pobj, "COLOR")
        st.brush_radius = 25
        dabs = sum(paint_tool.apply_dab(pobj, psc, pcam, pvis, (x, 240), st, pli) for x in range(270, 370, 6))
        check(dabs > 0, f"dabs touched {dabs}")
        painted_before = (psc.layers[pli].alpha["albedo"] > 0.5).sum()
        check(painted_before > 20, f"stroke on the model: {painted_before} surfels")
        sidecar.run("model_set", path=recipe, id="tube", changes={"radius": 0.055})
        check(bpy.ops.splatpaint.remodel() == {"FINISHED"}, "remodel: re-seed and carry the paint")
        psc2 = store.get_scene(pobj)
        check(
            len(pobj.data.points) == len(psc2) and len(psc2.layers) == len(psc.layers), "geometry rebuilt, layers kept"
        )
        after = (psc2.layers[pli].alpha["albedo"] > 0.5).sum()
        check(after > 0.5 * painted_before, f"stroke survived remodeling ({painted_before} -> {after} surfels)")
        obj_model = pobj

        # character with field-riding skin: pose it, paint it posed, the paint lands at rest
        try:
            from splatchar.paint.commands import paint_new  # noqa: F401  (needs splatchar here too)

            have_core = True
        except ImportError:
            have_core = False
        if have_core:
            pkg = make_sheet_arm(tmp)
            proj = str(tmp / "arm.splatpaint.npz")
            sidecar.run("paint_new", source=pkg, out=proj)
            check(bpy.ops.splatpaint.open(filepath=proj) == {"FINISHED"}, "open the sheet-bound arm project")
            aobj = bpy.context.active_object
            asc = store.get_scene(aobj)
            check(asc.meta.get("binding") == "sheet", "skin rides the skin sheet")
            bpy.ops.splatpaint.smart_material(name="skin_base")
            rest_pos = store.read_attr(aobj.data, "position").copy()
            t0 = time.time()
            check(bpy.ops.splatpaint.pose(pose='{"lowerarm01.L": [0, -90, 0]}') == {"FINISHED"}, "pose (flesh solver)")
            asc = store.get_scene(aobj)
            moved = np.linalg.norm(store.read_attr(aobj.data, "position") - rest_pos, axis=1).max()
            check(
                asc.is_posed and moved > 0.1,
                f"viewport shows the posed skin (moved {moved:.2f} m, {time.time() - t0:.0f} s)",
            )
            acam = front_cam(asc.draw_positions.mean(0), 0.9)
            avis = BR.visible_splats(asc, acam)
            st.brush_mode, st.brush_color, st.brush_radius = "COLOR", (0.1, 0.2, 0.8), 25
            aobj.splatpaint_active = len(asc.layers) - 1
            ali = ops.paint_layer_for(asc, aobj, "COLOR")
            touched = set()
            for x in range(200, 440, 6):
                idx, _ = BR.brush_weights(asc, acam, (x, 240), 25, visible=avis)
                touched.update(idx.tolist())
                paint_tool.apply_dab(aobj, asc, acam, avis, (x, 240), st, ali)
            hit = np.nonzero(asc.layers[ali].alpha["albedo"] > 0.5)[0]
            px, _, _ = acam.project(asc.draw_positions[hit])
            check(
                len(hit) > 30 and np.abs(px[:, 1] - 240).max() < 40,
                f"posed stroke lands under the brush ({len(hit)} splats)",
            )
            bpy.ops.splatpaint.save(filepath=proj)
            check(
                bpy.ops.splatpaint.pose(rest=True) == {"FINISHED"} and not store.get_scene(aobj).is_posed,
                "back to rest",
            )
            back = store.get_scene(aobj)
            check(
                (back.layers[ali].alpha["albedo"] > 0.5).sum() == len(hit), "the paint stays on the same splats at rest"
            )
            bpy.ops.splatpaint.pose(pose='{"lowerarm01.L": [0, -90, 0]}')
            obj_arm = aobj
    else:
        print("skip: sidecar checks (pass --splatchar)")

    if a.render:
        import mathutils

        st.display = "LIT"
        world = bpy.data.worlds.new("w")
        world.color = (0.03, 0.03, 0.035)
        scn.world = world
        scn.render.engine = "CYCLES"
        scn.cycles.device = "CPU"
        scn.cycles.samples = a.samples
        scn.render.resolution_x, scn.render.resolution_y = 960, 640
        scn.view_settings.view_transform = "Standard"
        cam_data = bpy.data.cameras.new("cam")
        cam_obj = bpy.data.objects.new("cam", cam_data)
        scn.collection.objects.link(cam_obj)
        scn.camera = cam_obj
        shots = [("prop", obj, (0.45, -0.75, 0.25), 50)]
        if a.splatchar:
            shots.append(("model", obj_model, (0.45, -0.6, 0.35), 50))
            if "obj_arm" in locals():
                shots.append(("arm_posed", obj_arm, (0.0, -0.9, 0.25), 45))
        for name, target_obj, offset, lens in shots:
            for o in bpy.data.objects:
                if o.type == "POINTCLOUD":
                    o.hide_render = o is not target_obj
            tsc = store.get_scene(target_obj)
            target = mathutils.Vector(tsc.draw_positions.mean(0).tolist())
            cam_obj.location = target + mathutils.Vector(offset)
            cam_obj.rotation_euler = (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
            cam_data.lens = lens
            out = a.render.replace(".png", f"_{name}.png")
            scn.render.filepath = out
            bpy.ops.render.render(write_still=True)  # render_pre shades and culls toward this camera
            check(Path(out).exists(), f"rendered {out}")

    splat_painter.unregister()
    print("ALL OK")


if __name__ == "__main__":
    main()
