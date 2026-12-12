# SPDX-License-Identifier: GPL-3.0-or-later
"""Path-traced reference of a hero shot with Blender Cycles (bpy from PyPI, GPLv3).

Film studios judge skin against a path tracer with random-walk subsurface scattering, so
this is the bar for the splat renderer. It renders the *polygon* twin of a shot (same
posed body, same fitted colour, same lights) exported by ``hero_e2e.py`` as an .npz:

- ``verts`` (V, 3), ``tris`` (T, 3), ``albedo`` (V, 3) linear Rec.709 per vertex;
- ``implant_verts``, ``implant_tris`` (optional, steel);
- ``K`` (3, 3), ``world_to_camera`` (4, 4) OpenCV, ``size`` (W, H);
- ``sun_dirs`` (S, 3) towards the light, ``sun_irr`` (S, 3) linear Rec.709 irradiance;
- ``env`` (h, w, 3) linear Rec.709 radiance, already in Blender's equirectangular layout
  (row 0 at the bottom, u = 0.5 looking along +X);
- ``samples`` (int), ``sss_radius_mm`` (3,);
- optional ``roughness``; ``dual_lobe`` (lobe 0 and 1 roughness scales, weight of lobe 0),
  ``pore`` (pore cell, pore depth, wrinkle scale, wrinkle depth in metres) and ``rest``
  (V, 3): the film renderer's skin specular and pore and wrinkle bump, built from shader
  nodes on the rest positions (Voronoi F1 for the pores, as ``film.cellular_f1``; Perlin
  noise scaled to the same standard deviation for the wrinkles, as ``film.value_noise``,
  whose std is 0.371 against 0.126 for Blender's noise factor); ``passes`` (1 writes the
  light split).

Writes ``<out>.npy``: (H, W, 4) linear Rec.709 RGBA, and with ``passes``
``<out>_passes.npz`` (``specular`` = glossy, ``diffuse`` = diffuse with subsurface, both
(H, W, 3) linear Rec.709). Run with a Python that has bpy:
``python3.11 scripts/cycles_reference.py shot.npz out``.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np


def main(src: str, out: str) -> None:
    import bpy
    from mathutils import Matrix

    d = np.load(src)
    W, H = (int(x) for x in d["size"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
                gpus = [dv for dv in prefs.devices if dv.type == kind]
                if gpus:
                    for dv in prefs.devices:
                        dv.use = dv.type == kind
                    sc.cycles.device = "GPU"
                    device = kind
                    break
            except TypeError:
                continue
    except Exception as e:  # noqa: BLE001
        print("cycles GPU setup failed:", e)
    samples = int(d["samples"]) if device != "CPU" else min(int(d["samples"]), 64)  # CPU: keep it bounded
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 8
    sc.render.film_transparent = True
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Standard"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"

    def mesh(name, V, T, mat, colors=None, rest=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata(V.tolist(), [], T.tolist())
        me.update()
        for p in me.polygons:
            p.use_smooth = True
        if colors is not None:
            attr = me.color_attributes.new("albedo", "FLOAT_COLOR", "POINT")
            rgba = np.c_[np.clip(colors, 0, 1), np.ones(len(colors))].astype(np.float32)
            attr.data.foreach_set("color", rgba.ravel())
        if rest is not None:
            ra = me.attributes.new("rest", "FLOAT_VECTOR", "POINT")
            ra.data.foreach_set("vector", np.asarray(rest, np.float32).ravel())
        ob = bpy.data.objects.new(name, me)
        ob.data.materials.append(mat)
        sc.collection.objects.link(ob)
        return ob

    skin = bpy.data.materials.new("skin")
    skin.use_nodes = True
    nt = skin.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    out_node = nt.nodes["Material Output"]
    col = nt.nodes.new("ShaderNodeAttribute")
    col.attribute_name = "albedo"
    rough = float(d["roughness"]) if "roughness" in d.files else 0.5

    def skin_bsdf(b, r):
        nt.links.new(col.outputs["Color"], b.inputs["Base Color"])
        b.subsurface_method = (
            "RANDOM_WALK_SKIN"
            if "RANDOM_WALK_SKIN" in [e.identifier for e in b.bl_rna.properties["subsurface_method"].enum_items]
            else "RANDOM_WALK"
        )
        b.inputs["Subsurface Weight"].default_value = 1.0
        rr = d["sss_radius_mm"]
        b.inputs["Subsurface Radius"].default_value = (float(rr[0]), float(rr[1]), float(rr[2]))
        b.inputs["Subsurface Scale"].default_value = 0.001  # mm -> m
        b.inputs["Roughness"].default_value = r
        b.inputs["IOR"].default_value = 1.4

    skin_bsdf(bsdf, rough)
    bsdfs = [bsdf]
    if "dual_lobe" in d.files:  # the film renderer's two lobes: mix two BSDFs, same diffuse
        s0, s1, w0 = (float(x) for x in d["dual_lobe"])
        bsdf.inputs["Roughness"].default_value = min(rough * s0, 1.0)
        b1 = nt.nodes.new("ShaderNodeBsdfPrincipled")
        skin_bsdf(b1, min(rough * s1, 1.0))
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = 1.0 - w0
        nt.links.new(bsdf.outputs[0], mix.inputs[1])
        nt.links.new(b1.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out_node.inputs["Surface"])
        bsdfs.append(b1)
    if "pore" in d.files:
        cell, pdepth, wscale, wdepth = (float(x) for x in d["pore"])
        rest_attr = nt.nodes.new("ShaderNodeAttribute")
        rest_attr.attribute_name = "rest"
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.voronoi_dimensions, vor.feature, vor.distance = "3D", "F1", "EUCLIDEAN"
        vor.inputs["Scale"].default_value = 1.0 / cell
        vor.inputs["Randomness"].default_value = 1.0
        nt.links.new(rest_attr.outputs["Vector"], vor.inputs["Vector"])

        def math(op, a, b=None):
            n = nt.nodes.new("ShaderNodeMath")
            n.operation = op
            for i, v in enumerate((a, b)):
                if v is None:
                    continue
                if isinstance(v, float):
                    n.inputs[i].default_value = v
                else:
                    nt.links.new(v, n.inputs[i])
            return n.outputs[0]

        # pore: -depth * clamp(1 - f1 / 0.32, 0, 1)^2
        u = math("MAXIMUM", math("SUBTRACT", 1.0, math("DIVIDE", vor.outputs["Distance"], 0.32)), 0.0)
        pore = math("MULTIPLY", math("MULTIPLY", u, u), -pdepth)

        def noise(scale_vec):
            mv = nt.nodes.new("ShaderNodeVectorMath")
            mv.operation = "MULTIPLY"
            nt.links.new(rest_attr.outputs["Vector"], mv.inputs[0])
            mv.inputs[1].default_value = scale_vec
            nz = nt.nodes.new("ShaderNodeTexNoise")
            nz.inputs["Scale"].default_value = 1.0
            nz.inputs["Detail"].default_value = 0.0
            nt.links.new(mv.outputs[0], nz.inputs["Vector"])
            return math("MULTIPLY", math("SUBTRACT", nz.outputs["Fac"], 0.5), 0.371 / 0.1257)

        w1 = noise((1 / wscale, 1 / wscale, 3 / wscale))
        w2 = noise((1 / (0.4 * wscale),) * 3)
        wr = math("MULTIPLY", math("ADD", w1, math("MULTIPLY", w2, 0.5)), wdepth)
        height = math("ADD", pore, wr)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 1.0
        bump.inputs["Distance"].default_value = 1.0  # height is in metres (object units)
        nt.links.new(height, bump.inputs["Height"])
        for b in bsdfs:
            nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    mesh("skin", d["verts"], d["tris"], skin, d["albedo"], d["rest"] if "rest" in d.files else None)
    if "implant_verts" in d.files:
        steel = bpy.data.materials.new("steel")
        steel.use_nodes = True
        b2 = steel.node_tree.nodes["Principled BSDF"]
        b2.inputs["Base Color"].default_value = (0.56, 0.57, 0.58, 1)
        b2.inputs["Metallic"].default_value = 1.0
        b2.inputs["Roughness"].default_value = 0.22
        mesh("implant", d["implant_verts"], d["implant_tris"], steel)
    # lights
    for i, (dirn, irr) in enumerate(zip(d["sun_dirs"], d["sun_irr"], strict=True)):
        li = bpy.data.lights.new(f"sun{i}", "SUN")
        m = float(max(irr.max(), 1e-6))
        li.energy = m
        li.color = tuple(float(x) for x in irr / m)
        li.angle = np.radians(3.0)
        ob = bpy.data.objects.new(f"sun{i}", li)
        z = np.asarray(dirn, float) / np.linalg.norm(dirn)  # light shines along -local Z
        x = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.99 else np.array([1.0, 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z
        ob.matrix_world = Matrix(M.tolist())
        sc.collection.objects.link(ob)
    env = d["env"].astype(np.float32)
    h, w = env.shape[:2]
    img = bpy.data.images.new("env", w, h, float_buffer=True)
    img.pixels.foreach_set(np.c_[env.reshape(-1, 3), np.ones(h * w, np.float32)].ravel())
    world = bpy.data.worlds.new("world")
    sc.world = world
    world.use_nodes = True
    wn = world.node_tree
    tex = wn.nodes.new("ShaderNodeTexEnvironment")
    tex.image = img
    wn.links.new(tex.outputs["Color"], wn.nodes["Background"].inputs["Color"])
    # camera (OpenCV -> Blender: flip y and z)
    M = np.asarray(d["world_to_camera"], float)
    R, t = M[:3, :3], M[:3, 3]
    C = -R.T @ t
    Rb = R.T @ np.diag([1.0, -1.0, -1.0])
    cam = bpy.data.cameras.new("cam")
    K = np.asarray(d["K"], float)
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36.0
    cam.lens = float(K[0, 0]) * 36.0 / W
    cam.clip_start = 0.01
    co = bpy.data.objects.new("cam", cam)
    T4 = np.eye(4)
    T4[:3, :3], T4[:3, 3] = Rb, C
    co.matrix_world = Matrix(T4.tolist())
    sc.collection.objects.link(co)
    sc.camera = co
    if os.environ.get("CYCLES_DEBUG"):
        print("objects", [(o.name, o.type, tuple(o.location)) for o in sc.objects])
        print("camera", co.matrix_world, cam.lens)
    t0 = time.time()
    passes = "passes" in d.files and int(d["passes"])
    if passes:
        vl = sc.view_layers[0]
        for k in (
            "diffuse_direct",
            "diffuse_indirect",
            "diffuse_color",
            "glossy_direct",
            "glossy_indirect",
            "glossy_color",
        ):
            setattr(vl, f"use_pass_{k}", True)
        ims = sc.render.image_settings
        if "media_type" in ims.bl_rna.properties:  # Blender 5.x
            ims.media_type = "MULTI_LAYER_IMAGE"
        ims.file_format = "OPEN_EXR_MULTILAYER"
    sc.render.filepath = out + ".exr"
    bpy.ops.render.render(write_still=True)
    secs = time.time() - t0
    if passes:
        layers = read_multilayer(out + ".exr", W, H)
        arr = layers["Combined"]
        light = {
            k: (layers[f"{p} Direct"] + layers[f"{p} Indirect"]) * layers[f"{p} Color"]
            for k, p in (("diffuse", "Diffuse"), ("specular", "Glossy"))
        }
        np.savez(out + "_passes.npz", **light)
    else:
        im = bpy.data.images.load(out + ".exr")
        px = np.empty(W * H * 4, np.float32)
        im.pixels.foreach_get(px)
        arr = px.reshape(H, W, 4)[::-1]  # Blender rows start at the bottom
    np.save(out + ".npy", arr)
    print(f"cycles_reference: {W}x{H} {samples} spp on {device} in {secs:.1f} s")


def read_multilayer(path: str, W: int, H: int) -> dict:
    """{pass name ("Combined", "Diffuse Direct", ...): (H, W, 3 or 4) float32} from a Cycles
    multilayer EXR (one part per pass in Blender 5; OpenEXR bindings, rows from the top)."""
    import OpenEXR

    out = {}
    with OpenEXR.File(path, separate_channels=True) as f:
        for part in f.parts:
            for name, c in part.channels.items():
                bits = name.split(".")
                if len(bits) >= 2:
                    out.setdefault(bits[-2], {})[bits[-1]] = np.asarray(c.pixels, np.float32).reshape(H, W)
    return {p: np.stack([cs[k] for k in ("R", "G", "B", "A") if k in cs], -1) for p, cs in out.items() if "R" in cs}


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
