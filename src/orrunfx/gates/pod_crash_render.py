# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the pod crash gate shot in Blender Cycles. Runs inside Blender, not in orrun-fx.

    blender --background --factory-startup --python pod_crash_render.py -- \
        --shot SHOT_DIR [--out SHOT_DIR/renders] [--frames all] [--samples 128] [--res 1920x1080] [--movie]

SHOT_DIR is what ``python -m orrunfx.gates.pod_crash --out SHOT_DIR`` wrote (manifest.json, frames/*.npz).
Uses bpy, numpy (both ship with Blender) and the fluid-surface nodes of orrunfx/render/blender_scene.py.

What it builds: an open rocky plain under a low sun and a hazy sky; the pod's bed and hull pieces as
bevelled aluminium with a glass canopy; the rock; the cryo liquid meshed every frame (points -> volume ->
mesh) as a glowing cyan gel; the pilot's body; the suit, restraint straps and hardware as thin solid cloth;
a camera that frames the impact and follows the pod in.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "render"))
from blender_scene import principled, use_gpu  # noqa: E402  (bpy-only module next door)


def args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shot", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--frames", default="all", help="all, 12, 0-48, 0-48x2")
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--res", default="1920x1080")
    p.add_argument("--device", default="GPU", choices=["GPU", "CPU"])
    p.add_argument("--movie", action="store_true", help="also write shot.mp4 from the rendered frames")
    p.add_argument("--blend", default="", help="save the built scene (first frame) to this .blend")
    return p.parse_args(argv)


def frames_list(text: str, n: int) -> list[int]:
    if text == "all":
        return list(range(n))
    step = 1
    if "x" in text:
        text, s = text.split("x")
        step = int(s)
    if "-" in text:
        a, b = (int(v) for v in text.split("-"))
        return [f for f in range(a, min(b, n - 1) + 1, step)]
    return [int(v) for v in text.split()]


# -- materials --------------------------------------------------------------------------------
def noise_material(name: str, c1, c2, rough: float, scale: float, bump: float, metallic: float = 0.0):
    m = principled(name, **{"Roughness": rough, "Metallic": metallic})
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    coord = nt.nodes.new("ShaderNodeTexCoord")  # object space: the pattern keeps its size in metres
    nt.links.new(coord.outputs["Object"], tex.inputs["Vector"])
    tex.inputs["Detail"].default_value = 12.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*c1, 1)
    ramp.color_ramp.elements[1].color = (*c2, 1)
    nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    if bump:
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = bump
        nt.links.new(tex.outputs["Fac"], b.inputs["Height"])
        nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def materials() -> dict:
    m = {
        "ground": noise_material("Ground", (0.05, 0.035, 0.03), (0.30, 0.17, 0.10), 0.92, 1.2, 0.8),
        "rock": noise_material("Rock", (0.10, 0.09, 0.09), (0.30, 0.27, 0.25), 0.8, 4.0, 1.0),
        "hull": noise_material("Hull", (0.55, 0.57, 0.60), (0.75, 0.76, 0.78), 0.32, 30.0, 0.05, metallic=1.0),
        "bed": principled("Bed", **{"Base Color": (0.08, 0.09, 0.10, 1), "Metallic": 1.0, "Roughness": 0.45}),
        "canopy": principled("Canopy", **{"Base Color": (0.85, 0.95, 1.0, 1), "Roughness": 0.03, "IOR": 1.5,
                                          "Transmission Weight": 1.0}),  # fmt: skip
        "canopy_broken": principled("CanopyBroken", **{"Base Color": (0.85, 0.95, 1.0, 1), "Roughness": 0.25,
                                                       "IOR": 1.5, "Transmission Weight": 1.0}),  # fmt: skip
        "skin": principled("Skin", **{"Base Color": (0.62, 0.45, 0.36, 1), "Roughness": 0.5,
                                      "Subsurface Weight": 0.25, "Subsurface Radius": (0.9, 0.4, 0.2)}),  # fmt: skip
        "suit": principled("Suit", **{"Base Color": (0.03, 0.10, 0.13, 1), "Roughness": 0.7, "Sheen Weight": 0.15}),
        "strap": principled("Leather", **{"Base Color": (0.17, 0.08, 0.035, 1), "Roughness": 0.45}),
        "metal": principled("Brass", **{"Base Color": (0.85, 0.62, 0.30, 1), "Metallic": 1.0, "Roughness": 0.25}),
    }
    gel = principled("CryoGel", **{"Base Color": (0.75, 0.97, 1.0, 1), "Roughness": 0.05, "IOR": 1.36,
                                   "Transmission Weight": 1.0, "Emission Color": (0.2, 0.85, 1.0, 1),
                                   "Emission Strength": 0.6})  # fmt: skip
    nt = gel.node_tree
    absorb = nt.nodes.new("ShaderNodeVolumeAbsorption")
    absorb.inputs["Color"].default_value = (0.35, 0.85, 0.95, 1)
    absorb.inputs["Density"].default_value = 3.0
    nt.links.new(absorb.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    m["gel"] = gel
    return m


# -- objects ----------------------------------------------------------------------------------
def mesh_object(name: str, n_points: int, triangles: np.ndarray, mat, smooth: bool = True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(0.0, 0.0, 0.0)] * n_points, [], [tuple(map(int, t)) for t in triangles])
    if smooth:
        me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def set_points(ob, x: np.ndarray) -> None:
    ob.data.vertices.foreach_set("co", np.asarray(x, np.float32).ravel())
    ob.data.update()


def cube(name: str, half, mat, bevel: float):
    bpy.ops.mesh.primitive_cube_add(size=2.0)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.transform(Matrix.Diagonal((*half, 1.0)))
    ob.data.materials.append(mat)
    if bevel:
        mod = ob.modifiers.new("Bevel", "BEVEL")
        mod.width = min(bevel, 0.45 * min(half))
        mod.segments = 3
    return ob


def liquid_nodes(spacing: float, material):
    ng = bpy.data.node_groups.new("CryoSurface", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n, link = ng.nodes, ng.links.new
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    m2p = n.new("GeometryNodeMeshToPoints")
    p2v = n.new("GeometryNodePointsToVolume")
    try:
        p2v.resolution_mode = "VOXEL_SIZE"
    except (AttributeError, TypeError):
        pass
    p2v.inputs["Voxel Size"].default_value = spacing * 0.35
    p2v.inputs["Radius"].default_value = spacing * 1.0
    v2m = n.new("GeometryNodeVolumeToMesh")
    v2m.inputs["Threshold"].default_value = 0.3
    pos = n.new("GeometryNodeInputPosition")
    blur = n.new("GeometryNodeBlurAttribute")
    blur.data_type = "FLOAT_VECTOR"
    blur.inputs["Iterations"].default_value = 4
    setp = n.new("GeometryNodeSetPosition")
    smooth = n.new("GeometryNodeSetShadeSmooth")
    setmat = n.new("GeometryNodeSetMaterial")
    setmat.inputs["Material"].default_value = material
    link(gi.outputs[0], m2p.inputs["Mesh"])
    link(m2p.outputs["Points"], p2v.inputs["Points"])
    link(p2v.outputs["Volume"], v2m.inputs["Volume"])
    link(v2m.outputs["Mesh"], setp.inputs["Geometry"])
    link(pos.outputs[0], blur.inputs["Value"])
    link(blur.outputs["Value"], setp.inputs["Position"])
    link(setp.outputs[0], smooth.inputs["Geometry"])
    link(smooth.outputs[0], setmat.inputs["Geometry"])
    link(setmat.outputs[0], go.inputs[0])
    return ng


def world_and_sun() -> None:
    w = bpy.data.worlds.new("Sky")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes["Background"]
    try:
        sky = nt.nodes.new("ShaderNodeTexSky")
        for t in ("NISHITA", "MULTIPLE_SCATTERING", "PREETHAM"):
            try:
                sky.sky_type = t
                break
            except TypeError:
                continue
        if hasattr(sky, "sun_elevation"):
            sky.sun_elevation = math.radians(9.0)
            sky.sun_rotation = math.radians(200.0)
        for attr, v in (("air_density", 3.0), ("dust_density", 6.0), ("aerosol_density", 6.0)):
            if hasattr(sky, attr):
                setattr(sky, attr, v)
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.12
    except RuntimeError:
        bg.inputs["Color"].default_value = (0.55, 0.42, 0.35, 1)
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 4.0
    sun.angle = math.radians(1.5)
    sun.color = (1.0, 0.78, 0.6)
    so = bpy.data.objects.new("Sun", sun)
    bpy.context.collection.objects.link(so)
    so.rotation_euler = (math.radians(72), 0.0, math.radians(-150))
    fill = bpy.data.lights.new("Fill", "AREA")
    fill.energy = 600.0
    fill.size = 6.0
    fill.color = (0.55, 0.7, 1.0)
    fo = bpy.data.objects.new("Fill", fill)
    bpy.context.collection.objects.link(fo)
    fo.location = (2.0, -6.0, 5.0)
    fo.rotation_euler = (math.radians(45), 0.0, 0.0)


def camera(res: tuple[int, int]):
    cam = bpy.data.cameras.new("Camera")
    cam.lens = 28.0
    cam.dof.use_dof = True
    cam.dof.aperture_fstop = 5.6
    ob = bpy.data.objects.new("Camera", cam)
    bpy.context.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    r = bpy.context.scene.render
    r.resolution_x, r.resolution_y = res
    return ob


def place_camera(ob, k: int, n: int, focus: Vector) -> None:
    s = k / max(1, n - 1)
    s = s * s * (3 - 2 * s)
    start, end = Vector((-0.5, -6.8, 1.4)), Vector((1.8, -6.2, 1.15))
    ob.location = start.lerp(end, s)
    target = Vector((1.8, 0.0, 0.7)).lerp(Vector((4.4, 0.2, 0.4)), s)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (target - ob.location).to_track_quat("-Z", "Y")
    ob.data.dof.focus_distance = (focus - ob.location).length


def build(shot: Path, m: dict, mats: dict) -> dict:
    scn = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.mesh.primitive_plane_add(size=60.0, location=(4.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "Ground"
    ground.data.materials.append(mats["ground"])
    objs = {"pieces": [], "cloth": {}}
    meshes = m.get("meshes", {})
    for name, half in zip(m["pieces"], m["half"], strict=True):
        mat = mats["rock"] if name == "rock" else mats["bed"] if name == "bed" else mats["canopy"] if name.startswith("canopy") else mats["hull"]
        if name in meshes:  # a glass shard: its own broken shape, the broken faces a little frosted
            d = np.load(shot / meshes[name])
            ob = mesh_object(name.replace("/", "_"), len(d["vertices"]), d["faces"], mat, smooth=False)
            set_points(ob, d["vertices"])
            ob.data.materials.append(mats["canopy_broken"])
            ob.data.polygons.foreach_set("material_index", d["interior"].astype(np.int32))
            ob.data.update()
        else:
            ob = cube(name, half, mat, 0.04 if name == "rock" else 0.008)
        ob.rotation_mode = "QUATERNION"
        ob.hide_render = name == "pilot_proxy"  # pass 1's stand-in for the pilot; the body mesh is drawn instead
        objs["pieces"].append(ob)
    if m.get("body_triangles"):
        tri = np.load(shot / m["body_triangles"])
        objs["body"] = mesh_object("Pilot", int(tri.max()) + 1, tri, mats["skin"])
    for name, c in m["cloth"].items():
        tri = np.load(shot / c["triangles"])
        if not len(tri):
            continue
        mat = mats["metal"] if c["kind"] == "hardware" else mats["strap"] if c["kind"] == "strap" or "belt" in name else mats["suit"]
        if "pouch" in name:
            mat = mats["strap"]
        ob = mesh_object(name, int(tri.max()) + 1, tri, mat)
        if c["kind"] != "hardware":
            so = ob.modifiers.new("Thickness", "SOLIDIFY")
            so.thickness = 0.004 if c["kind"] == "strap" else 0.0015
            so.offset = 0.0
            sub = ob.modifiers.new("Smooth", "SUBSURF")
            sub.levels = sub.render_levels = 1
        objs["cloth"][name] = ob
    me = bpy.data.meshes.new("CryoLiquid")
    liquid = bpy.data.objects.new("CryoLiquid", me)
    scn.collection.objects.link(liquid)
    mod = liquid.modifiers.new("Surface", "NODES")
    mod.node_group = liquid_nodes(float(m["spacing"]), mats["gel"])
    objs["liquid"] = liquid
    world_and_sun()
    return objs


def show_frame(shot: Path, objs: dict, k: int) -> Vector:
    d = np.load(shot / "frames" / f"f{k:04d}.npz")
    for ob, q in zip(objs["pieces"], d["q"], strict=True):
        ob.location = tuple(map(float, q[:3]))
        ob.rotation_quaternion = Quaternion((float(q[6]), float(q[3]), float(q[4]), float(q[5])))
    x = d["liquid"]
    me = objs["liquid"].data
    if len(me.vertices) != len(x):
        me.clear_geometry()
        me.vertices.add(len(x))
    me.vertices.foreach_set("co", np.asarray(x, np.float32).ravel())
    me.update()
    if "body" in objs:
        objs["body"].hide_render = "body" not in d
        if "body" in d:
            set_points(objs["body"], d["body"])
    for name, ob in objs["cloth"].items():
        key = f"cloth_{name}"
        ob.hide_render = key not in d
        if key in d:
            set_points(ob, d[key])
    bed = d["q"][0]
    return Vector(tuple(map(float, bed[:3])))


def movie(out: Path, frames: list[int], fps: float) -> Path:
    scn = bpy.data.scenes.new("Movie")
    scn.render.fps = int(round(fps))
    se = scn.sequence_editor_create()
    first = out / f"f{frames[0]:04d}.png"
    strips = se.strips if hasattr(se, "strips") else se.sequences  # renamed to strips in Blender 5
    strip = strips.new_image("shot", str(first), 1, 1)
    for f in frames[1:]:
        strip.elements.append(f"f{f:04d}.png")
    scn.frame_start, scn.frame_end = 1, len(frames)
    r = scn.render
    r.resolution_x, r.resolution_y = bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y
    if hasattr(r.image_settings, "media_type"):  # Blender 5 picks image or video first
        r.image_settings.media_type = "VIDEO"
    r.image_settings.file_format = "FFMPEG"
    r.ffmpeg.format = "MPEG4"
    r.ffmpeg.codec = "H264"
    r.ffmpeg.constant_rate_factor = "HIGH"
    r.filepath = str(out / "shot.mp4")
    bpy.ops.render.render(animation=True, scene=scn.name)
    return out / "shot.mp4"


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    a = args(argv)
    shot = Path(a.shot).resolve()
    m = json.loads((shot / "manifest.json").read_text(encoding="utf-8"))
    out = Path(a.out).resolve() if a.out else shot / "renders"
    out.mkdir(parents=True, exist_ok=True)
    scn = bpy.context.scene
    scn.render.engine = "CYCLES"
    print("orrun-fx: Cycles device", use_gpu(a.device))
    scn.cycles.samples = a.samples
    scn.cycles.use_denoising = True
    scn.view_settings.view_transform = "AgX" if "AgX" in [v.identifier for v in type(scn.view_settings).bl_rna.properties["view_transform"].enum_items] else "Filmic"
    scn.view_settings.exposure = -0.6
    scn.view_settings.look = "AgX - Medium High Contrast" if scn.view_settings.view_transform == "AgX" else "None"
    w, h = (int(v) for v in a.res.split("x"))
    mats = materials()
    objs = build(shot, m, mats)
    cam = camera((w, h))
    frames = frames_list(a.frames, int(m["frames"]))
    for i, k in enumerate(frames):
        focus = show_frame(shot, objs, k)
        place_camera(cam, k, int(m["frames"]), focus)
        if a.blend and i == 0:
            bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.blend).resolve()))
        scn.render.filepath = str(out / f"f{k:04d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"orrun-fx: frame {k} -> {scn.render.filepath}", flush=True)
    if a.movie and len(frames) > 1:
        print("orrun-fx: movie", movie(out, frames, float(m["fps"])))
    return 0


if __name__ == "__main__":
    main()
