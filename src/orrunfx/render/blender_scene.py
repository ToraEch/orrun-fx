# SPDX-License-Identifier: GPL-3.0-or-later
"""Render an orrun-fx cache (.usda) in Blender Cycles. Runs inside Blender, not in orrun-fx.

    blender --background --factory-startup --python blender_scene.py -- \
        --cache shot.usda --out renders/shot_#### --frames 1-48 [--samples 256] [--res 1920x1080]

Usually started by ``orrunfx-blender`` (orrunfx/render/blender.py), which finds Blender for you.
This file uses only bpy and the standard library, so Blender's own Python can run it.

What it builds:
- the cache through Blender's USD importer (animated boxes, animated fluid points);
- fluid points meshed every frame (points -> volume -> mesh, smoothed) and shaded as water;
- the tank (a guide cube in the cache) as a glass tank on a dark frame;
- boxes with bevelled edges and a material each;
- a studio: glossy floor, soft lit backdrop, key light, a camera framing the tank.
Pass ``--blend out.blend`` to also save the scene for lighting by hand.
"""

from __future__ import annotations

import argparse
import math
import sys

import bpy
from mathutils import Vector

GLASS_T = 0.008  # tank wall thickness, outside the fluid domain
BOX_COLOURS = [(0.80, 0.36, 0.10), (0.12, 0.38, 0.75), (0.82, 0.78, 0.70), (0.25, 0.55, 0.28), (0.60, 0.15, 0.20)]


def parse_frames(text: str, start: int, end: int) -> list[int]:
    """"all", "12", "1-48", "1-48x2" (every 2nd) or "3 4 8" / "3,4,8", clipped to the cache's range."""
    text = text.strip().lower()
    if text in ("", "all"):
        return list(range(start, end + 1))
    out: list[int] = []
    for part in text.replace(",", " ").split():
        step = 1
        if "x" in part:
            part, s = part.split("x", 1)
            step = max(1, int(s))
        if "-" in part:
            a, b = part.split("-", 1)
            out += range(int(a), int(b) + 1, step)
        else:
            out.append(int(part))
    return [f for f in dict.fromkeys(out) if start <= f <= end]


def args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="blender_scene.py")
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True, help="output path; #### becomes the frame number")
    p.add_argument("--frames", default="all")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--res", default="1920x1080")
    p.add_argument("--device", default="AUTO", choices=["AUTO", "GPU", "CPU"])
    p.add_argument("--blend", default="", help="also save the built scene here")
    p.add_argument("--no-render", action="store_true", help="build (and save) only")
    return p.parse_args(argv)


# -- materials --------------------------------------------------------------------------------


def principled(name: str, **inputs) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    for k, v in inputs.items():
        b.inputs[k].default_value = v
    return m


def water_material() -> bpy.types.Material:
    m = principled("Water", **{"Base Color": (1, 1, 1, 1), "Roughness": 0.0, "IOR": 1.333, "Transmission Weight": 1.0})
    nt = m.node_tree
    absorb = nt.nodes.new("ShaderNodeVolumeAbsorption")
    absorb.inputs["Color"].default_value = (0.55, 0.82, 0.86, 1)
    absorb.inputs["Density"].default_value = 1.6
    nt.links.new(absorb.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    return m


# -- fluid ------------------------------------------------------------------------------------


def particle_radius(obj) -> float:
    """The cache's point width / 2 (Blender imports USD widths as a radius attribute)."""
    pts = obj.data
    if "radius" in pts.attributes and len(pts.attributes["radius"].data):
        return float(pts.attributes["radius"].data[0].value)
    return 0.01


def surface_nodes(spacing: float, material) -> bpy.types.NodeTree:
    ng = bpy.data.node_groups.new("OrrunFluidSurface", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n, link = ng.nodes, ng.links.new
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    p2v = n.new("GeometryNodePointsToVolume")
    p2v.inputs["Density"].default_value = 1.0
    try:
        p2v.resolution_mode = "VOXEL_SIZE"
    except (AttributeError, TypeError):
        pass
    p2v.inputs["Voxel Size"].default_value = spacing * 0.4
    p2v.inputs["Radius"].default_value = spacing * 1.1
    v2m = n.new("GeometryNodeVolumeToMesh")
    v2m.inputs["Threshold"].default_value = 0.35
    v2m.inputs["Adaptivity"].default_value = 0.0
    pos = n.new("GeometryNodeInputPosition")
    blur = n.new("GeometryNodeBlurAttribute")
    blur.data_type = "FLOAT_VECTOR"
    blur.inputs["Iterations"].default_value = 4
    setp = n.new("GeometryNodeSetPosition")
    smooth = n.new("GeometryNodeSetShadeSmooth")
    setmat = n.new("GeometryNodeSetMaterial")
    setmat.inputs["Material"].default_value = material
    link(gi.outputs[0], p2v.inputs["Points"])
    link(p2v.outputs["Volume"], v2m.inputs["Volume"])
    link(v2m.outputs["Mesh"], setp.inputs["Geometry"])
    link(pos.outputs[0], blur.inputs["Value"])
    link(blur.outputs["Value"], setp.inputs["Position"])
    link(setp.outputs[0], smooth.inputs["Geometry"])
    link(smooth.outputs[0], setmat.inputs["Geometry"])
    link(setmat.outputs[0], go.inputs[0])
    return ng


def mesh_fluids(water) -> list:
    clouds = [o for o in bpy.data.objects if o.type == "POINTCLOUD"]
    for o in clouds:
        spacing = 2.0 * particle_radius(o)
        mod = o.modifiers.new("Surface", "NODES")  # after the importer's cache modifier
        mod.node_group = surface_nodes(spacing, water)
    return clouds


# -- tank, boxes, studio ----------------------------------------------------------------------


def box(name: str, lo, hi, mat):
    bpy.ops.mesh.primitive_cube_add()
    o = bpy.context.active_object
    o.name = name
    o.location = [(a + b) / 2 for a, b in zip(lo, hi)]
    o.scale = [(b - a) / 2 for a, b in zip(lo, hi)]
    o.data.materials.append(mat)
    return o


def find_tank():
    """The cache's tank guide cube, as (lo, hi), and hide it; None if the cache has none."""
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.split(".")[0] == "tank":
            c, s = o.matrix_world.translation, o.matrix_world.to_scale()
            # the cube mesh spans -1..1 (USD size 2) or -0.5..0.5 depending on the importer
            half = Vector([abs(v) for v in s]) * max(abs(v.co.x) for v in o.data.vertices)
            o.hide_render = True
            o.hide_viewport = True
            return tuple(c - half), tuple(c + half)
    return None


def fluid_bounds(clouds) -> tuple | None:
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in clouds:
        e = o.evaluated_get(dg)
        mw = o.matrix_world
        if hasattr(e.data, "points"):
            pts += [mw @ p.co for p in e.data.points]
    if not pts:
        return None
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    return tuple(lo), tuple(hi)


def build_tank(lo, hi) -> None:
    glass = principled("Glass", **{"Base Color": (0.96, 1.0, 0.99, 1), "Roughness": 0.0, "IOR": 1.5,
                                   "Transmission Weight": 1.0})  # fmt: skip
    frame = principled("Frame", **{"Base Color": (0.02, 0.02, 0.022, 1), "Metallic": 1.0, "Roughness": 0.35})
    t, (x0, y0, z0), (x1, y1, z1) = GLASS_T, lo, hi
    top = z0 + 0.62 * (z1 - z0)  # walls a little above the water, not the full simulated height
    box("GlassFloor", (x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), glass)
    box("GlassXlo", (x0 - t, y0 - t, z0), (x0, y1 + t, top), glass)
    box("GlassXhi", (x1, y0 - t, z0), (x1 + t, y1 + t, top), glass)
    box("GlassYlo", (x0, y0 - t, z0), (x1, y0, top), glass)
    box("GlassYhi", (x0, y1, z0), (x1, y1 + t, top), glass)
    f = 0.018
    for x in (x0 - t - f, x1 + t):
        for y in (y0 - t - f, y1 + t):
            box("Post", (x, y, z0 - t - 0.04), (x + f, y + f, top), frame)
    box("Base", (x0 - t - f - 0.02, y0 - t - f - 0.02, z0 - t - 0.06), (x1 + t + f + 0.02, y1 + t + f + 0.02, z0 - t), frame)


def dress_boxes() -> int:
    """Bevel and colour every rigid box the cache brought in (Xform with a cube child)."""
    n = 0
    for o in sorted(bpy.data.objects, key=lambda o: o.name):
        if o.type != "MESH" or o.name.split(".")[0] == "tank" or o.hide_render or o.name.startswith(("Glass", "Post", "Base", "Floor", "Backdrop")):
            continue
        if not o.parent or o.parent.type != "EMPTY":
            continue
        r, g, b = BOX_COLOURS[n % len(BOX_COLOURS)]
        o.data.materials.clear()
        o.data.materials.append(principled(f"Box_{o.parent.name}", **{"Base Color": (r, g, b, 1), "Roughness": 0.45}))
        bev = o.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.004
        bev.segments = 3
        bev.affect = "EDGES"
        n += 1
    return n


def studio(lo, hi) -> bpy.types.Object:
    c = (Vector(lo) + Vector(hi)) / 2
    size = max(Vector(hi) - Vector(lo))
    floor_z = lo[2] - GLASS_T - 0.06
    bpy.ops.mesh.primitive_plane_add(size=1)
    floor = bpy.context.active_object
    floor.name = "Floor"
    floor.scale = (14 * size, 14 * size, 1)
    floor.location = (c.x, c.y, floor_z)
    floor.data.materials.append(principled("Floor", **{"Base Color": (0.01, 0.011, 0.012, 1), "Roughness": 0.18}))

    # a soft gradient backdrop behind the tank: water reads through refraction against it
    m = bpy.data.materials.new("Backdrop")
    m.use_nodes = True
    nt = m.node_tree
    for node in list(nt.nodes):
        if node.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(node)
    em, tc, sep, ramp = (nt.nodes.new(t) for t in ("ShaderNodeEmission", "ShaderNodeTexCoord", "ShaderNodeSeparateXYZ",
                                                  "ShaderNodeValToRGB"))  # fmt: skip
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].color = (0.01, 0.012, 0.016, 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (0.62, 0.72, 0.82, 1)
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
    em.inputs["Strength"].default_value = 2.2
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    bpy.ops.mesh.primitive_plane_add(size=1)
    bd = bpy.context.active_object
    bd.name = "Backdrop"
    bd.scale = (7.5 * size, 1.8 * size, 1)
    bd.rotation_euler = (math.radians(90), 0, math.radians(-14))
    bd.location = (c.x - 0.4 * size, c.y + 2.0 * size, floor_z + 0.8 * size)
    bd.data.materials.append(m)

    key = bpy.data.lights.new("Key", "AREA")
    key.energy = 400.0 * size * size
    key.size = 1.5 * size
    ko = bpy.data.objects.new("Key", key)
    ko.location = (c.x - 0.6 * size, c.y - 0.8 * size, lo[2] + 2.2 * size)
    bpy.context.scene.collection.objects.link(ko)
    aim(ko, c)

    cam = bpy.data.cameras.new("Camera")
    cam.lens = 50
    co = bpy.data.objects.new("Camera", cam)
    bpy.context.scene.collection.objects.link(co)
    co.location = c + Vector((0.55, -1.45, 0.62)) * (1.75 * size)
    aim(co, c + Vector((0, 0, -0.12 * size)))
    bpy.context.scene.camera = co

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.02, 0.022, 0.026, 1)
    bpy.context.scene.world = world
    return co


def aim(obj, target) -> None:
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (Vector(target) - obj.location).to_track_quat("-Z", "Y")


# -- render -----------------------------------------------------------------------------------


def use_gpu(device: str) -> str:
    """Cycles on the GPU when asked or available (OptiX, then CUDA, HIP, Metal, oneAPI); else CPU."""
    scn = bpy.context.scene
    scn.cycles.device = "CPU"
    if device == "CPU":
        return "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return "CPU"
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except (TypeError, ValueError):
            continue
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            scn.cycles.device = "GPU"
            return kind
    if device == "GPU":
        print("orrun-fx: no GPU found for Cycles, rendering on the CPU", file=sys.stderr)
    return "CPU"


def build(a: argparse.Namespace) -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    try:
        result = bpy.ops.wm.usd_import(filepath=a.cache, import_guide=True)  # the tank is a guide prim
    except TypeError:
        result = bpy.ops.wm.usd_import(filepath=a.cache)
    if "FINISHED" not in result:
        raise RuntimeError(f"Blender could not import {a.cache}")
    scn = bpy.context.scene
    start, end = scn.frame_start, scn.frame_end
    scn.frame_set(start)
    clouds = [o for o in bpy.data.objects if o.type == "POINTCLOUD"]
    tank = find_tank() or fluid_bounds(clouds)  # before meshing: afterwards the clouds evaluate to meshes
    mesh_fluids(water_material())
    if tank is None:
        raise RuntimeError("the cache has no tank and no fluid to frame")
    build_tank(*tank)
    boxes = dress_boxes()
    studio(*tank)
    w, h = (int(v) for v in a.res.lower().split("x"))
    scn.render.engine = "CYCLES"
    scn.render.resolution_x, scn.render.resolution_y = w, h
    scn.render.resolution_percentage = 100
    scn.render.image_settings.file_format = "PNG"
    scn.cycles.samples = a.samples
    scn.cycles.use_denoising = True
    scn.cycles.max_bounces = 16
    scn.cycles.transmission_bounces = 16
    scn.cycles.volume_bounces = 4
    scn.view_settings.view_transform = "AgX"
    device = use_gpu(a.device)
    frames = parse_frames(a.frames, start, end)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=a.blend)
    return {"start": start, "end": end, "frames": frames, "fluids": len(clouds), "boxes": boxes, "device": device}


def render(a: argparse.Namespace, frames: list[int]) -> list[str]:
    scn = bpy.context.scene
    written = []
    for f in frames:
        scn.frame_set(f)
        path = a.out.replace("####", f"{f:04d}") if "####" in a.out else f"{a.out}_{f:04d}"
        if not path.lower().endswith(".png"):
            path += ".png"
        scn.render.filepath = path
        bpy.ops.render.render(write_still=True)
        written.append(path)
        print(f"orrun-fx: frame {f} -> {path}", flush=True)
    return written


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    a = args(argv)
    info = build(a)
    print(f"orrun-fx: frames {info['start']}-{info['end']}, {info['fluids']} fluid(s), {info['boxes']} box(es), "
          f"Cycles on {info['device']}", flush=True)  # fmt: skip
    if not a.no_render:
        render(a, info["frames"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
