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

A character cache (``splatchar.mesh_cache``: a ``Skin`` mesh carried by the skin sheet, rigid
``Implants``, optional cameras, and ``<cache>.look.json`` beside it) gets a portrait studio instead:
a skin material with random-walk subsurface scattering and UDIM textures, steel implants, a
three-point softbox setup on a seamless backdrop, and the cache's camera (``--camera``) or one
framing the whole body.
Pass ``--blend out.blend`` to also save the scene for lighting by hand.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
    p.add_argument("--camera", default="", help="character caches: the cache camera to render through")
    p.add_argument("--motion-blur", action="store_true", help="character caches: render with motion blur")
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


# -- characters -------------------------------------------------------------------------------


def look_for(cache: str) -> dict | None:
    """The ``<cache>.look.json`` written beside a character cache, or None."""
    stem, _ = os.path.splitext(cache)
    path = stem + ".look.json"
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        look = json.load(f)
    look["_dir"] = os.path.dirname(os.path.abspath(path))
    return look


def base(o) -> str:
    return o.name.split(".")[0]


def character_parts(look: dict | None = None) -> tuple[list, list]:
    """(skin meshes, implant meshes) the importer made from a character cache. Implants are the
    meshes named after a part in the look file (the importer may fold the part's Xform into them)."""
    skins = [o for o in bpy.data.objects if o.type == "MESH" and base(o) == "Skin"]
    parts = set((look or {}).get("implants", {}))
    implants = [o for o in bpy.data.objects if o.type == "MESH" and base(o) in parts]
    return skins, implants


def texture(nt, look: dict, key: str, colour: bool):
    """An Image Texture node for look[key] (a path with <UDIM>, relative to the look file), or None."""
    rel = look.get("skin", {}).get(key)
    if not isinstance(rel, str) or not rel:
        return None
    path = rel if os.path.isabs(rel) else os.path.join(look["_dir"], rel)
    first = path.replace("<UDIM>", "1001")
    if not os.path.isfile(first):
        print(f"orrun-fx: skin texture {first} is missing", file=sys.stderr)
        return None
    img = bpy.data.images.load(first, check_existing=True)
    if "<UDIM>" in path:
        img.source = "TILED"
        img.filepath = path
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    node.interpolation = "Cubic"
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "st"
    nt.links.new(uv.outputs["UV"], node.inputs["Vector"])
    return node


def skin_material(look: dict) -> bpy.types.Material:
    """Principled BSDF with random-walk skin subsurface; textures from the look file."""
    sk = look.get("skin", {})
    m = bpy.data.materials.new("OrrunSkin")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    methods = [e.identifier for e in b.bl_rna.properties["subsurface_method"].enum_items]
    b.subsurface_method = "RANDOM_WALK_SKIN" if "RANDOM_WALK_SKIN" in methods else "RANDOM_WALK"
    b.inputs["Subsurface Weight"].default_value = float(sk.get("subsurface_weight", 1.0))
    r = sk.get("sss_radius_mm", [3.67, 1.37, 0.68])
    b.inputs["Subsurface Radius"].default_value = tuple(float(v) for v in r)
    b.inputs["Subsurface Scale"].default_value = 0.001  # mm -> m
    b.inputs["IOR"].default_value = float(sk.get("ior", 1.4))
    if "Subsurface IOR" in b.inputs:
        b.inputs["Subsurface IOR"].default_value = float(sk.get("ior", 1.4))
    b.inputs["Base Color"].default_value = (*[float(v) for v in sk.get("base_color", [0.45, 0.3, 0.24])], 1.0)
    b.inputs["Roughness"].default_value = float(sk.get("roughness", 0.5)) if not isinstance(sk.get("roughness"), str) else 0.5
    spec = sk.get("specular", 0.5)
    b.inputs["Specular IOR Level"].default_value = float(spec) if not isinstance(spec, str) else 0.5
    alb = texture(nt, look, "albedo", True)
    if alb is not None:
        nt.links.new(alb.outputs["Color"], b.inputs["Base Color"])
    rough = texture(nt, look, "roughness", False)
    if rough is not None:
        nt.links.new(rough.outputs["Color"], b.inputs["Roughness"])
    spec_t = texture(nt, look, "specular", False)
    if spec_t is not None:
        nt.links.new(spec_t.outputs["Color"], b.inputs["Specular IOR Level"])
    return m


def dress_character(look: dict) -> dict:
    skins, implants = character_parts(look)
    skin = skin_material(look)
    for o in skins:
        o.data.materials.clear()
        o.data.materials.append(skin)
        o.data.shade_smooth()
    metals = look.get("implants", {})
    for o in implants:
        spec = metals.get(base(o), {})
        m = principled(f"Implant_{base(o)}", **{
            "Base Color": (*[float(v) for v in spec.get("base_color", [0.56, 0.57, 0.58])], 1.0),
            "Metallic": float(spec.get("metallic", 1.0)), "Roughness": float(spec.get("roughness", 0.22))})  # fmt: skip
        o.data.materials.clear()
        o.data.materials.append(m)
        o.data.shade_smooth()
    return {"skins": len(skins), "implants": len(implants)}


def character_bounds(skins) -> tuple:
    dg = bpy.context.evaluated_depsgraph_get()
    lo, hi = Vector((1e9, 1e9, 1e9)), Vector((-1e9, -1e9, -1e9))
    for o in skins:
        e = o.evaluated_get(dg)
        for c in e.bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector([min(a, b) for a, b in zip(lo, w)])
            hi = Vector([max(a, b) for a, b in zip(hi, w)])
    return tuple(lo), tuple(hi)


def area_light(name: str, energy: float, size: float, loc, target, colour=(1, 1, 1)):
    li = bpy.data.lights.new(name, "AREA")
    li.energy = energy
    li.size = size
    li.color = colour
    ob = bpy.data.objects.new(name, li)
    ob.location = loc
    bpy.context.scene.collection.objects.link(ob)
    aim(ob, target)
    return ob


def portrait_studio(lo, hi, camera: str = "") -> bpy.types.Object:
    """A seamless grey backdrop, a large key softbox, a fill, a rim, and the camera."""
    c = (Vector(lo) + Vector(hi)) / 2
    h = max(hi[2] - lo[2], 0.3)
    floor_z = lo[2]
    # backdrop: a floor and a wall behind (+Y is the character's back)
    bpy.ops.mesh.primitive_plane_add(size=1)
    bd = bpy.context.active_object
    bd.name = "Backdrop"
    bd.scale = (8 * h, 8 * h, 1)
    bd.location = (c.x, c.y + 2.5 * h, floor_z)
    bd.data.materials.append(principled("Backdrop", **{"Base Color": (0.18, 0.18, 0.18, 1), "Roughness": 0.85}))
    bpy.ops.mesh.primitive_plane_add(size=1)
    wall = bpy.context.active_object
    wall.name = "BackdropWall"
    wall.scale = (8 * h, 4 * h, 1)
    wall.rotation_euler = (math.radians(90), 0, 0)
    wall.location = (c.x, c.y + 1.6 * h, floor_z + 2 * h)
    wall.data.materials.append(bpy.data.materials["Backdrop"])
    head = Vector((c.x, c.y, hi[2] - 0.12 * h))
    area_light("Key", 650.0 * h * h / 3.2, 1.4 * h, (c.x - 1.1 * h, c.y - 1.3 * h, hi[2] + 0.35 * h), head, (1.0, 0.96, 0.92))
    area_light("Fill", 180.0 * h * h / 3.2, 2.0 * h, (c.x + 1.6 * h, c.y - 0.9 * h, c.z), c, (0.92, 0.96, 1.0))
    area_light("Rim", 500.0 * h * h / 3.2, 0.8 * h, (c.x + 0.6 * h, c.y + 1.2 * h, hi[2] + 0.2 * h), head)
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.03, 0.032, 0.035, 1)
    bpy.context.scene.world = world
    cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
    chosen = next((o for o in cams if camera and base(o) == camera), None)
    if camera and chosen is None:
        raise RuntimeError(f"no camera {camera!r} in the cache (it has {[base(o) for o in cams]})")
    if chosen is None:
        cam = bpy.data.cameras.new("Camera")
        cam.lens = 50
        chosen = bpy.data.objects.new("Camera", cam)
        bpy.context.scene.collection.objects.link(chosen)
        fov = 2 * math.atan(cam.sensor_width / 2 / cam.lens)
        dist = 0.62 * h / math.tan(fov / 2) * 1.05
        chosen.location = c + Vector((-0.42, -1.0, 0.05)).normalized() * dist
        aim(chosen, c)
    chosen.data.clip_start = 0.01
    bpy.context.scene.camera = chosen
    return chosen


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
    look = look_for(a.cache)
    skins, _ = character_parts()
    extra: dict = {}
    clouds = [o for o in bpy.data.objects if o.type == "POINTCLOUD"]
    boxes = 0
    if look is not None or skins:
        extra = dress_character(look or {"_dir": os.path.dirname(a.cache)})
        portrait_studio(*character_bounds(skins), camera=getattr(a, "camera", ""))
        scn.render.use_motion_blur = bool(getattr(a, "motion_blur", False))
    else:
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
    return {"start": start, "end": end, "frames": frames, "fluids": len(clouds), "boxes": boxes, "device": device,
            **extra}  # fmt: skip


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
