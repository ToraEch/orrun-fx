# SPDX-License-Identifier: GPL-3.0-or-later
"""Render smoke and fire frames (a folder from ``export_gas_sequence``) in Blender Cycles. Runs inside Blender.

    blender --background --factory-startup --python blender_pyro.py -- \
        --dir out/gas --out renders/fire_#### [--frames 12-48] [--samples 256] [--res 1920x1080]

Usually started by ``orrunfx-blender out/gas`` (a folder holding pyro.json). Uses only bpy and the standard
library, so Blender's own Python can run it.

The look, from the grids the gas solver writes:
- soot: Principled Volume density from ``density`` (times ``--density``), a warm grey that scatters light;
- fire: blackbody emission at the real temperature (``temperature`` is kelvin above the air, so the air
  temperature from pyro.json is added back) with strength from ``flame`` (times ``--flame``); hot air
  without flame stays dark, as it does in life;
- a dark, slightly glossy ground that catches the firelight, one cool key light and a camera framing the
  domain from its lower half, where the action usually is.
Pass ``--blend out.blend`` to also save the scene for lighting by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="blender_pyro.py")
    p.add_argument("--dir", required=True, help="folder with pyro.json and gas_####.vdb")
    p.add_argument("--out", required=True, help="output path; #### becomes the frame number")
    p.add_argument("--frames", default="all", help='"all", "12", "1-48", "1-48x2" or "3 4 8" (written frames only)')
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--res", default="1920x1080")
    p.add_argument("--device", default="AUTO", choices=["AUTO", "GPU", "CPU"])
    p.add_argument("--density", type=float, default=6.0, help="soot thickness multiplier")
    p.add_argument("--flame", type=float, default=6.0, help="fire brightness multiplier")
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--key", type=float, default=1.0, help="key light strength multiplier (0 = firelight only)")
    p.add_argument("--blend", default="", help="also save the built scene here")
    p.add_argument("--no-render", action="store_true", help="build (and save) only")
    return p.parse_args(argv)


def parse_frames(text: str, available: list[int]) -> list[int]:
    """Frames to render, kept to the ones the folder has, in the order asked."""
    have = set(available)
    if text.strip().lower() == "all":
        return sorted(have)
    out: list[int] = []
    for part in text.replace(",", " ").split():
        step = 1
        if "x" in part:
            part, s = part.split("x", 1)
            step = max(1, int(s))
        if "-" in part:
            a, b = (int(v) for v in part.split("-", 1))
            out += list(range(a, b + 1, step))
        else:
            out.append(int(part))
    return [f for f in dict.fromkeys(out) if f in have]


def pyro_material(ambient: float, density: float, flame: float) -> bpy.types.Material:
    m = bpy.data.materials.new("Pyro")
    m.use_nodes = True
    nt = m.node_tree
    for node in list(nt.nodes):
        nt.nodes.remove(node)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.46, 0.43, 0.40, 1.0)  # soot scatters a warm grey
    vol.inputs["Absorption Color"].default_value = (0.02, 0.02, 0.02, 1.0)
    vol.inputs["Anisotropy"].default_value = 0.3  # forward scattering, as smoke does
    # the node's own attribute fields multiply its inputs by grids of those names; our links do it instead
    for field in ("Density Attribute", "Color Attribute", "Temperature Attribute"):
        if field in vol.inputs:
            vol.inputs[field].default_value = ""

    def attr(name: str):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = name
        return a.outputs["Fac"]

    def math(op: str, a, b: float):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        nt.links.new(a, n.inputs[0])
        n.inputs[1].default_value = b
        return n.outputs[0]

    nt.links.new(math("MULTIPLY", attr("density"), density), vol.inputs["Density"])
    nt.links.new(math("MULTIPLY", attr("flame"), flame), vol.inputs["Blackbody Intensity"])
    nt.links.new(math("ADD", attr("temperature"), ambient), vol.inputs["Temperature"])
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    return m


def principled(name: str, **inputs) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    for k, v in inputs.items():
        bsdf.inputs[k].default_value = v
    return m


def aim(obj, target) -> None:
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (Vector(target) - obj.location).to_track_quat("-Z", "Y")


def studio(lo, hi, key_strength: float = 1.0) -> bpy.types.Object:
    lo, hi = Vector(lo), Vector(hi)
    c = (lo + hi) / 2
    size = max(hi - lo)
    bpy.ops.mesh.primitive_plane_add(size=1)
    floor = bpy.context.active_object
    floor.name = "Ground"
    floor.scale = (12 * size, 12 * size, 1)
    floor.location = (c.x, c.y, lo.z)
    floor.data.materials.append(principled("Ground", **{"Base Color": (0.035, 0.032, 0.03, 1), "Roughness": 0.55}))

    key = bpy.data.lights.new("Key", "AREA")
    key.energy = 24.0 * size * size * key_strength
    key.size = 2.0 * size
    key.color = (0.75, 0.85, 1.0)  # cool moonlight against warm fire
    ko = bpy.data.objects.new("Key", key)
    ko.location = (c.x - 1.2 * size, c.y + 0.8 * size, hi.z + 0.6 * size)
    bpy.context.scene.collection.objects.link(ko)
    aim(ko, c)

    cam = bpy.data.cameras.new("Camera")
    cam.lens = 40
    co = bpy.data.objects.new("Camera", cam)
    bpy.context.scene.collection.objects.link(co)
    # frame the whole domain height with the ground line inside the shot (a 40 mm lens sees about 14 degrees
    # either side vertically and 24 horizontally), so the base of a fire is never cut off
    target = Vector((c.x, c.y, lo.z + 0.4 * (hi.z - lo.z)))
    reach = max(1.9 * (hi.z - lo.z), 1.2 * max(hi.x - lo.x, hi.y - lo.y))
    co.location = target + Vector((0.35, -1.0, 0.12)).normalized() * reach
    aim(co, target)
    bpy.context.scene.camera = co

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.005, 0.007, 1)
    bpy.context.scene.world = world
    return co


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
    folder = Path(a.dir)
    man = json.loads((folder / "pyro.json").read_text(encoding="utf-8"))
    files = {int(f["frame"]): str((folder / f["file"]).resolve()) for f in man["frames"]}
    if not files:
        raise RuntimeError(f"{folder / 'pyro.json'} lists no frames")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    frames = parse_frames(a.frames, sorted(files))
    if not frames:
        raise RuntimeError(f"none of the frames {a.frames!r} were written; the folder has {sorted(files)}")
    vol = bpy.data.volumes.new("Pyro")
    vol.filepath = files[frames[0]]
    vol.materials.append(pyro_material(float(man["ambient"]), a.density, a.flame))
    obj = bpy.data.objects.new("Pyro", vol)
    scn.collection.objects.link(obj)
    studio(man["lo"], man["hi"], a.key)
    w, h = (int(v) for v in a.res.lower().split("x"))
    scn.render.engine = "CYCLES"
    scn.render.resolution_x, scn.render.resolution_y = w, h
    scn.render.resolution_percentage = 100
    scn.render.image_settings.file_format = "PNG"
    scn.render.fps = int(round(man.get("fps", 24)))
    scn.frame_start, scn.frame_end = min(files), max(files)
    scn.cycles.samples = a.samples
    scn.cycles.use_denoising = True
    scn.cycles.volume_bounces = 2
    scn.cycles.volume_step_rate = 1.0
    scn.cycles.volume_max_steps = 1024
    scn.view_settings.view_transform = "AgX"
    scn.view_settings.exposure = a.exposure
    device = use_gpu(a.device)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.blend).resolve()))
    return {"frames": frames, "files": files, "device": device, "burns": bool(man.get("burns"))}


def render(a: argparse.Namespace, info: dict) -> list[str]:
    scn = bpy.context.scene
    vol = bpy.data.volumes["Pyro"]
    written = []
    for f in info["frames"]:
        scn.frame_set(f)
        vol.filepath = info["files"][f]  # frames may be sparse (every Nth): point at the file itself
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
    print(f"orrun-fx: smoke and fire, {len(info['frames'])} frame(s), Cycles on {info['device']}", flush=True)
    if not a.no_render:
        render(a, info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
