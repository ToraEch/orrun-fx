# SPDX-License-Identifier: GPL-3.0-or-later
"""Orrun FX Sound: physically based sound for Blender rigid-body and liquid simulations.

Install this file as a Blender add-on (Edit > Preferences > Add-ons > Install from Disk). It needs
Orrun FX installed in a normal Python (set its path in the add-on preferences, or ORRUNFX_PYTHON):
the sound engine runs there, not inside Blender.

In the 3D view's sidebar (N) under **Orrun Sound**:

1. Give objects a sound material (Object properties > Orrun Sound, or the ``orrun:sound_material``
   custom property the sim-ready tags use). Sheet-metal parts are ``shell`` with a thickness.
2. **Bake Sound** steps the rigid-body simulation over the frame range, writes a sound bake (meshes and
   motion), runs the Orrun FX engine on it, and places one speaker per sounding object, parented to it,
   with its stem starting at the first frame. Or it puts the mix in the Video Sequencer.
3. Liquids: a Mantaflow liquid domain that keeps its FLIP particles (the domain's use_flip_particles),
   or any object with a particle system tagged ``orrun:liquid``, is read as water: splashing
   particles trap air bubbles, and rigid bodies plunging in make a plop.

Only bpy and numpy are imported here, so the add-on works in any Blender 4.2 or later.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatProperty, StringProperty

bl_info = {
    "name": "Orrun FX Sound",
    "author": "Orrun FX",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Orrun Sound",
    "description": "Physically based sound for rigid-body and liquid simulations (modal synthesis, bubbles)",
    "category": "Physics",
}

FORMAT = "orrunfx-sound-bake-1"
# keep in step with orrunfx.audio.modal.materials (a test checks)
MATERIALS = ("auto", "ceramic", "glass", "wood", "plastic", "iron", "polycarbonate", "steel", "brass", "aluminium",
             "titanium", "concrete", "stone", "leather", "rubber")  # fmt: skip
COLLECTION = "Orrun Sound"


# -- reading the scene ------------------------------------------------------------------------


def sound_material(obj) -> str:
    """The object's sound material: the add-on's own setting, then the sim-ready tags, then auto."""
    own = getattr(obj, "orrun_sound_material", "auto")
    if own and own != "auto":
        return own
    for key in ("orrun:sound_material", "orrun:preset", "orrun_sound_material"):
        v = obj.get(key)
        if isinstance(v, str) and v.lower() in MATERIALS:
            return v.lower()
    return "auto"


def form_and_thickness(obj) -> tuple[str, float]:
    form = getattr(obj, "orrun_sound_form", "auto")
    tags = str(obj.get("orrun:form", "")).lower()
    thickness = float(getattr(obj, "orrun_sound_thickness", 0.0) or obj.get("orrun:thickness", 0.0) or 0.0)
    if form == "auto":
        form = "shell" if tags in ("shell", "sheet", "thin") else "solid"
    if form == "shell" and thickness <= 0:
        for mod in obj.modifiers:
            if mod.type == "SOLIDIFY":
                thickness = abs(float(mod.thickness))
                break
    if form == "shell" and thickness <= 0:
        thickness = 0.002
    return form, thickness


def _is_fluid_part(obj) -> bool:
    return any(m.type == "FLUID" and m.fluid_type in ("DOMAIN", "FLOW") for m in obj.modifiers)


def liquid_source(scene):
    """The object whose particles are the liquid: a Mantaflow domain with FLIP particles, or an object
    tagged ``orrun:liquid`` that has a particle system. None if the scene has no liquid."""
    for obj in scene.objects:
        if obj.type == "MESH" and obj.particle_systems and (obj.get("orrun:liquid") or _is_domain_with_flip(obj)):
            return obj
    return None


def _is_domain_with_flip(obj) -> bool:
    liquid = any(m.type == "FLUID" and m.fluid_type == "DOMAIN" and m.domain_settings.domain_type == "LIQUID"
                 for m in obj.modifiers)  # fmt: skip
    return liquid and any(p.settings.type == "FLIP" for p in obj.particle_systems)


def _particles(obj, depsgraph) -> tuple[np.ndarray, np.ndarray]:
    """World positions and velocities of the live particles of the object's liquid particle system."""
    ev = obj.evaluated_get(depsgraph)
    systems = [p for p in ev.particle_systems if p.settings.type == "FLIP"] or list(ev.particle_systems)
    xs, vs = [], []
    for ps in systems:
        pa = ps.particles
        n = len(pa)
        if n == 0:
            continue
        x, v, alive = np.zeros(n * 3), np.zeros(n * 3), np.zeros(n, dtype=np.int32)
        pa.foreach_get("location", x)
        pa.foreach_get("velocity", v)
        try:
            pa.foreach_get("alive_state", alive)
            keep = alive == bpy.types.Particle.bl_rna.properties["alive_state"].enum_items["ALIVE"].value
        except (TypeError, RuntimeError):
            keep = np.ones(n, dtype=bool)
        xs.append(x.reshape(-1, 3)[keep])
        vs.append(v.reshape(-1, 3)[keep])
    if not xs:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.concatenate(xs), np.concatenate(vs)


def sounding_objects(scene, only_selected: bool = False) -> list:
    """Mesh objects that take part in the rigid-body world, plus any tagged with a sound material."""
    out = []
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render or _is_fluid_part(obj) or obj.get("orrun:liquid"):
            continue
        if only_selected and not obj.select_get():
            continue
        if obj.rigid_body is not None or sound_material(obj) != "auto":
            out.append(obj)
    return out


def _decompose(matrix_world):
    loc, rot, scale = matrix_world.decompose()
    m = np.eye(4)
    m[:3, :3] = np.array(rot.to_matrix())
    m[:3, 3] = np.array(loc)
    return m, np.array(scale)


def _mesh(obj, depsgraph, scale) -> tuple[np.ndarray, np.ndarray]:
    """Triangulated mesh in the object's frame with its scale applied (modifiers included)."""
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        v = np.zeros(len(me.vertices) * 3)
        me.vertices.foreach_get("co", v)
        t = np.zeros(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", t)
    finally:
        ev.to_mesh_clear()
    return v.reshape(-1, 3) * scale[None, :], t.reshape(-1, 3)


def bake(scene, path: str | os.PathLike, frame_start: int | None = None, frame_end: int | None = None,
         objects=None) -> dict:  # fmt: skip
    """Step the scene through its frames and write a sound bake ``.npz``. Returns a summary."""
    objects = list(objects if objects is not None else sounding_objects(scene))
    liquid = liquid_source(scene)
    if not objects and liquid is None:
        raise ValueError("no sounding objects: add rigid bodies, or give meshes a sound material")
    names = [o.name for o in objects]
    if len(set(names)) != len(names):
        raise ValueError("object names must be unique")
    f0 = scene.frame_start if frame_start is None else int(frame_start)
    f1 = scene.frame_end if frame_end is None else int(frame_end)
    if f1 <= f0:
        raise ValueError("the frame range needs at least two frames")
    keep = scene.frame_current
    rbw = scene.rigidbody_world
    if rbw is not None and rbw.point_cache.frame_start > f0:
        raise ValueError(f"the rigid-body cache starts at frame {rbw.point_cache.frame_start}, after {f0}")
    # step from the cache's start so the simulation runs in order
    first = min(f0, rbw.point_cache.frame_start) if rbw is not None else f0
    for f in range(first, f0):
        scene.frame_set(f)
    scene.frame_set(f0)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    meshes, scales = [], []
    for o in objects:
        _, scale = _decompose(o.matrix_world)
        scales.append(scale)
        meshes.append(_mesh(o, depsgraph, scale))
    mats = np.zeros((len(objects), f1 - f0 + 1, 4, 4))
    lx, lv, ln = [], [], []
    for k, f in enumerate(range(f0, f1 + 1)):
        scene.frame_set(f)
        for i, o in enumerate(objects):
            mats[i, k], _ = _decompose(o.matrix_world)
        if liquid is not None:
            x, v = _particles(liquid, bpy.context.evaluated_depsgraph_get())
            lx.append(x)
            lv.append(v)
            ln.append(len(x))
    scene.frame_set(keep)
    meta = []
    for o in objects:
        rb = o.rigid_body
        moving = (rb is not None and rb.type == "ACTIVE") or bool(o.animation_data and o.animation_data.action)
        form, thickness = form_and_thickness(o)
        meta.append({"name": o.name, "dynamic": bool(moving), "mass": float(rb.mass) if rb is not None and moving else 0.0,
                     "material": sound_material(o), "form": form, "thickness": thickness})  # fmt: skip
    arrays = {"format": np.array(FORMAT), "fps": np.array(scene.render.fps / scene.render.fps_base),
              "frame_start": np.array(f0), "names": np.array(names), "meta": np.array(json.dumps(meta)),
              "gravity": np.array(scene.gravity if scene.use_gravity else (0.0, 0.0, 0.0), dtype=np.float64)}  # fmt: skip
    for i, (v, t) in enumerate(meshes):
        arrays[f"v{i}"], arrays[f"f{i}"], arrays[f"m{i}"] = v, t, mats[i]
    if liquid is not None:
        arrays.update(liquid_name=np.array(liquid.name), lq_n=np.array(ln, dtype=np.int64), lq_x=np.concatenate(lx),
                      lq_v=np.concatenate(lv), lq_spacing=np.array(float(liquid.get("orrun:particle_spacing", 0.0))))  # fmt: skip
    path = Path(bpy.path.abspath(str(path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return {"path": str(path), "objects": names, "frames": f1 - f0 + 1, "dynamic": [m["name"] for m in meta if m["dynamic"]],
            "liquid": liquid.name if liquid is not None else None, "particles": max(ln, default=0)}  # fmt: skip


# -- running the engine ------------------------------------------------------------------------


def engine_python() -> str:
    """The Python that has Orrun FX: add-on preference, then ORRUNFX_PYTHON, then python on PATH."""
    try:
        prefs = bpy.context.preferences.addons[__name__].preferences
        if prefs.python:
            return bpy.path.abspath(prefs.python)
    except (KeyError, AttributeError):
        pass
    return os.environ.get("ORRUNFX_PYTHON") or shutil.which("python3") or shutil.which("python") or "python"


def render(bake_path, out_dir, room: str = "", python: str | None = None, max_modes: int = 64,
           timeout: float = 3600) -> dict:  # fmt: skip
    """Run the Orrun FX sound engine on a bake; returns its report."""
    cmd = [python or engine_python(), "-m", "orrunfx.audio.modal.bridge", str(bake_path), "--out", str(out_dir),
           "--max-modes", str(int(max_modes))]  # fmt: skip
    if room:
        cmd += ["--room", room]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"the Orrun FX sound engine failed: {r.stderr.strip()[-2000:] or r.stdout.strip()[-2000:]}")
    report = Path(out_dir) / "report.json"  # stdout also carries Warp's start-up lines
    return json.loads(report.read_text(encoding="utf-8"))


# -- placing the sound ---------------------------------------------------------------------------


def _collection(scene):
    col = bpy.data.collections.get(COLLECTION)
    if col is None:
        col = bpy.data.collections.new(COLLECTION)
    if col.name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def clear(scene) -> int:
    """Remove the speakers and sequencer strips this add-on made."""
    n = 0
    col = bpy.data.collections.get(COLLECTION)
    if col is not None:
        for ob in list(col.objects):
            data = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.speakers.remove(data)
            n += 1
    ed = scene.sequence_editor
    if ed is not None:
        for s in [s for s in ed.strips if s.get("orrun_sound")]:
            ed.strips.remove(s)
            n += 1
    return n


def place(scene, out_dir, placement: str = "speakers") -> list[str]:
    """Put the rendered stems in the scene: a speaker per object (3D) or the mix in the sequencer."""
    out = Path(bpy.path.abspath(str(out_dir)))
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    start = int(report.get("frame_start", scene.frame_start))
    fps = scene.render.fps / scene.render.fps_base
    clear(scene)
    made = []
    if placement == "sequencer":
        ed = scene.sequence_editor_create()
        mix = out / ("mix_room.wav" if (out / "mix_room.wav").is_file() else "mix.wav")
        if mix.is_file():
            used = {s.channel for s in ed.strips}
            channel = next(c for c in range(1, 129) if c not in used)
            s = ed.strips.new_sound("Orrun sound", str(mix), channel, start)
            s["orrun_sound"] = True
            made.append(s.name)
        return made
    col = _collection(scene)
    for name, fname in report.get("stems", {}).items():
        target = scene.objects.get(name)
        path = out / fname
        if not path.is_file():
            continue
        keep = scene.frame_current
        scene.frame_current = start
        bpy.ops.object.speaker_add(location=(0.0, 0.0, 0.0))  # also makes the NLA sound strip at this frame
        scene.frame_current = keep
        spk = bpy.context.view_layer.objects.active
        spk.name = f"{name} sound"
        spk.data.name = f"{name} sound"
        spk.data.sound = bpy.data.sounds.load(str(path), check_existing=True)
        seconds = float(report.get("seconds", 0.0)) or 1.0
        for track in spk.animation_data.nla_tracks:
            for strip in track.strips:
                strip.frame_start_ui = start
                strip.frame_end_ui = start + max(1, round(seconds * fps))
        for c in list(spk.users_collection):
            c.objects.unlink(spk)
        col.objects.link(spk)
        if target is not None:
            spk.parent = target
            spk.matrix_parent_inverse = target.matrix_world.inverted()
            spk.matrix_world = target.matrix_world.copy()
        spk["orrun_sound"] = True
        made.append(spk.name)
    return made


# -- user interface ------------------------------------------------------------------------------


class ORRUNFX_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __name__
    python: StringProperty(name="Orrun FX Python", subtype="FILE_PATH",
                           description="The Python executable that has Orrun FX installed (its .venv)")  # type: ignore  # fmt: skip

    def draw(self, context):
        self.layout.prop(self, "python")


class ORRUNFX_OT_bake_sound(bpy.types.Operator):
    """Bake the rigid-body motion, render its sound with Orrun FX and place it in the scene"""

    bl_idname = "orrunfx.bake_sound"
    bl_label = "Bake Sound"
    bl_options = {"REGISTER"}

    def execute(self, context):
        sc = context.scene
        out = Path(bpy.path.abspath(sc.orrun_sound_dir))
        try:
            info = bake(sc, out / "sound_bake.npz")
            report = render(info["path"], out, sc.orrun_sound_room)
            made = place(sc, out, sc.orrun_sound_placement)
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{report.get('impacts', 0)} impacts, {report.get('slides', 0)} slides, {report.get('bubbles', 0)} bubbles; "
                              f"{len(made)} sound{'s' if len(made) != 1 else ''} placed")  # fmt: skip
        return {"FINISHED"}


class ORRUNFX_OT_clear_sound(bpy.types.Operator):
    """Remove the speakers and strips Orrun FX Sound made"""

    bl_idname = "orrunfx.clear_sound"
    bl_label = "Clear Sound"

    def execute(self, context):
        self.report({"INFO"}, f"removed {clear(context.scene)}")
        return {"FINISHED"}


class ORRUNFX_PT_sound(bpy.types.Panel):
    bl_label = "Orrun Sound"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Orrun Sound"

    def draw(self, context):
        sc, lay = context.scene, self.layout
        lay.prop(sc, "orrun_sound_dir")
        lay.prop(sc, "orrun_sound_room")
        lay.prop(sc, "orrun_sound_placement", expand=True)
        lay.operator(ORRUNFX_OT_bake_sound.bl_idname, icon="SPEAKER")
        lay.operator(ORRUNFX_OT_clear_sound.bl_idname, icon="TRASH")
        ob = context.object
        if ob is not None and ob.type == "MESH":
            box = lay.box()
            box.label(text=ob.name)
            box.prop(ob, "orrun_sound_material")
            box.prop(ob, "orrun_sound_form")
            if ob.orrun_sound_form == "shell":
                box.prop(ob, "orrun_sound_thickness")


CLASSES = (ORRUNFX_AddonPreferences, ORRUNFX_OT_bake_sound, ORRUNFX_OT_clear_sound, ORRUNFX_PT_sound)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    T = bpy.types
    T.Object.orrun_sound_material = EnumProperty(name="Sound material", items=[(m, m.title(), "") for m in MATERIALS],
                                                 default="auto", description="What it sounds like (auto: by its "
                                                 "rigid-body role: steel if it moves, concrete if not)")  # fmt: skip
    T.Object.orrun_sound_form = EnumProperty(name="Form", items=[("auto", "Auto", "From the sim-ready tags"),
                                             ("solid", "Solid", "A chunk of material"),
                                             ("shell", "Sheet", "Thin sheet (sheet metal): its mesh is the mid-surface")],
                                             default="auto")  # fmt: skip
    T.Object.orrun_sound_thickness = FloatProperty(name="Thickness", unit="LENGTH", min=0.0, max=0.2, default=0.0,
                                                   description="Sheet thickness (0: from Solidify, else 2 mm)")  # fmt: skip
    T.Scene.orrun_sound_dir = StringProperty(name="Folder", subtype="DIR_PATH", default="//sound/")
    T.Scene.orrun_sound_room = StringProperty(name="Room", default="",
                                              description="booth, room, workshop, hangar, or a baked impulse-response "
                                              ".wav (Orrun FX acoustics_bake); empty for dry")  # fmt: skip
    T.Scene.orrun_sound_placement = EnumProperty(name="Place", items=[("speakers", "Speakers", "One 3D speaker per object"),
                                                 ("sequencer", "Sequencer", "The mix in the Video Sequencer")])  # fmt: skip


def unregister():
    T = bpy.types
    for owner, props in ((T.Object, ("orrun_sound_material", "orrun_sound_form", "orrun_sound_thickness")),
                         (T.Scene, ("orrun_sound_dir", "orrun_sound_room", "orrun_sound_placement"))):  # fmt: skip
        for p in props:
            if hasattr(owner, p):
                delattr(owner, p)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
