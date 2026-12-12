# SPDX-License-Identifier: GPL-3.0-or-later
"""The Blender add-on, in real Blender (bpy): bake a rigid-body drop, render it with the engine, place speakers."""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from orrunfx.audio.modal import bridge, materials  # noqa: E402
from orrunfx.audio.modal.blender import orrunfx_sound as addon  # noqa: E402

ADDON = Path(addon.__file__)


@pytest.fixture(scope="module", autouse=True)
def registered():
    addon.register()
    yield
    addon.unregister()


def new_scene(fps=24, frames=36):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = fps, 1.0
    sc.frame_start, sc.frame_end = 1, frames
    return sc


def cube(name, size, loc, rigid=None, mass=1.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = size
    if rigid:
        bpy.ops.rigidbody.object_add(type=rigid)
        ob.rigid_body.mass = mass
        ob.rigid_body.restitution = 0.4
        ob.rigid_body.collision_shape = "BOX"
    return ob


def drop_scene(frames=36):
    """A 20 cm steel box dropped 1 m onto a passive concrete slab."""
    sc = new_scene(frames=frames)
    cube("slab", (4, 4, 0.2), (0, 0, -0.1), "PASSIVE")
    box = cube("box", (0.2, 0.2, 0.2), (0, 0, 1.1), "ACTIVE", mass=2.0)
    box.orrun_sound_material = "steel"
    sc.rigidbody_world.point_cache.frame_end = frames
    return sc


def test_addon_has_only_blender_and_numpy_imports():
    tree = ast.parse(ADDON.read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"__future__", "json", "os", "shutil", "subprocess", "pathlib", "bpy", "numpy"}, mods
    assert "orrunfx" not in mods and "PySide6" not in mods


def test_bl_info_and_materials_match_the_engine():
    tree = ast.parse(ADDON.read_text(encoding="utf-8"))
    names = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]
    assert "bl_info" in names
    assert addon.bl_info["blender"] >= (4, 2, 0)
    assert set(addon.MATERIALS) == {"auto"} | set(materials.MATERIALS)
    assert addon.FORMAT == bridge.FORMAT


def test_tags_choose_material_and_form():
    new_scene()
    ob = cube("panel", (1, 1, 0.01), (0, 0, 0))
    assert addon.sound_material(ob) == "auto"
    ob["orrun:preset"] = "Brass"
    assert addon.sound_material(ob) == "brass"
    ob["orrun:preset"] = "unobtainium"  # unknown tags are ignored
    assert addon.sound_material(ob) == "auto"
    ob.orrun_sound_material = "glass"
    assert addon.sound_material(ob) == "glass"
    assert addon.form_and_thickness(ob) == ("solid", 0.0)
    ob["orrun:form"] = "shell"
    assert addon.form_and_thickness(ob) == ("shell", 0.002)
    mod = ob.modifiers.new("thick", "SOLIDIFY")
    mod.thickness = 0.004
    form, t = addon.form_and_thickness(ob)
    assert form == "shell" and t == pytest.approx(0.004)
    ob.orrun_sound_thickness = 0.003
    assert addon.form_and_thickness(ob)[1] == pytest.approx(0.003)


def test_sounding_objects_are_rigid_bodies_or_tagged():
    drop_scene()
    cube("prop", (1, 1, 1), (5, 0, 0))
    tagged = cube("bell", (1, 1, 1), (8, 0, 0))
    tagged["orrun:sound_material"] = "brass"
    names = {o.name for o in addon.sounding_objects(bpy.context.scene)}
    assert names == {"slab", "box", "bell"}


def test_bake_reads_motion_meshes_and_settings(tmp_path):
    sc = drop_scene()
    sc.gravity = (0, 0, -9.0)
    info = addon.bake(sc, tmp_path / "b.npz")
    assert info["frames"] == 36 and info["dynamic"] == ["box"]
    s = bridge.BakedScene.load(tmp_path / "b.npz")
    assert s.fps == 24 and s.frame_start == 1 and s.gravity == pytest.approx((0, 0, -9.0))
    box = next(o for o in s.objects if o.name == "box")
    slab = next(o for o in s.objects if o.name == "slab")
    assert box.dynamic and box.mass == pytest.approx(2.0) and box.material == "steel"
    assert not slab.dynamic and slab.material == "auto"
    # scale lives in the vertices, the matrices are rigid
    assert np.ptp(box.vertices, axis=0) == pytest.approx([0.2, 0.2, 0.2], abs=1e-6)
    assert np.ptp(slab.vertices, axis=0) == pytest.approx([4, 4, 0.2], abs=1e-6)
    r = box.matrices[:, :3, :3]
    assert np.abs(np.einsum("nij,nkj->nik", r, r) - np.eye(3)).max() < 1e-5
    z = box.matrices[:, 2, 3]
    assert z[0] == pytest.approx(1.1, abs=1e-3)
    assert z.min() == pytest.approx(0.1, abs=0.03)  # comes to rest on the slab
    # the scene is left on the frame it was on
    assert sc.frame_current == 1


def test_bake_refuses_bad_ranges_and_empty_scenes(tmp_path):
    sc = new_scene()
    with pytest.raises(ValueError, match="no sounding objects"):
        addon.bake(sc, tmp_path / "x.npz")
    drop_scene()
    with pytest.raises(ValueError, match="two frames"):
        addon.bake(bpy.context.scene, tmp_path / "x.npz", 5, 5)


def test_baked_drop_makes_a_hit_on_the_slab(tmp_path):
    sc = drop_scene()
    addon.bake(sc, tmp_path / "b.npz")
    ev = bridge.events_from_motion(bridge.BakedScene.load(tmp_path / "b.npz"))
    hits = [e for e in ev.events if e.kind == "impact"]
    assert hits, "the drop should hit the slab"
    first = min(hits, key=lambda e: e.time)
    # 1 m free fall: 0.45 s, about 4.4 m/s
    assert first.time == pytest.approx(np.sqrt(2 * 1.0 / 9.81), abs=0.06)
    assert {first.a, first.b} == {"box", "slab"}


def test_render_runs_the_engine_and_places_speakers(tmp_path):
    sc = drop_scene()
    info = addon.bake(sc, tmp_path / "sound_bake.npz")
    report = addon.render(info["path"], tmp_path, python=sys.executable, max_modes=24)
    assert report["impacts"] >= 1 and (tmp_path / "report.json").is_file()
    made = addon.place(sc, tmp_path)
    assert "box sound" in made
    spk = bpy.data.objects["box sound"]
    assert spk.type == "SPEAKER" and spk.parent == bpy.data.objects["box"]
    assert Path(bpy.path.abspath(spk.data.sound.filepath)).is_file()
    strips = [s for t in spk.animation_data.nla_tracks for s in t.strips]
    assert strips and strips[0].frame_start == pytest.approx(report["frame_start"])
    assert tuple(spk.matrix_world.translation) == pytest.approx(tuple(bpy.data.objects["box"].matrix_world.translation), abs=1e-5)
    assert spk.users_collection[0].name == addon.COLLECTION
    # placing again replaces, never stacks
    again = addon.place(sc, tmp_path)
    assert sorted(again) == sorted(made) and len(bpy.data.collections[addon.COLLECTION].objects) == len(made)
    assert addon.clear(sc) == len(made) and not bpy.data.collections[addon.COLLECTION].objects


def test_sequencer_placement(tmp_path):
    sc = drop_scene()
    addon.bake(sc, tmp_path / "b.npz")
    addon.render(tmp_path / "b.npz", tmp_path, python=sys.executable, max_modes=16)
    made = addon.place(sc, tmp_path, "sequencer")
    assert len(made) == 1
    strip = sc.sequence_editor.strips[made[0]]
    assert strip.type == "SOUND" and (strip.left_handle if hasattr(strip, "left_handle") else strip.frame_final_start) == 1
    assert addon.clear(sc) == 1 and not len(sc.sequence_editor.strips)


def test_render_reports_engine_errors(tmp_path):
    with pytest.raises(RuntimeError, match="sound engine failed"):
        addon.render(tmp_path / "missing.npz", tmp_path, python=sys.executable)


def test_operator_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_PYTHON", sys.executable)
    sc = drop_scene(frames=30)
    sc.orrun_sound_dir = str(tmp_path)
    assert bpy.ops.orrunfx.bake_sound() == {"FINISHED"}
    rep = json.loads((tmp_path / "report.json").read_text())
    assert "box" in rep["stems"]
    assert "box sound" in bpy.data.objects
    assert bpy.ops.orrunfx.clear_sound() == {"FINISHED"}
    assert "box sound" not in bpy.data.objects


def test_operator_reports_failure_without_crashing(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_PYTHON", sys.executable)
    sc = new_scene()
    sc.orrun_sound_dir = str(tmp_path)
    with pytest.raises(RuntimeError, match="no sounding objects"):  # bpy raises the operator's ERROR report
        bpy.ops.orrunfx.bake_sound()


def emitter(name="spout", count=400):
    """A tagged particle emitter: a stream poured from 1 m (the stand-in for a liquid's FLIP particles)."""
    bpy.ops.mesh.primitive_plane_add(size=0.3, location=(0, 0, 1.0))
    em = bpy.context.active_object
    em.name = name
    em.modifiers.new("liquid", "PARTICLE_SYSTEM")
    ps = em.particle_systems[0].settings
    ps.count, ps.frame_start, ps.frame_end, ps.lifetime, ps.normal_factor = count, 1, 10, 200, 0.0
    em["orrun:liquid"] = True
    return em


def test_mantaflow_domain_with_flip_particles_is_the_liquid():
    new_scene()
    dom = cube("tank", (1, 1, 1), (0, 0, 0.5))
    m = dom.modifiers.new("Fluid", "FLUID")
    m.fluid_type = "DOMAIN"
    m.domain_settings.domain_type = "LIQUID"
    # a liquid domain keeps its FLIP particles in a particle system of type FLIP
    assert [p.settings.type for p in dom.particle_systems] == ["FLIP"]
    assert addon._is_domain_with_flip(dom) and addon.liquid_source(bpy.context.scene) == dom
    m.domain_settings.domain_type = "GAS"
    assert not addon._is_domain_with_flip(dom)
    assert dom not in addon.sounding_objects(bpy.context.scene)  # fluid parts never ring as solids


def test_bake_records_liquid_particles(tmp_path):
    sc = drop_scene(frames=24)
    em = emitter()
    assert addon.liquid_source(sc) == em and em not in addon.sounding_objects(sc)
    info = addon.bake(sc, tmp_path / "b.npz")
    assert info["liquid"] == "spout" and 390 <= info["particles"] <= 400
    s = bridge.BakedScene.load(tmp_path / "b.npz")
    q = s.liquid
    assert q.name == "spout" and len(q.counts) == 24 and q.counts[0] < q.counts[-1] == info["particles"]
    x, v = q.frame(23)
    assert np.isfinite(x).all() and x[:, 2].max() < 1.0  # falling
    assert v[:, 2].mean() < -5.0  # about g t after a second
    assert {o.name for o in s.objects} == {"slab", "box"}


def test_liquid_only_scene_bakes_and_renders(tmp_path):
    sc = new_scene(frames=20)
    emitter()
    info = addon.bake(sc, tmp_path / "b.npz")
    assert info["objects"] == [] and info["liquid"] == "spout"
    report = addon.render(info["path"], tmp_path, python=sys.executable)
    assert report["impacts"] == 0 and "bubbles" in report
