"""The Blender exporter, run in a real Blender (the bpy module from PyPI, same version as the studio's)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from orrunfx.audio.acoustics.geometry import AcousticScene

bpy = pytest.importorskip("bpy")
SCRIPT = Path(__file__).resolve().parents[3] / "src" / "orrunfx" / "audio" / "blender" / "export_acoustics.py"


@pytest.fixture
def ex():
    spec = importlib.util.spec_from_file_location("export_acoustics", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return mod


def cube(name, size, location, material=None, **props):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    o = bpy.context.object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if material:
        m = bpy.data.materials.get(material) or bpy.data.materials.new(material)
        o.data.materials.append(m)
    for k, v in props.items():
        o[k] = v
    return o


def test_room_with_camera_speaker_and_tags(ex, tmp_path):
    cube("Room", (8, 6, 3), (4, 3, 1.5), "Concrete_Wall.001")
    rug = cube("Rug", (2, 3, 0.02), (4, 3, 0.02), "Fabric_Red", orrun_acoustic="carpet")
    rug.data.materials[0]["orrun_preset"] = "wool"  # the object's own acoustic tag wins
    sofa = cube("Sofa", (2, 1, 0.8), (2, 5, 0.4), "Leather_Brown")
    sofa["orrun_preset"] = "upholstery"
    bpy.ops.object.speaker_add(location=(2, 2, 1.5))
    bpy.ops.object.camera_add(location=(6, 4, 1.6), rotation=(np.pi / 2, 0, np.pi / 2))  # looking down -X
    ghost = cube("Hidden", (1, 1, 1), (1, 1, 1), "Glass")
    ghost.hide_render = True
    ign = cube("Ignored", (1, 1, 1), (7, 1, 1), "Glass", orrun_acoustics="ignore")
    assert ign
    out = tmp_path / "set.npz"
    r = ex.export(str(out))
    assert r["sources"] == 1 and r["listeners"] == 1 and r["triangles"] == 36
    s = AcousticScene.load(out)
    mats = {m["label"]: m["material"] for m in s.summary()["materials"]}
    assert mats == {"Concrete_Wall.001": "concrete", "carpet": "carpet", "upholstery": "upholstery"}
    cam = s.listeners[0]
    assert np.allclose(cam.position, (6, 4, 1.6), atol=1e-5) and np.allclose(cam.ahead, (-1, 0, 0), atol=1e-5)
    assert np.allclose(cam.up, (0, 0, 1), atol=1e-5)
    assert np.allclose(s.sources[0].position, (2, 2, 1.5))
    lo, hi = s.bounds()
    assert np.allclose(lo, (0, 0, 0)) and np.allclose(hi, (8, 6, 3))


def test_modifiers_are_applied_and_units_scaled(ex, tmp_path):
    o = cube("Wall", (1, 1, 1), (0, 0, 0), "brick")
    o.modifiers.new("arr", "ARRAY").count = 3
    bpy.context.scene.unit_settings.scale_length = 0.01  # a set modelled in centimetres
    r = ex.export(str(tmp_path / "w.npz"))
    s = AcousticScene.load(tmp_path / "w.npz")
    assert r["triangles"] == 36
    lo, hi = s.bounds()
    assert hi[0] - lo[0] == pytest.approx(0.03)


def test_multi_material_mesh_keeps_each_slot(ex, tmp_path):
    o = cube("Box", (1, 1, 1), (0, 0, 0), "wood")
    o.data.materials.append(bpy.data.materials.new("glass"))
    o.data.polygons[0].material_index = 1
    ex.export(str(tmp_path / "m.npz"))
    s = AcousticScene.load(tmp_path / "m.npz")
    by = dict(zip(s.labels, s.area_by_label(), strict=True))
    assert by == pytest.approx({"wood": 5.0, "glass": 1.0})


def test_marked_listener_and_source_objects(ex, tmp_path):
    bpy.ops.object.empty_add(location=(1, 2, 3))
    bpy.context.object["orrun_sound_source"] = True
    bpy.context.object.name = "MouthEmpty"
    bpy.ops.object.empty_add(location=(3, 2, 1))
    bpy.context.object["orrun_listener"] = 1
    r = ex.export(str(tmp_path / "e.npz"))
    s = AcousticScene.load(tmp_path / "e.npz")
    assert r["triangles"] == 0 and s.sources[0].name == "MouthEmpty" and len(s.listeners) == 1


def test_frame_argument_moves_animated_objects(ex, tmp_path):
    o = cube("Door", (1, 0.05, 2), (0, 0, 1), "wood")
    o.location = (0, 0, 1)
    o.keyframe_insert("location", frame=1)
    o.location = (5, 0, 1)
    o.keyframe_insert("location", frame=10)
    ex.export(str(tmp_path / "f.npz"), frame=10)
    lo, _ = AcousticScene.load(tmp_path / "f.npz").bounds()
    assert lo[0] == pytest.approx(4.5)


def test_main_parses_arguments(ex, tmp_path, capsys):
    cube("A", (1, 1, 1), (0, 0, 0), "rock")
    ex.main(["--out", str(tmp_path / "c.npz")])
    assert "ORRUNFX_ACOUSTICS" in capsys.readouterr().out


def test_script_imports_no_orrunfx():
    src = SCRIPT.read_text(encoding="utf-8")
    assert "orrunfx" not in [ln.split()[1].split(".")[0] for ln in src.splitlines()
                             if ln.startswith(("import ", "from "))]
    assert sys.version_info >= (3, 11)
