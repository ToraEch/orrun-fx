# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx.look: the one set of materials, lights and colour settings every renderer reads."""

import ast
import json
import math
from pathlib import Path

import pytest

from orrunfx import look as L
from orrunfx.cloth import materials as cloth_materials
from orrunfx.destruction import crumple, debris

ROOT = Path(__file__).resolve().parents[2]


def test_studio_look_is_what_lit_showed_before():
    """Moving the viewport's constants into the look must not change the picture."""
    s = L.studio_look()
    key = s.key()
    assert key is not None and key.kind == "sun"
    assert key.radiance_scale() == pytest.approx((3.2, 3.05, 2.85))
    old = (0.45, -0.55, 0.70)
    n = math.sqrt(sum(x * x for x in old))
    assert key.towards() == pytest.approx(tuple(x / n for x in old))
    assert s.exposure_scale() == pytest.approx(1.25)
    assert s.floor.base_color == pytest.approx((0.2, 0.2, 0.205), abs=0.006)
    assert (s.world.zenith, s.world.horizon, s.world.ground) == ((0.13, 0.14, 0.16), (0.34, 0.345, 0.355),
                                                                  (0.07, 0.07, 0.072))  # fmt: skip
    assert s.view == "AgX" and s.working_space == "Rec709"


def test_snow_day_look_is_a_clear_winter_noon(tmp_path):
    """Snow's light (docs/MPM.md "Look"): the real sun disc 35 degrees up, a sky far dimmer than the sun and blue,
    and it saves and loads like any look."""
    s = L.LOOKS["snow_day"]()
    key = s.key()
    assert key.kind == "sun" and key.size == pytest.approx(0.53)
    assert math.degrees(math.asin(key.towards()[2])) == pytest.approx(35.0, abs=0.5)
    up = [1.1 * z + 0.4 * h for z, h in zip(s.world.zenith, s.world.horizon)]  # film.slang ambient() facing up
    assert 0.1 < math.pi * sum(up) / 3 / (key.power * key.towards()[2]) < 0.3
    assert up[2] > 1.5 * up[0]
    s.to_json(tmp_path / "snow.json")
    assert L.load_look(tmp_path / "snow.json") == s


def test_json_round_trip_and_unknown_fields_are_ignored(tmp_path):
    s = L.studio_look()
    s.materials["hero_skin"] = L.material("skin")
    s.lights.append(L.Light("rim", "spot", power=500, spot_angle=30))
    path = tmp_path / "look.json"
    s.to_json(path)
    assert L.load_look(path) == s
    d = json.loads(path.read_text())
    d["from_the_future"] = 1
    d["lights"][0]["new_thing"] = 2
    assert L.look_from_dict(d) == s


def test_every_physical_material_the_solvers_name_has_a_look():
    names = set(cloth_materials.SHEETS) | set(cloth_materials.RIGIDS) | set(debris.DUST) | set(crumple.SHEETS)
    missing = sorted(n for n in names if n not in L.LIBRARY)
    assert not missing, f"add these to orrunfx.look.LIBRARY: {missing}"


def test_library_values_are_physical():
    for m in L.LIBRARY.values():
        assert all(0.0 <= c <= 1.0 for c in m.base_color), m.name
        assert 0.0 <= m.roughness <= 1.0 and 1.0 <= m.ior <= 3.0, m.name
        if m.metallic == 0.0 and m.transmission_weight == 0.0:
            assert max(m.base_color) <= 0.9, f"{m.name}: no real diffuse surface is whiter than ~0.9"


def test_unknown_names_are_neutral_and_scene_overrides_win():
    assert L.material("unobtainium").base_color == (0.5, 0.5, 0.5)
    assert L.material(None) is L.NEUTRAL
    s = L.studio_look()
    red = L.Material("cotton", base_color=(0.8, 0.05, 0.05))
    s.materials["cotton"] = red
    assert s.material("cotton") is red and s.material("denim") is L.LIBRARY["denim"]


def test_bad_kinds_are_refused():
    with pytest.raises(ValueError):
        L.Light("x", "laser")
    with pytest.raises(ValueError):
        L.World(kind="skybox")
    with pytest.raises(ValueError):
        L.Look(working_space="P3")


def test_blender_inputs_match_principled_v2_and_the_bpy_side():
    """The Cycles export runs in Blender's own Python, so it keeps its own copy of the table."""
    m = L.material("skin").blender_inputs()
    assert m["Base Color"][3] == 1.0 and m["Subsurface Weight"] == 1.0
    src = (ROOT / "src/orrunfx/render/blender_look.py").read_text()
    tree = ast.parse(src)
    table = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "BLENDER_INPUTS")
    assert ast.literal_eval(table) == L.BLENDER_INPUTS


def test_colour_helpers():
    for c in (0.0, 0.002, 0.2, 0.5, 1.0):
        assert L.srgb_to_linear(L.linear_to_srgb(c)) == pytest.approx(c, abs=1e-6)
    assert L.to_working((1.0, 1.0, 1.0), "ACEScg") == pytest.approx((1.0, 1.0, 1.0), abs=2e-3)
    assert L.to_working((0.2, 0.3, 0.4), "Rec709") == (0.2, 0.3, 0.4)
    assert L.LIBRARY["cotton"].display_rgb() == pytest.approx((0.78, 0.76, 0.72), abs=1e-6)


def test_look_is_plain_data():
    """Every renderer may import it, so it must not pull in GL, Qt, Warp, Blender or the experimental tree."""
    src = (ROOT / "src/orrunfx/look/__init__.py").read_text()
    mods = {a.name.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"__future__", "json", "math", "dataclasses", "pathlib"}, mods
