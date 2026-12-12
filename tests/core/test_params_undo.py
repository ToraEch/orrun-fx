# SPDX-License-Identifier: GPL-3.0-or-later
"""Parameter limits, presets and undo/redo in the command API (no simulation needed)."""

import json

import pytest

from orrunfx.core import params as P
from orrunfx.core.commands import COMMANDS, CommandError, Engine


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.08)
    return e


# -- limits ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "param, value",
    [("density", 0.0), ("density", -5.0), ("half_extents", [0.1, -0.1, 0.1]), ("half_extents", [0.1, 0.1]),
     ("velocity", [0, 0, 1000.0]), ("density", "heavy")],
)  # fmt: skip
def test_out_of_limit_values_are_refused(engine, param, value):
    before = engine.get_object("heavy")
    with pytest.raises(CommandError):
        engine.set_param("heavy", param, value)
    assert engine.get_object("heavy") == before
    assert engine.get_history()["undo"] == ["new scene (fluid_tank_gate)"]  # refused edits leave no undo step


def test_fluid_corners_must_stay_ordered(engine):
    with pytest.raises(CommandError, match="above lo"):
        engine.set_param("water", "hi", [1.2, 0.6, 0.0])
    with pytest.raises(CommandError, match="above lo"):
        engine.create_object("fluid_block", "bad", lo=[0, 0, 0], hi=[0.1, -0.1, 0.1])
    with pytest.raises(CommandError, match="above lo"):
        engine.set_tank([0, 0, 0], [1, 1, 0])


def test_spacing_and_fps_limits(engine):
    with pytest.raises(CommandError):
        engine.set_param("water", "spacing", 0.0)
    with pytest.raises(CommandError):
        engine.set_settings(fps=0)
    engine.set_settings(fps=30)
    assert engine.scene.settings.fps == 30


def test_soft_ranges_sit_inside_hard_limits():
    for kind, specs in P.SPECS.items():
        for name, s in specs.items():
            assert s.min <= s.soft_min < s.soft_max <= s.max, (kind, name)
            assert s.step > 0 and s.label


def test_describe_params_is_json(engine):
    d = engine.describe_params()
    json.dumps(d)  # no infinities
    assert d["rigid_box"]["density"]["unit"] == "kg/m³"
    assert d["rigid_box"]["position"]["min"] == -10_000.0  # +-10 km: float32 keeps cm precision
    assert list(engine.describe_params("fluid_block")) == ["fluid_block"]
    with pytest.raises(CommandError):
        engine.describe_params("cloth")


# -- presets -------------------------------------------------------------------------
def test_presets_have_labels_and_build(engine):
    info = engine.describe_presets()
    assert [p["name"] for p in info] == engine.list_presets()
    assert {"fluid_tank_gate", "dam_break", "heavy_splash"} <= set(engine.list_presets())
    for p in info:
        assert p["label"] and p["description"]
        engine.new_scene(preset=p["name"], spacing=0.1)
        assert engine.scene.object_names()
    with pytest.raises(CommandError):
        engine.new_scene(preset="nope")


# -- undo / redo -------------------------------------------------------------------------
def test_undo_redo_param(engine):
    engine.set_param("heavy", "density", 2500.0)
    engine.set_param("heavy", "density", 2000.0)
    assert engine.undo()["undone"] == "set heavy.density"
    assert engine.get_param("heavy", "density") == 2500.0
    engine.undo()
    assert engine.get_param("heavy", "density") == 3000.0
    engine.redo()
    assert engine.get_param("heavy", "density") == 2500.0
    assert engine.get_history()["redo"] == ["set heavy.density"]


def test_undo_create_delete_and_new_scene(engine):
    engine.create_object("rigid_box", "crate", position=[0.5, 0.3, 0.8], half_extents=[0.05, 0.05, 0.05])
    engine.delete_object("light")
    engine.new_scene()
    assert engine.scene.object_names() == []
    engine.undo()
    assert "crate" in engine.scene.object_names() and "light" not in engine.scene.object_names()
    engine.undo()
    assert "light" in engine.scene.object_names()
    engine.undo()
    assert "crate" not in engine.scene.object_names()


def test_new_edit_clears_redo(engine):
    engine.set_param("heavy", "density", 2500.0)
    engine.undo()
    engine.set_param("light", "density", 300.0)
    assert engine.get_history()["redo"] == []
    with pytest.raises(CommandError, match="nothing to redo"):
        engine.redo()


def test_undo_invalidates_the_built_sim(engine):
    engine.sim = object()  # stand-in: any built sim must be dropped
    engine.set_param("heavy", "density", 2500.0)
    engine.sim = object()
    engine.undo()
    assert engine.sim is None


def test_nothing_to_undo():
    with pytest.raises(CommandError, match="nothing to undo"):
        Engine().undo()


def test_undo_history_is_capped(engine, monkeypatch):
    import orrunfx.core.commands as C

    monkeypatch.setattr(C, "UNDO_LIMIT", 5)
    for i in range(10):
        engine.set_param("heavy", "density", 2000.0 + i)
    assert len(engine.get_history()["undo"]) == 5


def test_new_commands_are_exposed():
    for c in ("undo", "redo", "get_history", "describe_params", "describe_presets"):
        assert c in COMMANDS


# -- markers ---------------------------------------------------------------------------
def test_markers_add_rename_remove_and_undo(engine):
    engine.add_marker(24, "impact", "pod hits the ground")
    engine.add_marker(12, "launch")
    assert [m["frame"] for m in engine.list_markers()] == [12, 24]
    engine.add_marker(24, "impact!")  # same frame renames
    assert engine.list_markers()[1]["name"] == "impact!"
    engine.remove_marker(12)
    assert [m["frame"] for m in engine.list_markers()] == [24]
    with pytest.raises(CommandError):
        engine.remove_marker(99)
    with pytest.raises(CommandError):
        engine.add_marker(-1)
    r = engine.undo()
    assert r["resimulate"] is False and len(engine.list_markers()) == 2


def test_marker_undo_keeps_the_cooked_sim(engine):
    class Sim:
        scene = None

    engine.add_marker(5, "x")
    engine.sim = sim = Sim()
    engine.undo()
    assert engine.sim is sim and engine.sim.scene is engine.scene


def test_markers_survive_save_and_load(engine, tmp_path):
    engine.add_marker(7, "beat", "note")
    engine.save_scene(str(tmp_path / "s.json"))
    e2 = Engine()
    e2.load_scene(str(tmp_path / "s.json"))
    assert e2.list_markers() == [{"frame": 7, "name": "beat", "note": "note"}]


def test_unicode_marker_names_round_trip(engine, tmp_path):
    # Windows defaults to a legacy code page; scenes must always be UTF-8
    engine.add_marker(3, "Kestrel’s spell ✦", "Orrun · storm")
    engine.save_scene(str(tmp_path / "u.json"))
    assert "✦" in (tmp_path / "u.json").read_text(encoding="utf-8")
    e2 = Engine()
    e2.load_scene(str(tmp_path / "u.json"))
    assert e2.list_markers()[0]["name"] == "Kestrel’s spell ✦"
