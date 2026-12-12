# SPDX-License-Identifier: GPL-3.0-or-later
"""Pyro presets, the gas nodes in the graph, and the agent commands that make and export smoke and fire."""

import pytest
import warp as wp

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.validate import validate_scene
from orrunfx.gas.presets import PYRO_PRESETS, build, describe
from orrunfx.gas.vdb import read_vdb
from orrunfx.scene.scene import Scene, Settings

wp.config.quiet = True


@pytest.mark.parametrize("name", list(PYRO_PRESETS))
def test_every_preset_builds_a_valid_scene(name):
    dom, sources = build(name, "fx")
    sc = Scene(settings=Settings(device="cpu"))
    sc.add(dom)
    for s in sources:
        sc.add(s)
    validate_scene(sc)
    assert sources and all(s.name.startswith("fx.") for s in sources)
    assert all(dom.lo[i] <= s.center[i] <= dom.hi[i] for s in sources for i in range(3) if not s.attach_to)


def test_scale_keeps_the_look():
    base, (src, *_) = build("campfire", "a")
    big, (bsrc, *_) = build("campfire", "a", position=(1.0, 2.0, 0.0), scale=4.0)
    assert big.voxel_size == pytest.approx(base.voxel_size * 4)  # same voxel count
    assert bsrc.size == pytest.approx(tuple(c * 4 for c in src.size))
    assert bsrc.velocity == pytest.approx(tuple(c * 2 for c in src.velocity))  # Froude: speed ~ sqrt(size)
    assert bsrc.center[:2] == pytest.approx((src.center[0] * 4 + 1.0, src.center[1] * 4 + 2.0))
    fine, _ = build("campfire", "a", detail=2.0)
    assert fine.voxel_size == pytest.approx(base.voxel_size / 2)


def test_bad_preset_values_are_refused():
    with pytest.raises(ValueError, match="unknown pyro preset"):
        build("volcano", "a")
    with pytest.raises(ValueError, match="above 0"):
        build("campfire", "a", scale=0.0)


def test_describe_lists_every_preset():
    assert [d["name"] for d in describe()] == list(PYRO_PRESETS)
    assert all(d["help"] and d["voxel_size"] > 0 for d in describe())


def graph():
    g = G.Graph()
    g.add_node("pyro_preset", "torch", {"preset": "torch", "scale": 0.5})
    g.add_node("gas_solver", "gas_solver")
    g.add_node("output", "output")
    g.connect("torch", "objects", "gas_solver", "objects")
    g.connect("gas_solver", "state", "output", "solvers")
    return g


def test_preset_node_cooks_and_round_trips():
    sc = Scene()
    graph().cook().apply(sc)
    assert [d.name for d in sc.gas_domains] == ["torch"]
    assert {s.name for s in sc.gas_sources} == {s.name for s in build("torch", "torch", scale=0.5)[1]}
    back = Scene()
    G.Graph(G.graph_from_scene(sc)).cook().apply(back)
    assert back.gas_domains == sc.gas_domains and back.gas_sources == sc.gas_sources


def test_two_gas_domains_are_a_clear_error():
    g = graph()
    g.add_node("gas_domain", "air", {"lo": (-1, -1, 0), "hi": (1, 1, 2), "sides": "open"})
    g.connect("air", "objects", "gas_solver", "objects")
    with pytest.raises(G.GraphError, match="gas domain"):
        g.cook()


def test_gas_domain_sides_map_to_closed_walls():
    g = G.Graph()
    g.add_node("gas_domain", "air", {"sides": "walls"})
    g.add_node("gas_source", "puff", {"center": (0, 0, 0.3)})
    g.add_node("gas_solver", "gas_solver")
    g.add_node("output", "output")
    for n in ("air", "puff"):
        g.connect(n, "objects", "gas_solver", "objects")
    g.connect("gas_solver", "state", "output", "solvers")
    sc = g.cook()
    assert set(sc.gas_domains[0].closed) == {"-z", "-x", "+x", "-y", "+y"}
    assert [s.name for s in sc.gas_sources] == ["puff"]


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    e.set_settings(device="cpu")
    return e


def test_create_pyro_steps_and_exports_vdb(engine, tmp_path):
    assert {p["name"] for p in engine.list_pyro_presets()} == set(PYRO_PRESETS)
    made = engine.create_pyro(preset="smoke_column", name="smoke", scale=0.25, detail=0.5)
    assert made["domain"]["name"] == "smoke" and made["sources"]
    engine.create_object(kind="rigid_box", name="lid", position=[0.0, 0.0, 0.5], half_extents=[0.05, 0.05, 0.05])
    engine.set_coupling(source="rigid", target="gas", mode="lagged")
    engine.step(frames=3)
    stats = engine.get_scene_stats()
    assert "gas" in str(stats)
    out = engine.export_gas_vdb(path=str(tmp_path / "smoke.vdb"))
    grids = read_vdb(tmp_path / "smoke.vdb")
    assert {"density", "temperature", "velocity"} <= set(grids) and out
    with pytest.raises(CommandError, match=r"\.vdb"):
        engine.export_gas_vdb(path=str(tmp_path / "smoke.exr"))


def test_create_pyro_refuses_clashes(engine):
    engine.create_pyro(preset="candle", name="c")
    with pytest.raises(CommandError, match="already exists"):
        engine.create_pyro(preset="torch", name="c")
    with pytest.raises(CommandError, match="one gas domain"):
        engine.create_pyro(preset="torch", name="t")
    with pytest.raises(CommandError, match="pyro preset"):
        engine.create_pyro(preset="volcano", name="v")


def test_gas_objects_take_params_and_undo(engine):
    engine.create_object(kind="gas_domain", name="air", lo=[-0.5, -0.5, 0], hi=[0.5, 0.5, 1], sides="open")
    engine.create_object(kind="gas_source", name="puff", center=[0, 0, 0.2], fuel=1.0)
    engine.set_param("puff", "temperature", 900.0)
    assert engine.get_param("puff", "temperature") == 900.0
    with pytest.raises(CommandError):
        engine.set_param("puff", "attach_to", "ghost")
    engine.translate_object("puff", [0.1, 0.0, 0.0])
    assert engine.get_param("puff", "center")[0] == pytest.approx(0.1)
    engine.undo()
    assert engine.get_param("puff", "center")[0] == pytest.approx(0.0)


def test_without_gas_export_is_refused(engine):
    engine.create_object(kind="rigid_box", name="b", position=[0, 0, 0.5], half_extents=[0.05, 0.05, 0.05])
    with pytest.raises(CommandError, match="no gas domain"):
        engine.export_gas_vdb(path="x.vdb")


def test_viewport_preview_shows_smoky_and_hot_voxels(engine):
    engine.create_pyro(preset="campfire", name="fire", scale=0.5, detail=0.5)
    engine.step(frames=4)
    pts, dens, heat = engine.sim.solvers["gas"].preview(max_points=500)
    assert 0 < len(pts) <= 500 and len(pts) == len(dens) == len(heat)
    assert heat.max() > 0.1 and 0.0 <= heat.min() and heat.max() <= 1.0
    lo, hi = engine.scene.gas_domains[0].lo, engine.scene.gas_domains[0].hi
    assert (pts >= lo).all() and (pts <= hi).all()


def test_gas_sequence_for_blender(engine, tmp_path):
    import json

    engine.create_pyro(preset="campfire", name="fire", scale=0.5, detail=0.5)
    r = engine.export_gas_sequence(folder=str(tmp_path / "gas"), end=6, every=3)
    assert r["frames"] == [3, 6]
    man = json.loads((tmp_path / "gas" / "pyro.json").read_text())
    assert man["format"] == "orrunfx-pyro-1" and man["burns"] and man["ambient"] == pytest.approx(293.15)
    assert {"flame", "temperature"} <= set(read_vdb(tmp_path / "gas" / "gas_0006.vdb"))
    with pytest.raises(CommandError, match="after the current frame"):
        engine.export_gas_sequence(folder=str(tmp_path / "gas"), end=6)
