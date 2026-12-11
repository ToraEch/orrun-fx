# SPDX-License-Identifier: GPL-3.0-or-later
"""The procedural node graph: editing rules, cooking, caching, and the commands on top of it."""

import json

import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine
from orrunfx.scene.presets import PRESETS
from orrunfx.scene.scene import Scene


def sim_part(scene):
    d = scene.to_dict()
    out = {k: d[k] for k in ("tank", "rigid_boxes", "fluids")}
    # the graph makes rigid and fluid solvers; cloth and animated colliders are not graph nodes yet
    out["coupling"] = [r for r in d["coupling"] if r["source"] in G.SOLVER_KINDS and r["target"] in G.SOLVER_KINDS]
    return out


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    return e


# -- scenes become graphs that cook back to the same scene ----------------------------------------
@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_preset_round_trips_through_its_graph(preset):
    scene = PRESETS[preset].build(spacing=0.1)
    g = G.Graph(G.graph_from_scene(scene))
    g.validate()
    cooked = Scene()
    g.cook().apply(cooked)
    assert sim_part(cooked) == sim_part(scene)


def test_empty_scene_has_an_empty_graph():
    assert G.graph_from_scene(Scene()) == {"nodes": {}, "links": []}
    assert Engine().describe_graph() == {"nodes": [], "edges": []}


def test_infrastructure_nodes_step_aside_for_object_names():
    e = Engine()
    e.set_tank([0, 0, 0], [1, 1, 1])
    e.create_object("rigid_box", "output1", position=[0.5, 0.5, 0.5], half_extents=[0.1, 0.1, 0.1])
    s = Scene.from_dict({**e.scene.to_dict(), "graph": None})
    s.rigid_boxes[0].name = "tank"
    g = G.graph_from_scene(s)
    assert g["nodes"]["tank"]["type"] == "rigid_box" and g["nodes"]["tank1"]["type"] == "tank"


def test_old_layouts_carry_over():
    s = PRESETS["fluid_tank_gate"].build(spacing=0.1)
    s.node_layout = {"obj:heavy": [5, 6], "solver:rigid": [7, 8], "collider:tank": [9, 10], "output": [11, 12]}
    n = G.graph_from_scene(s)["nodes"]
    assert (n["heavy"]["pos"], n["rigid_solver"]["pos"], n["tank"]["pos"], n["output"]["pos"]) == (
        [5.0, 6.0], [7.0, 8.0], [9.0, 10.0], [11.0, 12.0])  # fmt: skip


# -- editing rules ------------------------------------------------------------------------------
def test_wires_are_type_checked():
    g = G.Graph()
    g.add_node("rigid_box", "a")
    g.add_node("rigid_solver", "rs")
    g.add_node("output", "out")
    with pytest.raises(G.GraphError, match="cannot wire"):
        g.connect("a", "objects", "out", "solvers")
    with pytest.raises(G.GraphError, match="no output"):
        g.connect("a", "nope", "rs", "objects")
    with pytest.raises(G.GraphError, match="no node"):
        g.connect("ghost", "objects", "rs", "objects")
    with pytest.raises(G.GraphError, match="only coupling wires"):
        g.connect("a", "objects", "rs", "objects", mode="lagged")
    g.connect("a", "objects", "rs", "objects")
    assert len(g.links) == 1


def test_loops_are_refused_but_two_way_coupling_is_fine():
    g = G.Graph()
    for k in ("t1", "t2"):
        g.add_node("transform", k)
    g.connect("t1", "objects", "t2", "objects")
    with pytest.raises(G.GraphError, match="loop"):
        g.connect("t2", "objects", "t1", "objects")
    with pytest.raises(G.GraphError, match="itself"):
        g.connect("t1", "objects", "t1", "objects")
    g.add_node("rigid_solver", "rs")
    g.add_node("fluid_solver", "fs")
    g.connect("rs", "coupled out", "fs", "coupled in")
    g.connect("fs", "coupled out", "rs", "coupled in", "one_way")  # relation wires may point both ways
    g.validate()
    with pytest.raises(G.GraphError, match="coupling mode"):
        g.connect("rs", "coupled out", "fs", "coupled in", "sideways")


def test_single_inputs_swap_and_multi_inputs_collect():
    g = G.Graph()
    for k in ("a", "b"):
        g.add_node("rigid_box", k)
    g.add_node("transform", "t")
    g.add_node("merge", "m")
    g.connect("a", "objects", "t", "objects")
    g.connect("b", "objects", "t", "objects")
    assert [e["from"] for e in g.links if e["to"] == "t"] == ["b"]
    g.connect("a", "objects", "m", "objects")
    g.connect("b", "objects", "m", "objects")
    g.connect("b", "objects", "m", "objects")  # the same wire twice is one wire
    assert [e["from"] for e in g.links if e["to"] == "m"] == ["a", "b"]


def test_params_are_checked_against_their_limits():
    g = G.Graph()
    g.add_node("array", "arr")
    with pytest.raises(G.GraphError, match="whole number"):
        g.set_param("arr", "count", 2.5)
    with pytest.raises(G.GraphError, match="outside its limits"):
        g.set_param("arr", "count", 0)
    with pytest.raises(G.GraphError, match="no parameter"):
        g.set_param("arr", "colour", 1)
    with pytest.raises(G.GraphError, match="unknown node type"):
        g.add_node("teapot")
    with pytest.raises(G.GraphError, match="already exists"):
        g.add_node("merge", "arr")


def test_one_output_and_generated_ids():
    g = G.Graph()
    assert g.add_node("output") == "output"
    with pytest.raises(G.GraphError, match="already has an Output"):
        g.add_node("output")
    assert [g.add_node("array"), g.add_node("array"), g.add_node("rigid_solver")] == ["array1", "array2", "rigid_solver"]


def test_validate_catches_bad_files():
    for bad, msg in [
        ({"nodes": {"a": {"type": "teapot", "params": {}, "pos": [0, 0]}}, "links": []}, "unknown type"),
        ({"nodes": {"a": {"type": "array", "params": {"count": 3}, "pos": [0, 0]}}, "links": []}, "do not match"),
        ({"nodes": {"a": {"type": "transform", "params": {"translate": [0, 0, 0], "scale": 1.0}, "pos": [0, 0]},
                    "b": {"type": "transform", "params": {"translate": [0, 0, 0], "scale": 1.0}, "pos": [0, 0]}},
          "links": [{"from": "a", "out": "objects", "to": "b", "in": "objects"},
                    {"from": "b", "out": "objects", "to": "a", "in": "objects"}]}, "loop"),
    ]:  # fmt: skip
        with pytest.raises(G.GraphError, match=msg):
            G.Graph(bad).validate()


# -- cooking -----------------------------------------------------------------------------------
def build(*mods):
    """box -> mods... -> rigid solver -> output"""
    g = G.Graph()
    g.add_node("rigid_box", "box", {"position": [0.0, 0.0, 1.0], "half_extents": [0.1, 0.1, 0.1], "density": 500.0})
    last = "box"
    for i, (t, p) in enumerate(mods):
        k = g.add_node(t, f"m{i}", p)
        g.connect(last, "objects", k, "objects")
        last = k
    g.add_node("rigid_solver", "rs")
    g.add_node("output", "out")
    g.connect(last, "objects", "rs", "objects")
    g.connect("rs", "state", "out", "solvers")
    return g


def test_array_names_and_positions():
    r = build(("array", {"count": 3, "offset": [0.5, 0.0, 0.0]})).cook()
    assert [b.name for b in r.rigid_boxes] == ["box", "box.001", "box.002"]
    assert [b.position for b in r.rigid_boxes] == [(0.0, 0.0, 1.0), (0.5, 0.0, 1.0), (1.0, 0.0, 1.0)]
    assert r.makers == {"box": "box", "box.001": "m0", "box.002": "m0"}


def test_arrays_of_arrays_make_a_grid_with_unique_names():
    r = build(("array", {"count": 2, "offset": [1, 0, 0]}), ("array", {"count": 2, "offset": [0, 1, 0]})).cook()
    assert [b.name for b in r.rigid_boxes] == ["box", "box.001", "box.002", "box.003"]
    assert {b.position[:2] for b in r.rigid_boxes} == {(0, 0), (1, 0), (0, 1), (1, 1)}


def test_transform_and_set_density():
    r = build(("transform", {"translate": [1.0, 0.0, 0.0], "scale": 2.0}), ("set_density", {"density": 2000.0})).cook()
    b = r.rigid_boxes[0]
    assert b.position == (1.0, 0.0, 2.0) and b.half_extents == (0.2, 0.2, 0.2) and b.density == 2000.0


def test_randomize_is_repeatable_and_per_object():
    mods = [("array", {"count": 4, "offset": [0.3, 0, 0]}),
            ("randomize", {"seed": 7, "position": [0.05, 0.05, 0.0], "density": 0.2})]
    a, b = build(*mods).cook(), build(*mods).cook()
    assert a.rigid_boxes == b.rigid_boxes
    c = build(mods[0], ("randomize", {"seed": 8, "position": [0.05, 0.05, 0.0], "density": 0.2})).cook()
    assert c.rigid_boxes != a.rigid_boxes
    for box in a.rigid_boxes:
        assert 400.0 <= box.density <= 600.0 and box.position[2] == 1.0
    # one more copy leaves the first four exactly where they were
    more = build(("array", {"count": 5, "offset": [0.3, 0, 0]}), mods[1]).cook()
    assert more.rigid_boxes[:4] == a.rigid_boxes


def test_unwired_nodes_do_nothing_and_missing_inputs_explain_themselves():
    g = build()
    g.add_node("fluid_block", "loose")
    assert g.cook().fluids == []
    g.add_node("transform", "t")
    g.connect("t", "objects", "rs", "objects")
    with pytest.raises(G.GraphError, match="'t': nothing is wired into 'objects'"):
        g.cook()


def test_solvers_take_their_own_kind_and_warn_about_the_rest():
    g = build()
    g.add_node("fluid_block", "water")
    g.connect("water", "objects", "rs", "objects")
    r = g.cook()
    assert r.fluids == [] and "ignores 1 object(s)" in r.warnings[0] and "water" in r.warnings[0]


def test_assembly_limits_are_clear_errors():
    g = build()
    g.add_node("merge", "m")
    g.connect("box", "objects", "m", "objects")
    g.connect("m", "objects", "rs", "objects")
    r = g.cook()  # the same object along two paths is used once
    assert len(r.rigid_boxes) == 1 and "arrives twice" in r.warnings[0]
    g.add_node("transform", "t", {"translate": [1, 0, 0], "scale": 1.0})
    g.connect("box", "objects", "t", "objects")
    g.connect("t", "objects", "rs", "objects")
    with pytest.raises(G.GraphError, match="two different objects are named 'box'"):
        g.cook()
    g = build()
    g.add_node("rigid_solver", "rs2")
    g.connect("rs2", "state", "out", "solvers")
    with pytest.raises(G.GraphError, match="two rigid solvers"):
        g.cook()
    g = build()
    for i in (1, 2):
        g.add_node("tank", f"tank{i}", {"lo": [0, 0, 0], "hi": [i, 1, 1]})
        g.connect(f"tank{i}", "objects", "rs", "objects")
    with pytest.raises(G.GraphError, match="2 different tanks"):
        g.cook()
    g = build(("array", {"count": 2, "offset": [1, 0, 0]}))
    g.add_node("tank", "tank")
    g.connect("tank", "objects", "m0", "objects")
    with pytest.raises(G.GraphError, match="tank cannot be copied"):
        g.cook()


def test_only_what_changed_recooks():
    g = build(("array", {"count": 2, "offset": [1, 0, 0]}))
    g.add_node("rigid_box", "other")
    g.connect("other", "objects", "rs", "objects")
    cache = {}
    first = g.cook(cache)
    assert sorted(first.cooked) == ["box", "m0", "other", "out", "rs"] and first.reused == []
    again = g.cook(cache)
    assert again.cooked == [] and again.reused == ["out"]  # nothing upstream is even visited
    g.set_param("m0", "count", 3)
    third = g.cook(cache)
    assert sorted(third.cooked) == ["m0", "out", "rs"] and sorted(third.reused) == ["box", "other"]
    assert len(third.rigid_boxes) == 4
    g.nodes["box"]["pos"] = [500.0, 500.0]  # layout is not part of a node's key
    assert g.cook(cache).cooked == []
    assert len(cache) == 5  # stale entries are dropped


def test_cooking_is_deterministic():
    a = build(("array", {"count": 3, "offset": [0.2, 0, 0]}), ("randomize", {"seed": 3, "position": [0.1, 0.1, 0.1], "density": 0.5}))
    b = G.Graph(json.loads(json.dumps(a.data)))
    assert a.cook().rigid_boxes == b.cook().rigid_boxes


# -- commands ------------------------------------------------------------------------------------
def test_node_commands_are_exposed():
    for c in ("describe_node_types", "describe_graph", "graph_status", "create_node", "delete_node", "get_node",
              "set_node_param", "connect", "disconnect", "set_node_layout"):
        assert c in COMMANDS and callable(getattr(Engine, c))
    types = Engine().describe_node_types()
    assert types["array"]["params"]["count"]["default"] == 3 and types["array"]["params"]["count"]["integer"]
    assert types["merge"]["inputs"] == [{"name": "objects", "type": "objects", "multi": True}]
    json.dumps(types)


def test_build_a_stack_procedurally(engine):
    engine.create_node("array", "row", {"count": 4, "offset": [0.0, 0.0, 0.2]})
    assert engine.scene.object_names() == ["light", "neutral", "heavy", "water"]  # not wired yet: no change
    engine.connect("heavy", "objects", "row", "objects")
    engine.disconnect("heavy", "objects", "rigid_solver", "objects")
    engine.connect("row", "objects", "rigid_solver", "objects")
    assert [b.name for b in engine.scene.rigid_boxes] == ["light", "neutral", "heavy", "heavy.001", "heavy.002", "heavy.003"]
    assert engine.describe_graph()["makers"]["heavy.002"] == "row"
    engine.set_node_param("row", "count", 2)
    assert engine.graph_status()["cooked"] == ["row", "rigid_solver", "output"]
    assert len(engine.scene.rigid_boxes) == 4
    for _ in range(5):
        engine.undo()
    assert engine.scene.object_names() == ["light", "neutral", "heavy", "water"] and "row" not in engine.scene.graph["nodes"]
    for _ in range(5):
        engine.redo()
    assert len(engine.scene.rigid_boxes) == 4


def test_a_failed_edit_changes_nothing(engine):
    before = engine.scene.to_dict()
    history = engine.get_history()
    engine.create_node("transform", "t")
    with pytest.raises(CommandError, match="nothing is wired"):
        engine.connect("t", "objects", "rigid_solver", "objects")
    with pytest.raises(CommandError, match="hi .* must be above lo"):
        engine.set_node_param("water", "hi", [1.2, 0.6, -1.0])
    engine.undo()  # the create_node
    assert engine.scene.to_dict() == before and engine.get_history()["undo"] == history["undo"]


def test_object_commands_edit_source_nodes(engine):
    engine.set_param("heavy", "density", 5000.0)
    assert engine.get_node("heavy")["params"]["density"] == 5000.0 and engine.scene.find("heavy").density == 5000.0
    engine.translate_object("water", [0.0, 0.0, 0.1])
    assert engine.get_node("water")["params"]["lo"] == [0.0, 0.0, 0.1]
    engine.create_object("rigid_box", "crate", position=[0.5, 0.3, 0.8], half_extents=[0.05, 0.05, 0.05])
    assert {"from": "crate", "out": "objects", "to": "rigid_solver", "in": "objects"} in engine.scene.graph["links"]
    engine.delete_object("crate")
    assert "crate" not in engine.scene.graph["nodes"]
    engine.set_tank([0, 0, 0], [2, 1, 1])
    assert engine.get_node("tank")["params"]["hi"] == [2, 1, 1] and engine.scene.tank.hi == (2, 1, 1)


def test_derived_objects_point_at_their_node(engine):
    engine.create_node("array", "row")
    engine.connect("light", "objects", "row", "objects")
    engine.disconnect("light", "objects", "rigid_solver", "objects")
    engine.connect("row", "objects", "rigid_solver", "objects")
    for call in (lambda: engine.set_param("light.001", "density", 10.0), lambda: engine.delete_object("light.001"),
                 lambda: engine.translate_object("light.001", [0, 0, 1])):
        with pytest.raises(CommandError, match="made by node 'row'"):
            call()
    engine.translate_object("light", [0.0, 0.0, 0.1])  # moving the source moves the whole row
    assert all(abs(b.position[2] - 0.7) < 1e-9 for b in engine.scene.rigid_boxes if b.name.startswith("light"))


def test_layout_edits_keep_the_simulation(engine):
    class Sim:
        scene = None

    engine.sim = sim = Sim()
    engine.set_node_layout({"output": [900, 40]})
    engine.create_node("merge", "spare")
    assert engine.sim is sim  # neither changed what cooks
    assert engine.get_node("output")["pos"] == [900.0, 40.0]
    with pytest.raises(CommandError, match="no node"):
        engine.set_node_layout({"nope": [0, 0]})
    assert engine.undo()["resimulate"] is False and engine.sim is sim
    engine.set_node_param("heavy", "density", 2999.0)
    assert engine.sim is None


def test_coupling_commands_draw_and_remove_wires(engine):
    assert engine.remove_coupling("rigid", "fluid") == []
    with pytest.raises(CommandError, match="no coupling"):
        engine.remove_coupling("rigid", "fluid")
    engine.set_coupling("fluid", "rigid", "one_way")
    engine.set_coupling("fluid", "rigid", "lagged")  # same pair: the mode changes
    assert engine.scene.coupling == [{"source": "fluid", "target": "rigid", "mode": "lagged"}]
    with pytest.raises(CommandError, match="unknown solver"):
        engine.set_coupling("smoke", "rigid")


def test_graph_is_saved_and_loaded(engine, tmp_path):
    engine.create_node("array", "row", {"count": 2, "offset": [0.0, 0.0, 0.2]})
    engine.connect("heavy", "objects", "row", "objects")
    engine.connect("row", "objects", "rigid_solver", "objects")
    path = tmp_path / "g.json"
    engine.save_scene(str(path))
    e2 = Engine()
    e2.load_scene(str(path))
    assert e2.scene.to_dict() == engine.scene.to_dict() and "heavy.001" in e2.scene.object_names()
    data = json.loads(path.read_text(encoding="utf-8"))
    data["graph"]["nodes"]["row"]["type"] = "teapot"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(CommandError, match="unknown type"):
        Engine().load_scene(str(path))


def test_scene_files_from_before_the_graph_still_load(tmp_path):
    scene = PRESETS["heavy_splash"].build(spacing=0.1)
    data = scene.to_dict()
    del data["graph"]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    e = Engine()
    e.load_scene(str(path))
    assert sim_part(e.scene) == sim_part(scene) and "block" in e.scene.graph["nodes"]


def test_procedural_scene_simulates(engine):
    engine.new_scene()
    engine.set_tank([0, 0, 0], [1.0, 0.6, 1.0])
    engine.set_settings(device="cpu")
    engine.create_node("rigid_box", "crate", {"position": [0.2, 0.3, 0.3], "half_extents": [0.05, 0.05, 0.05]})
    engine.create_node("array", "row", {"count": 3, "offset": [0.25, 0.0, 0.0]})
    engine.connect("crate", "objects", "row", "objects")
    engine.connect("row", "objects", "rigid_solver", "objects")
    stats = engine.step(2)
    assert stats["built"] and stats["frame"] == 2
    assert engine.scene.object_names() == ["crate", "crate.001", "crate.002"]


def test_create_object_rewires_a_solver_cut_off_from_the_output(engine):
    engine.disconnect("fluid_solver", "state", "output", "solvers")
    assert engine.scene.fluids == []
    engine.create_object("fluid_block", "puddle", lo=[0.0, 0.0, 0.0], hi=[0.2, 0.2, 0.1])
    assert [f.name for f in engine.scene.fluids] == ["water", "puddle"]


def test_create_object_never_half_succeeds(engine):
    engine.delete_node("output")
    engine.create_node("output", "out2")
    before = engine.scene.to_dict()
    engine.create_object("rigid_box", "crate", position=[0.5, 0.3, 0.8], half_extents=[0.05, 0.05, 0.05])
    assert "crate" in engine.scene.object_names()  # the solver was wired to the Output that exists
    engine.undo()
    assert engine.scene.to_dict() == before
