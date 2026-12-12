# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry nodes and the geometry commands agents use (describe_geometry, get_geometry)."""

import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine


def chain(e: Engine, *nodes):
    """Create nodes [(type, name, params)] and wire each one's geometry into the next."""
    prev = None
    for t, name, params in nodes:
        e.create_node(t, name, params)
        if prev is not None:
            src_out = "objects" if G.NODE_TYPES[e.scene.graph["nodes"][prev]["type"]].outputs[0].type == "objects" else "geometry"
            e.connect(prev, src_out, name, G.NODE_TYPES[t].inputs[0].name)
        prev = name
    return prev


def test_grid_box_sphere_line_shapes():
    e = Engine()
    e.create_node("grid", "g", {"rows": 3, "columns": 4})
    e.create_node("box_mesh", "b")
    e.create_node("sphere_mesh", "s", {"rows": 4, "columns": 6})
    e.create_node("line", "l", {"points": 5})
    assert e.describe_geometry("g")["counts"] == {"point": 12, "vertex": 24, "prim": 6, "detail": 1}
    assert e.describe_geometry("b")["counts"]["prim"] == 6
    s = e.describe_geometry("s")["counts"]
    assert s["point"] == 2 + 3 * 6 and s["prim"] == 6 + 2 * 6 + 6
    assert e.describe_geometry("l")["counts"] == {"point": 5, "vertex": 5, "prim": 1, "detail": 1}


def test_scatter_attributes_groups_into_rigid_boxes():
    e = Engine()
    e.set_tank([-2, -2, 0], [2, 2, 2])
    chain(e, ("grid", "grid1", {"size": [2.0, 2.0, 0.0], "center": [0, 0, 1]}),
          ("scatter", "sc", {"count": 40, "seed": 3}),
          ("attribute_randomize", "rnd", {"name": "pscale", "min": [0.5, 0, 0], "max": [1.5, 0, 0]}),
          ("group_create", "left", {"name": "left", "mode": "bounding box", "lo": [-9, -9, -9], "hi": [0, 9, 9]}),
          ("attribute_create", "heavy", {"name": "density", "value": [5000, 0, 0], "group": "left"}),
          ("copy_to_points", "boxes", {"half_extents": [0.04, 0.04, 0.04]}))
    e.connect("boxes", "objects", "rigid_solver", "objects")
    boxes = e.scene.rigid_boxes
    assert len(boxes) == 40 and boxes[0].name == "boxes.0000"
    geo = e.geometry("heavy")
    left = geo.group("point", "left")
    dens = geo.attrib("point", "density")
    assert set(dens[left].tolist()) == {5000.0} and set(dens[~left].tolist()) == {1000.0}
    by_name = {b.name: b for b in boxes}
    for i in range(40):
        b = by_name[f"boxes.{i:04d}"]
        assert b.density == dens[i]
        assert b.half_extents[0] == pytest.approx(0.04 * geo.attrib("point", "pscale")[i])
    assert e.describe_graph()["makers"]["boxes.0003"] == "boxes"
    e.step(2)  # the boxes simulate


def test_scatter_is_repeatable_and_seeded():
    a, b = Engine(), Engine()
    for e in (a, b):
        chain(e, ("sphere_mesh", "s", {}), ("scatter", "sc", {"count": 25, "seed": 7}))
    assert a.get_geometry("sc", count=25)["columns"]["P"] == b.get_geometry("sc", count=25)["columns"]["P"]
    a.set_node_param("sc", "seed", 8)
    assert a.get_geometry("sc", count=25)["columns"]["P"] != b.get_geometry("sc", count=25)["columns"]["P"]


def test_randomize_values_do_not_shift_when_points_are_added():
    e = Engine()
    chain(e, ("line", "l", {"points": 10}), ("attribute_randomize", "r", {"seed": 1}))
    before = e.get_geometry("r", count=10)["columns"]["pscale"]
    e.set_node_param("l", "points", 20)
    after = e.get_geometry("r", count=20)["columns"]["pscale"]
    assert after[:10] == before


def test_get_geometry_pages_filters_and_reports_errors():
    e = Engine()
    chain(e, ("grid", "g", {"rows": 10, "columns": 10}),
          ("group_create", "gc", {"name": "even", "mode": "numbers", "numbers": "0-99:2"}))
    page = e.get_geometry("gc", element="point", start=5, count=3, group="even", attributes=["P"])
    assert page["total"] == 50 and page["index"] == [10, 12, 14] and list(page["columns"]) == ["P"]
    assert page["groups"]["even"] == [True, True, True]
    prims = e.get_geometry("gc", element="prim", count=2)
    assert prims["columns"]["@vertices"][0] == [0, 1, 11, 10]
    assert e.get_geometry("gc", element="detail")["total"] == 1
    with pytest.raises(CommandError, match="no point group"):
        e.get_geometry("gc", group="odd")
    with pytest.raises(CommandError, match="element"):
        e.get_geometry("gc", element="edge")
    with pytest.raises(CommandError, match="no node"):
        e.describe_geometry("missing")
    e.create_node("rigid_solver", "solver")
    with pytest.raises(CommandError, match="outputs no geometry"):
        e.describe_geometry("solver")


def test_broken_geometry_node_is_refused_with_its_name():
    e = Engine()
    chain(e, ("line", "l", {}), ("attribute_promote", "pr", {"name": "density"}))
    with pytest.raises(CommandError, match="node 'pr'.*density"):
        e.describe_geometry("pr")
    # a broken side branch does not stop the scene cooking (it does not reach the Output)
    e.create_node("rigid_box", "box")


def test_objects_show_as_points_in_the_spreadsheet():
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.08)
    src = next(k for k, n in e.scene.graph["nodes"].items() if n["type"] == "rigid_box")
    rows = e.get_geometry(src)
    assert rows["total"] == 1 and rows["columns"]["name"] == [src] and rows["columns"]["kind"] == ["rigid_box"]


def test_objects_to_points_round_trip_edits_objects():
    e = Engine()
    e.set_tank([0, 0, 0], [2, 2, 2])
    e.create_object("rigid_box", "crate", position=[1.0, 1.0, 0.5])
    e.create_node("objects_to_points", "o2p")
    e.connect("crate", "objects", "o2p", "objects")
    chain(e, ("transform_geometry", "lift", {"translate": [0, 0, 0.5]}))
    e.connect("o2p", "geometry", "lift", "geometry")
    chain(e, ("copy_to_points", "back", {}))
    e.connect("lift", "geometry", "back", "geometry")
    geo = e.geometry("lift")
    assert geo.P[0].tolist() == [1.0, 1.0, 1.0] and geo.attrib("point", "name").tolist() == ["crate"]
    out = G.Graph(e.scene.graph).evaluate("back")["objects"]
    assert out.rigid_boxes[0].name == "crate" and out.rigid_boxes[0].position == (1.0, 1.0, 1.0)


def test_promote_blast_merge_transform():
    e = Engine()
    chain(e, ("grid", "g", {"rows": 3, "columns": 3}),
          ("attribute_create", "ac", {"name": "w", "value": [2.0, 0, 0]}),
          ("attribute_promote", "pr", {"name": "w", "from": "point", "to": "prim", "method": "sum"}),
          ("blast", "bl", {"element": "prim", "group": "0"}),
          ("transform_geometry", "tr", {"rotate": [0, 0, 90], "scale": [2, 2, 2]}))
    assert e.get_geometry("pr", element="prim")["columns"]["w"] == [8.0] * 4
    assert e.describe_geometry("bl")["counts"]["prim"] == 3
    e.create_node("merge_geometry", "m")
    e.connect("bl", "geometry", "m", "geometry")
    e.connect("tr", "geometry", "m", "geometry")
    assert e.describe_geometry("m")["counts"]["prim"] == 6
    tr = e.geometry("tr")
    N = tr.attrib("point", "N")
    assert N[:, 2].tolist() == pytest.approx([1.0] * len(N))


def test_copy_to_points_limits_and_unique_names():
    e = Engine()
    chain(e, ("line", "l", {"points": 3}), ("attribute_create", "nm", {"name": "name", "type": "string", "text": "same"}),
          ("copy_to_points", "c", {}))
    with pytest.raises(Exception, match="two points are named"):
        G.Graph(e.scene.graph).evaluate("c")


def test_text_and_toggle_params_are_checked():
    e = Engine()
    e.create_node("blast", "b")
    with pytest.raises(CommandError, match="text"):
        e.set_node_param("b", "group", 3)
    with pytest.raises(CommandError, match="true or false"):
        e.set_node_param("b", "keep", 1)
    e.set_node_param("b", "keep", True)
    assert e.get_node("b")["params"]["keep"] is True


def test_geometry_commands_are_mcp_tools():
    assert {"describe_geometry", "get_geometry"} <= set(COMMANDS)
    from orrunfx.agent import GROUPS

    assert set(GROUPS["geometry"]) == {"describe_geometry", "get_geometry"}


def test_graph_with_geometry_saves_and_loads(tmp_path):
    e = Engine()
    chain(e, ("grid", "g", {}), ("scatter", "s", {"count": 5}), ("copy_to_points", "c", {}))
    e.connect("c", "objects", e.create_node("rigid_solver")["id"], "objects")
    e.save_scene(str(tmp_path / "s.orrun"))
    f = Engine()
    f.load_scene(str(tmp_path / "s.orrun"))
    assert f.get_geometry("s") == e.get_geometry("s")
