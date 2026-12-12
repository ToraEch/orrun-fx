# SPDX-License-Identifier: GPL-3.0-or-later
"""Display, bypass and template flags and node status badges (docs/NODE_GRAPH.md "Flags and badges")."""

import numpy as np
import pytest

from orrunfx.app import geo_overlay as O
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine
from orrunfx.core.geometry import Geometry


@pytest.fixture
def eng():
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 3, "columns": 3})
    e.create_node("transform_geometry", "t", {"translate": [0, 0, 1]})
    e.connect("g", "geometry", "t", "geometry")
    e.create_node("attribute_create", "a", {"name": "foo", "value": [1, 0, 0]})
    e.connect("t", "geometry", "a", "geometry")
    return e


def test_commands_are_mcp_tools():
    assert "set_node_flag" in COMMANDS and "get_node_status" in COMMANDS


def test_display_is_one_node_at_a_time(eng):
    eng.set_node_flag("t", "display")
    eng.set_node_flag("a", "display")
    st = eng.get_node_status()
    assert st["display"] == "a"
    assert st["nodes"]["a"]["display"] and not st["nodes"]["t"]["display"]
    eng.set_node_flag("a", "display", False)
    assert eng.get_node_status()["display"] is None
    eng.undo()
    assert eng.get_node_status()["display"] == "a"


def test_bypass_passes_the_input_through(eng):
    assert eng.geometry("t").P[:, 2].max() == pytest.approx(1.0)
    eng.set_node_flag("t", "bypass")
    assert eng.geometry("t").P[:, 2].max() == pytest.approx(0.0)  # as if the transform were not there
    assert eng.geometry("a").has_attrib("point", "foo")
    eng.set_node_flag("t", "bypass", False)
    assert eng.geometry("t").P[:, 2].max() == pytest.approx(1.0)
    assert "flags" not in eng.scene.graph["nodes"]["t"]  # cleared flags leave no trace in the file


def test_bypass_with_no_input_gives_empty_geometry():
    e = Engine()
    e.create_node("transform_geometry", "t", {})
    e.set_node_flag("t", "bypass")
    assert e.geometry("t").count("point") == 0


def test_flags_refuse_nonsense(eng):
    with pytest.raises(CommandError, match="unknown flag"):
        eng.set_node_flag("t", "freeze")
    with pytest.raises(CommandError):
        eng.set_node_flag("nope", "bypass")
    solver = next((k for k, n in eng.scene.graph["nodes"].items() if G.NODE_TYPES[n["type"]].category == "solver"), None)
    if solver is None:
        eng.set_tank([-1, -1, 0], [1, 1, 1])
        solver = next(k for k, n in eng.scene.graph["nodes"].items()
                      if G.NODE_TYPES[n["type"]].category == "solver")
    with pytest.raises(CommandError, match="cannot be bypassed"):
        eng.set_node_flag(solver, "bypass")
    with pytest.raises(CommandError, match="display"):
        eng.set_node_flag(solver, "display")


def test_flags_survive_save_and_describe(eng, tmp_path):
    eng.set_node_flag("g", "template")
    eng.set_node_flag("a", "display")
    d = eng.get_node("g")["flags"]
    assert d == {"display": False, "bypass": False, "template": True}
    path = tmp_path / "s.orrun"
    eng.save_scene(str(path))
    e2 = Engine()
    e2.load_scene(str(path))
    st = e2.get_node_status()
    assert st["display"] == "a" and st["nodes"]["g"]["template"]


def test_deleting_the_displayed_node_clears_display(eng):
    eng.set_node_flag("a", "display")
    eng.delete_node("a")
    assert eng.get_node_status()["display"] is None
    assert "display" not in eng.scene.graph


def test_status_names_the_broken_node_and_waits_downstream(eng):
    eng.create_node("attribute_promote", "bad", {"name": "missing"})
    eng.connect("a", "geometry", "bad", "geometry")
    eng.create_node("blast", "after", {})
    eng.connect("bad", "geometry", "after", "geometry")
    st = eng.get_node_status()["nodes"]
    assert st["bad"]["error"] and "missing" in st["bad"]["error"]
    assert st["after"]["upstream_error"] == "bad" and not st["after"]["error"]
    assert not st["a"]["error"] and not st["a"]["upstream_error"]


def test_status_marks_time_dependent_nodes_and_their_downstream(eng):
    st = eng.get_node_status()["nodes"]
    assert not any(s["time_dependent"] for s in st.values())
    eng.set_expression("t", "translate", "F * 0.1", component="z")
    st = eng.get_node_status(frame=10)["nodes"]
    assert st["t"]["time_dependent"] and st["a"]["time_dependent"] and not st["g"]["time_dependent"]
    assert eng.geometry("a", frame=10).P[:, 2].max() == pytest.approx(1.0)


# -- what the viewport draws -------------------------------------------------------------------------
def test_overlay_build_faces_edges_and_points():
    grid = Geometry.from_polys(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [5, 5, 5]], float),
                               [[0, 1, 2, 3]])
    m = O.build(grid, "g")
    assert m.tris.shape == (2, 3)
    assert len(m.edges) == 8  # four edges as pairs
    assert len(m.crosses) == 1  # the loose point
    assert O.build(None) is None and O.build(Geometry()) is None


def test_overlay_draws_objects_as_boxes():
    pts = Geometry.from_points(np.array([[0, 0, 0], [1, 1, 1]], float))
    pts.set_attrib("point", "scale", np.array([[0.1, 0.2, 0.3]] * 2))
    m = O.build(pts)
    assert len(m.boxes) == 2 * 24 and len(m.crosses) == 0
    assert m.boxes[:, 2].max() == pytest.approx(1.3)


def test_thick_lines_are_the_same_width_in_pixels_at_any_depth():
    vp = np.eye(4)
    vp[3] = [0, 0, -1, 0]  # perspective: w = -z
    pts = np.array([[-0.5, 0, -1], [0.5, 0, -1], [-0.5, 0, -10], [0.5, 0, -10]], float)
    tris = O.thick_line_tris(vp, pts, width_px=6, w_px=1000, h_px=500)
    assert tris.shape == (12, 3)
    for seg in tris.reshape(2, 6, 3):
        height_px = (seg[:, 1].max() - seg[:, 1].min()) * 500 / 2
        assert height_px == pytest.approx(6, rel=1e-6)


def test_thick_lines_clip_at_the_camera():
    vp = np.eye(4)
    vp[3] = [0, 0, -1, 0]
    behind = np.array([[0, 0, 1], [1, 0, 2]], float)
    assert len(O.thick_line_tris(vp, behind, 4, 100, 100)) == 0
    across = np.array([[0, 0, 1], [0, 0, -2]], float)
    t = O.thick_line_tris(vp, across, 4, 100, 100)
    assert len(t) == 6 and np.isfinite(t).all()
