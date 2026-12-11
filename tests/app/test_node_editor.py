# SPDX-License-Identifier: GPL-3.0-or-later
"""Node editor: graph projection, commands, and the editor widget."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.node_editor import NodeView  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    return e


def test_graph_projection(engine):
    g = engine.describe_graph()
    ids = [n["id"] for n in g["nodes"]]
    assert ids == ["obj:light", "obj:neutral", "obj:heavy", "obj:water", "collider:tank", "solver:rigid",
                   "solver:fluid", "output"]
    coupling = [e for e in g["edges"] if not e["fixed"]]
    assert coupling == [{"from": "solver:rigid", "out": "coupled out", "to": "solver:fluid", "in": "coupled in",
                         "fixed": False, "mode": "lagged"}]
    # the tank feeds both solvers; every object feeds its own solver
    assert {e["to"] for e in g["edges"] if e["from"] == "collider:tank"} == {"solver:rigid", "solver:fluid"}
    pos = {n["id"]: n["pos"] for n in g["nodes"]}
    assert pos["obj:light"][0] < pos["solver:rigid"][0] < pos["output"][0]


def test_empty_and_fluid_only_graphs():
    e = Engine()
    assert e.describe_graph() == {"nodes": [], "edges": []}
    e.new_scene(preset="dam_break", spacing=0.1)
    ids = [n["id"] for n in e.describe_graph()["nodes"]]
    assert "solver:rigid" not in ids and "solver:fluid" in ids


def test_remove_coupling_and_undo(engine):
    engine.remove_coupling("rigid", "fluid")
    assert engine.scene.coupling == []
    with pytest.raises(CommandError):
        engine.remove_coupling("rigid", "fluid")
    engine.undo()
    assert len(engine.scene.coupling) == 1


def test_node_layout_is_saved_and_keeps_the_sim(engine, tmp_path):
    engine.set_node_layout({"output": [900, 40]})
    assert next(n for n in engine.describe_graph()["nodes"] if n["id"] == "output")["pos"] == [900, 40]
    with pytest.raises(CommandError):
        engine.set_node_layout({"nope": [0, 0]})

    class Sim:
        scene = None

    engine.sim = sim = Sim()
    assert engine.undo()["resimulate"] is False and engine.sim is sim
    engine.redo()
    engine.save_scene(str(tmp_path / "g.json"))
    e2 = Engine()
    e2.load_scene(str(tmp_path / "g.json"))
    assert e2.scene.node_layout == {"output": [900.0, 40.0]}


# -- widget --------------------------------------------------------------------------------
@pytest.fixture
def view(app, engine):
    v = NodeView()
    v.resize(900, 400)
    v.set_graph(engine.describe_graph())
    v.show()
    app.processEvents()
    return v


def at(v, item, scene_pt):
    return v.mapFromScene(scene_pt)


def test_selecting_a_node_selects_its_object(view):
    got = []
    view.objectSelected.connect(got.append)
    item = view.items_by_id["obj:heavy"]
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(item.pos() + item.boundingRect().center()))
    assert got[-1] == "heavy"
    view.select_object("light")  # syncing from the outliner does not echo back
    assert got[-1] == "heavy" and view.items_by_id["obj:light"].isSelected()


def test_draw_a_coupling_wire(view, engine):
    engine.remove_coupling("rigid", "fluid")
    view.set_graph(engine.describe_graph())
    added = []
    view.couplingAdded.connect(lambda a, b: added.append((a, b)))
    src = view.items_by_id["solver:fluid"].socket_pos("coupled out", False)
    dst = view.items_by_id["solver:rigid"].socket_pos("coupled in", True)
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(src))
    QTest.mouseMove(view.viewport(), view.mapFromScene(dst))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(dst))
    assert added == [("fluid", "rigid")]


def test_fixed_wires_cannot_be_drawn(view):
    msgs = []
    view.message.connect(msgs.append)
    src = view.items_by_id["obj:heavy"].socket_pos("body", False)
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(src))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(src))
    assert msgs and "Only coupling wires" in msgs[0]


def test_dragging_a_node_reports_its_new_position(view):
    moved = []
    view.nodesMoved.connect(moved.append)
    item = view.items_by_id["output"]
    start = view.mapFromScene(item.pos() + item.boundingRect().center())
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), start + QPoint(40, 10))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=start + QPoint(40, 10))
    assert moved and "output" in moved[-1]


def test_selected_coupling_edge(view):
    edge = next(e for e in view.edges if not e.fixed)
    edge.setSelected(True)
    assert view.selected_coupling() == ("rigid", "fluid")


def test_add_menu_offers_both_kinds(view):
    titles = [a.text() for a in view.add_menu().actions() if a.text()]
    assert "Rigid Box" in titles and "Fluid Block" in titles


# -- window integration ----------------------------------------------------------------------
def wait(app, cond, timeout=300):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(app):
    w = MainWindow(end_frame=48)
    w.resize(1400, 900)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.06, device="cpu")
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    yield w
    w.close()


def test_window_node_editor_edits_the_scene(app, window):
    assert len(window.node_view.items_by_id) == 8
    window.select("neutral")
    assert window.node_view.items_by_id["obj:neutral"].isSelected()
    edge = next(e for e in window.node_view.edges if not e.fixed)
    window.node_view.select_object(None)
    edge.setSelected(True)
    window.delete_selected()  # X on a selected coupling wire removes the coupling
    wait(app, lambda: not window.busy)
    assert window.engine.scene.coupling == []
    window.add_coupling("rigid", "fluid")
    wait(app, lambda: not window.busy)
    assert len(window.engine.scene.coupling) == 1
    window.add_object("fluid_block")
    wait(app, lambda: not window.busy)
    assert "fluid1" in window.engine.scene.object_names() and "obj:fluid1" in window.node_view.items_by_id
