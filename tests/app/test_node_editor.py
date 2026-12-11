# SPDX-License-Identifier: GPL-3.0-or-later
"""Node editor: graph projection, commands, and the editor widget."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QLabel  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.node_editor import NodeView  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    return e


def test_graph_description(engine):
    g = engine.describe_graph()
    ids = [n["id"] for n in g["nodes"]]
    assert ids == ["light", "neutral", "heavy", "water", "tank", "rigid_solver", "fluid_solver", "output"]
    coupling = [e for e in g["edges"] if "mode" in e]
    assert coupling == [{"from": "rigid_solver", "out": "coupled out", "to": "fluid_solver", "in": "coupled in",
                         "mode": "lagged", "fixed": False}]
    # the tank feeds both solvers; every object feeds its own solver
    assert {e["to"] for e in g["edges"] if e["from"] == "tank"} == {"rigid_solver", "fluid_solver"}
    pos = {n["id"]: n["pos"] for n in g["nodes"]}
    assert pos["light"][0] < pos["rigid_solver"][0] < pos["output"][0]
    heavy = next(n for n in g["nodes"] if n["id"] == "heavy")
    assert heavy["object"] == "heavy" and heavy["socket_types"] == {"objects": "objects"}


def test_fluid_only_graph():
    e = Engine()
    e.new_scene(preset="dam_break", spacing=0.1)
    ids = [n["id"] for n in e.describe_graph()["nodes"]]
    assert "rigid_solver" not in ids and "fluid_solver" in ids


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
    item = view.items_by_id["heavy"]
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(item.pos() + item.boundingRect().center()))
    assert got[-1] == "heavy"
    view.select_object("light")  # syncing from the outliner does not echo back
    assert got[-1] == "heavy" and view.items_by_id["light"].isSelected()


def test_draw_a_coupling_wire(view, engine):
    engine.remove_coupling("rigid", "fluid")
    view.set_graph(engine.describe_graph())
    added = []
    view.linkAdded.connect(lambda *a: added.append(a))
    src = view.items_by_id["fluid_solver"].socket_pos("coupled out", False)
    dst = view.items_by_id["rigid_solver"].socket_pos("coupled in", True)
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(src))
    QTest.mouseMove(view.viewport(), view.mapFromScene(dst))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(dst))
    assert added == [("fluid_solver", "coupled out", "rigid_solver", "coupled in")]


def drag(view, a, b):
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(a))
    QTest.mouseMove(view.viewport(), view.mapFromScene(b))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(b))


def test_wires_only_join_matching_sockets(view):
    msgs, added = [], []
    view.message.connect(msgs.append)
    view.linkAdded.connect(lambda *a: added.append(a))
    heavy, solver = view.items_by_id["heavy"], view.items_by_id["fluid_solver"]
    drag(view, heavy.socket_pos("objects", False), solver.socket_pos("coupled in", True))
    assert not added and "carries objects" in msgs[-1]
    drag(view, heavy.socket_pos("objects", False), solver.socket_pos("objects", True))
    assert added == [("heavy", "objects", "fluid_solver", "objects")]
    drag(view, solver.socket_pos("objects", True), heavy.socket_pos("objects", False))
    assert len(added) == 1 and "Drag from an output" in msgs[-1]


def test_selecting_any_node_reports_it(view):
    got = []
    view.nodeSelected.connect(got.append)
    item = view.items_by_id["rigid_solver"]
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(item.pos() + QPointF(60, 10)))
    assert got[-1] == "rigid_solver" and view.selected_nodes() == ["rigid_solver"]


def test_dragging_a_node_reports_its_new_position(view):
    moved = []
    view.nodesMoved.connect(moved.append)
    item = view.items_by_id["output"]
    start = view.mapFromScene(item.pos() + item.boundingRect().center())
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), start + QPoint(40, 10))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=start + QPoint(40, 10))
    assert moved and "output" in moved[-1]


def test_any_wire_can_be_selected(view):
    edge = next(e for e in view.edges if e.edge["from"] == "heavy")
    edge.setSelected(True)
    assert view.selected_link()["to"] == "rigid_solver"


def test_add_menu_lists_every_node_type(view, engine):
    titles = [a.text() for a in view.add_menu().actions() if a.text()]
    assert "Rigid Box" in titles and "Fluid Block" in titles
    view.node_types = engine.describe_node_types()
    asked = []
    view.addRequested.connect(lambda t, pos: asked.append((t, pos)))
    menu = view.add_menu(QPointF(120, 40))
    titles = [a.text() for a in menu.actions()]
    assert titles.index("Objects") < titles.index("Array") < titles.index("Rigid Solver") < titles.index("Output")
    next(a for a in menu.actions() if a.text() == "Array").trigger()
    assert asked == [("array", [120, 40])]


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
    assert window.node_view.items_by_id["neutral"].isSelected()
    edge = next(e for e in window.node_view.edges if "mode" in e.edge)
    window.node_view.select_object(None)
    edge.setSelected(True)
    window.delete_selected()  # X on a selected coupling wire removes the coupling
    wait(app, lambda: not window.busy)
    assert window.engine.scene.coupling == []
    window.add_coupling("rigid", "fluid")
    wait(app, lambda: not window.busy)
    assert len(window.engine.scene.coupling) == 1
    window.add_node("fluid_block")
    wait(app, lambda: not window.busy)
    assert "fluid1" in window.engine.scene.object_names() and "fluid1" in window.node_view.items_by_id


def shown(window, cls):
    QApplication.processEvents()
    return [w for w in window.params.findChildren(cls) if w.isVisibleTo(window.params)]


def test_window_builds_a_row_of_boxes_with_nodes(app, window):
    window.add_node("array", [130, 200])
    wait(app, lambda: not window.busy and "array1" in window.node_view.items_by_id)
    window.add_link("heavy", "objects", "array1", "objects")
    window.add_link("array1", "objects", "rigid_solver", "objects")
    wait(app, lambda: not window.busy and "heavy.002" in window.engine.scene.object_names())
    # selecting the Array shows its parameters; editing one recooks the row
    window.node_view.items_by_id["array1"].setSelected(True)
    assert window.selected_node == "array1" and window.selected is None
    spins = shown(window, QDoubleSpinBox)
    assert len(spins) == 4 and spins[0].decimals() == 0  # count, offset x y z
    window._edit("__node__:array1", "count", None, 2.0)
    wait(app, lambda: not window.busy and "heavy.002" not in window.engine.scene.object_names())
    assert window.engine.get_node("array1")["params"]["count"] == 2
    # a copy points back at the node that made it, and its fields are locked
    window.select("heavy.001")
    assert any("Made by node" in lab.text() for lab in shown(window, QLabel))
    spins = shown(window, QDoubleSpinBox)
    assert spins and not any(s.isEnabled() for s in spins)
    # X deletes the selected node; the row goes with it
    window.node_view.select_node("array1")
    window._on_graph_node("array1")
    window.delete_selected()
    wait(app, lambda: not window.busy and "array1" not in window.engine.scene.graph["nodes"])
    assert "heavy.001" not in window.engine.scene.object_names() and "heavy" in window.engine.scene.object_names()
