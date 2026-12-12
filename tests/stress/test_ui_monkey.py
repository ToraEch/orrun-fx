# SPDX-License-Identifier: GPL-3.0-or-later
"""UI stress tests: seeded random sequences of real user actions against the whole window.

Each run drives the app the way a hurried user would (clicks, drags, keys, undo
bursts, node edits, resizing, workspace switches) and fails on any exception
raised inside Qt, any worker error, or any broken invariant between the engine,
the node editor, the outliner and the viewport. Seeds are fixed so a failure
reproduces; set ORRUNFX_STRESS_SEEDS / ORRUNFX_STRESS_STEPS for longer runs.
"""

from __future__ import annotations

import os
import random
import sys
import time
import traceback

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import WORKSPACE_DOCKS, MainWindow  # noqa: E402
from orrunfx.core import nodegraph as G  # noqa: E402

SEEDS = [int(s) for s in os.environ.get("ORRUNFX_STRESS_SEEDS", "1,2,3").split(",")]
STEPS = int(os.environ.get("ORRUNFX_STRESS_STEPS", "120"))
PRESET_OPTS = dict(spacing=0.1, device="cpu")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class Errors:
    """Collects exceptions that Qt slots raise (PySide6 hands them to sys.excepthook) and worker failures."""

    def __init__(self):
        self.items: list[str] = []

    def hook(self, kind, value, tb):
        self.items.append("".join(traceback.format_exception(kind, value, tb)))


@pytest.fixture
def errors():
    e = Errors()
    old = sys.excepthook
    sys.excepthook = e.hook
    yield e
    sys.excepthook = old


def pump(app, seconds=0.0):
    end = time.time() + seconds
    while True:
        app.processEvents()
        if time.time() >= end:
            break
        time.sleep(0.005)


def settle(app, w, timeout=120):
    end = time.time() + timeout
    while w.busy or w.pending:
        assert time.time() < end, "the window never went idle"
        app.processEvents()
        time.sleep(0.01)
    pump(app)


@pytest.fixture
def window(app):
    w = MainWindow(end_frame=24)
    w.resize(1400, 900)
    w.show()
    w.failures = []
    w.worker.failed.connect(w.failures.append)
    w.load_preset("fluid_tank_gate", **PRESET_OPTS)
    settle(app, w)
    yield w
    w.stop()
    w.cancel_cook()
    w.close()
    pump(app, 0.05)


# -- actions ---------------------------------------------------------------------------------------
def rand_point(r, widget):
    return QPoint(r.randrange(2, max(3, widget.width() - 2)), r.randrange(2, max(3, widget.height() - 2)))


def a_click_viewport(r, w):
    w.set_tool(r.choice(["select", "select", "move", "add"]))
    QTest.mouseClick(w.viewport, Qt.LeftButton, pos=rand_point(r, w.viewport))


def a_drag_viewport(r, w):
    w.set_tool(r.choice(["select", "move"]))
    button = r.choice([Qt.LeftButton, Qt.MiddleButton, Qt.RightButton])
    a, b = rand_point(r, w.viewport), rand_point(r, w.viewport)
    QTest.mousePress(w.viewport, button, pos=a)
    for t in (0.25, 0.5, 0.75, 1.0):
        QTest.mouseMove(w.viewport, a + (b - a) * t)
    QTest.mouseRelease(w.viewport, button, pos=b)


def a_wheel(r, w):
    target = r.choice([w.viewport, w.node_view.viewport()])
    w_ev = QTest  # noqa: F841  (wheel via the widget API keeps it platform-independent)
    if target is w.viewport and hasattr(w.viewport, "camera"):
        w.viewport.camera.distance *= r.choice([0.8, 1.25])
        w.viewport.update()
    else:
        w.node_view.scale(*(r.choice([0.8, 1.25]),) * 2)


def a_key(r, w):
    key, mod = r.choice([
        (Qt.Key_W, Qt.NoModifier), (Qt.Key_G, Qt.NoModifier), (Qt.Key_X, Qt.NoModifier),
        (Qt.Key_Delete, Qt.NoModifier), (Qt.Key_Escape, Qt.NoModifier), (Qt.Key_Space, Qt.NoModifier),
        (Qt.Key_Right, Qt.NoModifier), (Qt.Key_Left, Qt.NoModifier), (Qt.Key_Home, Qt.NoModifier),
        (Qt.Key_M, Qt.NoModifier), (Qt.Key_Z, Qt.ControlModifier), (Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier),
        (Qt.Key_L, Qt.NoModifier),
    ])  # fmt: skip
    target = r.choice([w, w.viewport, w.node_view])
    target.setFocus()
    QTest.keyClick(target, key, mod)


def a_undo_burst(r, w):
    for _ in range(r.randint(2, 8)):
        (w.undo if r.random() < 0.6 else w.redo)()


def a_select(r, w):
    names = w.engine.scene.object_names()
    if names and r.random() < 0.8:
        w.select(r.choice(names))
    else:
        w.deselect()


def a_edit_param(r, w):
    names = w.engine.scene.object_names()
    if not names:
        return
    name = r.choice(names)
    w.select(name)
    from orrunfx.core import params as P
    from orrunfx.core.commands import CommandError

    try:  # the test's own read can race the worker; the window's must not
        obj = w.engine.get_object(name)
    except CommandError:
        return

    key = r.choice([k for k in obj if P.spec(obj["kind"], k)])
    spec = P.spec(obj["kind"], key)
    value = r.uniform(spec.soft_min, spec.soft_max)
    if r.random() < 0.1:
        value = spec.max * 10 if spec.max != float("inf") else 1e9  # past the limit: must be refused, not crash
    w._edit(name, key, r.choice("xyz") if spec.vector else None, value)


def a_add_node(r, w):
    t = r.choice(list(G.NODE_TYPES))
    w.add_node(t, [r.uniform(-100, 600), r.uniform(-100, 400)])


def a_wire(r, w):
    """Wire a random output to a random input of the same type, the way a drag in the editor would."""
    g = G.Graph(w.engine.scene.graph)
    outs = [(k, s) for k in g.nodes for s in g.type_of(k).outputs]
    ins = [(k, s) for k in g.nodes for s in g.type_of(k).inputs]
    if not outs or not ins:
        return
    k1, s1 = r.choice(outs)
    match = [(k, s) for k, s in ins if s.type == s1.type and k != k1]
    if match:
        k2, s2 = r.choice(match)
        w.add_link(k1, s1.name, k2, s2.name)


def a_delete_in_editor(r, w):
    view = w.node_view
    choice = r.random()
    if choice < 0.5 and view.edges:
        view.select_node(None)
        r.choice(view.edges).setSelected(True)
    elif view.items_by_id:
        k = r.choice(list(view.items_by_id))
        view.select_node(k)
        w._on_graph_node(k)
    w.delete_selected()


def a_drag_node(r, w):
    view = w.node_view
    if not view.items_by_id:
        return
    item = r.choice(list(view.items_by_id.values()))
    start = view.mapFromScene(item.pos() + QPointF(40, 8))
    end = start + QPoint(r.randint(-80, 80), r.randint(-60, 60))
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)


def a_drag_socket(r, w):
    """Drag from a random socket to a random point: exercises wire drawing, refusals and drops on nothing."""
    view = w.node_view
    if not view.items_by_id:
        return
    item = r.choice(list(view.items_by_id.values()))
    names = [(n, False) for n in item.node["outputs"]] + [(n, True) for n in item.node["inputs"]]
    if not names:
        return
    name, is_input = r.choice(names)
    start = view.mapFromScene(item.socket_pos(name, is_input))
    end = rand_point(r, view.viewport())
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)


def a_node_param(r, w):
    nodes = [k for k, n in w.engine.scene.graph["nodes"].items() if G.NODE_TYPES[n["type"]].params]
    if not nodes:
        return
    k = r.choice(nodes)
    node = w.engine.scene.graph["nodes"].get(k)
    if node is None:
        return
    t = G.NODE_TYPES[node["type"]]
    key = r.choice(list(t.params))
    spec = t.params[key]
    value = r.uniform(spec.soft_min, spec.soft_max)
    w.node_view.select_node(k)
    w._on_graph_node(k)
    w._edit("__node__:" + k, key, r.choice("xyz") if spec.vector else None, value)


def a_timeline(r, w):
    op = r.choice(["scrub", "step", "prev", "start", "end", "play", "range", "marker", "cook"])
    if op == "scrub":
        w.slider.setValue(r.randint(0, w.slider.maximum()))
    elif op == "step":
        w.step()
    elif op == "prev":
        w.prev_frame()
    elif op == "start":
        w.jump_start()
    elif op == "end":
        w.jump_end()
    elif op == "play":
        w.toggle_play()
    elif op == "range":
        a = r.randint(0, w.slider.maximum())
        w.set_play_range(a, r.randint(a, w.slider.maximum()))
    elif op == "marker":
        w.add_marker()
    else:
        w.cook_to(r.randint(0, 12))


def a_window(r, w):
    op = r.choice(["resize", "workspace", "view", "display", "maximize", "maximize_dock", "pin", "palette", "dock",
                   "repeatable", "components"])
    if op == "resize":
        w.resize(r.randint(640, 1800), r.randint(480, 1100))
    elif op == "workspace":
        w.set_workspace(r.choice(list(WORKSPACE_DOCKS)))
    elif op == "view":
        w.set_view(r.choice(["persp", "front", "side", "top"]))
    elif op == "display":
        w.set_display(r.choice(["grid", "tank", "particles", "bodies"]), r.random() < 0.5)
    elif op == "maximize":
        w.toggle_maximize()
    elif op == "maximize_dock":
        w.toggle_maximize(r.choice(w.docks()))
    elif op == "pin":
        d = r.choice(w.docks())
        d.pin_btn.setChecked(not d.pin_btn.isChecked())
    elif op == "palette":
        w.open_palette()
        w.palette.input.setText(r.choice(["", "pre", "undo", "zz", "node"]))
        QTest.keyClick(w.palette.input, Qt.Key_Escape)
    elif op == "repeatable":
        w.repeat_badge.click()
    elif op == "components":  # Help > Components: tick things about, never start a download
        d = w.show_components()
        for row in d.rows.values():
            if row.check.isEnabled() and r.random() < 0.5:
                row.check.setChecked(not row.check.isChecked())
            if row.accept is not None and r.random() < 0.5:
                row.accept.setChecked(not row.accept.isChecked())
        d.refresh()
        d.close()
    else:
        w.node_dock.setFloating(not w.node_dock.isFloating())


def a_scene(r, w):
    op = r.choice(["preset", "preset", "new"])
    if op == "new":
        w.new_scene()
    else:
        w.load_preset(r.choice(["fluid_tank_gate", "dam_break", "heavy_splash"]), **PRESET_OPTS)


ACTIONS = [
    (a_click_viewport, 6), (a_drag_viewport, 5), (a_wheel, 2), (a_key, 10), (a_undo_burst, 5), (a_select, 6),
    (a_edit_param, 6), (a_add_node, 5), (a_wire, 6), (a_delete_in_editor, 4), (a_drag_node, 3),
    (a_drag_socket, 4), (a_node_param, 5), (a_timeline, 8), (a_window, 4), (a_scene, 1),
]  # fmt: skip


# -- invariants -------------------------------------------------------------------------------------
def check_consistent(w):
    scene, graph = w.engine.scene, w.engine.scene.graph
    assert set(w.node_view.items_by_id) == set(graph["nodes"]), "node editor out of step with the graph"
    edges = {(e.edge["from"], e.edge["out"], e.edge["to"], e.edge["in"]) for e in w.node_view.edges}
    assert edges == {(e["from"], e["out"], e["to"], e["in"]) for e in graph["links"]}, "wires out of step"
    G.Graph(graph).validate()
    names = scene.object_names()
    assert len(names) == len(set(names)), f"duplicate object names {names}"
    shown = [w.outliner.topLevelItem(i).child(k).data(0, Qt.UserRole)
             for i in range(w.outliner.topLevelItemCount()) for k in range(w.outliner.topLevelItem(i).childCount())]
    assert sorted(n for n in shown if n) == sorted(names), "outliner out of step with the scene"
    assert w.selected is None or w.selected in names, f"selection {w.selected!r} points at nothing"
    assert w.viewport.hidden <= set(names)
    # the cooked scene matches a fresh cook of the graph
    fresh = G.Graph(graph).cook()
    assert [b.name for b in fresh.rigid_boxes] == [b.name for b in scene.rigid_boxes]
    assert [f.name for f in fresh.fluids] == [f.name for f in scene.fluids]


def run_monkey(app, w, errors, seed, steps):
    r = random.Random(seed)
    funcs, weights = zip(*ACTIONS, strict=True)
    log = []
    for i in range(steps):
        f = r.choices(funcs, weights)[0]
        log.append(f.__name__)
        try:
            f(r, w)
        except Exception:  # a direct call raising is a bug too
            errors.items.append(f"step {i} {f.__name__}:\n{traceback.format_exc()}")
        pump(app, r.choice([0.0, 0.0, 0.01, 0.03]))
        if errors.items:
            break
    w.stop()
    settle(app, w)
    trail = " → ".join(log[-12:])
    assert not errors.items, f"seed {seed}: exception after {trail}\n\n" + "\n".join(errors.items)
    # worker failures from commands the engine refused are fine (they are messages to the user);
    # anything that is not a CommandError is a crash in the engine
    crashes = [m for m in w.failures if "Traceback" in m or "Error:" in m and "CommandError" not in m]
    assert not crashes, f"seed {seed}: worker crashed after {trail}\n" + "\n".join(crashes)
    try:
        check_consistent(w)
    except AssertionError as e:
        activity = [w.log.item(i).text() for i in range(max(0, w.log.count() - 15), w.log.count())]
        raise AssertionError(f"seed {seed}, after {' → '.join(log[-20:])}: {e}\nactivity: {activity}") from None


@pytest.mark.parametrize("seed", SEEDS)
def test_monkey(app, window, errors, seed):
    run_monkey(app, window, errors, seed, STEPS)


# -- targeted bursts ----------------------------------------------------------------------------------
def test_rapid_undo_redo_does_not_desync(app, window, errors):
    w = window
    for i in range(6):
        w.add_node("array", [100.0 * i, 300.0])
    w.add_link("heavy", "objects", "array1", "objects")
    w.add_link("array1", "objects", "rigid_solver", "objects")
    settle(app, w)
    for _ in range(40):
        w.undo()
    for _ in range(40):
        w.redo()
    for _ in range(25):
        w.undo()
        w.redo()
        w.undo()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    check_consistent(w)


def test_many_nodes(app, window, errors):
    w = window
    w.add_node("merge", [400.0, 400.0])
    settle(app, w)
    for i in range(60):
        w.add_node("rigid_box", None)
    settle(app, w)
    assert len(w.engine.scene.rigid_boxes) == 63
    for i in range(20):
        w.node_view.select_node(f"box{i + 1}")
        w._on_graph_node(f"box{i + 1}")
        w.select(f"box{i + 1}")
        w.delete_selected()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    assert len(w.engine.scene.rigid_boxes) == 43
    check_consistent(w)


def test_hammering_keys_while_cooking(app, window, errors):
    w = window
    w.cook_to(20)
    for i in range(80):
        QTest.keyClick(w, [Qt.Key_Right, Qt.Key_Left, Qt.Key_Space, Qt.Key_Z, Qt.Key_X][i % 5],
                       Qt.ControlModifier if i % 5 == 3 else Qt.NoModifier)
        names = w.engine.scene.object_names()
        if i % 10 == 0 and names:  # X may have deleted everything; that is fine
            w.select(names[0])
            if w.selected is None:
                continue
            # both kinds have a density; the test must not read the engine itself, the worker may be mid-undo
            w._edit(w.selected, "density", None, 500.0 + i)
        pump(app, 0.005)
    w.stop()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    check_consistent(w)
