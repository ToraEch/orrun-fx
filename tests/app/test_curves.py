# SPDX-License-Identifier: GPL-3.0-or-later
"""Keyframe buttons in Properties, the Curves editor and timeline keys."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.curve_editor import CurveEditor, _nice  # noqa: E402
from orrunfx.app.main_window import KeyButton, MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=120):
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
    w.load_preset("fluid_tank_gate", spacing=0.08, device="cpu")
    wait(app, lambda: w.engine.sim is not None and not w.busy)
    yield w
    w.close()


def box(w):
    return next(k for k, n in w.engine.scene.graph["nodes"].items() if n["type"] == "rigid_box")


def key_buttons(w):
    return [b for b in w.params.findChildren(KeyButton) if b.isVisible()]


def test_key_button_keys_and_unkeys_the_current_frame(app, window):
    w, b = window, box(window)
    w.select(b)
    app.processEvents()
    assert key_buttons(w), "number fields of an object get keyframe buttons"
    w.go_to(10)
    w.toggle_key(b, "position.z")
    wait(app, lambda: not w.busy)
    assert w.engine.get_animation(b)["channels"]["position.z"]["keys"][0][0] == 10
    assert w._chan_state(b, "position.z") == "keyed" and w.slider.keyframes == [10.0]
    assert "position.z" in w.curves.channels
    w.toggle_key(b, "position.z")
    wait(app, lambda: not w.busy)
    assert w.engine.get_animation(b)["channels"] == {}


def test_editing_an_animated_field_keys_it(app, window):
    w, b = window, box(window)
    w.select(b)
    w._anim_edit("set_keyframe", b, "density", frame=0.0, value=500.0)
    wait(app, lambda: not w.busy)
    w.go_to(20)
    app.processEvents()
    w._edit(b, "density", None, 900.0)
    wait(app, lambda: not w.busy)
    keys = w.engine.get_animation(b)["channels"]["density"]["keys"]
    assert [k[:2] for k in keys] == [[0.0, 500.0], [20.0, 900.0]]
    assert w.engine.get_node(b)["params"]["density"] != 900.0, "the plain value is untouched"


def test_expression_field_is_read_only_and_follows_the_frame(app, window):
    w, b = window, box(window)
    w.select(b)
    w.edit_expression(b, "density", "500 + F * 10")
    wait(app, lambda: not w.busy)
    assert w._chan_state(b, "density") == "expression"
    w.go_to(12)
    wait(app, lambda: not w.busy)
    app.processEvents()
    assert w.engine.evaluate_param(b, "density", 12) == 620.0
    w._edit(b, "density", None, 1.0)  # refused: driven by the expression
    assert w.engine.get_animation(b)["channels"]["density"]["expression"] == "500 + F * 10"
    w.edit_expression(b, "density", "")
    wait(app, lambda: not w.busy)
    assert w.engine.get_animation(b)["channels"] == {}


def test_bad_expression_is_refused_with_a_message(app, window):
    w, b = window, box(window)
    w.failures = []
    w.worker.failed.connect(w.failures.append)
    w.edit_expression(b, "density", "wind * 2")
    wait(app, lambda: not w.busy)
    assert any("unknown name" in m for m in w.failures)
    assert w.engine.get_animation(b)["channels"] == {}


def test_anim_menu_lists_actions(app, window):
    w, b = window, box(window)
    m = w.anim_menu(b, "density")
    texts = [a.text() for a in m.actions()]
    assert any("Insert keyframe" in t for t in texts) and any("expression" in t for t in texts)


def test_curve_editor_drag_add_delete(app):
    ed = CurveEditor()
    ed.resize(600, 300)
    ed.show()
    keys = [[0.0, 0.0, "linear"], [10.0, 1.0, "linear"]]
    samples = [(f, f / 10) for f in range(11)]
    ed.set_channels("n", {"density": {"keys": keys, "expression": None, "samples": samples}}, (0, 10))
    got = []
    ed.keysEdited.connect(lambda n, c, k: got.append(("edit", c, k)))
    ed.keyAdded.connect(lambda n, c, f, v: got.append(("add", c, f)))
    ed.keyDeleted.connect(lambda n, c, f: got.append(("del", c, f)))
    p = ed.to_px(10.0, 1.0, "density").toPoint()
    QTest.mousePress(ed, Qt.LeftButton, pos=p)
    QTest.mouseMove(ed, p + QPoint(0, 40))
    QTest.mouseRelease(ed, Qt.LeftButton, pos=p + QPoint(0, 40))
    assert got and got[-1][0] == "edit" and got[-1][2][1][1] < 1.0 and got[-1][2][1][0] == 10.0
    q = ed.to_px(5.0, 0.5, "density").toPoint()
    QTest.mouseDClick(ed, Qt.LeftButton, pos=q)
    assert got[-1][:2] == ("add", "density") and got[-1][2] == 5.0
    ed.selected = ("density", 0)
    QTest.keyClick(ed, Qt.Key_X)
    assert got[-1] == ("del", "density", 0.0)
    assert ed.key_at(QPointF(-100, -100)) is None


def test_curve_editor_normalizes_several_channels(app):
    ed = CurveEditor()
    ed.resize(600, 300)
    chans = {"density": {"keys": [[0, 500.0, "linear"], [10, 1500.0, "linear"]], "samples": [(0, 500.0), (10, 1500.0)]},
             "position.z": {"keys": [[0, 0.1, "linear"], [10, 0.2, "linear"]], "samples": [(0, 0.1), (10, 0.2)]}}
    ed.set_channels("n", chans, (0, 10))
    assert ed.normalized
    a, b = ed.to_px(10, 1500.0, "density"), ed.to_px(10, 0.2, "position.z")
    assert abs(a.y() - b.y()) < 1.0, "each channel spans the same height"
    ed.set_normalize(False)
    assert not ed.normalized
    ed.grab()  # paints without errors in both modes


def test_nice_steps():
    assert [_nice(x) for x in (0.3, 3, 7, 40)] == [0.5, 5, 10, 50]


def test_expression_dialog_never_blocks(app, window):
    w, b = window, box(window)
    w.edit_expression(b, "density", "500")
    wait(app, lambda: not w.busy)
    w.toggle_key(b, "density")  # an expression channel: opens the editor without stopping the event loop
    dlg = w.expression_dialog
    assert dlg is not None and dlg.isVisible() and dlg.textValue() == "500"
    dlg.setTextValue("600 + F")
    dlg.accept()
    wait(app, lambda: not w.busy)
    assert w.engine.get_animation(b)["channels"]["density"]["expression"] == "600 + F"
