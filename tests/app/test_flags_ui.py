# SPDX-License-Identifier: GPL-3.0-or-later
"""Flag strips and status badges in the node editor, and the displayed node in the viewport."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.node_editor import FLAG_W, NODE_W  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(app):
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 4, "columns": 4})
    e.create_node("transform_geometry", "t", {"translate": [0, 0, 0.5]})
    e.connect("g", "geometry", "t", "geometry")
    e.create_node("attribute_promote", "bad", {"name": "missing"})
    e.connect("t", "geometry", "bad", "geometry")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    yield w
    w.close()


def item(w, k):
    return w.node_view.items_by_id[k]


def test_flag_strip_hit_areas():
    from orrunfx.app.node_editor import NodeItem

    it = NodeItem({"id": "n", "title": "N", "pos": [0, 0], "inputs": [], "outputs": ["geometry"], "flags": {}})
    y = it.h / 2
    assert it.flag_at(QPointF(FLAG_W / 2, y)) == "bypass"
    assert it.flag_at(QPointF(NODE_W - FLAG_W / 2, y)) == "display"
    assert it.flag_at(QPointF(NODE_W - FLAG_W * 1.5, y)) == "template"
    assert it.flag_at(QPointF(NODE_W / 2, y)) is None
    assert it.flag_at(QPointF(FLAG_W / 2, it.h + 5)) is None


def test_clicking_strips_and_hotkeys_toggle_flags(app, window):
    w = window
    w.toggle_flag("t", "display")
    wait(app, lambda: not w.busy)
    assert w.engine.scene.graph.get("display") == "t"
    assert w.viewport.overlay_display is not None and len(w.viewport.overlay_display.tris)
    w.node_view.select_node("g")
    w._on_graph_node("g")  # what a click on the node does
    w.node_view.setFocus()
    QTest.keyClick(w.node_view, Qt.Key_W)
    wait(app, lambda: not w.busy)
    assert w.engine.scene.graph["nodes"]["g"].get("flags", {}).get("template")
    assert len(w.viewport.overlay_templates) == 1
    QTest.keyClick(w.node_view, Qt.Key_W)
    wait(app, lambda: not w.busy)
    assert not w.engine.scene.graph["nodes"]["g"].get("flags")
    w.node_view.select_node("t")
    w._on_graph_node("t")
    QTest.keyClick(w.node_view, Qt.Key_Q)
    wait(app, lambda: not w.busy)
    assert w.engine.scene.graph["nodes"]["t"]["flags"]["bypass"]
    disp = w.viewport.overlay_display
    assert disp is not None and abs(float(disp.points[:, 2].max())) < 1e-6  # bypassed: grid stays at z=0
    w.undo()
    wait(app, lambda: not w.busy)
    assert not w.engine.scene.graph["nodes"]["t"].get("flags")


def test_badges_show_errors_and_waiting_nodes(app, window):
    w = window
    w._refresh_flags()
    assert item(w, "bad").status.get("error")
    assert "missing" in item(w, "bad").toolTip()
    assert not item(w, "t").status.get("error")
    w.engine.create_node("blast", "after", {})
    w.engine.connect("bad", "geometry", "after", "geometry")
    w._refresh_scene()
    w._refresh_flags()
    assert item(w, "after").status.get("upstream_error") == "bad"


def test_display_refused_on_a_bad_node_reports_and_keeps_going(app, window):
    w = window
    w.toggle_flag("bad", "display")
    wait(app, lambda: not w.busy)
    assert w.viewport.overlay_display is None  # broken node: nothing to draw, no crash
    w.grab()
