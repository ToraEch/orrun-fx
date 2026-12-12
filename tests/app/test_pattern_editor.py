# SPDX-License-Identifier: GPL-3.0-or-later
"""The 2D pattern window in the Cloth workspace: what the user does there becomes pattern commands."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "software")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.pattern_editor import TOOLS, PatternEditor  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def settle(app, w, timeout=60):
    end = time.time() + timeout
    while w.pending:
        assert time.time() < end, "the window never went idle"
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


@pytest.fixture
def window(app):
    e = Engine()
    e.new_scene("cloth_gate")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1920, 1080)
    w.show()
    w._refresh_scene()
    w.set_workspace("Cloth")
    app.processEvents()
    w.pattern.frame_all()
    yield w
    w.close()


def screen(w, u, v) -> QPoint:
    return w.pattern.to_screen(u, v).toPoint()


def panel_point(w, name, u, v) -> QPoint:
    off = w.pattern._layouts[name]
    return screen(w, u + off[0], v + off[1])


def garment(w):
    return w.engine.scene.garments[0]


def test_cloth_workspace_shows_the_pattern(window):
    assert window.workspace_buttons["Cloth"].isEnabled()
    assert window.pattern_dock.isVisible() and window.pattern.garment == "tunic"
    assert window.pattern_garment.currentText() == "tunic"
    assert set(window.pattern_tools) == {t[0] for t in TOOLS}
    assert window.pattern.width() > 300
    img = window.pattern.grab()
    assert img.width() > 300


def test_drag_a_panel_moves_it_in_the_window_only(app, window):
    w = window
    w.pattern.set_tool("select")
    start = w.pattern._layouts["back"]
    a = panel_point(w, "back", 0.3, 0.2)
    QTest.mousePress(w.pattern, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(w.pattern, a + QPoint(40, 0))
    QTest.mouseRelease(w.pattern, Qt.LeftButton, Qt.NoModifier, a + QPoint(40, 0))
    settle(app, w)
    back = garment(w).panels[1]
    assert back.layout[0] == pytest.approx(start[0] + 40 / w.pattern.scale, abs=2e-3)
    assert back.outline[1] == (0.6, 0.0)  # the cloth itself is unchanged
    assert w.pattern.selected_panel == "back" and w.pattern_fabric.isEnabled()


def test_fabric_picker_sets_the_selected_panels_fabric(app, window):
    w = window
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.3, 0.2))
    assert w.pattern.selected_panel == "front"
    w.pattern_fabric.setCurrentText("denim")
    w._set_pattern_fabric()
    settle(app, w)
    assert garment(w).panels[0].material == "denim"


def test_draw_a_rectangle_adds_a_panel(app, window):
    w = window
    w.pattern.set_tool("rectangle")
    a, b = screen(w, 0.2, -0.5), screen(w, 0.4, -0.3)
    QTest.mousePress(w.pattern, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(w.pattern, b)
    QTest.mouseRelease(w.pattern, Qt.LeftButton, Qt.NoModifier, b)
    settle(app, w)
    p = garment(w).panels[-1]
    assert p.name == "panel1"
    span = np.ptp(np.asarray(p.outline), axis=0)
    assert span == pytest.approx([0.2, 0.2], abs=3 / w.pattern.scale)
    assert p.layout == pytest.approx((0.3, -0.4), abs=3 / w.pattern.scale)


def test_polygon_tool_and_seam_tool(app, window):
    w = window
    w.pattern.set_tool("polygon")
    for u, v in ((0.0, -0.6), (0.3, -0.6), (0.15, -0.35)):
        QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, screen(w, u, v))
    QTest.keyClick(w.pattern, Qt.Key_Return)
    settle(app, w)
    tri = garment(w).panels[-1]
    assert len(tri.outline) == 3
    n_seams = len(garment(w).seams)
    w.pattern.set_tool("seam")
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.3, 0.0))  # hem, edge 0
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, screen(w, 0.15, -0.6))  # the triangle's edge 0
    settle(app, w)
    s = garment(w).seams[-1]
    assert len(garment(w).seams) == n_seams + 1 and (s.a, s.a_edge, s.b, s.b_edge) == ("front", 0, tri.name, 0)


def test_edit_points_drag_insert_and_delete(app, window):
    w = window
    w.pattern.set_tool("points")
    a = panel_point(w, "front", 0.0, 0.0)
    QTest.mousePress(w.pattern, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(w.pattern, a + QPoint(0, 30))
    QTest.mouseRelease(w.pattern, Qt.LeftButton, Qt.NoModifier, a + QPoint(0, 30))
    settle(app, w)
    assert garment(w).panels[0].outline[0][1] == pytest.approx(-30 / w.pattern.scale, abs=2e-3)
    m = panel_point(w, "front", 0.3, garment(w).panels[0].outline[0][1] / 2)  # middle of the hem, now sloped
    QTest.mouseDClick(w.pattern, Qt.LeftButton, Qt.NoModifier, m)
    settle(app, w)
    assert len(garment(w).panels[0].outline) == 8
    p1 = garment(w).panels[0].outline[1]
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", *p1))
    assert w.pattern.selected_points == [1]
    QTest.keyClick(w.pattern, Qt.Key_Delete)
    settle(app, w)
    assert len(garment(w).panels[0].outline) == 7


def test_curve_tool_bows_an_edge(app, window):
    w = window
    w.pattern.set_tool("curve")
    a = panel_point(w, "front", 0.3, 0.0)
    QTest.mousePress(w.pattern, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(w.pattern, a + QPoint(0, 25))  # down: away from the panel
    QTest.mouseRelease(w.pattern, Qt.LeftButton, Qt.NoModifier, a + QPoint(0, 25))
    settle(app, w)
    curves = garment(w).panels[0].curves
    assert curves and int(curves[0][0]) == 0 and curves[0][2] < -0.02


def test_dart_hole_and_notch_tools(app, window):
    w = window
    for tool, at in (("dart", (0.3, 0.0)), ("hole", (0.3, 0.3)), ("notch", (0.6, 0.27))):
        w.pattern.set_tool(tool)
        QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", *at))
        settle(app, w)
    p = garment(w).panels[0]
    assert p.darts and int(p.darts[0][0]) == 0 and p.holes and p.notches and int(p.notches[0][0]) == 1


def test_seam_select_flip_and_delete(app, window):
    w = window
    w.pattern.set_tool("select")
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.6, 0.27))  # side seam
    assert w.pattern.selected_seam == 2
    QTest.keyClick(w.pattern, Qt.Key_F)
    settle(app, w)
    assert garment(w).seams[2].reverse is False
    QTest.keyClick(w.pattern, Qt.Key_Delete)
    settle(app, w)
    assert len(garment(w).seams) == 3


def test_tool_keys_mirror_and_undo(app, window):
    w = window
    w.pattern.setFocus()
    QTest.keyClick(w.pattern, Qt.Key_W)
    assert w.pattern.tool == "points" and w.pattern_tools["points"].isChecked()
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.3, 0.3))
    w._mirror_pattern_panel()
    settle(app, w)
    assert garment(w).panels[-1].name == "front_l" and garment(w).panels[-1].mirror == "front"
    w.undo()
    settle(app, w)
    assert [p.name for p in garment(w).panels] == ["front", "back"]


def test_new_garment_from_an_empty_scene(app):
    w = MainWindow(end_frame=24)
    w.resize(1600, 900)
    w.show()
    w.set_workspace("Cloth")
    app.processEvents()
    ed = w.pattern
    assert ed.current() is None
    ed.set_tool("ellipse")
    a, b = ed.to_screen(-0.1, -0.1).toPoint(), ed.to_screen(0.1, 0.1).toPoint()
    QTest.mousePress(ed, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(ed, b)
    QTest.mouseRelease(ed, Qt.LeftButton, Qt.NoModifier, b)
    settle(app, w)
    assert [g.name for g in w.engine.scene.garments] == ["garment1"]
    assert len(w.engine.scene.garments[0].panels[0].curves) == 4
    assert w.pattern_garment.currentText() == "garment1"
    w.close()


def test_editor_stands_alone_and_ignores_stray_input(app):
    ed = PatternEditor()
    ed.resize(400, 300)
    ed.show()
    for tool in [t[0] for t in TOOLS]:
        ed.set_tool(tool)
        QTest.mouseClick(ed, Qt.LeftButton, Qt.NoModifier, QPoint(200, 150))
        QTest.mouseDClick(ed, Qt.LeftButton, Qt.NoModifier, QPoint(200, 150))
        QTest.keyClick(ed, Qt.Key_Delete)
    ed.wheelEvent  # zoom and pan with no garment
    ed.set_tool("bogus")
    assert ed.tool == TOOLS[-1][0]
    ed.grab()
    assert ed.pick(QPointF(10, 10)) is None


def test_3d_view_shows_the_edited_pattern_before_simulating(app, window):
    """Every pattern edit reaches the 3D view at once, panel by panel, and the picked panel lights up there."""
    w = window
    w.send("add_dart", garment="tunic", panel="front", edge=0, at=0.5, width=0.03, depth=0.1)
    settle(app, w)
    end = time.time() + 10
    while not (w.viewport.snapshot is not None and w.viewport.snapshot.cloth):
        assert time.time() < end
        app.processEvents()
    c = w.viewport.snapshot.cloth["tunic"]
    assert [p[0] for p in c["panels"]] == ["front", "back"] and not c["simulated"]
    assert sum(len(p[2]) for p in c["panels"]) == len(c["triangles"])
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "back", 0.3, 0.3))
    assert w.viewport.cloth_highlight == ("tunic", "back")
    w.viewport.grab()  # draws the cloth (software viewport in tests)


def test_cloth_view_falls_back_and_never_raises():
    from orrunfx.app import cloth_view as CLV

    e = Engine()
    e.new_scene("cloth_gate")
    out = CLV.gather(e)
    assert set(out) == {"tunic"} and out["tunic"]["points"].shape[1] == 3
    lo, hi = CLV.bounds(out)
    assert (hi - lo).min() > 0.1
    assert CLV.fabric_rgb("denim") == CLV.fabric_rgb("denim") != CLV.fabric_rgb("silk")
    assert CLV.bounds({}) is None
