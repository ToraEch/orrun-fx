# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport handles in the window: shown for the selected node, picked and dragged with the mouse."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import handles_view as HV  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.viewport import OrbitCamera  # noqa: E402
from orrunfx.core import handles as H  # noqa: E402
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
    e.create_node("sphere_mesh", "ball", {"radius": 0.3, "center": [0, 0, 0.5]})
    e.create_node("transform_geometry", "xf", {"pivot": [0, 0, 0.5]})
    e.connect("ball", "geometry", "xf", "geometry")
    e.set_node_flag("xf", "display")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    w.viewport.camera.target[:] = [0, 0, 0.5]
    w.viewport.camera.distance = 2.0
    yield w
    w.close()


def screen_of(w, point):
    vp = w.viewport
    x0, vw = vp.view_at(1)
    p, _ = vp.camera.project(np.asarray([point], float), vw, vp.height())
    return QPoint(int(round(p[0][0] + x0)), int(round(p[0][1])))


def mouse(w, kind, pos, buttons=Qt.LeftButton):
    t = {"press": QMouseEvent.MouseButtonPress, "move": QMouseEvent.MouseMove,
         "release": QMouseEvent.MouseButtonRelease}[kind]
    btn = Qt.LeftButton if kind != "move" else Qt.NoButton
    ev = QMouseEvent(t, pos, w.viewport.mapToGlobal(pos), btn, buttons if kind != "release" else Qt.NoButton,
                     Qt.NoModifier)
    QApplication.sendEvent(w.viewport, ev)


def test_selecting_a_node_shows_its_handles_and_chips(app, window):
    w = window
    assert w.viewport.handles == []
    w._on_graph_node("xf")
    assert [g.name for g in w.viewport.handles] == ["translate"]
    assert [b.text() for b in w.handle_buttons] == ["Translate", "Rotate", "Scale", "Pivot"]
    assert w.handle_bar.isVisible()
    w.handle_buttons[1].click()
    assert w.viewport.handles[0].desc["kind"] == "rotate"
    w._on_graph_node("ball")  # first handle of another type; the choice for xf is remembered
    assert w.viewport.handles[0].name == "center" and w.handle_bar.isVisible()
    w._on_graph_node("xf")
    assert w.viewport.handles[0].name == "rotate"
    w.deselect()
    w.selected_node = None
    w._refresh_handles()
    assert w.viewport.handles == [] and not w.handle_bar.isVisible()


def test_dragging_the_z_arrow_moves_and_undoes_in_one_step(app, window):
    w = window
    w._on_graph_node("xf")
    g = w.viewport.handles[0]
    L = g.unit(w.viewport.camera, w.viewport.height())
    tip = np.array(g.desc["origin"]) + np.array([0, 0, L])
    start = screen_of(w, tip)
    assert HV.pick(w.viewport.handles, w.viewport.camera, w.viewport.width(), w.viewport.height(),
                   start.x(), start.y())[1] == "z"
    mouse(w, "move", start, Qt.NoButton)  # hover lights the part
    assert g.hot == "z"
    mouse(w, "press", start)
    end = screen_of(w, tip + np.array([0, 0, 0.3]))
    for i in range(1, 6):
        mouse(w, "move", start + (end - start) * i / 5)
    t0 = time.time()
    while time.time() - t0 < 0.1:  # the last preview runs once the 30 per second limit allows
        app.processEvents()
    assert w.viewport.overlay_display is not None
    assert w.viewport.overlay_display.points[:, 2].max() == pytest.approx(0.8 + 0.3, abs=0.03)  # live preview
    assert w.engine.get_node("xf")["params"]["translate"] == [0, 0, 0]  # nothing applied yet
    mouse(w, "release", end)
    wait(app, lambda: not w.busy)
    t = w.engine.get_node("xf")["params"]["translate"]
    assert t[0] == pytest.approx(0, abs=1e-9) and t[2] == pytest.approx(0.3, abs=0.03)
    w.undo()
    wait(app, lambda: not w.busy)
    assert w.engine.get_node("xf")["params"]["translate"] == [0, 0, 0]


def test_dragging_on_an_animated_channel_keys_the_frame(app, window):
    w = window
    w.engine.set_keyframe("xf", "translate", 0, 0.0, component="z")
    w.engine.set_keyframe("xf", "translate", 20, 0.0, component="z")
    w._refresh_scene()
    w.go_to(10)
    w._on_graph_node("xf")
    g = w.viewport.handles[0]
    w._on_handle(g, "z", {"by": [0, 0, 0.25]}, True)
    wait(app, lambda: not w.busy)
    keys = w.engine.get_animation("xf")["channels"]["translate.z"]["keys"]
    assert [k[0] for k in keys] == [0, 10, 20] and keys[1][1] == pytest.approx(0.25)


def test_drag_maths_for_each_kind():
    cam = OrbitCamera()
    cam.target[:] = [0, 0, 0]
    cam.distance = 3
    w, h = 1000, 700
    for t, specs in H.HANDLES.items():
        from orrunfx.core import nodegraph as G

        p = dict(G.NODE_TYPES[t].defaults)
        for s in specs:
            g = HV.Gizmo("n", t, H.describe(s, p))
            shapes = g.shapes(cam, h)
            assert shapes, (t, s.name)
            for part in H.describe(s, p)["parts"]:
                d = HV.Drag(g, part, cam, h, cam.ray(w / 2, h / 2, w, h), (w / 2, h / 2))
                args = d.args(cam.ray(w / 2 + 30, h / 2 - 20, w, h), (w / 2 + 30, h / 2 - 20))
                if args is not None:
                    try:
                        H.drag(s, p, part, **args)
                    except H.HandleError:
                        pass  # e.g. a line tip dragged onto its origin: refused, not a crash


def test_handles_keep_their_size_on_screen():
    cam = OrbitCamera()
    g = HV.Gizmo("n", "grid", H.describe(H.spec("grid", "center"), {"center": [0, 0, 0], "size": [1, 1, 0]}))
    sizes = []
    for dist in (1.0, 10.0, 100.0):
        cam.distance = dist
        tip = g.shapes(cam, 800)[2].dots[0]  # the z arrow's tip
        pts, _ = cam.project(np.array([[0, 0, 0], tip]), 1200, 800)
        sizes.append(np.linalg.norm(pts[1] - pts[0]))
    assert max(sizes) - min(sizes) < 1.0
