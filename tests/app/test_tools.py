# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport tools: picking, select, move, add, delete."""

import math
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.picking import pick, ray_aabb, ray_obb, ray_plane_z  # noqa: E402
from orrunfx.app.viewport import OrbitCamera, Viewport  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.scene.presets import fluid_tank_gate  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


# -- pure geometry ----------------------------------------------------------------------
def test_ray_box_hits_and_misses():
    assert ray_aabb([0, 0, -5], [0, 0, 1], [-1, -1, -1], [1, 1, 1]) == pytest.approx(4.0)
    assert ray_aabb([3, 0, -5], [0, 0, 1], [-1, -1, -1], [1, 1, 1]) is None
    assert ray_aabb([0, 0, 5], [0, 0, 1], [-1, -1, -1], [1, 1, 1]) is None  # box behind
    assert ray_aabb([0, 0, 0], [1, 0, 0], [-1, -1, -1], [1, 1, 1]) == pytest.approx(1.0)  # from inside


def test_rotated_box():
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    # a 45° box is wider along x than its half size: a ray at x=1.2 still hits
    assert ray_obb([1.2, 0, 5], [0, 0, -1], np.zeros(3), R, [1, 1, 1]) is not None
    assert ray_obb([1.2, 0, 5], [0, 0, -1], np.zeros(3), np.eye(3), [1, 1, 1]) is None


def test_plane():
    assert ray_plane_z([0, 0, 2], [0, 0.6, -0.8], 0.0) == pytest.approx([0, 1.5, 0])
    assert ray_plane_z([0, 0, 2], [1, 0, 0], 0.0) is None


def test_camera_ray_inverts_projection():
    cam = OrbitCamera()
    cam.target[:] = (0.4, 0.2, 0.3)
    p = np.array([0.7, 0.1, 0.5])
    xy, _ = cam.project(p, 800, 600)
    o, d = cam.ray(*xy[0], 800, 600)
    # the point lies on the ray
    v = p - o
    assert np.linalg.norm(v - (v @ d) * d) < 1e-9


def test_pick_prefers_bodies_inside_fluid():
    scene = fluid_tank_gate(spacing=0.1)
    o = np.array([0.95, 0.3, 3.0])  # straight above "heavy"
    assert pick(scene, None, o, np.array([0, 0, -1.0])) == "heavy"
    assert pick(scene, None, o, np.array([0, 0, -1.0]), hidden={"heavy"}) == "water"
    assert pick(scene, None, np.array([5.0, 5, 5]), np.array([0, 0, 1.0])) is None


# -- engine --------------------------------------------------------------------------------
def test_translate_object_is_one_undo_step():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    e.translate_object("heavy", [0.1, 0, 0])
    assert e.get_param("heavy", "position") == pytest.approx([1.05, 0.3, 0.6])
    e.translate_object("water", [0, 0, 0.05])
    assert e.get_param("water", "lo")[2] == pytest.approx(0.05) and e.get_param("water", "hi")[2] == pytest.approx(0.45)
    assert e.undo()["undone"] == "move water"
    assert e.get_param("water", "lo")[2] == 0.0
    with pytest.raises(CommandError):
        e.translate_object("heavy", [1, 2])


# -- viewport mouse ------------------------------------------------------------------------
@pytest.fixture
def vp(app):
    v = Viewport()
    v.resize(800, 600)
    v.set_scene(fluid_tank_gate(spacing=0.1))
    v.show()
    return v


def screen_of(v, p):
    xy, _ = v.camera.project(np.array(p, float), v.width(), v.height())
    return QPoint(round(xy[0][0]), round(xy[0][1]))


def test_click_selects_and_empty_click_deselects(vp):
    got = []
    vp.on_pick = got.append
    QTest.mouseClick(vp, Qt.LeftButton, pos=screen_of(vp, (0.25, 0.3, 0.68)))  # top of "light"
    QTest.mouseClick(vp, Qt.LeftButton, pos=QPoint(5, 5))
    assert got == ["light", None]


def test_move_tool_drags_on_a_horizontal_plane(vp):
    moved = []
    vp.on_move = lambda n, off: moved.append((n, off))
    vp.on_pick = lambda n: None
    vp.tool = "move"
    a = screen_of(vp, (0.95, 0.3, 0.6))
    b = screen_of(vp, (0.95, 0.5, 0.6))
    QTest.mousePress(vp, Qt.LeftButton, pos=a)
    QTest.mouseMove(vp, b)
    assert vp.ghost is not None and vp.ghost[0] == "heavy"
    QTest.mouseRelease(vp, Qt.LeftButton, pos=b)
    name, off = moved[0]
    assert name == "heavy" and off[1] == pytest.approx(0.2, abs=0.02) and off[2] == 0.0
    assert vp.ghost is None


def test_add_tool_drops_a_box_above_the_click(vp):
    added = []
    vp.on_add = added.append
    vp.tool = "add"
    QTest.mouseClick(vp, Qt.LeftButton, pos=screen_of(vp, (0.6, 0.3, 0.0)))
    x, y, z = added[0]
    assert (x, y) == pytest.approx((0.6, 0.3), abs=0.01) and z == pytest.approx(0.85)


def test_middle_mouse_orbits_without_selecting(vp):
    got = []
    vp.on_pick = got.append
    yaw = vp.camera.yaw
    QTest.mousePress(vp, Qt.MiddleButton, pos=QPoint(400, 300))
    QTest.mouseMove(vp, QPoint(450, 300))
    QTest.mouseRelease(vp, Qt.MiddleButton, pos=QPoint(450, 300))
    assert vp.camera.yaw != yaw and got == []


# -- window -----------------------------------------------------------------------------------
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


def test_tool_shelf_switches_tools(window):
    window.tool_buttons["move"].click()
    assert window.viewport.tool == "move"
    window.set_tool("add")
    assert window.tool_buttons["add"].isChecked()


def test_add_move_delete_from_the_window(app, window):
    window._on_add([0.6, 0.3, 0.85])
    wait(app, lambda: not window.busy)
    assert "box1" in window.engine.scene.object_names() and window.selected == "box1"
    window._on_move("box1", [0.0, 0.1, 0.0])
    wait(app, lambda: not window.busy)
    assert window.engine.get_param("box1", "position")[1] == pytest.approx(0.4)
    window.delete_selected()
    wait(app, lambda: not window.busy)
    assert "box1" not in window.engine.scene.object_names() and window.selected is None
    window.undo()
    wait(app, lambda: not window.busy)
    assert "box1" in window.engine.scene.object_names()


def test_deselect_clears_properties(app, window):
    window.select("heavy")
    window._on_pick(None)
    app.processEvents()
    assert window.selected is None and window.viewport.selected is None
