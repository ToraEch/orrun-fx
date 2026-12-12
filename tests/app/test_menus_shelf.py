# SPDX-License-Identifier: GPL-3.0-or-later
"""U3: the full menu bar (Add, Object, Select, View, Simulate, Render), the floating shelf, the live cook badge."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QMimeData, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QDropEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenu  # noqa: E402

from orrunfx.app import shelf as SH  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(app):
    w = MainWindow(end_frame=12)
    w.resize(1600, 900)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.06, device="cpu")
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    yield w
    w.close()


def menu_texts(m: QMenu) -> list[str]:
    return [a.text() for a in m.actions() if not a.isSeparator()]


def top(w, title) -> QMenu:
    return next(b.menu() for b in w.top_menus if b.text() == title)


def test_menu_bar_has_every_blender_menu_and_they_tear_off(app):
    w = MainWindow(end_frame=12)
    try:
        titles = [b.text() for b in w.top_menus]
        assert titles[:8] == ["File", "Edit", "Add", "Object", "Select", "View", "Simulate", "Render"]
        assert titles[8:] == ["Window", "Help"]
        assert "New from Template" in menu_texts(top(w, "File"))  # templates moved under File, as in Blender
        assert all(b.menu().isTearOffEnabled() for b in w.top_menus)
        assert "Jump to Start" in menu_texts(top(w, "Simulate"))  # not shadowed by the Start Screen action
        assert w.act_start.text() == "Jump to Start" and w.act_start_screen.text() == "Start Screen"
        assert "Start Screen" in menu_texts(top(w, "Help"))
        assert {"Save Viewport Image…", "Render Flipbook…"} <= set(menu_texts(top(w, "Render")))
        view = top(w, "View")
        view.aboutToShow.emit()
        assert {"Frame All", "Shelf", "Start Screen"} <= set(menu_texts(view))
        # every shortcut in the menus is unique, so no key does two things
        keys = [a.shortcut().toString() for a in w.findChildren(type(w.act_start)) if not a.shortcut().isEmpty()]
        dupes = {k for k in keys if keys.count(k) > 1} - {"Del"}
        assert not dupes, dupes
    finally:
        w.close()


def test_object_and_select_menus_act_on_the_scene(app, window):
    names = window.engine.scene.object_names()
    assert len(names) >= 2
    window.select(names[0])
    window.select_step(1)
    assert window.selected == names[1]
    window.select_step(-1)
    window.select_step(-1)
    assert window.selected == names[-1]  # wraps around
    window.toggle_selected_hidden()
    assert names[-1] in window.viewport.hidden
    window.show_all()
    assert not window.viewport.hidden
    sel = top(window, "Select")
    sel.aboutToShow.emit()
    objs = next(a.menu() for a in sel.actions() if a.menu() is not None)
    objs.aboutToShow.emit()
    assert set(names) <= set(menu_texts(objs))


def test_render_menu_saves_the_view_and_a_flipbook(app, window, tmp_path):
    p = window.save_viewport_image(str(tmp_path / "view.png"))
    assert p and (tmp_path / "view.png").stat().st_size > 1000
    window.cook_to(3)
    wait(app, lambda: not window.busy and 3 in window.frames)
    window.slider.range_out = 3
    out = window.render_flipbook(str(tmp_path / "flip"))
    assert [os.path.basename(f) for f in out] == ["frame_0000.png", "frame_0001.png", "frame_0002.png", "frame_0003.png"]


def test_shelf_floats_hides_and_remembers(app, tmp_path):
    s = QSettings(str(tmp_path / "o.ini"), QSettings.IniFormat)
    w = MainWindow(end_frame=12, settings=s)
    w.resize(1400, 900)
    w.show()
    try:
        app.processEvents()
        assert w.shelf_visible() and w.shelf.parent() is w.viewport
        assert set(w.shelf.buttons) == {t.key for t in SH.TOOLS}
        w.shelf.buttons["solid"].click()
        assert w.viewport.shading == "solid"
        w.shelf.float_btn.setChecked(True)
        assert w.shelf.isWindow() and w.shelf.isVisible()
        w.shelf.float_btn.setChecked(False)
        assert not w.shelf.isWindow() and w.shelf.parent() is w.viewport
        w.shelf.close_btn.click()
        assert not w.shelf_visible()
    finally:
        w.close()
    w2 = MainWindow(end_frame=12, settings=s)
    try:
        assert not w2.shelf_visible()
        w2.set_shelf_visible(True)
        assert w2.shelf_visible()
    finally:
        w2.close()


def test_dropping_the_box_tool_on_the_floor_adds_a_box(app, window):
    vp = window.viewport
    data = QMimeData()
    data.setData(SH.MIME, b"box")
    centre = QPointF(vp.width() / 2, vp.height() * 0.62)
    assert vp.floor_point(centre) is not None
    ev = QDropEvent(centre, Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
    vp.dropEvent(ev)
    wait(app, lambda: not window.busy)
    assert "box1" in window.engine.scene.object_names()


def test_live_cook_badge_shows_while_cooking(app, window):
    window.cook_to(6)
    assert window.cook_badge.isVisible() and "cooking" in window.cook_badge.text()
    wait(app, lambda: not window.busy)
    assert not window.cook_badge.isVisible()
