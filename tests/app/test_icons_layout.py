# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender-style look: icons, area layout, outliner visibility, scene properties."""

import os
import re
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import icons  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.widgets import PropPanel  # noqa: E402

APP = Path(icons.__file__).parent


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
    w = MainWindow(end_frame=48)
    w.resize(1400, 900)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.06, device="cpu")
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    yield w
    w.close()


def test_icon_set_is_credited():
    readme = (icons.ICON_DIR / "README.md").read_text(encoding="utf-8")
    assert "GPL-2.0-or-later" in readme and "Blender Authors" in readme and "065ab41f" in readme
    assert "trademark" in readme


def test_every_icon_named_in_the_app_exists():
    used = set()
    for f in ("main_window.py", "widgets.py", "character_panel.py", "create_panel.py", "workspaces.py"):
        src = (APP / f).read_text(encoding="utf-8")
        used |= set(re.findall(r'(?:icon|icon_button|pixmap)\(\s*"([a-z_]+)"', src))
        used |= set(re.findall(r'"icon": "([a-z_]+)"', src))  # workspaces.PIPELINES
        used |= set(re.findall(r'Workspace\("[A-Za-z]+", "([a-z_]+)"', src))  # workspaces.WORKSPACES
        used |= set(re.findall(r'\("[a-z]+", "([a-z_]+)", "[A-Z][a-z]+", "', src))  # workspaces.SHOW_MODES
        used |= set(re.findall(r'\("[a-z]+", "([a-z_]+)", "[A-Z]', src))  # VIEWS / DISPLAY tables
        used |= set(re.findall(r'(?:Area|AreaHeader|_dock)\([^)]*"([a-z_0-9]+)"', src))
    missing = used - set(icons.available())
    assert not missing, missing
    assert len(used) > 20


def test_icons_render_in_theme_colours(app):
    pm = icons.pixmap("play", "#ff0000", 16)
    img = pm.toImage()
    colours = {img.pixelColor(x, y).name() for x in range(img.width()) for y in range(img.height())
               if img.pixelColor(x, y).alpha() > 200}
    assert colours == {"#ff0000"}
    with pytest.raises(KeyError):
        icons.pixmap("not_an_icon", "text")


def test_prop_panel_collapses(app):
    p = PropPanel("Transform")
    p.show()
    assert p.is_open and p.body.isVisible()
    p.toggle.click()
    assert not p.is_open and not p.body.isVisible()


def test_layout_matches_blender_defaults(window):
    # outliner above properties in the right column, activity tabbed with the outliner
    assert window.outliner_dock.geometry().bottom() < window.params_dock.geometry().top()
    assert window.outliner_dock.geometry().left() > window.viewport.mapTo(window, window.viewport.rect().topRight()).x()
    assert window.log_dock in window.tabifiedDockWidgets(window.outliner_dock)
    assert window.menuWidget() is window.header


def test_outliner_eye_hides_objects(window):
    window.set_hidden("heavy", True)
    assert "heavy" in window.viewport.hidden
    window.set_hidden("heavy", False)
    assert "heavy" not in window.viewport.hidden


def test_maximize_viewport_and_back(window):
    window.toggle_maximize()
    assert not window.params_dock.isVisible() and not window.timeline.isVisible()
    window.toggle_maximize()
    assert window.params_dock.isVisible() and window.timeline.isVisible()


def test_scene_properties_edit_frame_rate(app, window):
    window.show_props("scene")
    assert window.prop_tabs["scene"].isChecked()
    window._edit("__settings__", "fps", None, 30.0)
    wait(app, lambda: not window.busy)
    assert window.engine.scene.settings.fps == 30.0
    window._edit("__settings__", "gravity", "z", -5.0)
    wait(app, lambda: not window.busy)
    assert window.engine.scene.settings.gravity[2] == -5.0
    window.undo()
    wait(app, lambda: not window.busy)
    assert window.engine.scene.settings.gravity[2] == pytest.approx(-9.81)


def test_object_properties_use_panels(app, window):
    window.select("heavy")
    app.processEvents()
    titles = [w.toggle.text() for w in window.params.findChildren(PropPanel) if w.isVisibleTo(window.params)]
    assert titles[:2] == ["Transform", "Rigid Body"] and "Live" in titles


def test_maximize_a_dock_and_back(window):
    window.toggle_maximize(window.node_dock)
    assert window.maximized is window.node_dock
    assert window.node_dock.isVisible() and not window.centralWidget().isVisible()
    assert not window.params_dock.isVisible() and not window.timeline.isVisible()
    window.node_dock.max_btn.click()  # the same button restores
    assert window.maximized is None and window.centralWidget().isVisible() and window.params_dock.isVisible()


def test_ctrl_space_maximizes_the_area_under_the_mouse(window, monkeypatch):
    monkeypatch.setattr(window, "area_under_cursor", lambda: window.params_dock)
    window.act_max.trigger()
    assert window.maximized is window.params_dock
    window.act_max.trigger()
    assert window.maximized is None
    monkeypatch.setattr(window, "area_under_cursor", lambda: None)
    window.act_max.trigger()
    assert window.maximized == "viewport" and window.centralWidget().isVisible()
    window.act_max.trigger()


def test_area_under_cursor_finds_the_dock(window, monkeypatch):
    from orrunfx.app import main_window as mw

    inner = window.outliner
    monkeypatch.setattr(mw.QApplication, "widgetAt", staticmethod(lambda pos: inner))
    assert window.area_under_cursor() is window.outliner_dock
    monkeypatch.setattr(mw.QApplication, "widgetAt", staticmethod(lambda pos: window.viewport))
    assert window.area_under_cursor() is None


def test_pinned_area_stays_open_in_every_workspace(window):
    window.log_dock.pin_btn.setChecked(True)
    window.set_workspace("Review")  # Review shows no docks
    assert window.log_dock.isVisible() and not window.params_dock.isVisible()
    window.set_workspace("FX")
    assert window.log_dock.isVisible()
    window.log_dock.pin_btn.setChecked(False)  # unpinned: each workspace keeps the layout it was left with
    assert window.pinned_docks() == [] and not getattr(window.log_dock, "pinned")
    window.set_workspace("Layout")


def test_switching_workspace_leaves_maximize(window):
    window.toggle_maximize(window.node_dock)
    window.set_workspace("FX")
    assert window.maximized is None and window.centralWidget().isVisible()
    window.set_workspace("Layout")
