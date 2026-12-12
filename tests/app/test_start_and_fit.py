# SPDX-License-Identifier: GPL-3.0-or-later
"""Start screen, the top bar and area headers that fit narrow windows, and the status bar's mouse hints (U2)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QPixmap  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from orrunfx.app import start_screen as SS  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402

CHECKS = [SS.Check("ok", "GPU: test"), SS.Check("warn", "1 required tool not downloaded yet", "Set up…", None)]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def make(app, settings=None, width=1400, height=900):
    w = MainWindow(end_frame=24, settings=settings)
    w.resize(width, height)
    w.show()
    app.processEvents()
    return w


def need_width(app, w, width, height=760):
    """Resize, and skip when the test screen can't hold that width (Windows CI clamps windows to its desktop)."""
    w.resize(width, height)
    app.processEvents()
    if w.width() != width:
        w.close()
        pytest.skip(f"screen too small for a {width} px window (got {w.width()})")


def ini(tmp_path):
    return QSettings(str(tmp_path / "orrunfx.ini"), QSettings.IniFormat)


# -- start screen ------------------------------------------------------------------------------------
def test_start_screen_covers_the_window_and_lists_templates(app, tmp_path):
    w = make(app, ini(tmp_path))
    try:
        scr = w.show_start_screen(checks=CHECKS)
        app.processEvents()
        assert scr.isVisible() and scr.geometry() == w.rect()
        assert scr.card.geometry().center().x() == pytest.approx(w.width() / 2, abs=2)
        keys = set(scr.new_buttons)
        assert {"empty", "open", "character", "fluid_tank_gate", "dam_break"} <= keys
        assert len(scr.check_rows) == 2 and scr.show_at_start.isChecked()
        assert set(scr.focus_buttons) == {k for k, *_ in SS.FOCUS} and scr.focus_buttons["fx"].isChecked()
    finally:
        w.close()


def test_picking_a_template_loads_it_and_closes(app, tmp_path):
    w = make(app, ini(tmp_path))
    try:
        scr = w.show_start_screen(checks=CHECKS)
        scr.new_buttons["dam_break"].click()
        app.processEvents()
        assert not scr.isVisible() and w.preset == "dam_break"
    finally:
        w.close()


def test_escape_and_click_outside_close_it(app, tmp_path):
    w = make(app, ini(tmp_path))
    try:
        scr = w.show_start_screen(checks=CHECKS)
        QTest.keyClick(scr, Qt.Key_Escape)
        app.processEvents()
        assert not scr.isVisible()
        scr = w.show_start_screen(checks=CHECKS)
        QTest.mouseClick(scr, Qt.LeftButton, pos=scr.card.geometry().topLeft() / 2)  # outside the card
        assert not scr.isVisible()
    finally:
        w.close()


def test_focus_picks_the_workspace_and_is_kept(app, tmp_path):
    s = ini(tmp_path)
    w = make(app, s)
    try:
        scr = w.show_start_screen(checks=CHECKS)
        scr.focus_buttons["splat"].click()
        assert w.workspace == "Splat" and s.value("start/focus") == "splat"
        scr2 = w.show_start_screen(checks=CHECKS)
        assert scr2.focus_buttons["splat"].isChecked()
    finally:
        w.close()


def test_show_at_startup_can_be_turned_off(app, tmp_path):
    s = ini(tmp_path)
    w = make(app, s)
    try:
        assert w.maybe_show_start_screen() is not None
        w.start_screen.show_at_start.setChecked(False)
        w.start_screen.close_screen()
        assert s.value("start/show") == "false"
        assert w.maybe_show_start_screen() is None
        assert w.act_start_screen.text() == "Start Screen"  # Help menu still opens it
    finally:
        w.close()


def test_recent_scenes_keep_order_limit_and_thumbnails(tmp_path):
    s = ini(tmp_path)
    pm = QPixmap(64, 40)
    pm.fill(Qt.red)
    for i in range(SS.MAX_RECENT + 2):
        p = tmp_path / f"s{i}.orrun"
        p.write_text("{}")
        SS.add_recent(s, str(p), pm)
    SS.add_recent(s, str(tmp_path / "s3.orrun"))  # opened again: moves to the front, keeps its picture
    rec = SS.recent_scenes(s)
    assert len(rec) == SS.MAX_RECENT and rec[0]["name"] == "s3" and rec[0]["thumb"] is not None
    assert all(r["exists"] for r in rec)
    (tmp_path / "s3.orrun").unlink()
    assert not SS.recent_scenes(s)[0]["exists"]


def test_recent_tiles_open_their_scene(app, tmp_path):
    s = ini(tmp_path)
    w = make(app, s)
    opened = []
    w.open_path = opened.append
    try:
        p = tmp_path / "shot.orrun"
        p.write_text("{}")
        SS.add_recent(s, str(p), w.view_thumbnail())
        scr = w.show_start_screen(checks=CHECKS)
        assert len(scr.recent_tiles) == 1
        scr.recent_tiles[0].click()
        assert opened == [str(p)]
    finally:
        w.close()


# -- fitting narrow windows ----------------------------------------------------------------------------
def _overlaps(parent: QWidget) -> list[tuple[str, str]]:
    kids = [c for c in parent.children() if isinstance(c, QWidget) and c.isVisible()]
    out = []
    for i, a in enumerate(kids):
        for b in kids[i + 1:]:
            if a.geometry().intersects(b.geometry()) and a.parent() is b.parent():
                out.append((a.objectName() or type(a).__name__, b.objectName() or type(b).__name__))
    return out


@pytest.mark.parametrize("width", [1024, 1280, 1366, 1600, 1920])
def test_top_bar_never_overlaps_or_elides(app, width):
    w = make(app, width=width, height=760)
    need_width(app, w, width)
    try:
        bar = w.header
        assert bar.width() <= w.width()
        assert _overlaps(bar) == []
        for c in bar.findChildren(QWidget):
            if c.isVisible() and c.parent() is bar and c.objectName() in ("menu", "tab", "palette"):
                assert c.width() >= c.minimumSizeHint().width() - 1, (width, c.text())
        assert w.palette_button.isVisible() and w.undo_btn.isVisible()
        tabs_shown = all(b.isVisible() for b in w.workspace_buttons.values())
        if not tabs_shown:  # tabs fold last: the search text and the scene name went first
            assert w.palette_button.text() == w.TOPBAR_SEARCH[2] and not w.scene_label.isVisible()
            assert w.menus_btn.isVisible()  # menus fold before the tabs
        if width >= 1920:  # wide enough with any platform font (Windows CI's is wider)
            assert tabs_shown
    finally:
        w.close()


def test_narrow_window_folds_menus_then_workspace_tabs(app):
    w = make(app, width=1100, height=700)
    try:
        app.processEvents()
        assert w.menus_btn.isVisible() and not any(b.isVisible() for b in w.top_menus)
        w._fill_menus_btn()
        assert [a.text() for a in w.menus_btn.menu().actions()][:3] == ["File", "Edit", "Add"]
        w.resize(400, 700)  # as narrow as the window goes: tabs show, or fold into one workspace button
        app.processEvents()
        assert w.ws_menu_btn.isVisible() != w.workspace_buttons["Layout"].isVisible()
        w.set_workspace("FX")
        assert w.ws_menu_btn.text() == "FX"
        need_width(app, w, 3000, 900)  # room for every menu with any font (skips where the desktop is smaller)
        assert not w.ws_menu_btn.isVisible() and w.workspace_buttons["FX"].isVisible()
        assert not w.menus_btn.isVisible() and all(b.isVisible() for b in w.top_menus)
    finally:
        w.close()


def test_headers_fold_into_a_more_menu_instead_of_forcing_width(app):
    w = make(app, width=1000, height=700)
    try:
        assert w.centralWidget().minimumSizeHint().width() < 500  # the Cloth pattern column can have room
        w.viewport_area.setMaximumWidth(420)  # a narrow centre whatever the platform font
        app.processEvents()
        w._fit_headers()
        assert w.view_more.isVisible() and w.display_row.isHidden()
        m = w.view_more.menu()
        m.aboutToShow.emit()
        texts = [a.text() for a in m.actions()]
        assert "Show grid" in texts
        hd = w.viewport_area.header
        assert hd.lay.minimumSize().width() <= hd.width()
        w.viewport_area.setMaximumWidth(16777215)
        need_width(app, w, 1920, 1000)
        w._fit_headers()
        assert not w.view_more.isVisible() and w.display_row.isVisible()
    finally:
        w.close()


# -- mouse hints -------------------------------------------------------------------------------------------
def test_status_bar_says_what_the_mouse_does_in_each_area(app):
    w = make(app)
    try:
        assert "orbit" in w.hint_label.text()
        QApplication.sendEvent(w.node_view.viewport(), QEvent(QEvent.Enter))
        assert w.hint_area == "nodes" and "add node" in w.hint_label.text()
        QApplication.sendEvent(w.slider, QEvent(QEvent.Enter))
        assert w.hint_area == "timeline" and "scrub" in w.hint_label.text()
    finally:
        w.close()


def test_top_bar_fits_at_every_width_in_between(app):
    """Sweep widths: the fold must happen before anything is squeezed (the window's side margins count)."""
    w = make(app, width=960, height=760)
    try:
        squeezed = []
        for width in range(960, 1800, 5):
            w.resize(width, 760)
            app.processEvents()
            for c in w.header.findChildren(QWidget):
                if c.isVisible() and c.parent() is w.header and c.objectName() in ("menu", "tab", "palette"):
                    if c.width() < c.minimumSizeHint().width() - 1:
                        squeezed.append((w.width(), c.objectName(), c.width(), c.minimumSizeHint().width()))
        assert not squeezed, squeezed[:5]
    finally:
        w.close()
