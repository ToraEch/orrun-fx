# SPDX-License-Identifier: GPL-3.0-or-later
"""U4: workspaces that really differ (FX is Houdini's split, Review is for watching) and a shelf you can reorder."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import shelf as SH  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def make(app, settings=None):
    w = MainWindow(end_frame=12, settings=settings)
    w.resize(1600, 900)
    w.show()
    app.processEvents()
    return w


def ini(tmp_path):
    return QSettings(str(tmp_path / "o.ini"), QSettings.IniFormat)


def test_fx_puts_the_network_beside_the_viewport_and_layout_gets_it_back(app):
    w = make(app)
    try:
        assert w.dockWidgetArea(w.node_dock) == Qt.BottomDockWidgetArea
        w.set_workspace("FX")
        app.processEvents()
        assert w.dockWidgetArea(w.node_dock) == Qt.RightDockWidgetArea
        assert w.node_dock.isVisible() and w.params_dock.isVisible() and not w.outliner_dock.isVisible()
        assert w.dockWidgetArea(w.spreadsheet_dock) == Qt.BottomDockWidgetArea
        assert w.node_dock.geometry().top() > w.params_dock.geometry().top()  # parameters over the network
        assert w.shelf.tabs.tabText(w.shelf.tabs.currentIndex()) == "Simulate"
        w.set_workspace("Layout")
        app.processEvents()
        assert w.dockWidgetArea(w.node_dock) == Qt.BottomDockWidgetArea and w.outliner_dock.isVisible()
        assert w.shelf.tabs.tabText(w.shelf.tabs.currentIndex()) == "Create"
    finally:
        w.close()


def test_fx_default_does_not_leak_into_a_fresh_layout(app, tmp_path):
    s = ini(tmp_path)
    w = make(app, s)
    w.set_workspace("FX")
    w.close()  # saves FX as the last workspace, Layout's state was saved when leaving it
    s.remove("workspaces/Layout")
    w2 = make(app, s)
    try:
        assert w2.workspace == "FX"
        w2.set_workspace("Layout")
        app.processEvents()
        assert w2.dockWidgetArea(w2.node_dock) == Qt.BottomDockWidgetArea
    finally:
        w2.close()


def test_review_is_for_watching(app, tmp_path):
    w = make(app, ini(tmp_path))
    try:
        w.set_shading("solid")
        w.loop_btn.setChecked(False)
        assert w.shelf_visible()
        w.set_workspace("Review")
        app.processEvents()
        assert not w.shelf_visible() and w.viewport.shading in ("lit", "solid")
        assert w.loop_btn.isChecked() and w.realtime_btn.isChecked()
        assert not any(d.isVisible() for d in w.docks())
        w.set_shelf_visible(True)  # remembered for Review only
        w.set_workspace("Layout")
        assert w.shelf_visible()
        w.set_shelf_visible(False)
        w.set_workspace("Review")
        assert w.shelf_visible()
        w.set_workspace("Layout")
        assert not w.shelf_visible()
    finally:
        w.close()


def test_shelf_tools_reorder_and_the_order_is_kept(app, tmp_path):
    s = ini(tmp_path)
    w = make(app, s)
    try:
        assert w.shelf.order("Create") == ["box", "fluid", "character", "marker"]
        w.shelf.move_tool("marker", 0)
        assert w.shelf.order("Create") == ["marker", "box", "fluid", "character"]
    finally:
        w.close()
    w2 = make(app, s)
    try:
        assert w2.shelf.order("Create") == ["marker", "box", "fluid", "character"]
        w2.shelf.reset_order("Create")
        assert w2.shelf.order("Create") == [t.key for t in SH.TOOLS if t.tab == "Create"]
    finally:
        w2.close()
    w3 = make(app, s)
    try:
        assert w3.shelf.order("Create") == ["box", "fluid", "character", "marker"]
    finally:
        w3.close()


def test_set_order_ignores_unknown_and_keeps_missing_tools():
    app = QApplication.instance() or QApplication([])
    sh = SH.Shelf()
    sh.set_order("View", ["frame", "nope", "lit"])
    assert sh.order("View") == ["frame", "lit", "solid", "debug"]
    sh.deleteLater()
    app.processEvents()
