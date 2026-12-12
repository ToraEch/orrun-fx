# SPDX-License-Identifier: GPL-3.0-or-later
"""The Spreadsheet panel shows a node's attributes, filtered by element and group."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from orrunfx.app.spreadsheet import Spreadsheet
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def engine():
    e = Engine()
    e.create_node("grid", "g", {"rows": 4, "columns": 5})
    e.create_node("group_create", "gc", {"name": "first", "mode": "numbers", "numbers": "0-4"})
    e.connect("g", "geometry", "gc", "geometry")
    return e


def test_shows_points_prims_and_groups(app, engine):
    s = Spreadsheet(engine)
    s.show_node("gc")
    m = s.model
    assert m.rowCount() == 20
    headers = [m.headerData(c, Qt.Horizontal) for c in range(m.columnCount())]
    assert headers[:3] == ["P.x", "P.y", "P.z"] and "group: first" in headers and "uv.x" in headers
    assert m.data(m.index(0, headers.index("group: first"))) == "●"
    s.set_class("prim")
    assert m.rowCount() == 12 and m.headerData(0, Qt.Horizontal) == "Vertices"
    assert m.data(m.index(0, 0)) == "0 1 6 5"
    s.set_class("vertex")
    assert m.rowCount() == 48
    s.set_class("detail")
    assert m.rowCount() == 1
    assert "Points 20" in s.count_label.text()


def test_group_filter_and_bad_filter(app, engine):
    s = Spreadsheet(engine)
    s.show_node("gc")
    s.set_group("first")
    assert s.model.rowCount() == 5 and "showing 5 of 20" in s.count_label.text()
    s.set_group("!first")
    assert s.model.rowCount() == 15
    s.set_group("nope")
    assert "no point group" in s.message.text() and s.model.rowCount() == 20


def test_pin_keeps_the_node_and_errors_show_as_text(app, engine):
    s = Spreadsheet(engine)
    s.show_node("g")
    s.pin_btn.click()
    s.show_node("gc")
    assert s.node == "g" and "pinned" in s.node_label.text()
    s.pin_btn.click()
    engine.create_node("attribute_promote", "bad", {"name": "missing"})
    engine.connect("g", "geometry", "bad", "geometry")
    s.show_node("bad")
    assert "missing" in s.message.text() and s.model.rowCount() == 0
    engine.delete_node("bad")
    s.refresh()
    assert s.node is None and "Select a node" in s.message.text()


def test_large_geometry_stays_lazy(app):
    e = Engine()
    e.create_node("grid", "big", {"rows": 1000, "columns": 1000})
    s = Spreadsheet(e)
    s.show_node("big")
    assert s.model.rowCount() == 1_000_000
    assert s.model.data(s.model.index(999_999, 0)) is not None
