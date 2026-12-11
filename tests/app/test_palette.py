# SPDX-License-Identifier: GPL-3.0-or-later
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from orrunfx.app.palette import CommandPalette, Entry, fuzzy_score, rank  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_subsequence_matching():
    assert fuzzy_score("db", "Dam break") is not None
    assert fuzzy_score("xyz", "Dam break") is None
    assert fuzzy_score("", "anything") == 0.0


def test_word_starts_and_prefixes_rank_higher():
    assert fuzzy_score("dam", "Dam break") > fuzzy_score("dam", "Load a medium")
    assert fuzzy_score("fr", "Front view") > fuzzy_score("fr", "Step one frame")


def test_rank_keeps_order_for_ties_and_limits():
    entries = [Entry(f"Item {i}", "Action", lambda: None) for i in range(20)]
    out = rank("item", entries, limit=5)
    assert [e.title for e in out] == [f"Item {i}" for i in range(5)]


def test_palette_filters_and_runs(app):
    ran = []
    host = QWidget()
    host.resize(900, 600)
    entries = [
        Entry("Load preset: Dam break", "Preset", lambda: ran.append("dam")),
        Entry("Front view", "View", lambda: ran.append("front")),
        Entry("Undo", "Action", lambda: ran.append("undo"), enabled=False),
    ]
    p = CommandPalette(host, lambda: entries)
    host.show()
    p.open()
    assert p.isVisible() and p.list.count() == 3
    p.input.setText("front")
    assert p.list.count() == 1
    QTest.keyClick(p.input, Qt.Key_Return)
    assert ran == ["front"] and not p.isVisible()
    # disabled entries are listed but do not run
    p.open()
    p.input.setText("undo")
    p.run_current()
    assert ran == ["front"]
    # arrows move, Esc closes
    p.input.setText("")
    QTest.keyClick(p.input, Qt.Key_Down)
    assert p.list.currentRow() == 1
    QTest.keyClick(p.input, Qt.Key_Escape)
    assert not p.isVisible()
    p.input.setText("zzzz")
    assert p.list.count() == 0 and not p.empty.isHidden()
