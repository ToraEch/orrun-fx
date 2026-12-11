# SPDX-License-Identifier: GPL-3.0-or-later
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.timeline import MIN_LABEL_PX, RULER_H, TimelineWidget, label_step  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tl(app):
    w = TimelineWidget()
    w.resize(1012, 60)  # 1000 px of frames + padding
    w.setRange(0, 250)
    w.set_play_range(0, 250)
    w.show()
    return w


@pytest.mark.parametrize("ppf", [0.3, 1.0, 4.0, 12.0, 60.0])
def test_labels_never_crowd(ppf):
    step = label_step(ppf)
    assert step * ppf >= MIN_LABEL_PX or step == 9600


def test_labels_prefer_whole_seconds():
    assert label_step(56 / 24 + 0.01, 24) == 24
    assert label_step(1.0, 24) in (96, 120)


def test_frame_and_x_round_trip(tl):
    for f in (0, 1, 100, 250):
        assert tl.frame_at(tl.x_of(f)) == f


def test_click_and_drag_moves_playhead(tl):
    seen = []
    tl.valueChanged.connect(seen.append)
    QTest.mouseClick(tl, Qt.LeftButton, pos=QPoint(round(tl.x_of(100)), 40))
    assert tl.value() == 100 and seen == [100]
    tl.setValue(999)
    assert tl.value() == 250  # clamped


def test_drag_in_handle_changes_range(tl):
    got = []
    tl.rangeChanged.connect(lambda a, b: got.append((a, b)))
    y = RULER_H - 3
    QTest.mousePress(tl, Qt.LeftButton, pos=QPoint(round(tl.x_of(0)), y))
    QTest.mouseMove(tl, QPoint(round(tl.x_of(50)), y))
    QTest.mouseRelease(tl, Qt.LeftButton, pos=QPoint(round(tl.x_of(50)), y))
    assert tl.range_in == 50 and got[-1] == (50, 250)
    tl.set_play_range(200, 100)  # out before in is corrected
    assert tl.range_out > tl.range_in


def test_double_click_asks_for_a_marker(tl):
    got = []
    tl.markerActivated.connect(got.append)
    tl.markers = [{"frame": 30, "name": "impact", "note": ""}]
    QTest.mouseDClick(tl, Qt.LeftButton, pos=QPoint(round(tl.x_of(31)), 10))
    assert got == [30]  # snaps to the marker under the cursor
    assert tl.marker_at(tl.x_of(30), 10)["name"] == "impact"


def test_paints_all_states(tl):
    tl.lanes = [("rigid", "solver.rigid"), ("fluid", "solver.fluid")]
    tl.has_cache, tl.cached_to, tl.cooking_to = True, 40, 80
    tl.markers = [{"frame": 10, "name": "a", "note": "b"}]
    img = tl.grab()
    assert img.width() >= 1000
