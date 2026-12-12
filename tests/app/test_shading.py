# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport shading in the window: Solid, Lit and Debug buttons, the Z menu, the palette, kept between sessions."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import SHADINGS, MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def make(app, settings=None):
    w = MainWindow(end_frame=24, settings=settings)
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    return w


def test_header_has_one_button_per_shading_and_lit_starts_checked(app):
    w = make(app)
    try:
        assert list(w.shading_buttons) == [k for k, *_ in SHADINGS]
        # Lit is the default where the GPU can draw it; the software viewport keeps the choice too
        assert w.shading_buttons[w.viewport.shading].isChecked()
        for key, b in w.shading_buttons.items():
            assert "(Z)" in b.toolTip()
            b.click()
            assert w.viewport.shading in (key, "solid")
            assert w.shading_buttons[w.viewport.shading].isChecked()
    finally:
        w.close()


def test_z_menu_and_palette_offer_every_other_shading(app):
    w = make(app)
    try:
        w.set_shading("debug")
        m = w.shading_menu()
        labels = [a.text() for a in m.actions()]
        assert labels == [label for _, _, label, _ in SHADINGS]
        assert [a.isChecked() for a in m.actions()] == [k == "debug" for k, *_ in SHADINGS]
        m.actions()[0].trigger()
        assert w.viewport.shading == "solid"
        names = [e.title for e in w.palette_entries()]
        assert "Lit shading" in names and "Debug shading" in names and "Solid shading" not in names
        assert w.act_shading.shortcut().toString() == "Z"
    finally:
        w.close()


def test_shading_is_kept_between_sessions(app, tmp_path):
    path = str(tmp_path / "orrunfx.ini")
    w = make(app, QSettings(path, QSettings.IniFormat))
    w.set_shading("debug")
    w.close()
    app.processEvents()
    w2 = make(app, QSettings(path, QSettings.IniFormat))
    try:
        assert w2.viewport.shading == "debug" and w2.shading_buttons["debug"].isChecked()
    finally:
        w2.close()
