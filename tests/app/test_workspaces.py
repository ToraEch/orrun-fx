# SPDX-License-Identifier: GPL-3.0-or-later
"""Workspaces: the Poly and Splat character workspaces, switching, and saved layouts."""

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import workspaces as WS  # noqa: E402
from orrunfx.app.character_panel import CharacterPanel  # noqa: E402
from orrunfx.app.main_window import WORKSPACE_DOCKS, MainWindow  # noqa: E402
from orrunfx.app.theme import TOKENS  # noqa: E402

TEST_BODY = Path(__file__).parents[1] / "data" / "insideout" / "TestBody"  # a real InsideOut package


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def make(app, settings=None):
    w = MainWindow(end_frame=24, settings=settings)
    w.resize(1400, 900)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.08, device="cpu")
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    return w


@pytest.fixture
def window(app):
    w = make(app)
    yield w
    w.close()


def test_table_is_consistent():
    names = [w.name for w in WS.WORKSPACES]
    assert len(names) == len(set(names))
    assert {"Layout", "Poly", "Splat"} <= set(names)
    keys = [w.shortcut for w in WS.WORKSPACES if w.shortcut]
    assert len(keys) == len(set(keys))
    for w in WS.WORKSPACES:
        assert w.hint and w.group in ("scene", "character", "shot")
        if w.pipeline:
            assert w.pipeline in WS.PIPELINES and w.group == "character" and "Character" in w.docks
            assert TOKENS[WS.PIPELINES[w.pipeline]["token"]]
    assert {w.pipeline for w in WS.WORKSPACES if w.pipeline} == set(WS.PIPELINES)
    assert set(WORKSPACE_DOCKS) == {w.name for w in WS.WORKSPACES if w.enabled}


def test_neighbour_wraps_and_skips_disabled():
    names = [w.name for w in WS.enabled()]
    assert WS.neighbour(names[-1], 1) == names[0]
    assert WS.neighbour(names[0], -1) == names[-1]
    assert "Cloth" not in names  # disabled until cloth shows in the viewport


def test_character_workspaces_wear_their_pipeline(window):
    assert window.pipeline is None and window.pipe_chip.isHidden() and window.character_dock.isHidden()
    window.set_workspace("Poly")
    assert window.pipeline == "poly" and window.pipe_chip.text() == "POLY" and not window.pipe_chip.isHidden()
    assert window.character_show == "mesh" and window.show_buttons["mesh"].isChecked()
    assert window.character_dock.isVisible() and window.character_panel.cards["poly"].lit
    assert not window.character_panel.cards["splat"].lit
    assert window.workspace_buttons["Poly"].property("pipeline") == "poly"
    assert "polygon" in window.status_left.text()
    window.set_workspace("Splat")
    assert window.pipeline == "splat" and window.character_show == "surfels"
    assert window.character_panel.cards["splat"].lit and not window.character_panel.cards["poly"].lit
    window.set_workspace("Layout")
    assert window.pipe_chip.isHidden() and window.character_dock.isHidden()
    assert window.character_show == "surfels"  # Layout keeps your last choice


def test_switching_keeps_scene_selection_and_frame(window, app):
    window.select("light")
    window.step(2)
    wait(app, lambda: not window.busy)
    frame = window.slider.value()
    for name in ("Poly", "Splat", "FX", "Review", "Layout"):
        window.set_workspace(name)
        assert window.selected == "light" and window.slider.value() == frame
        assert window.engine.scene.object_names() == ["light", "neutral", "heavy", "water"]


def test_show_mode_can_be_overridden_in_a_workspace(window):
    window.set_workspace("Poly")
    window.show_buttons["compare"].click()
    assert window.character_show == "compare"
    window.set_workspace("Splat")
    assert window.character_show == "surfels"  # entering a character workspace sets its own view


def test_shortcuts_switch_workspaces(window, app):
    window.activateWindow()
    actions = {a.text(): a for a in window.actions()}
    actions["Splat Workspace"].trigger()
    assert window.workspace == "Splat"
    actions["Next Workspace"].trigger()
    assert window.workspace == WS.neighbour("Splat", 1)
    actions["Previous Workspace"].trigger()
    assert window.workspace == "Splat"
    assert actions["Poly Workspace"].shortcut().toString() == "Ctrl+3"


def test_palette_lists_workspaces_and_show_modes(window):
    titles = {e.title: e for e in window.palette_entries()}
    assert titles["Poly workspace"].enabled and not titles["Cloth workspace"].enabled
    assert "Import character…" in titles
    titles["Splat workspace"].run()
    assert window.workspace == "Splat"
    titles = {e.title for e in window.palette_entries()}
    assert "Show characters as mesh" in titles and "Show characters as surfels" not in titles


def test_empty_character_workspace_offers_import(window, app):
    window.set_workspace("Poly")
    app.processEvents()
    assert window.viewport_hint.isVisible() and "no character" in window.viewport_hint_title.text()
    assert window.character_panel.empty.isVisible()
    window.set_workspace("Layout")
    assert not window.viewport_hint.isVisible()


def test_panel_shows_both_outputs_of_one_character(app):
    p = CharacterPanel()
    p.show()
    assert p.empty.isVisible() and not p.cards["poly"].isVisible()
    p.set_characters([{"name": "Kestrel", "source": "/x/kestrel/v003/kestrel.usda", "triangles": 27420,
                       "frames": 48, "version": "v003", "skinned": True}])
    assert p.current["name"] == "Kestrel" and not p.empty.isVisible()
    assert p.cards["poly"].state_key == "ready" and "27,420 triangles, 48 frames" in p.cards["poly"].detail.text()
    assert p.cards["splat"].state_key == "waiting"
    p.set_characters([{"name": "Kestrel", "source": "k.usda", "surfels": 120000}, {"name": "Shawna", "source": ""}])
    assert p.current["name"] == "Kestrel" and p.cards["splat"].state_key == "ready"
    picked = []
    p.characterPicked.connect(picked.append)
    p.picker.setCurrentText("Shawna")
    assert picked == ["Shawna"]
    p.set_pipeline("splat")
    assert p.cards["splat"].lit and not p.cards["poly"].lit
    p.set_characters([])
    assert p.empty.isVisible() and p.current is None


def test_imported_character_shows_in_outliner_and_panel(window, app):
    pytest.importorskip("pxr")
    window.import_character(str(TEST_BODY))
    wait(app, lambda: not window.busy)
    assert [c["name"] for c in window.characters()] == ["TestBody"]
    window.set_workspace("Splat")
    app.processEvents()
    assert not window.viewport_hint.isVisible() and window.character_panel.current["name"] == "TestBody"
    assert "176 triangles" in window.character_panel.cards["poly"].detail.text()
    rows = [window.outliner.topLevelItem(i) for i in range(window.outliner.topLevelItemCount())]
    chars = next(g for g in rows if g.text(0) == "Characters")
    body = chars.child(0)
    assert body.text(0) == "TestBody" and [body.child(i).text(0) for i in range(body.childCount())] == [
        "Posed mesh", "Posed surfels"]
    window.outliner.setCurrentItem(body)
    assert window.selected == "TestBody"
    window.undo()  # importing is one undo step
    wait(app, lambda: not window.busy)
    assert window.characters() == [] and window.character_panel.empty.isVisible()


def test_layouts_are_kept_between_sessions(app, tmp_path):
    settings = QSettings(str(tmp_path / "orrunfx.ini"), QSettings.IniFormat)
    w = make(app, settings)
    w.set_workspace("Poly")
    w.outliner_dock.hide()  # the user closes the outliner in Poly
    w.close()
    app.processEvents()
    assert settings.value("workspace") == "Poly"
    w2 = make(app, QSettings(str(tmp_path / "orrunfx.ini"), QSettings.IniFormat))
    try:
        assert w2.workspace == "Poly" and w2.pipeline == "poly"
        assert w2.outliner_dock.isHidden() and w2.character_dock.isVisible()
        w2.set_workspace("Layout")
        assert w2.outliner_dock.isVisible()
    finally:
        w2.close()


def test_old_layouts_are_ignored(app, tmp_path):
    settings = QSettings(str(tmp_path / "old.ini"), QSettings.IniFormat)
    settings.setValue("layout_version", 1)
    settings.setValue("workspace", "Review")
    w = make(app, settings)
    try:
        assert w.workspace == "Layout"
    finally:
        w.close()
