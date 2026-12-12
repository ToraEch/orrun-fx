# SPDX-License-Identifier: GPL-3.0-or-later
"""UI tests: run headless (QT_QPA_PLATFORM=offscreen) on the CPU."""

import os
import time

import pytest
from orrunfx_testing import assert_fast

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.theme import TOKENS, stylesheet  # noqa: E402
from orrunfx.app.viewport import OrbitCamera, quat_to_matrix  # noqa: E402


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


def test_stylesheet_uses_tokens():
    css = stylesheet()
    assert TOKENS["accent"] in css and TOKENS["bg.app"] in css


def test_camera_projects_target_to_centre():
    cam = OrbitCamera()
    cam.target[:] = (1.0, 2.0, 3.0)
    xy, z = cam.project(cam.target, 800, 600)
    assert xy[0] == pytest.approx([400, 300]) and z[0] == pytest.approx(cam.distance)


def test_camera_starts_above_the_ground():
    cam = OrbitCamera()
    cam.target[:] = (0.5, 0.5, 0.2)
    assert cam.eye()[2] > cam.target[2]


def test_quat_identity():
    assert (quat_to_matrix([0, 0, 0, 1]) == pytest.approx(__import__("numpy").eye(3)))


def test_scene_loads_into_outliner_and_viewport(window):
    top = [window.outliner.topLevelItem(i).text(0) for i in range(window.outliner.topLevelItemCount())]
    assert top == ["Rigid Bodies", "Fluids", "Colliders"]
    assert window.outliner.topLevelItem(0).childCount() == 3
    assert window.coupling_list.count() == 1
    assert window.viewport.snapshot is not None and window.viewport.snapshot.points is not None


def test_step_play_and_scrub(app, window):
    window.step(2)
    wait(app, lambda: not window.busy and max(window.frames) >= 2)
    assert window.frame_label.text() == "F 002"
    window.toggle_play()
    wait(app, lambda: max(window.frames) >= 4)
    window.toggle_play()
    wait(app, lambda: not window.busy)
    assert not window.play_timer.isActive()
    window.slider.setValue(1)  # scrubbing shows a cached frame without simulating
    assert window.viewport.snapshot.frame == 1


@pytest.mark.serial
def test_ui_never_blocks_while_stepping(app, window):
    # sending a step returns at once: the simulation runs on the worker thread
    t0 = time.perf_counter()
    window.step(6)
    assert_fast(time.perf_counter() - t0, 0.05, "sending a step")
    # while it runs, the event loop keeps turning (each pass only paints a frame)
    while window.busy:
        t0 = time.perf_counter()
        app.processEvents()
        assert_fast(time.perf_counter() - t0, 0.5, "one pass of the event loop while stepping")
        time.sleep(0.01)


def test_select_and_edit_parameter_rebuilds(app, window):
    window.select("heavy")
    assert window.viewport.selected == "heavy"
    window._edit("heavy", "density", None, 2500.0)
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    assert window.engine.get_param("heavy", "density") == 2500.0
    assert window.engine.sim.frame == 0


def test_activity_log_merges_steps(app, window):
    window.step(1)
    wait(app, lambda: not window.busy)
    window.step(1)
    wait(app, lambda: not window.busy)
    assert window.log.item(window.log.count() - 1).text().endswith("step × 2")


def test_errors_are_shown_not_raised(app, window):
    window.send("set_param", name="nope", param="density", value=1)
    wait(app, lambda: not window.busy)
    assert "nope" in window.status_left.text()


def test_reset(app, window):
    window.step(2)
    wait(app, lambda: not window.busy)
    window.reset()
    wait(app, lambda: not window.busy)
    assert window.engine.sim.frame == 0 and list(window.frames) == [0]


def test_screenshot(window, tmp_path):
    img = window.grab()
    assert img.width() > 1000
    assert img.save(str(tmp_path / "ui.png"))


def test_workspaces_switch_panels(app, window):
    assert not window.workspace_buttons["Cloth"].isEnabled()
    window.set_workspace("Review")
    assert not window.params_dock.isVisible() and not window.outliner_dock.isVisible()
    window.set_workspace("FX")
    assert window.params_dock.isVisible() and not window.log_dock.isVisible()
    window.set_workspace("Layout")  # back to its saved layout
    assert window.log_dock.isVisible() and window.outliner_dock.isVisible()
    window.set_workspace("Cloth")  # not available yet: ignored
    assert window.workspace == "Layout"


def test_view_rails(window):
    window.set_view("top")
    assert window.viewport.camera.pitch > 1.4 and window.view_buttons["top"].isChecked()
    window.set_view("front")
    assert window.viewport.camera.pitch == 0.0
    window.display_buttons["particles"].setChecked(False)
    assert window.viewport.show_particles is False
    window.set_display("particles", True)
    assert window.viewport.show_particles and window.display_buttons["particles"].isChecked()


def test_preset_strip_loads_presets(app, window):
    assert window.preset_actions["fluid_tank_gate"].isChecked()
    window.preset_actions["dam_break"].trigger()
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    assert window.engine.scene.object_names() == ["water"]
    assert window.scene_label.text() == "Dam break"


def test_undo_redo_from_the_window(app, window):
    assert not window.redo_btn.isEnabled()
    window._edit("heavy", "density", None, 2200.0)
    wait(app, lambda: not window.busy)
    assert window.undo_btn.isEnabled() and "heavy.density" in window.undo_btn.toolTip()
    window.undo()
    wait(app, lambda: not window.busy)
    assert window.engine.get_param("heavy", "density") == 3000.0
    assert window.redo_btn.isEnabled() and "Undid" in window.notice_label.text()
    window.redo()
    wait(app, lambda: not window.busy)
    assert window.engine.get_param("heavy", "density") == 2200.0


def test_auto_cook_resimulates_to_the_playhead(app, window):
    window.step(3)
    wait(app, lambda: not window.busy)
    assert window.slider.value() == 3
    window._edit("light", "density", None, 300.0)
    wait(app, lambda: not window.busy)
    assert window.cooking is None and window.engine.sim.frame == 3
    assert sorted(window.frames) == [0, 1, 2, 3]


def test_auto_cook_off_only_rebuilds(app, window):
    window.autocook_btn.setChecked(False)
    window.step(2)
    wait(app, lambda: not window.busy)
    window._edit("light", "density", None, 350.0)
    wait(app, lambda: not window.busy)
    assert window.engine.sim.frame == 0


def test_cook_can_be_cancelled(app, window):
    window.cook_to(40)
    assert window.cooking is not None and window.cancel_btn.isVisibleTo(window)
    wait(app, lambda: len(window.frames) >= 2)
    window.escape()
    assert window.cooking is None and "cancelled" in window.notice_label.text()
    wait(app, lambda: not window.busy)
    assert window.engine.sim.frame < 40


def test_palette_runs_window_actions(app, window):
    window.open_palette()
    titles = [e.title for e in window.palette_entries()]
    assert "Select heavy" in titles and "Load preset: Dam break" in titles and "Top view" in titles
    window.palette.input.setText("top view")
    window.palette.run_current()
    assert window.view_buttons["top"].isChecked()


def test_playback_through_cache_and_loop(app, window):
    window.step(4)
    wait(app, lambda: not window.busy and window.last_cooked >= 4)
    window.set_play_range(1, 3)
    assert (window.in_spin.value(), window.out_spin.value()) == (1, 3)
    window.slider.setValue(0)
    window.toggle_play()  # starts at the range start, plays cached frames, loops
    seen = set()
    wait(app, lambda: seen.add(window.slider.value()) or seen >= {1, 2, 3})
    window.stop()
    assert window.last_cooked == 4  # nothing extra was cooked
    assert 0 not in seen and 4 not in seen


def test_play_without_loop_stops_at_end(app, window):
    window.loop_btn.setChecked(False)
    window.set_play_range(0, 2)
    window.toggle_play()
    wait(app, lambda: not window.play_timer.isActive())
    assert window.slider.value() == 2


def test_typing_past_the_end_extends_the_timeline(window):
    window.set_play_range(0, 300)
    assert window.slider.maximum() == 300 and window.end_frame == 300


def test_prev_frame_and_realtime(app, window):
    window.step(2)
    wait(app, lambda: not window.busy and window.last_cooked >= 2)
    window.prev_frame()
    assert window.slider.value() == 1
    window.realtime_btn.setChecked(True)
    assert window.play_timer.interval() == round(1000 / 24)


def test_markers_from_the_window(app, window):
    window.slider.setValue(0)
    window.add_marker("start")
    wait(app, lambda: not window.busy)
    assert window.slider.markers and window.slider.markers[0]["name"] == "start"
    assert any(e.title.startswith("Go to marker start") for e in window.palette_entries())
    window.undo()
    wait(app, lambda: not window.busy)
    assert window.slider.markers == [] and window.engine.sim is not None


def test_cache_lanes_follow_the_solvers(window):
    assert [name for name, _ in window.slider.lanes] == ["rigid", "fluid"]


def test_sound_material_is_a_drop_down_that_edits_the_box(app, window):
    from PySide6.QtWidgets import QComboBox

    window.select("heavy")
    app.processEvents()
    combos = [w for w in window.params.findChildren(QComboBox) if w.isVisibleTo(window.params)]
    assert len(combos) == 1 and combos[0].currentText() == "auto" and combos[0].count() > 10
    combos[0].setCurrentText("wood")
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    assert window.engine.get_param("heavy", "sound_material") == "wood"
    window._edit("heavy", "sound_material", None, "teapot")  # not on the list: refused, not raised
    wait(app, lambda: not window.busy)
    assert window.engine.get_param("heavy", "sound_material") == "wood"


def test_pyro_preset_from_the_window(app, window):
    """A smoke preset lands in the outliner, its panels show, and the ride-on name is a text field."""
    from PySide6.QtWidgets import QLineEdit

    window.new_scene()  # nothing else in the scene may refresh the views for it
    wait(app, lambda: not window.busy)
    window.add_pyro("smoke_column", scale=0.25, detail=0.5)
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    top = [window.outliner.topLevelItem(i).text(0) for i in range(window.outliner.topLevelItemCount())]
    assert "Smoke and Fire" in top
    assert [d.name for d in window.engine.scene.gas_domains] == ["smoke1"]
    source = window.engine.scene.gas_sources[0].name
    window.select(source)
    app.processEvents()
    fields = [w for w in window.params.findChildren(QLineEdit)
              if w.isVisibleTo(window.params) and w.objectName() != "qt_spinbox_lineedit"]
    assert len(fields) == 1 and fields[0].text() == ""
    window._edit(source, "attach_to", None, "ghost")  # names nothing: refused, not raised
    wait(app, lambda: not window.busy)
    assert window.engine.get_param(source, "attach_to") == ""
    window.add_pyro("campfire")  # one gas domain per scene: a notice, not a crash
    wait(app, lambda: not window.busy)
    assert len(window.engine.scene.gas_domains) == 1
    window.step(1)
    wait(app, lambda: not window.busy and 1 in window.frames)
    window.select("smoke1")
    app.processEvents()


def test_a_breakable_wall_from_the_node_menu_shows_its_panels_and_pieces(app, window):
    from PySide6.QtWidgets import QComboBox

    window.new_scene()
    wait(app, lambda: not window.busy)
    window.add_node("breakable")
    wait(app, lambda: not window.busy and window.engine.scene.breakables)
    name = window.engine.scene.breakables[0].name
    shown = [window.outliner.topLevelItem(i).text(0) for i in range(window.outliner.topLevelItemCount())]
    assert "Breakables" in shown
    window.select(name)
    app.processEvents()
    combos = [w for w in window.params.findChildren(QComboBox) if w.isVisibleTo(window.params)]
    assert {c.currentText() for c in combos} >= {"concrete", "auto", "on"}
    window._edit(name, "material", None, "glass")
    wait(app, lambda: not window.busy and window.engine.sim is not None)
    assert window.engine.get_object(name)["material"] == "glass"
    window.step()
    wait(app, lambda: not window.busy and window.engine.sim is not None and window.engine.sim.frame >= 1)
    app.processEvents()
    assert "pieces" in window.status_left.text()


def test_params_without_a_spec_show_text_and_toggles_not_number_boxes(window):
    # A node removed by the worker mid-refresh has no spec; its text value went into a number box and
    # crashed the window (ui-stress seed 7415 on main, issue 96).
    from orrunfx.app.main_window import NODE_OWNER
    from orrunfx.app.widgets import PropPanel

    panel = PropPanel("Parameters")
    window._rows(panel, "group", NODE_OWNER + "gone", {"class": "point", "on": True, "size": 2.0},
                 ["class", "on", "size"])
