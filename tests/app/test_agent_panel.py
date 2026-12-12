# SPDX-License-Identifier: GPL-3.0-or-later
"""An agent and the artist share one scene in the running app: same engine, same undo, live viewport."""

import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.agent_panel import changes_scene  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core.commands import CommandError  # noqa: E402
from orrunfx.mcp import live  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def agent(app, fn):
    """Run fn (the agent's side) on another thread while the UI keeps running, like orrunfx-mcp would."""
    box = {}

    def run():
        try:
            box["result"] = fn()
        except Exception as e:  # noqa: BLE001
            box["error"] = e

    t = threading.Thread(target=run)
    t.start()
    wait(app, lambda: not t.is_alive())
    if "error" in box:
        raise box["error"]
    return box["result"]


@pytest.fixture
def window(app, tmp_path):
    w = MainWindow(end_frame=48)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.08, device="cpu")
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    w.start_agent_link(path=tmp_path / "live.json")
    yield w, live.find_live(tmp_path / "live.json")
    w.close()


def test_agent_edits_land_in_the_open_scene_with_shared_undo(app, window):
    w, c = window
    assert c is not None
    agent(app, lambda: c.call("set_param", {"name": "heavy", "param": "density", "value": 2500.0}))
    wait(app, lambda: not w.busy)
    assert w.engine.get_param("heavy", "density") == 2500.0
    assert w.engine.get_history()["undo"][-1] == "Agent: set heavy.density"
    assert w.agent_panel.undo_btn.isEnabled()  # the newest change is the agent's
    texts = [w.log.item(i).text() for i in range(w.log.count())]
    assert any(t.startswith("agent") and "set_param" in t for t in texts)
    calls = w.agent_panel.calls  # the row is queued from the link's thread, so it can land just after the reply
    wait(app, lambda: calls.count() and "set_param" in calls.item(calls.count() - 1).text())
    # the artist undoes it with their own undo, from the panel
    w.agent_panel.undo_btn.click()
    wait(app, lambda: not w.busy and w.engine.get_param("heavy", "density") != 2500.0)
    assert not w.agent_panel.undo_btn.isEnabled()


def test_agent_steps_move_the_viewport(app, window):
    w, c = window
    out = agent(app, lambda: c.call("step", {"frames": 3}))
    assert out["frame"] == 3
    wait(app, lambda: not w.busy and 3 in w.frames)
    assert w.frame_label.text() == "F 003"


def test_refused_agent_calls_change_nothing_and_are_shown(app, window):
    w, c = window
    with pytest.raises(CommandError, match="outside its limits"):
        agent(app, lambda: c.call("set_param", {"name": "heavy", "param": "density", "value": -5}))
    calls = w.agent_panel.calls
    # the reply can reach the agent a moment before the panel lists the call, so wait for the row
    wait(app, lambda: not w.busy and calls.count() and calls.item(calls.count() - 1).text().startswith("✗"))
    assert "outside its limits" in calls.item(calls.count() - 1).text()
    with pytest.raises(CommandError, match="frames"):
        agent(app, lambda: c.call("step", {"frames": 0}))
    wait(app, lambda: not w.busy)


def test_artist_can_pause_agents(app, window):
    w, c = window
    w.agent_panel.allow.setChecked(False)
    with pytest.raises(CommandError, match="paused agents"):
        agent(app, lambda: c.call("describe_scene", {}))
    assert "paused" in w.agent_panel.status.text()
    w.agent_panel.allow.setChecked(True)
    assert "heavy" in str(agent(app, lambda: c.call("describe_scene", {})))


def test_link_off_when_the_window_closes(app, tmp_path):
    w = MainWindow(end_frame=24)
    w.start_agent_link(path=tmp_path / "live.json")
    assert live.find_live(tmp_path / "live.json") is not None
    w.close()
    assert live.find_live(tmp_path / "live.json") is None
    assert "off" in w.agent_panel.status.text()


def test_setup_snippets(app, window):
    w, _ = window
    assert w.agent_panel.copy_claude_setup() == "claude mcp add orrun-fx -- orrunfx-mcp"
    # where orrunfx-mcp isn't on PATH (a venv on the PC runner) Hermes gets python -m orrunfx.mcp instead
    hermes = w.agent_panel.copy_hermes_setup()
    assert "orrun-fx" in hermes and ("orrunfx-mcp" in hermes or "orrunfx.mcp" in hermes)


def test_which_commands_count_as_edits():
    assert changes_scene("set_param") and changes_scene("dress") and changes_scene("undo")
    assert not any(changes_scene(n) for n in ("get_object", "describe_scene", "list_presets", "step", "save_scene"))


def test_agent_sees_the_artists_viewport(app, window, tmp_path):
    from PySide6.QtGui import QImage

    w, c = window
    w.select("heavy")
    out = agent(app, lambda: c.call("capture_view", {"width": 400, "path": str(tmp_path / "v.png")}))
    assert out["source"] == "app viewport" and "heavy selected" in out["caption"]
    img = QImage(out["image"])
    assert not img.isNull() and img.width() <= 400


def test_contact_sheet_frames_play_in_the_viewport(app, window):
    w, c = window
    out = agent(app, lambda: c.call("contact_sheet", {"frames": 4, "shots": 2, "width": 400}))
    assert out["frames_shown"] == [0, 4]
    wait(app, lambda: not w.busy and 4 in w.frames)
    assert w.frame_label.text() == "F 004"


def test_agent_progress_shows_in_the_panel_and_clears(app, window):
    w, c = window
    seen = []
    w.worker.agentProgress.connect(lambda d, t, m: seen.append((d, t)))
    agent(app, lambda: c.call("step", {"frames": 3}))
    wait(app, lambda: not w.busy)
    assert seen[-1] == (3, 3) and w.worker.agent_progress is None
    assert w.agent_panel.progress.isHidden() and w.agent_panel.progress_text.isHidden()  # gone once the call ended
    w.agent_panel.set_progress(2, 5, "contact sheet: frame 2")
    assert "contact sheet: frame 2" in w.agent_panel.progress_text.text() and "2 / 5" in w.agent_panel.progress_text.text()
    w.agent_panel.set_progress(0, 0, "")
    h = agent(app, lambda: c.call("sim_health", {}))
    assert h["verdict"] == "ok" and h["frame"] == 3
