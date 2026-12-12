# SPDX-License-Identifier: GPL-3.0-or-later
"""The app's entry point: command line, scene files and the self-test the installer CI runs."""

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from orrunfx.app.__main__ import main, parse  # noqa: E402


def test_version(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("orrun-fx ")


def test_parse_scene_argument():
    assert parse([r"C:\shots\pod.orrun"]).scene == r"C:\shots\pod.orrun"
    assert parse([]).scene is None


def test_self_test_passes_and_reports(tmp_path):
    report = tmp_path / "report.json"
    assert main(["--self-test", str(report)]) == 0
    r = json.loads(report.read_text(encoding="utf-8"))
    assert r["ok"] and set(r["checks"]) == {"components", "warp", "simulate", "simulate_gpu", "character", "window"}
    assert r["checks"]["simulate"]["result"] == {"frame": 2, "objects": 4}
    assert r["checks"]["window"]["result"]["nodes"] == 0  # a fresh window has an empty graph


def test_self_test_reports_failures(tmp_path, monkeypatch):
    import orrunfx.core.commands as C

    monkeypatch.setattr(C.Engine, "step", lambda *a, **k: 1 / 0)
    report = tmp_path / "report.json"
    assert main(["--self-test", str(report)]) == 1
    r = json.loads(report.read_text(encoding="utf-8"))
    assert not r["ok"] and "ZeroDivisionError" in r["checks"]["simulate"]["error"]


def test_open_a_scene_file(tmp_path):
    import time

    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene(preset="dam_break", spacing=0.1, device="cpu")
    path = tmp_path / "shot.orrun"
    e.save_scene(str(path))
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.open_path(str(path))
    end = time.time() + 120
    while (w.pending or w.busy) and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert w.engine.scene.object_names() == ["water"]
    w.close()


def test_windowed_exe_without_streams_logs_to_a_file(tmp_path, monkeypatch):
    """A windowed orrunfx.exe has no stdout or stderr; Warp writes to them while it starts."""
    import sys

    from orrunfx.app import __main__ as M

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    M.ensure_streams()
    print("hello from the app")
    sys.stdout.flush()
    assert sys.stdout is sys.stderr
    assert "hello from the app" in (tmp_path / "orrun-fx" / "orrunfx.log").read_text(encoding="utf-8")
