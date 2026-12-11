# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx.exe --install-components, the first-run offer and the self-test's components check."""

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from orrunfx.app import __main__ as M  # noqa: E402
from orrunfx.components import store  # noqa: E402

from .test_store import model_component  # noqa: E402


def test_install_components_without_a_window(server, home, tmp_path, monkeypatch):
    from orrunfx.components import manifest

    a = model_component(server, cid="alpha", fname="a.safetensors")
    monkeypatch.setattr(manifest, "load", lambda: manifest.Manifest((a,), {}))
    import orrunfx.components as C

    monkeypatch.setattr(C, "load", manifest.load)
    report = tmp_path / "r.json"
    assert M.main(["--install-components", "alpha", "--report", str(report)]) == 0
    r = json.loads(report.read_text())
    assert r["ok"] and r["results"] == {"alpha": None}
    assert [e["state"] for e in r["events"]][-1] == "done"
    assert store.status(a).installed


def test_first_run_offer_happens_once(home, monkeypatch):
    shown = []

    class W:
        def show_components(self, first_run=False):
            shown.append(first_run)

    M.offer_first_run(W())
    M.offer_first_run(W())
    assert shown == [True]


def test_self_test_reports_components(home, tmp_path):
    report = tmp_path / "r.json"
    assert M.main(["--self-test", str(report)]) == 0
    comps = json.loads(report.read_text())["checks"]["components"]["result"]
    assert "zozo" in comps and comps["zozo"]["installed"] is False


def test_frozen_self_test_insists_on_bundled_components(home, tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("ORRUNFX_BUNDLED_COMPONENTS", str(tmp_path / "empty"))
    report = tmp_path / "r.json"
    assert M.main(["--self-test", str(report)]) == 1
    err = json.loads(report.read_text())["checks"]["components"]["error"]
    assert "steam-audio" in err


def test_a_hanging_zozo_load_is_reported_with_its_stack(monkeypatch):
    import threading

    from orrunfx.solvers import cloth_zozo

    gate = threading.Event()
    monkeypatch.setattr(cloth_zozo, "available", lambda: gate.wait(10) and (True, "x"))
    with pytest.raises(RuntimeError, match="did not finish") as e:
        M.zozo_loads(timeout=0.3)
    gate.set()
    assert "available" in str(e.value)


def test_zozo_load_reports_import_errors(monkeypatch):
    from orrunfx.solvers import cloth_zozo

    monkeypatch.setattr(cloth_zozo, "available", lambda: (False, "ZOZO at C:/z does not load: boom"))
    with pytest.raises(RuntimeError, match="boom"):
        M.zozo_loads(timeout=5)
