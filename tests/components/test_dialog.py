# SPDX-License-Identifier: GPL-3.0-or-later
"""The setup window: one row and one progress bar per tool, licence ticks, real downloads, stop."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.components_dialog import ComponentsDialog, eta, human  # noqa: E402
from orrunfx.components import fetch, manifest, store  # noqa: E402

from .test_store import model_component  # noqa: E402


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=30):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    assert cond()


def test_one_row_per_component_and_required_ones_ticked(app, home):
    m = manifest.load()
    d = ComponentsDialog(manifest=m, first_run=True)
    assert set(d.rows) == {c.id for c in m}
    for c in m:
        r = d.rows[c.id]
        if r.status.where == "system":  # this PC has its own copy (Blender on a dev machine)
            assert not r.check.isChecked() and r.bar.value() == 1000
            continue
        assert r.check.isChecked() == (c.required and c.supported())
        assert r.bar.value() == 0
    assert d.go.isEnabled() and d.go.text().startswith("Download ")
    d.close()


def test_licence_tick_gates_the_download(app, home):
    m = manifest.load()
    d = ComponentsDialog(manifest=m)
    for r in d.rows.values():
        r.check.setChecked(False)
    rv = d.rows["realvisxl-v5"]
    rv.check.setChecked(True)
    assert not d.go.isEnabled() and "accept" in d.go.toolTip()
    rv.accept.setChecked(True)
    assert d.go.isEnabled()
    d.close()


def test_downloads_fill_every_bar_and_the_total(app, home, server):
    a = model_component(server, data=os.urandom(300_000), cid="alpha", fname="a.safetensors")
    b = model_component(server, data=os.urandom(500_000), cid="beta", fname="b.safetensors")
    d = ComponentsDialog(manifest=manifest.Manifest((a, b), {}))
    for r in d.rows.values():
        r.check.setChecked(True)
    seen = []
    d.install_done.connect(seen.append)
    d.start()
    assert d.busy and not d.stop_button.isHidden()
    wait(app, lambda: seen)
    assert seen[0] == {"alpha": None, "beta": None}
    for r in d.rows.values():
        assert r.bar.value() == 1000 and r.status.installed and not r.check.isEnabled()
    assert d.total_bar.value() == 0 and "2 of 2 installed" in d.total_label.text()
    assert not d.go.isEnabled()  # nothing left to fetch
    d.close()


def test_failure_shows_on_its_row(app, home, server):
    a = model_component(server, cid="alpha", fname="a.safetensors")
    from dataclasses import replace

    a = replace(a, files=(replace(a.files[0], url=f"{server.url}/missing"),))
    d = ComponentsDialog(manifest=manifest.Manifest((a,), {}))
    d.rows["alpha"].check.setChecked(True)
    seen = []
    d.install_done.connect(seen.append)
    d.start()
    wait(app, lambda: seen)
    r = d.rows["alpha"]
    assert r.state.text().startswith("failed") and "404" in r.state.text()
    assert r.check.isChecked() and d.go.isEnabled()  # ready to try again
    d.close()


def test_stop_keeps_the_partial_download(app, home, server, monkeypatch):
    monkeypatch.setattr(fetch, "CHUNK", 1024)
    a = model_component(server, data=os.urandom(3_000_000), cid="alpha", fname="a.safetensors")
    server.slow = True
    d = ComponentsDialog(manifest=manifest.Manifest((a,), {}))
    d.rows["alpha"].check.setChecked(True)
    seen = []
    d.install_done.connect(seen.append)
    d.start()
    wait(app, lambda: d.rows["alpha"].bar.value() > 0)
    d.stop()
    wait(app, lambda: seen)
    assert seen[0] == {"alpha": "cancelled"}
    assert "resumes" in d.rows["alpha"].state.text()
    assert (home / ".cache" / "alpha" / "a.safetensors.part").exists()
    d.close()


def test_comfyui_folder_choice_is_saved(app, home, tmp_path, monkeypatch):
    monkeypatch.delenv("ORRUNFX_COMFYUI")
    d = ComponentsDialog(manifest=manifest.load())
    d.set_comfyui(str(tmp_path / "Comfy"))
    assert store.comfyui_dir() == tmp_path / "Comfy"
    assert str(tmp_path / "Comfy") in d.comfy_label.text()
    d.close()


def test_start_comfyui_button(app, home, tmp_path):
    d = ComponentsDialog(manifest=manifest.load())
    assert not d.comfy_start.isEnabled()  # no ComfyUI in the folder yet
    comfy = tmp_path / "ComfyUI"
    (comfy / ".venv" / "bin").mkdir(parents=True)
    (comfy / "main.py").write_text("")
    (comfy / ".venv" / "bin" / "python").write_text("")
    d.set_comfyui(str(comfy))
    assert d.comfy_start.isEnabled()
    calls = []
    assert d.start_comfyui(popen=lambda cmd, **kw: calls.append(cmd))
    assert calls and "starting" in d.comfy_label.text()
    d.close()


def test_users_own_blender_shows_as_found(app, home, tmp_path, monkeypatch):
    from orrunfx.render import blender

    own = tmp_path / "Blender" / ("blender" + manifest.platform_tokens()["exe"])
    own.parent.mkdir()
    own.write_bytes(b"")
    monkeypatch.setattr(blender, "candidates", lambda env=None, platform=None: [str(own)])
    d = ComponentsDialog(manifest=manifest.load())
    r = d.rows["blender"]
    if r.c.supported():
        assert "found on this PC" in r.state.text() and not r.check.isEnabled()
        assert str(own.parent) in r.state.toolTip()
    d.close()


def test_check_for_updates_ticks_the_rows(app, home, server, monkeypatch):
    c = model_component(server)
    store.install(c)
    m = manifest.Manifest((c,), {})
    monkeypatch.setattr(store, "check_updates", lambda manifest=None, online=True: {"model": "2.0"})
    d = ComponentsDialog(manifest=m)
    r = d.rows["model"]
    assert not r.check.isEnabled()
    d.check_updates()
    wait(app, lambda: d.update_thread is None)
    assert r.check.isChecked() and r.wanted and "→ 2.0" in r.state.text()
    assert d.go.isEnabled() and "1 update" in d.total_label.text()
    monkeypatch.setattr(store, "check_updates", lambda manifest=None, online=True: {})
    d.check_updates()
    wait(app, lambda: d.update_thread is None)
    assert "up to date" in d.total_label.text()
    d.close()


def test_help_menu_opens_it(app, home):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow()
    d = w.show_components()
    assert d.isVisible() and w.show_components() is d  # a second click raises the same window
    d.close()
    w.close()


def test_text_helpers():
    assert human(512) == "512 B" and human(6_938_065_488) == "6.9 GB"
    assert eta(30) == "30 s left" and eta(600) == "10 min left" and eta(7200) == "2.0 h left"
