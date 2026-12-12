# SPDX-License-Identifier: GPL-3.0-or-later
"""Crash safety: kill the engine at random moments (mid-save, mid-edit,
mid-simulation) and check that nothing saved is ever damaged and the autosave
recovers all finished work.

The kill is a hard kill (SIGKILL / TerminateProcess), like a power cut of the
process: no cleanup code runs.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

from orrunfx.core.commands import Engine

WORKER = Path(__file__).with_name("crash_worker.py")
SRC = Path(__file__).resolve().parents[2] / "src"
ROUNDS = int(os.environ.get("ORRUNFX_CRASH_ROUNDS", 6))


def _start(mode: str, path: Path) -> subprocess.Popen:
    ready = path.with_suffix(".ready")
    ready.unlink(missing_ok=True)
    env = {**os.environ, "PYTHONPATH": str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    p = subprocess.Popen([sys.executable, str(WORKER), mode, str(path), str(ready)], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    deadline = time.monotonic() + 120
    while not ready.exists():
        if p.poll() is not None:
            raise AssertionError(f"worker died: {p.stderr.read().decode()[-2000:]}")
        assert time.monotonic() < deadline, "worker never got ready"
        time.sleep(0.05)
    return p


def _kill_at_random(p: subprocess.Popen, lo: float, hi: float, rng: random.Random) -> None:
    time.sleep(rng.uniform(lo, hi))
    p.kill()  # SIGKILL on Linux/macOS, TerminateProcess on Windows
    p.wait(timeout=30)


def test_kill_mid_save_never_damages_the_file(tmp_path):
    rng = random.Random(1)
    path = tmp_path / "scene.json"
    for _ in range(ROUNDS):
        p = _start("save", path)
        _kill_at_random(p, 0.05, 0.6, rng)
        e = Engine()
        e.load_scene(str(path))  # must load: the old or the new version, never half of one
        names = e.scene.object_names()
        assert len(names) == 3000 and len({n[0] for n in names}) == 1, "file mixes two saves"


def test_kill_mid_edit_autosave_recovers_every_finished_edit(tmp_path):
    rng = random.Random(2)
    path = tmp_path / "autosave.json"
    p = _start("edit", path)
    _kill_at_random(p, 0.5, 1.5, rng)
    done = path.with_suffix(".log").read_text().split()
    assert done, "no edit finished before the kill"
    e = Engine.recover(path)
    names = e.scene.object_names()
    assert names[: len(done)] == done, "a finished edit was lost"
    assert len(names) - len(done) <= 1  # at most the edit in flight when killed


def test_kill_mid_simulation_autosave_recovers_scene_and_frame(tmp_path):
    rng = random.Random(3)
    path = tmp_path / "autosave.json"
    for _ in range(max(2, ROUNDS // 2)):
        p = _start("sim", path)
        _kill_at_random(p, 0.2, 1.5, rng)
        e = Engine.recover(path)
        assert e.scene.object_names() == ["block", "water"]
        assert e.recovered_frame >= 1
        e.disable_autosave()
        e.step(1)  # the recovered scene simulates


def test_autosave_survives_a_full_disk(tmp_path, monkeypatch):
    path = tmp_path / "autosave.json"
    e = Engine()
    e.enable_autosave(path)
    e.create_object("rigid_box", "a", position=[0, 0, 1], half_extents=[0.1] * 3)
    good = path.read_bytes()

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", full)
    e.create_object("rigid_box", "b", position=[0, 0, 1], half_extents=[0.1] * 3)  # the edit itself still works
    assert e.scene.object_names() == ["a", "b"]
    assert path.read_bytes() == good, "the last good autosave was damaged"


def test_recover_refuses_junk(tmp_path):
    from orrunfx.core.commands import CommandError

    for raw in [b"", b"{}", b'{"orrunfx_autosave": 1, "scene": 5}', json.dumps({"orrunfx_autosave": 2}).encode()]:
        p = tmp_path / "a.json"
        p.write_bytes(raw)
        with pytest.raises(CommandError):
            Engine.recover(p)
