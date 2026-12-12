# SPDX-License-Identifier: GPL-3.0-or-later
"""Placing the sound engine's output in a baked set: impulse-response WAVs wherever a room is asked for."""

import numpy as np
import pytest

from orrunfx.audio import wav
from orrunfx.audio.modal import metal, room

RATE = 48_000


def ir_file(path, channels=1, rate=RATE):
    t = np.arange(int(0.3 * rate)) / rate
    rng = np.random.default_rng(0)
    h = np.stack([rng.standard_normal(len(t)) * np.exp(-20 * t) * 0.05 for _ in range(channels)], axis=1)
    h[0] = 1.0
    h[int(0.01 * rate), :] += 0.5 * np.arange(1, channels + 1)  # each channel hears an echo of its own size
    wav.write(path, h if channels > 1 else h[:, 0], rate, "float")
    return path, h


def test_check_accepts_presets_and_existing_wavs_only(tmp_path):
    path, _ = ir_file(tmp_path / "set.wav")
    for ok in ("", None, "room", "hangar", str(path)):
        room.check(ok)
    for bad, msg in (("cathedral", "unknown room"), (str(tmp_path / "missing.wav"), "no such")):
        with pytest.raises(ValueError, match=msg):
            room.check(bad)


def test_a_mono_ir_file_is_convolved_exactly(tmp_path):
    path, h = ir_file(tmp_path / "set.wav")
    dry = np.zeros(1000)
    dry[100] = 2.0
    wet = room.add_room(dry, str(path), RATE)
    assert wet.shape == (1000 + len(h) - 1,)
    assert wet[100] == pytest.approx(2.0) and wet[100 + int(0.01 * RATE)] == pytest.approx(2.0 * h[int(0.01 * RATE), 0], rel=1e-6)


def test_a_stereo_ir_gives_a_stereo_result(tmp_path):
    path, h = ir_file(tmp_path / "set_stereo.wav", channels=2)
    dry = np.zeros(500)
    dry[0] = 1.0
    wet = room.add_room(dry, str(path), RATE)
    assert wet.shape == (500 + len(h) - 1, 2)
    echo = int(0.01 * RATE)
    assert wet[echo] == pytest.approx(h[echo], rel=1e-5)
    assert wet[echo, 1] > wet[echo, 0]


def test_wrong_rate_and_bad_files_are_refused(tmp_path):
    path, _ = ir_file(tmp_path / "set44.wav", rate=44_100)
    with pytest.raises(ValueError, match="44100 Hz"):
        room.room_ir(str(path), RATE)
    with pytest.raises(ValueError, match="no such"):
        room.room_ir(str(tmp_path / "missing.wav"), RATE)


def test_render_sound_uses_a_baked_set(tmp_path):
    from orrunfx.core.commands import CommandError, Engine
    from orrunfx.scene.scene import RigidBox, Scene

    path, _ = ir_file(tmp_path / "set_stereo.wav", channels=2)
    e = Engine(Scene(rigid_boxes=[RigidBox("bar", (0, 0, 0.3), (0.2, 0.02, 0.02), 7850.0, sound_material="steel")]))
    r = e.render_sound(0.6, str(tmp_path / "out"), floor=False, max_modes=8, room=str(path))
    x, rate = wav.read(tmp_path / "out" / "mix_room.wav")
    assert "mix_room" in r["files"] and rate == RATE and x.shape[1] == 2 and np.abs(x).max() > 0
    with pytest.raises(CommandError, match="no such"):
        e.render_sound(0.5, str(tmp_path / "x"), room=str(tmp_path / "nope.wav"))


def test_struck_panel_in_a_baked_set(tmp_path):
    path, _ = ir_file(tmp_path / "set.wav")
    r = metal.strike_panel(metal.Panel(0.4, 0.3, 0.002, max_modes=8, cells=8), [metal.Strike()], tmp_path / "p", 0.3,
                           room=str(path))  # fmt: skip
    wet, _ = wav.read(tmp_path / "p" / "panel_room.wav")
    assert r["files"] == ["panel.wav", "panel_room.wav"] and np.abs(wet).max() > 0
