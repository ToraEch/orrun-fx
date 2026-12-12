# SPDX-License-Identifier: GPL-3.0-or-later
"""End to end: a scene's rigid bodies fall, hit, and come out as stems, events and markers."""

import json

import numpy as np
import pytest

from orrunfx.audio import wav
from orrunfx.audio.events import EventList
from orrunfx.audio.modal.render import SoundSettings, box_mesh, guess_material
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene.scene import RigidBox, Scene, Settings

H = 0.3  # drop height of the bar's underside


def bar_scene():
    s = Scene(settings=Settings(device="cpu"))
    s.rigid_boxes.append(RigidBox("bar", (0, 0, H + 0.015), (0.15, 0.015, 0.015), density=7850.0))
    return s


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    out = tmp_path_factory.mktemp("sound")
    e = Engine(bar_scene())
    before = e.describe_scene()
    report = e.render_sound(1.0, str(out), materials={"bar": "steel"}, floor=False)
    assert e.describe_scene() == before and e.sim is None  # the engine's own scene and sim are untouched
    return out, report


def test_files_and_report(rendered):
    out, report = rendered
    names = {p.name for p in out.iterdir()}
    assert {"bar.wav", "mix.wav", "events.json", "events.csv", "markers.csv", "report.json"} <= names
    assert json.loads((out / "report.json").read_text())["materials"] == {"bar": "steel"}
    assert report["impacts"] >= 1 and report["dropped_records"] == 0
    x, rate = wav.read(out / "bar.wav")
    assert rate == 48_000 and x.shape[1] == 1 and np.all(np.isfinite(x))


def test_sound_starts_at_the_impact_and_rings_at_the_bars_pitch(rendered):
    out, report = rendered
    ev = EventList.from_json(out / "events.json")
    t_hit = ev.of_kind("impact")[0].time
    assert t_hit == pytest.approx(np.sqrt(2 * H / 9.81), abs=0.01)
    x, rate = wav.read(out / "mix.wav")
    x = x[:, 0]
    onset = np.argmax(np.abs(x) > 1e-3 * np.abs(x).max()) / rate
    assert onset == pytest.approx(t_hit, abs=1.5 / rate)
    # the loudest pitch is one of the bar's modes (bending ~1.67 kHz and up)
    seg = x[int(t_hit * rate) : int(t_hit * rate) + rate // 4]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    f = np.argmax(spec) * rate / len(seg)
    modes = Engine(bar_scene()).object_modes("bar", "steel", max_modes=24)["modes"]
    assert min(abs(f - m["hz"]) for m in modes) < 10.0
    assert 0.01 < report["peak_pa"]["bar"] < 2000.0


def test_listener_adds_distance_delay_and_falloff(tmp_path, rendered):
    out, report = rendered
    e = Engine(bar_scene())
    far = e.render_sound(1.0, str(tmp_path), materials={"bar": "steel"}, listener=[3.43, 0.0, 0.0], floor=False)
    near, _ = wav.read(out / "mix.wav")
    x, rate = wav.read(tmp_path / "mix.wav")
    on_near = np.argmax(np.abs(near[:, 0]) > 1e-3 * np.abs(near).max())
    on_far = np.argmax(np.abs(x[:, 0]) > 1e-3 * np.abs(x).max())
    assert (on_far - on_near) / rate == pytest.approx(3.43 / 343.0, abs=2 / rate)
    assert far["peak_pa"]["bar"] / report["peak_pa"]["bar"] == pytest.approx(1 / 3.43, rel=0.05)


def test_object_modes_and_materials_commands():
    e = Engine(bar_scene())
    r = e.object_modes("bar", "steel", max_modes=4)
    assert r["material"] == "steel" and len(r["modes"]) == 4
    assert 1500 < r["modes"][0]["hz"] < 1800 and r["modes"][0]["ring_seconds"] > 0.05
    assert e.object_modes("bar")["material"] == "steel"  # guessed from density 7850
    assert "glass" in e.list_sound_materials()


@pytest.mark.parametrize("call", [
    lambda e: e.render_sound(0.0),
    lambda e: e.render_sound(1000.0),
    lambda e: e.render_sound(1.0, listener=[1, 2]),
    lambda e: e.render_sound(1.0, materials={"ghost": "steel"}),
    lambda e: e.render_sound(1.0, materials={"bar": "unobtainium"}),
    lambda e: e.render_sound(1.0, max_modes=0),
    lambda e: e.object_modes("bar", "unobtainium"),
    lambda e: e.object_modes("bar", max_modes=10_000),
    lambda e: e.object_modes("nothing"),
])  # fmt: skip
def test_bad_arguments_are_command_errors(call):
    with pytest.raises(CommandError):
        call(Engine(bar_scene()))


def test_scene_without_rigid_boxes_is_refused():
    with pytest.raises(CommandError):
        Engine(Scene()).render_sound(1.0)  # empty: nothing to make sound


def test_guess_material_and_mesh_budget():
    assert guess_material(7850) == "steel" and guess_material(2600) in ("glass", "aluminium", "ceramic", "stone")
    assert guess_material(1e-6) and guess_material(1e9)
    m = box_mesh((2.0, 2.0, 0.001), SoundSettings())  # a huge thin panel stays affordable
    assert len(m.tets) <= 24 * 24 * 2 * 6


def test_pcm_stems_share_one_gain(tmp_path):
    from orrunfx.audio.modal.render import write_stems

    stems = {"a": np.array([0.0, 4.0, -2.0]), "b": np.array([0.0, 1.0, 0.0])}
    files, gain = write_stems(stems, tmp_path, bits=24)
    a, _ = wav.read(files["a"])
    b, _ = wav.read(files["b"])
    m, _ = wav.read(files["mix"])
    assert np.abs(m).max() == pytest.approx(10 ** (-1 / 20), abs=1e-6)  # the mix (5 Pa) is the loudest
    assert a[1, 0] / b[1, 0] == pytest.approx(4.0, rel=1e-5) and gain == pytest.approx(10 ** (-1 / 20) / 5)
    files, gain = write_stems({"s": np.zeros(4)}, tmp_path / "quiet", bits=16)
    assert gain == 1.0


def test_sound_gate_cli(tmp_path, capsys):
    from orrunfx.audio.modal import gate

    assert {o[2] for o in gate.OBJECTS.values()} >= {"steel", "aluminium", "wood", "glass", "ceramic", "plastic"}
    # one object keeps the test fast; the full gate runs on the GPU job
    assert gate.main(["--out", str(tmp_path), "--seconds", "0.6", "--device", "cpu", "--objects", "steel_bar"]) == 0
    text = capsys.readouterr().out
    out = json.loads(text[text.index("\n{") + 1 :] if not text.startswith("{") else text)  # skip Warp's load lines
    assert out["objects"]["steel_bar"]["impacts"] >= 1 and out["gain"] > 0
    x, rate = wav.read(tmp_path / "sequence.wav")
    assert rate == 48_000 and np.abs(x).max() == pytest.approx(10 ** (-1 / 20), rel=1e-3)
    rows = (tmp_path / "sequence.csv").read_text().splitlines()
    assert rows[0] == "start_s,object,material,floor" and rows[1].startswith("0.000,steel_bar,steel,concrete")
    assert (tmp_path / "steel_bar" / "mix_room.wav").exists() and (tmp_path / "steel_bar" / "ground.wav").exists()
    with pytest.raises(SystemExit):
        gate.main(["--objects", "anvil"])


@pytest.mark.slow  # about 3 minutes on the 4090
@pytest.mark.nightly  # ~12 minutes on a pod: the GPU job's nightly step runs it
@pytest.mark.skipif(not __import__("warp").is_cuda_available(), reason="needs a CUDA device")
def test_full_sound_gate_on_the_gpu(tmp_path):
    from orrunfx.audio.modal import gate

    report = gate.run(str(tmp_path), device="cuda:0")
    assert report["device"].startswith("cuda") and set(report["objects"]) == set(gate.OBJECTS)
    for name, o in report["objects"].items():
        assert o["impacts"] >= 1 or o["slides"] >= 1, f"{name} made no sound events"
        assert o["peak_pa"][name] > 0 and o["modes"][name]["count"] > 0
    assert report["objects"]["steel_plate_dragged"]["slides"] >= 1
    x, _ = wav.read(tmp_path / "sequence.wav")
    assert np.all(np.isfinite(x))
