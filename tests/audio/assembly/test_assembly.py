"""Film sound assembly: gathering, the first mix (rooms, ducking, loudness, limiter), stems, OTIO, changes."""

import json

import numpy as np
import opentimelineio as otio
import pytest
from orrunfx_testing import assert_fast
from scipy.io import wavfile

from orrunfx.audio.assembly import changes, mix
from orrunfx.audio.foley.timeline import url_to_path
from orrunfx.audio.assembly.project import Assembly, AssemblyError, Element, gather
from orrunfx.audio.voice.loudness import integrated
from orrunfx.core.commands import CommandError, Engine

SR = 48000


def tone(path, seconds, f=220.0, amp=0.3, sr=SR, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)
    wavfile.write(path, sr, x if channels == 1 else np.stack([x] * channels, 1))


def burst(path, seconds=0.5, amp=0.8, seed=0):
    x = np.zeros(int(seconds * SR), np.float32)
    x[:2000] = np.random.default_rng(seed).standard_normal(2000) * amp
    wavfile.write(path, SR, np.clip(x, -1, 1))


def speechy(path, seconds=2.0, amp=0.3):
    """Syllables: 150 Hz buzz switched on and off at 4 Hz, like speech's rhythm."""
    t = np.arange(int(seconds * SR)) / SR
    x = amp * np.sign(np.sin(2 * np.pi * 150 * t)) * (np.sin(2 * np.pi * 4 * t) > -0.3)
    wavfile.write(path, SR, x.astype(np.float32))


def room(path, seconds=0.5):
    n = int(seconds * SR)
    h = np.zeros((n, 2), np.float32)
    h[0] = 1
    tail = np.random.default_rng(1).standard_normal((n - 1000, 2)) * np.exp(-np.arange(n - 1000) / 4000)[:, None] * 0.2
    h[1000:] = tail
    wavfile.write(path, SR, h)


@pytest.fixture
def scene(tmp_path):
    speechy(tmp_path / "line_a.wav")
    speechy(tmp_path / "line_b.wav", seconds=1.5)
    tone(tmp_path / "music.wav", 20.0, channels=2)
    burst(tmp_path / "crash.wav")
    burst(tmp_path / "steps.wav", amp=0.2, seed=2)
    room(tmp_path / "room.wav")
    d = {"name": "sc", "fps": 24, "length": 20,
         "inputs": [{"file": "line_a.wav", "start": 5, "bus": "D", "name": "Hero line"},
                    {"file": "line_b.wav", "start": 11, "bus": "D", "name": "Villain line"},
                    {"music": "music.wav", "start": 0, "fade_in": 1, "fade_out": 2},
                    {"file": "crash.wav", "start": 8.25, "bus": "E", "name": "metal crash"},
                    {"file": "steps.wav", "start": 14.0, "bus": "E", "name": "footsteps gravel"}],
         "rooms": {"D": {"ir": "room.wav", "wet": 0.2}}}
    p = tmp_path / "sc.json"
    p.write_text(json.dumps(d))
    return p


def load(p):
    return Assembly.load(p)


# -- the assembly file -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("patch, msg", [
    ({"colour": 1}, "unknown keys"),
    ({"fps": 0}, "fps"),
    ({"sample_rate": 22050}, "sample_rate"),
    ({"length": -1}, "length"),
    ({"inputs": [{"file": "a.wav"}]}, "bus"),
    ({"inputs": [{"file": "a.wav", "otio": "b.otio", "bus": "D"}]}, "exactly one"),
    ({"inputs": [{"file": "a.wav", "bus": "D", "volume": 3}]}, "unknown keys"),
    ({"inputs": [{"file": "a.wav", "bus": "D", "wet": 2}]}, "wet"),
    ({"rooms": {"X": {"ir": "r.wav"}}}, "rooms"),
    ({"mix": {"loud": 1}}, "unknown mix setting"),
    ({"mix": {"dialogue_lufs": 0}}, "dialogue_lufs"),
    ({"mix": {"true_peak_db": 3}}, "true_peak_db"),
    ({"mix": {"duck": {"depth_db": 6}}}, "depth_db"),
    ({"mix": {"duck": {"speed": 6}}}, "unknown duck"),
    ({"mix": {"music_lufs": 0}}, "music_lufs"),
])
def test_bad_assembly_files(tmp_path, patch, msg):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"inputs": [], **patch}))
    with pytest.raises(AssemblyError, match=msg):
        Assembly.load(p)


def test_unreadable(tmp_path):
    (tmp_path / "a.json").write_text("{")
    with pytest.raises(AssemblyError, match="cannot read"):
        Assembly.load(tmp_path / "a.json")


def test_gather(scene):
    els = gather(load(scene))
    assert [e.bus for e in els] == ["D", "D", "M", "E", "E"]
    assert els[3].start == 8.25 and els[3].name == "metal crash"


def test_missing_audio_is_named(scene):
    d = json.loads(scene.read_text())
    d["inputs"].append({"file": "gone.wav", "bus": "E"})
    scene.write_text(json.dumps(d))
    with pytest.raises(AssemblyError, match="gone.wav"):
        gather(load(scene))


def test_music_cue_sheet(scene, tmp_path):
    (tmp_path / "cues.csv").write_text("file,start,name,fade_in,fade_out,gain_db\nmusic.wav,2,Theme,1,1,-3\n"
                                       "music.wav,30,Chase,,,\n")
    d = json.loads(scene.read_text())
    d["inputs"] = [{"music": "cues.csv"}]
    scene.write_text(json.dumps(d))
    els = gather(load(scene))
    assert [(e.name, e.start, e.gain_db, e.bus) for e in els] == [("Theme", 2.0, -3.0, "M"), ("Chase", 30.0, 0.0, "M")]


def test_otio_input_round_trip(tmp_path):
    """Foley/dialogue timelines come back in at their sample-exact times (frame start + padding inside the file)."""
    from orrunfx.audio.foley.timeline import write_otio

    burst(tmp_path / "hit.wav")
    placed = [{"id": "c1", "track": "metal", "start": 1.2345, "start_sample": round(1.2345 * SR), "length": 0.5,
               "gain_db": 0, "prompt": "hard, metal impact on stone", "file": str(tmp_path / "hit.wav")}]
    write_otio(tmp_path / "f" / "foley.otio", placed, SR, 24)
    (tmp_path / "a.json").write_text(json.dumps({"length": 3, "inputs": [{"otio": "f/foley.otio", "bus": "E"}]}))
    a = load(tmp_path / "a.json")
    els = gather(a)
    assert len(els) == 1 and "metal impact" in els[0].words
    a.mix["effects_lufs"] = None
    res = mix.render(a, els)
    onset = int(np.argmax(np.abs(res.stems["E"][0]) > 1e-4))
    assert abs(onset - round(1.2345 * SR)) <= 2


# -- the mix -----------------------------------------------------------------------------------------------------------
def test_stems_sum_to_the_mix_and_hit_targets(scene, tmp_path):
    a = load(scene)
    res = mix.render(a)
    assert np.allclose(res.stems["D"] + res.stems["M"] + res.stems["E"], res.mix, atol=1e-9)
    assert integrated(res.stems["D"], SR) == pytest.approx(-27, abs=0.6)  # the limiter may take a little
    assert integrated(res.stems["M"], SR) < -30  # bed level, then ducked under the lines
    assert mix.true_peak(res.mix, SR) <= -2 + 0.05
    assert res.mix.shape == (2, 20 * SR)


def test_music_ducks_under_dialogue_and_comes_back(scene):
    a = load(scene)
    a.mix["music_lufs"] = None
    res = mix.render(a)
    m = res.stems["M"][0]
    level = lambda t0, t1: 20 * np.log10(np.sqrt(np.mean(m[int(t0 * SR):int(t1 * SR)] ** 2)))
    assert level(5.5, 6.5) < level(2, 3) - 8  # ducked about 10 dB during the line
    assert level(9, 10) == pytest.approx(level(2, 3), abs=1.5)  # back up between lines
    assert level(4.97, 5.0) < level(2, 3) - 3  # already going down before the line starts (look-ahead)


def test_duck_gain_shape():
    key = np.zeros(SR * 4)
    key[SR: 2 * SR] = 0.3
    g = mix.duck_gain(key, SR, -12, -45, attack=0.1, release=0.5, hold=0.2)
    db = 20 * np.log10(g)
    assert db[int(0.5 * SR)] == pytest.approx(0, abs=0.1)
    assert db[int(1.5 * SR)] == pytest.approx(-12, abs=0.3)
    assert -12 < db[int(2.4 * SR)] < -1  # releasing
    assert db[int(3.9 * SR)] == pytest.approx(0, abs=0.3)
    assert np.all(np.diff(db[int(1.05 * SR):int(2.0 * SR)]) <= 1e-6) or db[int(1.05 * SR):int(2 * SR)].max() < -11.5


def test_no_duck_when_depth_zero_or_no_dialogue():
    assert np.all(mix.duck_gain(np.ones(1000) * 0.3, SR, 0, -45, 0.1, 0.5, 0.2) == 1)
    assert np.allclose(mix.duck_gain(np.zeros(SR), SR, -10, -45, 0.1, 0.5, 0.2), 1)
    assert mix.duck_gain(np.zeros(0), SR, -10, -45, 0.1, 0.5, 0.2).size == 0


def test_limiter_catches_inter_sample_peaks():
    """A sine at fs/4 with a 45 degree phase reads 0.707 on its samples but peaks at 1.0 between them."""
    n = SR
    x = np.sin(2 * np.pi * (SR / 4) * np.arange(n) / SR + np.pi / 4)[None, :].repeat(2, 0) * 1.2
    assert np.abs(x).max() < 0.9 and mix.true_peak(x, SR) > 1.4
    g = mix.limiter_gain(x, SR, -2.0)
    assert mix.true_peak(x * g, SR) <= -2 + 0.05


def test_limiter_leaves_quiet_audio_alone():
    x = 0.1 * np.random.default_rng(0).standard_normal((2, SR))
    assert np.allclose(mix.limiter_gain(x, SR, -2.0), 1.0)


def test_limiter_on_a_single_spike():
    x = np.zeros((2, SR))
    x[:, SR // 2] = 4.0
    g = mix.limiter_gain(x, SR, -1.0)
    y = x * g
    assert mix.true_peak(y, SR) <= -1 + 0.05
    assert g[0] == pytest.approx(1.0) and g[-1] > 0.99  # only around the spike


def test_room_adds_a_tail(scene):
    a = load(scene)
    dry = load(scene)
    dry.rooms = {}
    for x in (a, dry):
        x.mix["dialogue_lufs"] = -27
    wet_res, dry_res = mix.render(a), mix.render(dry)
    after = slice(int(7.02 * SR), int(7.2 * SR))  # just after the 2 s line at 5 s ends
    assert np.abs(wet_res.stems["D"][:, after]).max() > 10 * np.abs(dry_res.stems["D"][:, after]).max()


def test_integrated_target(scene):
    a = load(scene)
    a.mix["integrated_lufs"] = -24
    a.mix["true_peak_db"] = 0
    res = mix.render(a)
    assert integrated(res.mix, SR) == pytest.approx(-24, abs=0.7)


def test_warnings_for_music_over_dialogue(scene):
    a = load(scene)
    a.mix["music_lufs"] = -10
    a.mix["duck"]["depth_db"] = 0
    res = mix.render(a)
    assert any("music" in w for w in res.report["warnings"])


def test_length_cuts_and_warns(scene):
    a = load(scene)
    a.length = 10
    res = mix.render(a)
    assert res.mix.shape[1] == 10 * SR
    assert any("after the end" in w for w in res.report["warnings"])


def test_without_length_runs_to_the_last_sound(scene):
    a = load(scene)
    a.length = None
    assert mix.render(a).mix.shape[1] == 20 * SR  # the music is the longest


def test_resampled_and_mono_and_multichannel_inputs(tmp_path):
    tone(tmp_path / "a.wav", 1.0, sr=44100)
    x = np.random.default_rng(0).standard_normal((SR, 6)).astype(np.float32) * 0.1
    wavfile.write(tmp_path / "six.wav", SR, x)
    (tmp_path / "a.json").write_text(json.dumps({"inputs": [{"file": "a.wav", "bus": "E"},
                                                            {"file": "six.wav", "bus": "E", "start": 0.5}]}))
    res = mix.render(load(tmp_path / "a.json"))
    assert res.mix.shape == (2, int(1.5 * SR))


def test_nan_audio_is_refused(tmp_path):
    x = np.zeros(1000, np.float32)
    x[10] = np.nan
    wavfile.write(tmp_path / "bad.wav", SR, x)
    (tmp_path / "a.json").write_text(json.dumps({"inputs": [{"file": "bad.wav", "bus": "E"}]}))
    with pytest.raises(AssemblyError, match="NaN"):
        mix.render(load(tmp_path / "a.json"))


def test_empty_assembly(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"inputs": [], "length": 2}))
    res = mix.render(load(tmp_path / "a.json"))
    assert res.mix.shape == (2, 2 * SR) and not res.mix.any()


def test_write_outputs_and_resolve_timeline(scene, tmp_path):
    a = load(scene)
    res = mix.render(a)
    out = mix.write(res, a, tmp_path / "mix")
    for f in out["stems"].values():
        sr, x = wavfile.read(tmp_path / "mix" / f)
        assert sr == SR and x.shape == (20 * SR, 2)
    tl = otio.adapters.read_from_file(str(tmp_path / "mix" / "sc.otio"))
    enabled = [t.name for t in tl.tracks if t.enabled]
    assert enabled == ["dialogue stem", "music stem", "effects stem"]
    assert len(tl.tracks.markers) == 5
    for t in tl.tracks:
        for c in t.find_clips():
            assert c.media_reference.target_url.startswith("file:")
            assert url_to_path(c.media_reference.target_url, tmp_path).is_file()
    crash = [c for t in tl.tracks for c in t.find_clips() if c.name == "metal crash"][0]
    assert crash.metadata["orrunfx"]["frame_offset_seconds"] == pytest.approx(8.25 - 198 / 24)
    rep = json.loads((tmp_path / "mix" / "report.json").read_text())
    assert rep["loudness"]["dialogue"] == pytest.approx(-27, abs=0.6)


# -- plain-language changes ----------------------------------------------------------------------------------------------
def els_of(scene):
    return gather(load(scene))


@pytest.mark.parametrize("text, target, op", [
    ("make the crash louder", {"match": ["crash"]}, {"add": {"gain_db": 3.0}}),
    ("Make the crash a lot louder!", {"match": ["crash"]}, {"add": {"gain_db": 6.0}}),
    ("crash down 4.5 dB", {"match": ["crash"]}, {"add": {"gain_db": -4.5}}),
    ("bring the music down a bit", {"bus": ["M"]}, {"add": {"gain_db": -2.0}}),
    ("dialogue up 2db", {"bus": ["D"]}, {"add": {"gain_db": 2.0}}),
    ("mute the footsteps", {"match": ["footsteps"]}, {"set": {"mute": True}}),
    ("unmute the footsteps", {"match": ["footsteps"]}, {"set": {"mute": False}}),
    ("less reverb on the dialogue", {"bus": ["D"]}, {"add": {"wet": -0.1}}),
    ("more room on the villain", {"match": ["villain"]}, {"add": {"wet": 0.1}}),
    ("fade the music in over 3 seconds", {"bus": ["M"]}, {"set": {"fade_in": 3.0}}),
    ("make the whole mix quieter", {"all": True}, {"add": {"gain_db": -3.0}}),
    ("the hero is too quiet, more", {"match": ["hero"]}, {"add": {"gain_db": 3.0}}),
])
def test_parse(scene, text, target, op):
    ed = changes.parse(text, els_of(scene))
    assert ed["target"] == target and {k: ed[k] for k in op} == op


def test_parse_duck(scene):
    assert changes.parse("duck the music more", els_of(scene))["add"] == {"value": -3.0}
    assert changes.parse("duck the music less", els_of(scene))["add"] == {"value": 3.0}
    assert changes.parse("music lower under the dialogue by 5 dB", els_of(scene))["add"] == {"value": -5.0}
    with pytest.raises(AssemblyError, match="more or less"):
        changes.parse("duck the music", els_of(scene))


def test_parse_time(scene):
    ed = changes.parse("make the sound at 0:14 quieter", els_of(scene))
    assert ed["target"]["near"] == 14.0
    assert [e.name for e in changes.select(ed["target"], els_of(scene))] == ["footsteps gravel"]


def test_crash_finds_an_impact_by_its_prompt(scene):
    els = els_of(scene)
    els[3].name, els[3].words = "c017", "c017 metal hard, metal impact on stone"
    assert [e.id for e in changes.select(changes.parse("make the crash louder", els)["target"], els)] == [els[3].id]


def test_unplaceable_changes_explain(scene):
    with pytest.raises(AssemblyError, match="close names"):
        changes.parse("make the crashh louder", els_of(scene))
    with pytest.raises(AssemblyError, match="say what"):
        changes.parse("louder", els_of(scene))
    with pytest.raises(AssemblyError, match="louder, quieter"):
        changes.parse("the music", els_of(scene))
    with pytest.raises(AssemblyError, match="empty"):
        changes.parse("   ", els_of(scene))


def test_reverb_needs_a_room(scene):
    a = load(scene)
    els = gather(a)
    with pytest.raises(AssemblyError, match="no room"):
        changes.apply_edit(a, els, changes.parse("more reverb on the crash", els))


def test_change_edit_undo_through_the_engine(scene, tmp_path):
    e = Engine()
    base = e.assembly_render(str(scene), str(tmp_path / "m0"))
    r = e.assembly_change(str(scene), "make the crash 6 dB louder", out_dir=str(tmp_path / "m1"))
    assert r["applied"]["count"] == 1
    assert json.loads(scene.read_text())["edits"][0]["add"] == {"gain_db": 6.0}
    _, e0 = wavfile.read(tmp_path / "m0" / "stems" / "sc_effects.wav")
    _, e1 = wavfile.read(tmp_path / "m1" / "stems" / "sc_effects.wav")
    seg = slice(int(8.25 * SR), int(8.3 * SR))
    # the effects bus is levelled as a whole, so the crash rises against the footsteps rather than by exactly 6 dB
    steps = slice(int(14 * SR), int(14.05 * SR))
    ratio0 = np.abs(e0[seg]).max() / np.abs(e0[steps]).max()
    ratio1 = np.abs(e1[seg]).max() / np.abs(e1[steps]).max()
    assert 20 * np.log10(ratio1 / ratio0) == pytest.approx(6, abs=0.5)
    e.assembly_edit(str(scene), {"mix": "duck.depth_db"}, set={"value": -20})
    assert e.assembly_elements(str(scene))["edits"] == 2
    assert e.assembly_undo(str(scene), 2)["left"] == 0
    assert base["loudness"]["dialogue"] == pytest.approx(-27, abs=0.6)


def test_engine_errors_are_command_errors(scene, tmp_path):
    e = Engine()
    with pytest.raises(CommandError, match="close names|no element"):
        e.assembly_change(str(scene), "make the dragon louder")
    with pytest.raises(CommandError, match="set or add"):
        e.assembly_edit(str(scene), {"bus": "D"})
    with pytest.raises(CommandError, match="cannot read"):
        e.assembly_render(str(tmp_path / "nope.json"))
    assert json.loads(scene.read_text()).get("edits", []) == []  # a refused change is not saved


def test_cli(scene, tmp_path, capsys):
    from orrunfx.audio.cli import main

    assert main(["assembly-elements", str(scene)]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 5
    assert main(["assembly-change", str(scene), "mute the crash", "--no-render"]) == 0
    capsys.readouterr()
    assert main(["assembly-render", str(scene), "--out", str(tmp_path / "o")]) == 0
    assert json.loads(capsys.readouterr().out)["timeline"] == "sc.otio"
    assert main(["assembly-undo", str(scene)]) == 0
    capsys.readouterr()
    assert main(["assembly-change", str(scene), "make the unicorn louder"]) == 2


def test_lines_and_events_inputs_are_rendered_and_cached(tmp_path):
    """The assembly runs the voice kit and foley itself for line sheets and event files."""
    v = tmp_path / "voices"
    v.mkdir()
    (v / "hero.json").write_text(json.dumps({"name": "Hero", "kind": "actor"}))
    speechy(tmp_path / "t1.wav")
    (tmp_path / "lines.csv").write_text("id,character,start,take\nl1,Hero,1.0,t1.wav\n")
    lib = tmp_path / "lib"
    lib.mkdir()
    burst(lib / "metal_hit_stone.wav")
    (tmp_path / "ev.json").write_text(json.dumps([{"time": 2.0, "kind": "impact", "materials": ["steel", "concrete"],
                                                    "objects": ["pipe", "floor"], "impulse": 2.0}]))
    (tmp_path / "a.json").write_text(json.dumps({"length": 5, "inputs": [
        {"lines": "lines.csv", "voices": "voices", "bus": "D"},
        {"events": "ev.json", "generator": "library", "library": "lib", "bus": "E"}]}))
    a = load(tmp_path / "a.json")
    els = gather(a)
    assert sorted(e.bus for e in els) == ["D", "E"]
    otio_file = a.work / "00_dialogue" / "dialogue.otio"
    t0 = otio_file.stat().st_mtime_ns
    gather(a)
    assert otio_file.stat().st_mtime_ns == t0  # unchanged inputs: not rendered again
    d = [e for e in els if e.bus == "D"][0]
    assert d.start == pytest.approx(1.0, abs=1 / 24)


@pytest.mark.slow  # renders a 3 minute mix: about 20 s alone, much longer on a shared runner
def test_many_elements_quickly(tmp_path):
    """A busy scene: 400 foley hits and 60 lines in a 3 minute assembly. The bound only catches a runaway (say
    quadratic) render: shared CI runners running other jobs in parallel took 108 s, so it is 5 minutes."""
    import time

    burst(tmp_path / "h.wav", 0.3)
    speechy(tmp_path / "l.wav", 1.5)
    ins = [{"file": "h.wav", "bus": "E", "start": i * 0.45, "name": f"hit {i}"} for i in range(400)]
    ins += [{"file": "l.wav", "bus": "D", "start": i * 3.0, "name": f"line {i}"} for i in range(60)]
    (tmp_path / "a.json").write_text(json.dumps({"length": 180, "inputs": ins}))
    t = time.time()
    res = mix.render(load(tmp_path / "a.json"))
    assert_fast(time.time() - t, 300, "a 460-element mix")
    assert np.isfinite(res.mix).all() and mix.true_peak(res.mix, SR) <= -1.95


def test_element_dict_round_trip():
    e = Element("x", "n", "D", "f.wav", 1.0)
    assert Element(**e.as_dict()) == e


def test_sound_engine_report_input(tmp_path):
    """Stems from the physical sound engine: report.json 'files', all from 0, its own mixes skipped."""
    d = tmp_path / "sh030_sound"
    d.mkdir()
    for n in ("box_0", "box_1", "floor", "water", "mix", "mix_room"):
        burst(d / f"{n}.wav", 1.0, amp=0.05)
    files = ["box_0.wav", "box_1.wav", "floor.wav", "water.wav", "mix.wav", "mix_room.wav"]
    (d / "report.json").write_text(json.dumps({"files": files, "gain": 1.0, "seconds": 1.0,
                                               "settings": {"rate": 48000}, "device": "cpu"}))
    (tmp_path / "a.json").write_text(json.dumps({"inputs": [{"sound": "sh030_sound/report.json", "bus": "E",
                                                              "start": 2.0}]}))
    els = gather(load(tmp_path / "a.json"))
    assert [e.name for e in els] == ["box_0", "box_1", "floor", "water"] and all(e.start == 2.0 for e in els)
    ed = changes.parse("make the water quieter", els)
    assert [e.name for e in changes.select(ed["target"], els)] == ["water"]
    (tmp_path / "a.json").write_text(json.dumps({"inputs": [{"sound": "sh030_sound/report.json", "bus": "E",
                                                              "stems": ["mix_room"]}]}))
    assert [e.name for e in gather(load(tmp_path / "a.json"))] == ["mix_room"]
    (tmp_path / "a.json").write_text(json.dumps({"inputs": [{"sound": "sh030_sound/report.json", "bus": "E",
                                                              "stems": ["nope"]}]}))
    with pytest.raises(AssemblyError, match="not all in"):
        gather(load(tmp_path / "a.json"))
    (d / "report.json").write_text("{}")
    with pytest.raises(AssemblyError, match="files"):
        gather(load(tmp_path / "a.json"))


@pytest.mark.parametrize("url, want", [
    ("file:///tmp/a%20b.wav", "/tmp/a b.wav"),
    ("clips/x.wav", "BASE/clips/x.wav"),
    ("/abs/y.wav", "/abs/y.wav"),
])
def test_url_to_path(url, want):
    import sys

    if sys.platform == "win32" and url.startswith(("file:///tmp", "/abs")):
        pytest.skip("POSIX paths")
    assert url_to_path(url, "BASE").as_posix() == want


def test_media_urls_round_trip_with_spaces_and_unicode(tmp_path):
    from orrunfx.audio.foley.timeline import media_url

    names = ["line #1.wav", "take 100%41.wav", "why?.wav", "a&b;c=d.wav"]
    import os

    if os.name == "nt":
        names.remove("why?.wav")  # '?' isn't allowed in Windows file names
    (tmp_path / "scène 12").mkdir()
    for name in names:
        f = tmp_path / "scène 12" / name
        f.write_bytes(b"")
        assert url_to_path(media_url(f), "/elsewhere") == f.resolve(), name
