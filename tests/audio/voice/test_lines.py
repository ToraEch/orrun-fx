"""Dialogue line sheets: profiles, takes, stand-in conversion and TTS, stems and the Resolve timeline."""

import json
import shutil
import types

import numpy as np
import opentimelineio as otio
import pytest
from scipy.io import wavfile

from orrunfx.audio.foley.timeline import read_otio
from orrunfx.audio.voice import lines as L
from orrunfx.audio.voice.lines import LineError, VoiceProfile
from orrunfx.audio.voice.loudness import integrated

from .conftest import SR, vowel


def write_take(path, seconds=1.0, f0=150, sr=SR, peak=0.3, channels=1):
    x = vowel(seconds, f0=f0, sr=sr, peak=peak).astype(np.float32)
    wavfile.write(path, sr, x if channels == 1 else np.stack([x] * channels, 1))
    return path


class Calls:
    def __init__(self):
        self.convert, self.design, self.clone = [], [], []


@pytest.fixture
def stubs():
    calls = Calls()

    def converter(src, ref, out):
        calls.convert.append((src, ref))
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, out)
        return out

    def design(text, instruct, language):
        calls.design.append((text, instruct))
        return vowel(0.8, sr=24000).astype(np.float32), 24000

    def clone(text, ref, ref_text, language):
        calls.clone.append((text, ref))
        return vowel(0.6, sr=24000).astype(np.float32), 24000

    return calls, converter, types.SimpleNamespace(design=design, clone=clone)


@pytest.fixture
def film(tmp_path):
    v = tmp_path / "voices"
    v.mkdir()
    (v / "hero.json").write_text(json.dumps({"name": "Hero", "kind": "actor"}))
    (v / "beast.json").write_text(json.dumps({"name": "Beast", "kind": "creature", "reference": "beast_ref.wav",
                                              "fx": "large_creature"}))
    (v / "guard.json").write_text(json.dumps({"name": "Guard", "kind": "background",
                                              "tts": {"instruct": "a bored middle-aged guard"}}))
    (v / "crowd.json").write_text(json.dumps({"name": "Crowd", "kind": "background",
                                              "tts": {"ref_audio": "crowd_ref.wav", "ref_text": "hello"}}))
    write_take(v / "beast_ref.wav")
    write_take(v / "crowd_ref.wav")
    t = tmp_path / "takes"
    t.mkdir()
    write_take(t / "h1.wav", peak=0.05)
    write_take(t / "h2.wav", sr=44100, channels=2, peak=0.6)
    write_take(t / "b1.wav", f0=200)
    sheet = tmp_path / "lines.csv"
    sheet.write_text("id,character,start,take,text\n"
                     "sc1_001,Hero,0.5,takes/h1.wav,Where are we?\n"
                     "sc1_002,Beast,1.0,takes/b1.wav,\n"
                     "sc1_003,Guard,2.25,,Move along.\n"
                     "sc1_004,Hero,3.0,takes/h2.wav,Run!\n"
                     "sc1_005,Crowd,3.5,,Look!\n")
    return tmp_path, sheet, v


def test_full_line_sheet(film, stubs):
    root, sheet, voices = film
    calls, conv, tts = stubs
    r = L.run(sheet, voices, root / "out", fps=24, converter=conv, tts=tts)
    assert [ln["id"] for ln in r["lines"]] == ["sc1_001", "sc1_002", "sc1_003", "sc1_004", "sc1_005"]
    assert len(calls.convert) == 1 and calls.convert[0][1].name == "beast_ref.wav"
    assert calls.design == [("Move along.", "a bored middle-aged guard")]
    assert calls.clone[0][1].name == "crowd_ref.wav"
    for ln in r["lines"]:
        assert ln["lufs"] == pytest.approx(-27.0, abs=0.5) or ln["lufs"] < -27  # ceiling may hold a spiky take
    assert set(r["stems"]) == {"Hero", "Beast", "Guard", "Crowd"}
    for f in r["stems"].values():
        sr, x = wavfile.read(root / "out" / f)
        assert sr == SR and x.ndim == 2 and x.shape[1] == 2
    # the stereo 44.1 kHz take is resampled and kept stereo for an actor
    sr, x = wavfile.read(root / "out" / "lines" / "sc1_004.wav")
    assert sr == SR and x.ndim == 2 and abs(len(x) - SR) < 50


def test_lines_land_on_the_right_frames(film, stubs):
    root, sheet, voices = film
    _, conv, tts = stubs
    L.run(sheet, voices, root / "out", fps=24, converter=conv, tts=tts)
    tl = otio.adapters.read_from_file(str(root / "out" / "dialogue.otio"))
    starts = {}
    for tr in tl.tracks:
        for c in tr.find_clips():
            if tr.enabled and "start_sample" in c.metadata.get("orrunfx", {}):
                starts[c.name] = c.trimmed_range_in_parent().start_time.to_seconds()
    assert starts["sc1_003"] == pytest.approx(2.25, abs=1 / 24)
    assert starts["sc1_001"] <= 0.5 <= starts["sc1_001"] + 1 / 24
    assert read_otio(root / "out" / "dialogue.otio")


def test_mix_is_the_sum_of_stems(film, stubs):
    root, sheet, voices = film
    _, conv, tts = stubs
    r = L.run(sheet, voices, root / "out", converter=conv, tts=tts)
    out = root / "out"
    _, mix = wavfile.read(out / "dialogue_mix.wav")
    total = sum(wavfile.read(out / f)[1].astype(np.float64) for f in r["stems"].values())
    assert np.allclose(mix, total, atol=1e-5)


def test_missing_profile_named(film, stubs):
    root, sheet, voices = film
    sheet.write_text(sheet.read_text() + "sc1_006,Nobody,4,,hi\n")
    with pytest.raises(LineError, match="Nobody"):
        L.run(sheet, voices, root / "out", converter=stubs[1], tts=stubs[2])


def test_missing_take(film, stubs):
    root, sheet, voices = film
    sheet.write_text("id,character,start,take\nx1,Hero,0,takes/none.wav\n")
    with pytest.raises(LineError, match="not found"):
        L.run(sheet, voices, root / "out", converter=stubs[1], tts=stubs[2])


def test_background_line_needs_text(film, stubs):
    root, sheet, voices = film
    sheet.write_text("id,character,start,take,text\nx1,Guard,0,,\n")
    with pytest.raises(LineError, match="needs text"):
        L.run(sheet, voices, root / "out", converter=stubs[1], tts=stubs[2])


@pytest.mark.parametrize("row, msg", [
    ({"id": "a b", "character": "Hero"}, "line id"),
    ({"id": "", "character": "Hero"}, "line id"),
    ({"id": "../x", "character": "Hero"}, "line id"),
    ({"id": "a", "start": -1}, ">= 0"),
    ({"id": "a", "start": "nan"}, ">= 0"),
    ({"id": "a", "start": "soon"}, "seconds"),
])
def test_bad_rows(tmp_path, row, msg):
    p = tmp_path / "l.json"
    p.write_text(json.dumps([row]))
    with pytest.raises(LineError, match=msg):
        L.load_lines(p)


def test_duplicate_ids(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps({"lines": [{"id": "a", "character": "X"}, {"id": "a", "character": "X"}]}))
    with pytest.raises(LineError, match="unique"):
        L.load_lines(p)


@pytest.mark.parametrize("d, msg", [
    ({"name": "A", "kind": "robot"}, "kind"),
    ({"name": "A", "kind": "creature"}, "reference"),
    ({"name": "A", "kind": "background"}, "tts"),
    ({"name": "A", "fx": "no_such_chain"}, "presets"),
    ({"name": "A", "fx": {"pitch_semitones": 99}}, "two octaves"),
    ({"name": "A", "loudness": -3}, "out of range"),
    ({"name": "A", "colour": "red"}, "unknown keys"),
])
def test_bad_profiles(tmp_path, d, msg):
    p = tmp_path / "v.json"
    p.write_text(json.dumps(d))
    with pytest.raises(Exception, match=msg):
        VoiceProfile.load(p)


def test_unreadable_profile(tmp_path):
    p = tmp_path / "v.json"
    p.write_text("{not json")
    with pytest.raises(LineError, match="cannot read"):
        VoiceProfile.load(p)


def test_profile_fx_file_is_relative_to_the_profile(tmp_path):
    (tmp_path / "chain.json").write_text(json.dumps({"pitch_semitones": -3}))
    (tmp_path / "v.json").write_text(json.dumps({"name": "A", "fx": "chain.json"}))
    assert VoiceProfile.load(tmp_path / "v.json").fx == "chain.json"


def test_custom_loudness_target(film, stubs):
    root, _, voices = film
    v = VoiceProfile.load(voices / "hero.json")
    v.loudness = -20
    ln = L.Line("q1", "Hero", 0.0, str(root / "takes" / "b1.wav"))
    y = L.process_line(ln, v, root, stubs[1], stubs[2])
    assert integrated(y, SR) == pytest.approx(-20, abs=0.3)


def test_empty_sheet(tmp_path, film, stubs):
    _, _, voices = film
    p = tmp_path / "empty.json"
    p.write_text("[]")
    r = L.run(p, voices, tmp_path / "out", converter=stubs[1], tts=stubs[2])
    assert r["lines"] == [] and r["peak"] == 0.0


def test_many_lines_overlapping(tmp_path, film, stubs):
    """Crowd walla: 60 overlapping background lines must all land, spread across overlap lanes."""
    _, _, voices = film
    rows = [{"id": f"w{i:03d}", "character": "Crowd", "start": i * 0.1, "text": "rhubarb"} for i in range(60)]
    p = tmp_path / "walla.json"
    p.write_text(json.dumps(rows))
    r = L.run(p, voices, tmp_path / "out", converter=stubs[1], tts=stubs[2])
    tl = otio.adapters.read_from_file(str(tmp_path / "out" / "dialogue.otio"))
    clip_ids = {c.name for t in tl.tracks if t.enabled for c in t.find_clips()}
    assert len(r["lines"]) == 60 and len(clip_ids) == 60


# -- creatures spoken straight in their voice (TTS clone), no converter ----------------------------------------------
def test_creature_spoken_by_tts_in_its_own_voice(film, stubs):
    root, sheet, voices = film
    calls, conv, tts = stubs
    (voices / "beast.json").write_text(json.dumps({
        "name": "Beast", "kind": "creature", "fx": {"pitch_semitones": -1, "sub_octave": 0.1},
        "tts": {"ref_audio": "beast_ref.wav", "ref_text": "I am the beast."}}))
    sheet.write_text("id,character,start,take,text\n"
                     "b1,Beast,0.5,takes/b1.wav,You should not be here.\n"
                     "b2,Beast,2.0,,Leave.\n")
    r = L.run(sheet, voices, root / "out", converter=conv, tts=tts)
    assert calls.convert == []  # no converter at all
    assert [c[0] for c in calls.clone] == ["You should not be here.", "Leave."]
    assert all(c[1].name == "beast_ref.wav" for c in calls.clone)
    assert [ln["id"] for ln in r["lines"]] == ["b1", "b2"]


def test_spoken_creature_line_needs_text(film, stubs):
    root, sheet, voices = film
    calls, conv, tts = stubs
    (voices / "beast.json").write_text(json.dumps({"name": "Beast", "kind": "creature",
                                                   "tts": {"ref_audio": "beast_ref.wav", "ref_text": "hi"}}))
    sheet.write_text("id,character,start,take,text\nb1,Beast,0.5,takes/b1.wav,\n")
    with pytest.raises(LineError, match="needs text"):
        L.run(sheet, voices, root / "out", converter=conv, tts=tts)


@pytest.mark.parametrize("d, msg", [
    ({"name": "B", "kind": "creature"}, "reference clip to convert to, or tts.ref_audio"),
    ({"name": "B", "kind": "creature", "reference": "r.wav", "tts": {"ref_audio": "r.wav"}}, "not both"),
    ({"name": "B", "kind": "creature", "tts": {"instruct": "a big beast"}}, "tts.ref_audio"),
])
def test_creature_profile_needs_one_way_to_its_voice(tmp_path, d, msg):
    p = tmp_path / "b.json"
    p.write_text(json.dumps(d))
    with pytest.raises(LineError, match=msg):
        VoiceProfile.load(p)


def test_profile_converter_is_checked_and_passed_on(tmp_path, monkeypatch):
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"name": "B", "kind": "creature", "reference": "r.wav", "converter": "rvc"}))
    with pytest.raises(LineError, match="unknown voice converter"):
        VoiceProfile.load(p)
    v = VoiceProfile("B", "creature", reference="r.wav", converter="meanvc", folder=tmp_path)
    v.check()
    write_take(tmp_path / "r.wav")
    write_take(tmp_path / "t.wav")
    got = {}

    def fake_convert(src, ref, out, engine_name=None, **kw):
        got["engine"] = engine_name
        import shutil as sh

        sh.copy(src, out)
        return out

    monkeypatch.setattr("orrunfx.audio.voice.convert.convert", fake_convert)
    L.process_line(L.Line("x1", "B", 0.0, str(tmp_path / "t.wav")), v, tmp_path)
    assert got["engine"] == "meanvc"
