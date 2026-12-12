"""assembly-new: a shot folder becomes an assembly file, then a first mix, with no hand editing."""

import json

import pytest

from orrunfx.audio.assembly import autospot, mix
from orrunfx.audio.assembly.project import Assembly, AssemblyError, gather
from orrunfx.core.commands import CommandError, Engine

from .test_assembly import SR, burst, room, speechy, tone


@pytest.fixture
def shot(tmp_path):
    s = tmp_path / "sh010"
    (s / "sim").mkdir(parents=True)
    (s / "sim" / "events.json").write_text(json.dumps({"version": 1, "events": [
        {"time": 1.0, "kind": "impact", "a": "pipe", "b": "ground", "material_a": "steel", "material_b": "concrete",
         "impulse": 2.0, "normal_speed": 3.0, "tangential_speed": 0.0}]}))
    snd = s / "sim" / "sound"
    snd.mkdir()
    for n in ("box_0", "floor", "mix"):
        burst(snd / f"{n}.wav", 2.0, amp=0.05)
    (snd / "report.json").write_text(json.dumps({"files": ["box_0.wav", "floor.wav", "mix.wav"], "gain": 1.0,
                                                 "seconds": 2.0, "settings": {"rate": SR}, "device": "cpu"}))
    (s / "voices").mkdir()
    (s / "voices" / "hero.json").write_text(json.dumps({"name": "Hero", "kind": "actor"}))
    (s / "takes").mkdir()
    speechy(s / "takes" / "t1.wav")
    (s / "lines.csv").write_text("id,character,start,take\nl1,Hero,0.5,takes/t1.wav\n")
    (s / "music").mkdir()
    tone(s / "music" / "theme.wav", 4.0, channels=2)
    (s / "irs").mkdir()
    room(s / "irs" / "actor__Camera.stereo.wav")
    (s / "foley_out").mkdir()
    (s / "foley_out" / "foley.otio").write_text("{}")  # made from the events above: not listed twice
    lib = tmp_path / "lib"
    lib.mkdir()
    burst(lib / "metal_hit_stone.wav")
    return s, lib


def test_scan_finds_everything(shot):
    s, lib = shot
    res = autospot.scan(s, library=str(lib))
    kinds = [next(k for k in ("events", "sound", "lines", "otio", "music") if k in i) for i in res["assembly"]["inputs"]]
    assert sorted(kinds) == ["events", "lines", "music", "sound"]
    assert res["found"]["rooms"] == ["irs/actor__Camera.stereo.wav"]
    assert res["assembly"]["rooms"]["D"]["ir"] == "irs/actor__Camera.stereo.wav"
    ev = next(i for i in res["assembly"]["inputs"] if "events" in i)
    assert ev["generator"] == "library" and ev["library"] == str(lib)


def test_new_then_render_end_to_end(shot):
    s, lib = shot
    r = autospot.new(s, library=str(lib))
    a = Assembly.load(r["assembly"])
    els = gather(a)
    assert {e.bus for e in els} == {"D", "M", "E"}
    names = {e.name for e in els}
    assert {"box_0", "floor"} <= names and "mix" not in names  # the engine's own mix is not doubled
    res = mix.render(a, els)
    assert res.report["loudness"]["dialogue"] == pytest.approx(-27, abs=0.7)
    out = mix.write(res, a, s / "sh010_mix")
    assert (s / "sh010_mix" / out["timeline"]).is_file()
    # a second scan ignores what the first run produced
    again = autospot.scan(s, library=str(lib))
    assert len(again["assembly"]["inputs"]) == len(a.inputs)


def test_existing_assembly_is_kept(shot):
    s, lib = shot
    autospot.new(s, library=str(lib))
    with pytest.raises(AssemblyError, match="exists"):
        autospot.new(s, library=str(lib))
    assert autospot.new(s, library=str(lib), overwrite=True)["inputs"] == 4


def test_lines_without_voices(tmp_path):
    (tmp_path / "lines.csv").write_text("id,character,start,take\n")
    with pytest.raises(AssemblyError, match="voices"):
        autospot.scan(tmp_path)


def test_empty_and_missing_folders(tmp_path):
    with pytest.raises(AssemblyError, match="nothing to assemble"):
        autospot.scan(tmp_path)
    with pytest.raises(AssemblyError, match="no such folder"):
        autospot.scan(tmp_path / "nope")


def test_otio_from_elsewhere_is_used(tmp_path):
    (tmp_path / "from_editor").mkdir()
    (tmp_path / "from_editor" / "dialogue.otio").write_text("{}")
    (tmp_path / "fx.otio").write_text("{}")
    ins = autospot.scan(tmp_path)["assembly"]["inputs"]
    assert {"otio": "from_editor/dialogue.otio", "bus": "D"} in ins and {"otio": "fx.otio", "bus": "E"} in ins


def test_json_that_is_not_a_sound_report_is_ignored(tmp_path):
    (tmp_path / "report.json").write_text(json.dumps({"loudness": {}}))
    (tmp_path / "music").mkdir()
    tone(tmp_path / "music" / "a.wav", 1.0)
    ins = autospot.scan(tmp_path)["assembly"]["inputs"]
    assert ins == [{"music": "music/a.wav", "start": 0}]


def test_engine_and_cli(shot, capsys):
    from orrunfx.audio.cli import main

    s, lib = shot
    r = Engine().assembly_new(str(s), library=str(lib))
    assert r["inputs"] == 4
    with pytest.raises(CommandError, match="exists"):
        Engine().assembly_new(str(s))
    assert main(["assembly-new", str(s), "--library", str(lib), "--overwrite"]) == 0
    assert json.loads(capsys.readouterr().out)["inputs"] == 4
