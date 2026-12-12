"""Foley from sim events: spotting, frame-exact placement, Resolve (OTIO) timelines, LoRA datasets."""

import json
import sys
import types

import numpy as np
import pytest
from orrunfx_testing import assert_fast
from scipy.io import wavfile

from orrunfx.audio.foley import dataset, render, spotting, train
from orrunfx.audio.foley.spotting import Cue, SpotSettings, SpottingError, spot
from orrunfx.core.commands import CommandError, Engine

SR = 48000


def hit(t, a="steel", b="concrete", impulse=2.0, **kw):
    return {"time": t, "kind": kw.pop("kind", "impact"), "materials": [a, b], "objects": kw.pop("objects", ["pipe", "floor"]),
            "impulse": impulse, **kw}


def click(path, delay=0.0, sr=SR, length=0.3, freq=2000.0):
    """A test one-shot: silence, then a decaying tone burst."""
    n = int(length * sr)
    x = np.zeros(n, np.float32)
    k = int(delay * sr)
    t = np.arange(n - k) / sr
    x[k:] = 0.5 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 30)
    wavfile.write(path, sr, x)


# -- spotting ---------------------------------------------------------------------------------------------------------
def test_captions_use_the_shared_vocabulary():
    assert spotting.caption("impact", "sheet_steel", "concrete", 5.0) == (
        "hard, metal impact on stone, close perspective, dry studio foley, single sound")
    assert spotting.caption("impact", "concrete", "sheet_steel", 5.0) == spotting.caption("impact", "steel", "brick", 5.0)
    assert "fabric cloth movement" in spotting.caption("cloth", "denim", "wool", 0.1)
    assert "water splash" in spotting.caption("splash", "water", "", 30.0)
    assert spotting.caption("scrape", "wood", "stone", 1.0, speed=3.0).count("fast") == 1


def test_intensity_and_gain_are_monotonic():
    imps = [0.001, 0.05, 0.5, 5, 50, 500]
    gains = [spotting.gain_db(i) for i in imps]
    assert gains == sorted(gains) and gains[-1] == 12.0 and spotting.gain_db(2.0) == 0.0
    assert [spotting.intensity(i) for i in imps] == ["very soft", "soft", "medium", "hard", "very hard", "very hard"]


def test_family_mapping():
    assert spotting.family("Sheet_Steel") == "metal" and spotting.family("denim") == "fabric"
    assert spotting.family("mystery") == "object" and spotting.family(None) == "object"


def test_bounces_merge_and_quiet_contacts_drop():
    evs = [hit(1.0), hit(1.01), hit(1.02, impulse=8.0), hit(1.5), hit(2.0, impulse=0.0001)]
    cues = spot(evs)
    assert [round(c.start, 3) for c in cues] == [1.0, 1.5]
    assert cues[0].events == 3 and cues[0].gain_db == pytest.approx(spotting.gain_db(8.0))


def test_different_pairs_never_merge():
    cues = spot([hit(1.0), hit(1.0, objects=["cup", "table"], a="ceramic", b="wood")])
    assert len(cues) == 2 and len({c.track for c in cues}) == 2


def test_continuous_events_join_into_one_cue_with_their_length():
    evs = [hit(0.5, kind="scrape", duration=0.2, a="wood", b="stone", tangential_speed=0.5),
           hit(0.71, kind="scrape", duration=0.3, a="wood", b="stone")]
    (c,) = spot(evs)
    assert c.kind == "scrape" and c.duration == pytest.approx(0.51) and "slow" in c.prompt


def test_density_is_capped_loudest_first():
    evs = [hit(1.0 + k * 0.001, objects=[f"o{k}", "floor"], impulse=1 + k) for k in range(200)]
    cues = spot(evs, SpotSettings(max_cues_per_second=10))
    assert len(cues) == 10 and min(c.gain_db for c in cues) >= spotting.gain_db(191)


def test_seeds_are_stable_and_cues_sorted():
    evs = [hit(2.0), hit(0.5), hit(1.0, a="glass")]
    a, b = spot(evs), spot(list(reversed(evs)))
    assert [c.seed for c in a] == [c.seed for c in b] and [c.start for c in a] == [0.5, 1.0, 2.0]
    assert spot(evs, SpotSettings(seed=1))[0].seed != a[0].seed


@pytest.mark.parametrize("bad", [{"kind": "impact"}, hit(-1.0), hit(1.0, impulse=float("nan")),
                                 {"time": float("inf")}])
def test_bad_events_are_refused(bad):
    with pytest.raises((SpottingError, ValueError)):
        spot([bad])


def test_aliases_and_alternate_fields():
    (c,) = spot([{"t": 1.0, "kind": "fracture", "material_a": "glass", "material_b": "stone", "impulse": 3}])
    assert c.kind == "break" and "glass breaking on stone" in c.prompt
    (d,) = spot([{"time": 1.0, "kind": "slip", "end": 1.4, "materials": ["rubber"]}])
    assert d.kind == "slide" and d.duration == pytest.approx(0.4)


def test_load_events_formats(tmp_path):
    evs = [hit(1.0), hit(2.0)]
    (tmp_path / "a.json").write_text(json.dumps(evs))
    (tmp_path / "b.json").write_text(json.dumps({"events": evs}))
    (tmp_path / "c.jsonl").write_text("\n".join(json.dumps(e) for e in evs))
    (tmp_path / "d.csv").write_text("time,kind,materials,impulse\n1.0,impact,steel|concrete,2\n2.0,impact,steel|concrete,2\n")
    for f in "a.json", "b.json", "c.jsonl", "d.csv":
        assert len(spot(spotting.load_events(tmp_path / f))) == 2, f
    (tmp_path / "e.json").write_text('"nope"')
    with pytest.raises(SpottingError):
        spotting.load_events(tmp_path / "e.json")


def test_cue_sheet_timecode():
    (c,) = spot([hit(3661.5)])
    row = spotting.cue_sheet([c], fps=24)[0]
    assert row["timecode"] == "01:01:01:12" and row["frame"] == pytest.approx(87876.0)


def test_track_grouping_options():
    evs = [hit(1.0), hit(2.0, a="glass", objects=["cup", "floor"])]
    assert {c.track for c in spot(evs, SpotSettings(tracks="one"))} == {"foley"}
    assert {c.track for c in spot(evs, SpotSettings(tracks="object"))} == {"pipe", "cup"}
    with pytest.raises(SpottingError):
        spot(evs, SpotSettings(tracks="colour"))


# -- placement -------------------------------------------------------------------------------------------------------
class Fixed:
    """A generator that returns a click after a random-length silence, like a model that is late."""

    name = "fixed"

    def __init__(self, sr=44100, mono=True):
        self.sr, self.mono, self.calls = sr, mono, 0

    def generate(self, prompt, duration, seed):
        self.calls += 1
        rng = np.random.default_rng(seed)
        pre = int(rng.uniform(0.0, 0.2) * self.sr)
        n = int(duration * self.sr) + pre
        t = np.arange(n - pre) / self.sr
        x = np.zeros(n)
        x[pre:] = 0.5 * np.sin(2 * np.pi * 1500 * t) * np.exp(-t * 20)
        return self.sr, (x[None] if self.mono else np.stack([x, x * 0.5]))


@pytest.mark.parametrize("gen_sr", [44100, 48000, 22050])
def test_every_hit_lands_on_its_sample(gen_sr):
    times = [0.1, 0.5417, 1.0, 2.123456, 3.3]
    cues = spot([hit(t, objects=[f"o{k}", "floor"]) for k, t in enumerate(times)], SpotSettings(tracks="object"))
    res = render.render(cues, Fixed(gen_sr), length=4.0)
    assert len(res.stems) == 5
    for t, p in zip(times, res.placed, strict=True):
        stem = res.stems[p["track"]]
        assert stem.shape == (2, 4 * SR)
        assert p["start_sample"] == round(t * SR)
        seg = np.abs(stem[0, p["start_sample"] - 48: p["start_sample"] + 48])
        found = p["start_sample"] - 48 + int(np.argmax(seg > 0.5 * 10 ** (-30 / 20) * 0.5 * 0.9))
        assert abs(found - p["start_sample"]) <= 3, (t, found)  # within 3 samples: 0.06 ms
        assert not np.abs(stem[0, p["start_sample"] - 200: p["start_sample"] - 2]).any()


def test_gain_follows_the_impulse():
    soft = render.render(spot([hit(0.1, impulse=0.05)]), Fixed(), length=1.0)
    hard = render.render(spot([hit(0.1, impulse=5.0)]), Fixed(), length=1.0)
    ratio = np.abs(hard.mix).max() / np.abs(soft.mix).max()
    assert 20 * np.log10(ratio) == pytest.approx(40.0, abs=0.5)


def test_continuous_cues_fill_their_length_with_a_fade():
    cues = spot([hit(0.2, kind="scrape", duration=2.0, a="wood", b="stone")])
    x = render.fit(np.ones((1, SR)), SR, cues[0])
    assert x.shape[1] == round(cues[0].duration * SR) and x[0, -1] == 0.0
    assert np.all(x[0, : x.shape[1] - 500] > 0.9)  # looped, no gaps


def test_cues_past_the_end_are_dropped_safely():
    res = render.render(spot([hit(5.0)]), Fixed(), length=1.0)
    assert not res.mix.any() and res.placed[0]["start_sample"] == 5 * SR


def test_generator_nan_is_an_error():
    class Bad:
        name = "bad"

        def generate(self, p, d, s):
            return SR, np.full((1, SR), np.nan)

    with pytest.raises(render.RenderError, match="NaN"):
        render.render(spot([hit(0.1)]), Bad())


def test_cache_avoids_regenerating(tmp_path):
    g = Fixed()
    cues = spot([hit(0.1), hit(0.6, a="glass", objects=["a", "b"])])
    render.render(cues, g, cache_dir=tmp_path)
    render.render(cues, g, cache_dir=tmp_path)
    assert g.calls == 2


def test_onset_of_silence_and_of_a_click():
    assert render.onset(np.zeros((2, 100)), SR) == 0
    x = np.zeros(SR)
    x[1234:] = 0.3
    assert render.onset(x, SR) == 1234


# -- outputs ---------------------------------------------------------------------------------------------------------
def test_outputs_and_resolve_timeline(tmp_path):
    from orrunfx.audio.acoustics.pipeline import read_wav
    from orrunfx.audio.foley import timeline

    cues = spot([hit(0.25), hit(1.0123, a="glass", objects=["cup", "floor"]),
                 hit(1.05, a="glass", objects=["cup", "floor"], impulse=50),  # overlaps the cup hit before it
                 hit(1.5, kind="cloth", a="denim", b="", impulse=0.1)])
    res = render.render(cues, Fixed(), length=2.5, clip_dir=tmp_path / "clips")
    out = render.write_outputs(res, cues, tmp_path, fps=25, generator="fixed")
    assert set(out["stems"]) == {"metal+stone", "glass+stone", "fabric"} and out["timeline"] == "foley.otio"
    sr, mix = wavfile.read(tmp_path / "foley_mix.wav")
    assert sr == SR and mix.shape == (int(2.5 * SR), 2)
    tl = timeline.read_otio(tmp_path / "foley.otio")
    assert sorted(tl["markers"]) == pytest.approx([0.25, 1.0123, 1.05, 1.5], abs=1e-4)
    assert {"foley glass+stone", "foley glass+stone 2", "stem fabric"} <= set(tl["tracks"])
    assert not tl["tracks"]["stem fabric"]["enabled"]
    checked = 0
    for tr in tl["tracks"].values():
        for c in tr["clips"]:
            if not c["meta"]:
                continue
            # snapped to a frame, and the sound inside the file starts exactly at the hit
            assert c["position"] * 25 == pytest.approx(round(c["position"] * 25))
            clip, rate = read_wav(c["path"])
            lead = render.onset(clip, rate)
            assert c["position"] * SR + lead == pytest.approx(c["meta"]["start_sample"], abs=2)
            checked += 1
    assert checked == 4
    sheet = json.loads((tmp_path / "cues.json").read_text())
    assert sheet["fps"] == 25 and len(sheet["cues"]) == 4


def test_frame_align():
    from orrunfx.audio.foley import timeline

    x, f0, frames = timeline.frame_align(np.ones((2, 100)), SR, 1.03, 24)
    assert f0 == 24 and x.shape[1] == frames * 2000 and int(np.argmax(x[0] > 0)) == round(1.03 * SR) - 48000


def test_library_generator_picks_by_words(tmp_path):
    click(tmp_path / "glass_break_big.wav", freq=5000)
    click(tmp_path / "metal_hit_concrete.wav", freq=500)
    (tmp_path / "other.wav").write_bytes(b"")  # unreadable files are not picked first
    (tmp_path / "other.wav").unlink()
    g = render.LibraryGenerator(tmp_path)
    sr, x = g.generate(spotting.caption("impact", "steel", "concrete", 2.0), 1.0, 0)
    spec = np.abs(np.fft.rfft(x[0]))
    assert np.fft.rfftfreq(len(x[0]), 1 / sr)[np.argmax(spec)] == pytest.approx(500, abs=20)
    with pytest.raises(render.RenderError):
        render.LibraryGenerator(tmp_path / "empty")


def test_stable_audio_generator_uses_the_real_api(monkeypatch):
    calls = {}

    class FakeModel:
        class model:
            sample_rate = 44100

        def load_lora(self, paths):
            calls["lora"] = paths

        def generate(self, **kw):
            calls["kw"] = kw
            import types as _t

            arr = np.zeros((1, 2, 44100), np.float32)
            return _t.SimpleNamespace(detach=lambda: _t.SimpleNamespace(float=lambda: _t.SimpleNamespace(
                cpu=lambda: _t.SimpleNamespace(numpy=lambda: arr))))

    class SAM:
        @staticmethod
        def from_pretrained(name, device=None):
            calls["name"] = name
            return FakeModel()

    monkeypatch.delenv("ORRUNFX_SA3_PYTHON", raising=False)
    monkeypatch.setitem(sys.modules, "stable_audio_3", types.SimpleNamespace(StableAudioModel=SAM))
    g = render.StableAudioGenerator(lora=["foley.safetensors"], steps=8)
    sr, x = g.generate("hard, metal impact on stone", 0.4, 2**40)
    assert sr == 44100 and x.shape == (2, 44100) and calls["name"] == "small-sfx"
    assert calls["lora"] == ["foley.safetensors"] and calls["kw"]["duration"] == 3.0 and calls["kw"]["steps"] == 8
    assert 0 <= calls["kw"]["seed"] < 2**31 and "foley" in g.name
    g.generate("x", 1.75, 1)
    assert calls["kw"]["duration"] == 3.0  # whole seconds, at least 3: shorter requests come out as noise
    g.generate("x", 4.2, 1)
    assert calls["kw"]["duration"] == 5.0


def test_stable_audio_missing_says_how_to_install(monkeypatch):
    monkeypatch.delenv("ORRUNFX_SA3_PYTHON", raising=False)
    monkeypatch.setitem(sys.modules, "stable_audio_3", None)
    with pytest.raises(render.RenderError, match="pip install"):
        render.StableAudioGenerator().generate("x", 1.0, 0)


FAKE_SA3 = """
import json, os, numpy as np
LOG = os.environ["FAKE_SA3_LOG"]
class _Inner:
    sample_rate = 44100
class StableAudioModel:
    model = _Inner()
    @classmethod
    def from_pretrained(cls, name, device=None):
        with open(LOG, "a") as f:
            f.write(json.dumps({"load": name, "device": device}) + "\\n")
        return cls()
    def load_lora(self, paths):
        with open(LOG, "a") as f:
            f.write(json.dumps({"lora": paths}) + "\\n")
    def generate(self, **kw):
        with open(LOG, "a") as f:
            f.write(json.dumps({"gen": kw}) + "\\n")
        if kw["prompt"] == "boom":
            raise RuntimeError("CUDA out of memory")
        import sys
        sys.stderr.write("x" * 200000)  # a chatty progress bar must not stall the worker
        n = int(kw["duration"] * 44100)
        return np.full((1, 2, n), 0.25, np.float32)
"""


@pytest.fixture
def sa3_python(tmp_path, monkeypatch):
    pkg = tmp_path / "fake_site"
    pkg.mkdir()
    (pkg / "stable_audio_3.py").write_text(FAKE_SA3)
    log = tmp_path / "sa3.log"
    monkeypatch.setenv("PYTHONPATH", str(pkg))
    monkeypatch.setenv("FAKE_SA3_LOG", str(log))
    monkeypatch.setenv("ORRUNFX_SA3_PYTHON", sys.executable)
    monkeypatch.setitem(sys.modules, "stable_audio_3", None)  # never imported in-process
    return lambda: [json.loads(line) for line in log.read_text().splitlines()]


def test_stable_audio_runs_in_its_own_python_and_loads_once(sa3_python, tmp_path):
    lora = tmp_path / "foley.safetensors"
    g = render.StableAudioGenerator(lora=[str(lora)], steps=8)
    try:
        sr, x = g.generate("hard, metal impact on stone", 0.4, 2**40)
        sr2, y = g.generate("wood scrape", 4.2, 3)
    finally:
        g.close()
    assert sr == sr2 == 44100 and x.shape == (2, 3 * 44100) and y.shape == (2, 5 * 44100)
    assert np.allclose(x, 0.25, atol=1e-4)
    log = sa3_python()
    assert sum("load" in e for e in log) == 1 and log[0]["load"] == "small-sfx"
    assert log[1]["lora"] == [str(lora.resolve())]
    gens = [e["gen"] for e in log if "gen" in e]
    assert [g_["duration"] for g_ in gens] == [3.0, 5.0] and gens[0]["steps"] == 8 and gens[0]["seed"] < 2**31


def test_stable_audio_worker_errors_are_reported_and_it_keeps_going(sa3_python):
    g = render.StableAudioGenerator()
    try:
        with pytest.raises(render.RenderError, match="CUDA out of memory"):
            g.generate("boom", 1.0, 0)
        assert g.generate("ok", 1.0, 0)[1].shape == (2, 3 * 44100)
    finally:
        g.close()
    g.close()  # twice is fine


def test_stable_audio_worker_that_cannot_start(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_SA3_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "empty"))
    monkeypatch.setitem(sys.modules, "stable_audio_3", None)
    with pytest.raises(render.RenderError, match="No module named 'stable_audio_3'"):
        render.StableAudioGenerator().generate("x", 1.0, 0)


# -- datasets and training -------------------------------------------------------------------------------------------
def licence(folder, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    d = {"name": "our sessions", "commercial": True, "ai_training": True, **kw}
    (folder / "licence.json").write_text(json.dumps(d))


def test_dataset_slices_captions_and_records_provenance(tmp_path):
    src = tmp_path / "ours"
    licence(src)
    sr = 48000
    x = np.zeros(int(3.0 * sr), np.float32)
    for t0 in (0.2, 1.1, 2.2):  # three knocks in one take
        k = int(t0 * sr)
        tt = np.arange(int(0.3 * sr)) / sr
        x[k:k + len(tt)] = 0.6 * np.sin(2 * np.pi * 800 * tt) * np.exp(-tt * 25)
    wavfile.write(src / "IMPTWood_Door knock hard.wav", sr, x)
    click(src / "glass.wav")
    (src / "glass.txt").write_text("hard, glass breaking on stone, close perspective, dry studio foley, single sound")
    out = dataset.build([src], tmp_path / "ds")
    assert out["clips"] == 4 and not out["refused"]
    caps = sorted((tmp_path / "ds").glob("*.txt"))
    assert len(caps) == 4 and "hard, wood impact on object" in caps[0].read_text()
    rate, clip = wavfile.read(sorted((tmp_path / "ds").glob("*.wav"))[0])
    assert rate == 44100 and clip.ndim == 2 and np.abs(clip).max() == pytest.approx(0.89, rel=1e-3)
    man = json.loads((tmp_path / "ds" / "manifest.json").read_text())
    assert man["items"][1]["range"][0] == pytest.approx(1.1, abs=0.01) and man["items"][0]["licence"] == "our sessions"


@pytest.mark.parametrize("lic", [None, {"ai_training": False}, {"commercial": False}, "broken"])
def test_dataset_refuses_unlicensed_sounds(tmp_path, lic):
    src = tmp_path / "lib"
    src.mkdir()
    click(src / "a.wav")
    if lic == "broken":
        (src / "licence.json").write_text("{")
    elif lic is not None:
        licence(src, **lic)
    out = dataset.build([src], tmp_path / "ds")
    assert out["clips"] == 0 and len(out["refused"]) == 1


def test_caption_from_names():
    c = dataset.caption_from_name
    assert c("IMPTMetl_Steel pipe hit concrete hard_TS") .startswith("hard, metal impact on stone")
    assert c("Cloth rustle denim soft").startswith("soft, fabric cloth movement")
    assert c("big splash").startswith("hard, water splash")


def test_slice_onsets_edge_cases():
    assert dataset.slice_onsets(np.zeros((1, 1000)), 48000) == []
    assert dataset.slice_onsets(np.ones((1, 10)), 48000) == []


def test_train_plan_and_command(tmp_path):
    p = train.plan(tmp_path, tmp_path / "out")
    assert "--model small-sfx-base" in p["command"] and "--exclude seconds_total" in p["command"]
    assert p["warning"] and p["estimate_minutes_4090"] < 30 and p["estimate_pod_usd"] < 1
    with pytest.raises(ValueError):
        train.command(tmp_path, tmp_path, train.LoraSettings(model="huge"))
    with pytest.raises(FileNotFoundError):
        train.run(tmp_path, tmp_path, sa3_root=str(tmp_path))


# -- commands and MCP ------------------------------------------------------------------------------------------------
def test_engine_foley_commands(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    click(lib / "metal_hit_stone.wav")
    ev = tmp_path / "events.json"
    ev.write_text(json.dumps([hit(0.5), hit(1.0)]))
    e = Engine()
    sheet = e.foley_spot(str(ev))
    assert sheet["count"] == 2 and sheet["tracks"] == ["metal+stone"]
    out = e.foley_render(str(ev), str(tmp_path / "out"), generator="library", library=str(lib), length=2.0)
    assert out["timeline"] == "foley.otio" and (tmp_path / "out" / "foley_mix.wav").is_file()
    ir = np.zeros((2, 4800), np.float32)
    ir[:, 0] = 1.0
    wavfile.write(tmp_path / "ir.wav", SR, ir.T)
    out2 = e.foley_render(str(ev), str(tmp_path / "out2"), generator="library", library=str(lib), length=2.0,
                          room_ir=str(tmp_path / "ir.wav"))
    a, b = wavfile.read(tmp_path / "out" / "foley_mix.wav")[1], wavfile.read(tmp_path / "out2" / "foley_mix.wav")[1]
    assert np.allclose(a, b, atol=1e-6) and out2["cues"] == 2  # a unit IR changes nothing
    with pytest.raises(CommandError):
        e.foley_render(str(ev), str(tmp_path / "o3"), generator="library")
    with pytest.raises(CommandError):
        e.foley_render(str(ev), str(tmp_path / "o3"), generator="theremin")
    with pytest.raises(CommandError):
        e.foley_spot(str(tmp_path / "missing.json"))
    assert e.foley_train_plan(str(tmp_path), str(tmp_path / "lora"))["clips"] >= 0


@pytest.mark.slow
def test_ten_thousand_events_render_quickly(tmp_path):
    import time

    rng = np.random.default_rng(0)
    evs = [hit(float(t), objects=[f"o{k % 50}", "floor"], impulse=float(i))
           for k, (t, i) in enumerate(zip(rng.uniform(0, 120, 10_000), rng.lognormal(0, 2, 10_000), strict=True))]
    t0 = time.time()
    cues = spot(evs)
    res = render.render(cues, Fixed(), length=121.0, cache_dir=tmp_path)
    assert np.all(np.isfinite(res.mix)) and len(cues) > 1000
    assert_fast(time.time() - t0, 120, "10k foley events")


def test_cli_foley(tmp_path, capsys):
    from orrunfx.audio.cli import main

    lib = tmp_path / "lib"
    lib.mkdir()
    click(lib / "metal_hit_stone.wav")
    ev = tmp_path / "ev.json"
    ev.write_text(json.dumps([hit(0.5)]))
    assert main(["foley-spot", str(ev)]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 1
    assert main(["foley-render", str(ev), str(tmp_path / "o"), "--generator", "library", "--library", str(lib)]) == 0
    assert json.loads(capsys.readouterr().out)["timeline"] == "foley.otio"
    assert main(["foley-render", str(ev), str(tmp_path / "o"), "--generator", "library"]) == 2
    capsys.readouterr()
    assert main(["foley-train-plan", str(tmp_path), str(tmp_path / "l")]) == 0
    assert "small-sfx-base" in json.loads(capsys.readouterr().out)["command"]
    assert main(["foley-dataset", str(lib), "--out", str(tmp_path / "ds")]) == 0
    assert "licence.json" in json.loads(capsys.readouterr().out)["refused"][0]


def test_reads_the_sound_engines_event_lists(tmp_path):
    """The physical sound engine's events.json (orrunfx.audio.events) is the foley input as is."""
    ev = pytest.importorskip("orrunfx.audio.events")
    el = ev.EventList([
        ev.SoundEvent(0.5, "impact", "pipe", "ground", "steel", "concrete", (0, 0, 0), (0, 0, 1), 2.0, 3.0, 0.1),
        ev.SoundEvent(1.0, "slide", "crate", "ground", "oak", "concrete", (0, 0, 0), (0, 0, 1), 0.5, 0.1, 2.0,
                      duration=0.8),
        ev.SoundEvent(2.0, "splash", "rock", "tank", "granite", "water", (0, 0, 0), (0, 0, 1), 5.0, 4.0, 0.0),
    ])
    el.to_json(tmp_path / "events.json")
    cues = spot(spotting.load_events(tmp_path / "events.json"), SpotSettings())
    assert [c.kind for c in cues] == ["impact", "slide", "splash"]
    assert cues[0].objects == ("pipe", "ground")
    assert "wood slide on stone, fast" in cues[1].prompt and cues[1].duration == pytest.approx(0.8)
    assert "water splash" in cues[2].prompt


def test_cache_key_changes_with_the_cache_version(tmp_path, monkeypatch):
    """Clips cached before a generator fix must not come back after it."""
    calls = []

    class G:
        name = "g"

        def generate(self, prompt, duration, seed):
            calls.append(1)
            return SR, np.ones((1, 100), np.float32)

    c = spotting.Cue("c1", 0.0, 0.5, "impact", "p", 0.0, 1, ("a", "b"), ("x", "y"), (0, 0, 0))
    render._cached(G(), c, tmp_path)
    render._cached(G(), c, tmp_path)
    assert len(calls) == 1
    monkeypatch.setattr(render, "CACHE_VERSION", render.CACHE_VERSION + 1)
    render._cached(G(), c, tmp_path)
    assert len(calls) == 2


@pytest.mark.parametrize("path", [".", ":", "a\0b"])
def test_a_path_that_is_not_a_readable_file_is_a_command_error(path):
    # the fuzz test found these on Windows: a folder, a name the system refuses, a NUL in the name
    with pytest.raises(CommandError):
        Engine().foley_spot(path)


def test_unreadable_events_path_is_a_clear_error(tmp_path):
    # the command fuzzer found ":" (refused by Windows) and "." (a folder) crashing foley_spot
    from orrunfx.audio.foley.spotting import SpottingError, load_events

    with pytest.raises(SpottingError):
        load_events(tmp_path)  # a folder
    (tmp_path / "bin.json").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(SpottingError):
        load_events(tmp_path / "bin.json")
