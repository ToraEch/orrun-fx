"""Creature voice chain: settings checks, pitch and formant direction on both engines, odd inputs."""

import json
import sys

import numpy as np
import pytest

from orrunfx.audio.voice import fx
from orrunfx.audio.voice.fx import FxError

from .conftest import SR, centroid, f0_of, vowel


def _has(mod):
    return __import__("importlib").util.find_spec(mod) is not None


ENGINES = ["cepstral",
           pytest.param("praat", marks=pytest.mark.skipif(not _has("parselmouth"), reason="parselmouth missing")),
           pytest.param("world", marks=pytest.mark.skipif(not _has("pyworld"), reason="pyworld not installed"))]
# how far the spectral centroid must move for a 0.78 / 1.3 formant ratio (the cepstral fallback is weaker)
FORMANT_MOVE = {"cepstral": 0.05, "praat": 0.15, "world": 0.12}


@pytest.fixture(params=ENGINES)
def engine(request, monkeypatch):
    monkeypatch.setattr(fx, "engine", lambda: request.param)
    return request.param


def test_every_preset_loads_and_runs():
    x = vowel(0.5)
    for name in fx.PRESETS:
        y = fx.apply(x, SR, name)
        assert y.shape == (1, len(x)) and y.dtype == np.float32 and np.isfinite(y).all(), name


@pytest.mark.parametrize("bad, msg", [
    ({"pitch": 3}, "unknown chain settings"),
    ({"pitch_semitones": 30}, "two octaves"),
    ({"formant_ratio": 0.2}, "formant_ratio"),
    ({"formant_ratio": 3}, "formant_ratio"),
    ({"growl": 1.5}, "growl"),
    ({"breath": -0.1}, "breath"),
    ({"sub_octave": 2}, "sub_octave"),
])
def test_bad_settings_are_refused(bad, msg):
    with pytest.raises(FxError, match=msg):
        fx.load_chain(bad)


def test_unknown_preset_or_missing_file():
    with pytest.raises(FxError, match="presets"):
        fx.load_chain("no_such_preset")


def test_chain_from_json_file(tmp_path):
    p = tmp_path / "abrako.json"
    p.write_text(json.dumps({"pitch_semitones": -4, "pedalboard": [{"type": "Gain", "gain_db": -6}]}))
    assert fx.load_chain(p)["pitch_semitones"] == -4
    assert fx.load_chain(str(p))["pedalboard"][0]["type"] == "Gain"


@pytest.mark.parametrize("spec, msg", [
    ([{"type": "NoSuchPlugin"}], "unknown pedalboard plugin"),
    ([{"type": "Pedalboard"}], "unknown pedalboard plugin"),  # a container, not an effect
    ([{"type": "os"}], "unknown pedalboard plugin"),
    ([{"type": "Gain", "volume": 3}], "Gain"),
])
def test_bad_pedalboard_plugins(spec, msg):
    with pytest.raises(FxError, match=msg):
        fx.apply(vowel(0.1), SR, {"pedalboard": spec})


def test_neutral_is_a_passthrough():
    x = vowel(0.5)
    assert np.allclose(fx.apply(x, SR, "neutral")[0], x, atol=1e-6)


def test_gain(engine):
    x = vowel(0.3, peak=0.1)
    y = fx.apply(x, SR, {"gain_db": 6.0206})
    assert np.allclose(y[0], 2 * x, atol=1e-5)


@pytest.mark.parametrize("f0", [90, 150, 260])
@pytest.mark.parametrize("semis", [-12, -6, 5, 12])
def test_pitch_moves_by_the_right_interval(engine, semis, f0):
    if engine == "cepstral" and f0 * 2 ** (semis / 12) < 50:
        pytest.xfail("the last-resort engine's 2048-point envelope can't follow pitches under 50 Hz")
    x = vowel(1.0, f0=f0)
    y = fx.apply(x, SR, {"pitch_semitones": semis})[0]
    assert f0_of(y) == pytest.approx(f0 * 2 ** (semis / 12), rel=0.03)


def test_unvoiced_take_is_still_shifted(engine):
    """Whispers and noise have no pitch to track; the chain must still run and keep the length."""
    x = np.random.default_rng(3).standard_normal(SR // 2) * 0.1
    y = fx.apply(x, SR, {"pitch_semitones": -7, "formant_ratio": 0.8})
    assert y.shape == (1, len(x)) and np.isfinite(y).all() and np.abs(y).max() > 1e-3


def test_breath_adds_noise_where_the_voice_is(engine):
    x = np.concatenate([vowel(0.5), np.zeros(SR // 2)])
    y = fx.apply(x, SR, {"breath": 0.8})[0]
    assert np.abs(y[: SR // 2] - x[: SR // 2]).mean() > 1e-3
    assert np.abs(y[-SR // 4:]).max() < 0.05


@pytest.mark.parametrize("ratio", [0.78, 1.3])
def test_formants_move_the_right_way_without_moving_pitch(engine, ratio):
    x = vowel(1.0)
    y = fx.apply(x, SR, {"formant_ratio": ratio})[0]
    assert f0_of(y) == pytest.approx(150, rel=0.03)
    c0, c1 = centroid(x), centroid(y)
    m = FORMANT_MOVE[engine]
    assert (c1 < c0 * (1 - m)) if ratio < 1 else (c1 > c0 * (1 + m))


def test_large_creature_is_lower_and_darker_than_small(engine):
    x = vowel(1.0)
    big, small = fx.apply(x, SR, "large_creature")[0], fx.apply(x, SR, "small_creature")[0]
    assert f0_of(big) < 150 < f0_of(small)
    assert centroid(big) < centroid(small)


def test_pitch_down_keeps_formants_when_asked(engine):
    """A lower voice from the same throat: pitch down, formant ratio 1, so the vowel colour stays put."""
    x = vowel(1.0)
    y = fx.apply(x, SR, {"pitch_semitones": -6, "formant_ratio": 1.0})[0]
    assert centroid(y) == pytest.approx(centroid(x), rel=0.2)


def test_stereo_channels_are_processed_and_length_kept(engine):
    x = np.stack([vowel(0.7), vowel(0.7, f0=200)])
    y = fx.apply(x, SR, "small_creature")
    assert y.shape == x.shape


@pytest.mark.parametrize("n", [1, 50, 2048, 2049])
def test_tiny_takes(engine, n):
    y = fx.apply(vowel(1.0)[:n], SR, {"pitch_semitones": -3, "formant_ratio": 0.9, "growl": 0.2, "breath": 0.1})
    assert y.shape == (1, n) and np.isfinite(y).all()


def test_silence_stays_quiet(engine):
    y = fx.apply(np.zeros(SR // 2), SR, "large_creature")
    assert np.isfinite(y).all() and np.abs(y).max() < 1e-3


def test_hot_input_does_not_explode(engine):
    x = np.clip(vowel(0.5, peak=4.0), -1, 1)
    y = fx.apply(x, SR, "growl")
    assert np.isfinite(y).all() and np.abs(y).max() < 4


def test_other_sample_rates(engine):
    for sr in (16000, 22050, 44100, 96000):
        x = vowel(0.6, sr=sr)
        y = fx.apply(x, sr, {"pitch_semitones": -5, "formant_ratio": 0.85})
        assert y.shape == (1, len(x)) and np.isfinite(y).all()


def test_engine_order(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyworld", None)
    if _has("parselmouth"):
        assert fx.engine() == "praat"
    monkeypatch.setitem(sys.modules, "parselmouth", None)
    assert fx.engine() == "cepstral"
    y = fx.apply(vowel(0.5), SR, "large_creature")
    assert np.isfinite(y).all()


def test_fuzzed_chains_never_produce_nan(engine):
    rng = np.random.default_rng(7)
    x = vowel(0.4)
    for _ in range(12):
        c = {"pitch_semitones": float(rng.uniform(-24, 24)), "formant_ratio": float(rng.uniform(0.5, 2.0)),
             "breath": float(rng.uniform(0, 1)), "growl": float(rng.uniform(0, 1)),
             "sub_octave": float(rng.uniform(0, 1))}
        y = fx.apply(x, SR, c)
        assert y.shape == (1, len(x)) and np.isfinite(y).all(), c


# -- body resonance and rasp (shelled creatures) ---------------------------------------------------------------------
def band_energy(y, lo, hi, sr=SR):
    s = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    return s[(f >= lo) & (f < hi)].sum() / s.sum()


def test_body_modes_ring_at_their_frequencies():
    x = vowel(1.0, f0=110, formants=((500, 80), (1500, 120)))
    y = fx.apply(x, SR, {"body": {"modes": [[880, 0.4, 1.0]], "mix": 0.8}})[0]
    assert band_energy(y, 850, 910) > 3 * band_energy(x, 850, 910)
    assert np.sqrt(np.mean(y**2)) == pytest.approx(np.sqrt(np.mean(x**2)), rel=0.35)  # level kept roughly


def test_body_ir_file_is_relative_to_the_chain_file(tmp_path):
    h = np.zeros(4800, np.float32)
    h[0], h[2400] = 1.0, 0.8  # an echo 50 ms later
    from scipy.io import wavfile

    wavfile.write(tmp_path / "shell.wav", SR, h)
    (tmp_path / "chain.json").write_text(json.dumps({"body": {"ir": "shell.wav", "mix": 1.0}}))
    x = np.zeros(SR // 2)
    x[1000] = 0.5
    y = fx.apply(x, SR, tmp_path / "chain.json")[0]
    assert abs(y[3400]) > 0.3 * abs(y[1000]) > 0


@pytest.mark.parametrize("body, msg", [
    ({"mix": 0.5}, "either"),
    ({"ir": "a.wav", "modes": [[100, 0.1, 1]]}, "either"),
    ({"modes": [[100, 0.1]]}, "body mode"),
    ({"modes": [[5, 0.1, 1]]}, "body mode"),
    ({"modes": [[100, 0.1, 1]], "mix": 2}, "mix"),
    ("stone", "either"),
])
def test_bad_body_specs(body, msg):
    with pytest.raises(FxError, match=msg):
        fx.load_chain({"body": body})


def test_missing_body_ir(tmp_path):
    with pytest.raises(FxError, match="no body IR"):
        fx.apply(vowel(0.2), SR, {"body": {"ir": str(tmp_path / "none.wav")}})


def test_rasp_adds_grit_only_while_the_voice_sounds():
    x = np.concatenate([vowel(0.6, formants=((500, 80),)), np.zeros(SR // 2)])
    y = fx.apply(x, SR, {"rasp": 0.8})[0]
    voiced = slice(0, int(0.6 * SR))
    assert band_energy(y[voiced], 2000, 6000) > 2 * band_energy(x[voiced], 2000, 6000)
    assert np.abs(y[-SR // 4:]).max() < 1e-3


def test_rasp_range_checked():
    with pytest.raises(FxError, match="rasp"):
        fx.load_chain({"rasp": 1.5})


def test_stone_creature_is_deterministic(engine):
    x = vowel(0.5)
    assert np.array_equal(fx.apply(x, SR, "stone_creature"), fx.apply(x, SR, "stone_creature"))
