import numpy as np
import pytest

from orrunfx.audio.acoustics import metrics


def decay_noise(t60, fs=48000, seconds=None, seed=0):
    seconds = seconds or 1.5 * t60
    n = int(seconds * fs)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    return rng.standard_normal(n) * 10 ** (-3 * t / t60)


@pytest.mark.parametrize("t60", [0.3, 1.0, 2.5])
def test_decay_times_of_a_known_exponential(t60):
    d = metrics.decay(decay_noise(t60), 48000)
    assert d["t20_s"] == pytest.approx(t60, rel=0.05)
    assert d["t30_s"] == pytest.approx(t60, rel=0.05)
    assert d["edt_s"] == pytest.approx(t60, rel=0.12)


def test_band_decay():
    d = metrics.decay(decay_noise(1.2), 48000, 1000)
    assert d["t30_s"] == pytest.approx(1.2, rel=0.08)


def test_a_bare_impulse_is_all_clarity():
    x = np.zeros(48000)
    x[100] = 1.0
    c = metrics.clarity(x, 48000)
    assert c["d50"] == 1.0 and c["c50_db"] is None
    assert metrics.drr(x, 48000) is None


def test_silence_gives_none_not_nan():
    r = metrics.report(np.zeros(4800), 48000)
    assert r["broadband"]["t30_s"] is None and r["broadband"]["c80_db"] is None


def test_drr_of_impulse_plus_tail():
    x = decay_noise(0.5) * 0.01
    x[:240] = 0.0
    x[0] = 1.0
    expected = 10 * np.log10(1.0 / (x[1:] ** 2).sum())
    assert metrics.drr(x, 48000) == pytest.approx(expected, abs=0.1)


def test_too_short_a_decay_returns_none():
    x = decay_noise(5.0, seconds=0.2)  # never falls 35 dB
    assert metrics.decay(x, 48000)["t30_s"] is None


def test_band_above_nyquist_is_empty():
    assert metrics.decay(decay_noise(1.0, fs=16000), 16000, 8000)["t30_s"] is None
