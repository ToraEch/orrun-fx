"""BS.1770 loudness against the standard's own reference points."""

import numpy as np
import pytest

from orrunfx.audio.voice.loudness import DIALOGUE_LUFS, integrated, normalise

SR = 48000


def sine(dbfs, seconds=5.0, f=997.0, sr=SR, channels=1):
    t = np.arange(int(seconds * sr)) / sr
    x = 10 ** (dbfs / 20) * np.sin(2 * np.pi * f * t)
    return np.tile(x, (channels, 1))


def test_full_scale_997hz_in_one_channel_is_minus_3_01():
    """BS.1770-4: a 0 dBFS 997 Hz sine in one channel reads -3.01 LKFS."""
    assert integrated(sine(0), SR) == pytest.approx(-3.01, abs=0.05)


def test_minus_23_dbfs_stereo_reads_minus_23():
    assert integrated(sine(-23, channels=2), SR) == pytest.approx(-23.0, abs=0.1)


@pytest.mark.parametrize("sr", [44100, 48000, 96000])
def test_sample_rates(sr):
    assert integrated(sine(-20, sr=sr, channels=2), sr) == pytest.approx(-20.0, abs=0.15)


def test_gates_ignore_silence():
    """Absolute and relative gates: a tone with long silence reads like the tone alone (the few 400 ms blocks
    that straddle the tone's end count, as the standard says, so it reads slightly lower)."""
    x = np.concatenate([sine(-20)[0], np.zeros(SR * 20)])
    assert integrated(x, SR) == pytest.approx(integrated(sine(-20), SR), abs=0.25)


def test_relative_gate_drops_quiet_parts():
    x = np.concatenate([sine(-20)[0], sine(-45, seconds=5)[0]])
    assert integrated(x, SR) == pytest.approx(integrated(sine(-20), SR), abs=0.3)


@pytest.mark.parametrize("x", [np.zeros(SR), np.zeros(100), np.zeros(0), sine(-10, seconds=0.3)])
def test_silence_and_short_signals_are_minus_inf(x):
    assert integrated(x, SR) == float("-inf")


def test_normalise_hits_the_target():
    y, g = normalise(sine(-40, channels=2), SR)
    assert integrated(y, SR) == pytest.approx(DIALOGUE_LUFS, abs=0.1)
    assert g == pytest.approx(DIALOGUE_LUFS + 40, abs=0.2)


def test_normalise_respects_the_peak_ceiling():
    """A spiky take can't reach the target without clipping: the ceiling wins."""
    x = np.zeros(SR * 3)
    x[::4800] = 0.5
    y, _ = normalise(x, SR, target=-10)
    assert np.abs(y).max() == pytest.approx(10 ** (-1 / 20), rel=1e-3)


def test_normalise_silence_is_untouched():
    y, g = normalise(np.zeros((2, SR)), SR)
    assert g == 0.0 and not y.any()
