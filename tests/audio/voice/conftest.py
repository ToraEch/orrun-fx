import numpy as np
import pytest
from scipy.signal import lfilter

SR = 48000


def _res(x, f, bw, sr):
    r = np.exp(-np.pi * bw / sr)
    th = 2 * np.pi * f / sr
    return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


def vowel(seconds=1.0, f0=150.0, sr=SR, formants=((700, 90), (1200, 110)), peak=0.5):
    """A voice-like test signal: a glottal pulse train through two formant resonators."""
    n = int(seconds * sr)
    x = np.zeros(n)
    x[:: int(sr / f0)] = 1.0
    for f, bw in formants:
        x = _res(x, f, bw, sr)
    return (x / np.abs(x).max() * peak).astype(np.float64)


def f0_of(y, sr=SR):
    pw = pytest.importorskip("pyworld")
    f, _ = pw.harvest(np.ascontiguousarray(y, np.float64), sr, f0_floor=35.0, f0_ceil=1000.0)
    v = f[f > 0]
    return float(np.median(v)) if len(v) else 0.0


def centroid(y, sr=SR, top=4000.0):
    s = np.abs(np.fft.rfft(y))
    fr = np.fft.rfftfreq(len(y), 1 / sr)
    m = fr < top
    return float((s[m] * fr[m]).sum() / s[m].sum())


@pytest.fixture
def voice_signal():
    return vowel()
