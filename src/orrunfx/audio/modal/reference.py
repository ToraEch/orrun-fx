# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring impact sounds, real or ours, so the engine can be tuned against recordings.

* :func:`partials` finds the ringing pitches in an impact recording and how fast each dies.
* :func:`fit_damping` turns (pitch, decay) pairs from many recordings of one material into
  that material's damping (alpha, beta, eta). Damping belongs to the material, not the shape,
  so recordings of any objects made of it will do.
* :func:`describe` gives the handful of numbers we compare between a real hit and ours:
  brightness, length, and the strongest pitches.

Reference recordings (for example Stanford's ObjectFolder Real: 100 household objects, struck
at 30 to 50 points each) are used for private tuning and tests only and are never committed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .materials import AcousticMaterial


@dataclass
class Partial:
    hz: float
    decay: float  # 1/s: amplitude falls as exp(-decay * t)
    level_db: float  # relative to the strongest partial


def onset(x: np.ndarray, rate: int, threshold: float = 0.05) -> int:
    """Sample where the hit starts: the first sample above ``threshold`` of the peak."""
    a = np.abs(x)
    peak = a.max(initial=0.0)
    return int(np.argmax(a > threshold * peak)) if peak > 0 else 0


def partials(x: np.ndarray, rate: int, max_partials: int = 12, min_hz: float = 60.0, floor_db: float = -30.0,
             window: float = 0.25) -> list[Partial]:  # fmt: skip
    """The strongest ringing pitches after the hit, each with its decay rate.

    Peaks are picked from the spectrum of the first ``window`` seconds; each is then isolated
    with a narrow band-pass and its envelope's slope gives the decay.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[onset(x, rate) :]
    if len(x) < 256 or not np.any(x):
        return []
    n = min(len(x), int(window * rate))
    nfft = 1 << int(np.ceil(np.log2(4 * n)))
    spec = np.abs(np.fft.rfft(x[:n] * np.hanning(n), nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / rate)
    spec[freqs < min_hz] = 0.0
    top = spec.max()
    if top <= 0:
        return []
    sep = max(3, int(6.0 * nfft / n))  # bins: a Hann main lobe and its first side lobes
    found = []
    work = spec.copy()
    while len(found) < max_partials:
        i = int(np.argmax(work))
        if work[i] < top * 10 ** (floor_db / 20.0):
            break
        # refine the peak with a parabola through the log magnitudes
        if 0 < i < len(spec) - 1 and spec[i - 1] > 0 and spec[i + 1] > 0:
            a, b, c = np.log(spec[i - 1]), np.log(spec[i]), np.log(spec[i + 1])
            shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        else:
            shift = 0.0
        is_peak = 0 < i < len(spec) - 1 and spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1]
        if is_peak:  # not the shoulder of a peak already taken
            found.append(((i + float(np.clip(shift, -0.5, 0.5))) * rate / nfft, 20 * np.log10(spec[i] / top)))
        work[max(0, i - sep) : i + sep + 1] = 0.0
    out = []
    centres = np.array([f for f, _ in found])
    for hz, level in found:
        others = np.abs(centres - hz)
        gap = others[others > 0].min() if len(found) > 1 else hz
        decay = _track_decay(x, rate, hz, gap)
        if decay is not None:
            out.append(Partial(float(hz), decay, float(level)))
    return sorted(out, key=lambda p: p.hz)


def _track_decay(x: np.ndarray, rate: int, hz: float, gap: float, span_db: float = 25.0) -> float | None:
    """Decay rate of the partial at ``hz``: the slope of its log amplitude over sliding windows.

    A decaying sine seen through any window that slides along it keeps its exact slope, so
    the only care needed is a window long enough to separate it from its nearest neighbour
    (``gap`` Hz away) and short enough to catch it before it is gone.
    """
    length = int(rate * float(np.clip(4.0 / max(gap, 1.0), 0.008, 0.1)))
    hop = max(length // 8, 1)
    if len(x) < length + 3 * hop:
        return None
    win = np.hanning(length) * np.exp(-2j * np.pi * hz * np.arange(length) / rate)
    starts = np.arange(0, len(x) - length, hop)
    amp = np.array([abs(np.dot(x[i : i + length], win)) for i in starts[:4000]])
    if amp[0] <= 0:
        return None
    noise = np.median(amp[-max(len(amp) // 10, 1) :])
    limit = max(amp[0] * 10 ** (-span_db / 20.0), 3.0 * noise if noise < 0.1 * amp[0] else 0.0)
    below = np.nonzero(amp < limit)[0]
    n = int(below[0]) if len(below) else len(amp)
    if n < 3:
        return None
    k = np.polyfit(starts[:n] / rate, np.log(amp[:n]), 1)[0]
    return float(-k) if k < 0 else None


def fit_damping(pairs, material: AcousticMaterial | None = None) -> tuple[float, float, float]:
    """(alpha, beta, eta) that best explain measured ``(hz, decay 1/s)`` pairs.

    The decay of a mode is ``alpha/2 + (eta/2) w + (beta/2) w^2``, which is linear in the three
    numbers, so this is a non-negative least-squares fit. Rows are weighted by 1/decay so a
    fast-dying high partial counts no more than a slow low one.
    """
    pairs = np.asarray(list(pairs), dtype=np.float64).reshape(-1, 2)
    pairs = pairs[(pairs[:, 0] > 0) & (pairs[:, 1] > 0)]
    if len(pairs) < 3:
        raise ValueError("fit_damping needs at least three (hz, decay) pairs")
    w = 2 * np.pi * pairs[:, 0]
    sigma = pairs[:, 1]
    A = np.stack([np.full_like(w, 0.5), 0.5 * w, 0.5 * w * w], 1) / sigma[:, None]
    scale = np.array([1.0, 1e-4, 1e-8])  # condition the columns
    sol, _ = nnls(A * scale, np.ones(len(w)))
    alpha, eta, beta = sol * scale
    return float(alpha), float(beta), float(eta)


def robust_pairs(partial_lists, min_level_db: float = -30.0) -> np.ndarray:
    """(hz, decay) pairs pooled from many recordings, dropping faint partials and wild decays."""
    rows = [(p.hz, p.decay) for ps in partial_lists for p in ps if p.level_db >= min_level_db and p.decay > 0]
    if not rows:
        return np.zeros((0, 2))
    a = np.array(rows)
    # outliers: decays far from the running median in log-frequency bins
    keep = np.ones(len(a), dtype=bool)
    bins = np.floor(np.log2(a[:, 0]) * 2)
    for b in np.unique(bins):
        m = bins == b
        med = np.median(np.log(a[m, 1]))
        keep[m] = np.abs(np.log(a[m, 1]) - med) < np.log(5.0)
    return a[keep]


def describe(x: np.ndarray, rate: int) -> dict:
    """Numbers to compare two impact sounds by: brightness, length, strongest pitches."""
    x = np.asarray(x, dtype=np.float64)
    x = x[onset(x, rate) :]
    if len(x) == 0 or not np.any(x):
        return {"centroid_hz": 0.0, "t60": 0.0, "partials": []}
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / rate)
    # length: time for the backward-integrated energy (Schroeder curve) to fall 60 dB, from its -5..-25 dB slope
    e = np.cumsum(x[::-1] ** 2)[::-1]
    db = 10 * np.log10(np.maximum(e / e[0], 1e-30))
    i5, i25 = int(np.argmax(db <= -5)), int(np.argmax(db <= -25))
    t60 = 3.0 * (i25 - i5) / rate if i25 > i5 else 0.0
    ps = partials(x, rate)
    return {"centroid_hz": float((p * f).sum() / p.sum()), "t60": float(t60),
            "partials": [(round(q.hz, 1), round(q.decay, 2), round(q.level_db, 1)) for q in ps]}  # fmt: skip
