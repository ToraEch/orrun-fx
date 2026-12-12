# SPDX-License-Identifier: GPL-3.0-or-later
"""Room-acoustics numbers from an impulse response (ISO 3382 style): T20, T30, EDT, C50, C80, D50, DRR.

Decay times use Schroeder backward integration with a noise-floor guard, per octave band and broadband.
"""

from __future__ import annotations

import math

import numpy as np

OCTAVES = (125, 250, 500, 1000, 2000, 4000, 8000)


def _band(ir: np.ndarray, fs: int, centre: float | None) -> np.ndarray:
    if centre is None:
        return ir
    if len(ir) < 64:
        return np.zeros_like(ir)
    from scipy.signal import butter, sosfiltfilt

    lo, hi = centre / math.sqrt(2.0), centre * math.sqrt(2.0)
    nyq = fs / 2.0
    if hi >= nyq * 0.98:
        return np.zeros_like(ir)
    sos = butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, ir)


def schroeder_db(ir: np.ndarray) -> np.ndarray:
    e = np.cumsum((np.asarray(ir, float) ** 2)[::-1])[::-1]
    if e[0] <= 0:
        return np.full(len(ir), -np.inf)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(e / e[0])


def _fit(db: np.ndarray, fs: int, top: float, bottom: float) -> float | None:
    """Decay time (to -60 dB) of a least-squares line between top and bottom dB of the Schroeder curve."""
    idx = np.nonzero((db <= top) & (db >= bottom))[0]
    if len(idx) < 8 or db.min() > bottom or idx[-1] > 0.95 * len(db):
        return None  # never got that low, or only because the response was cut off
    t = idx / fs
    slope, _ = np.polyfit(t, db[idx], 1)
    return float(-60.0 / slope) if slope < 0 else None


def _trim_noise(ir: np.ndarray) -> np.ndarray:
    """Cut a trailing all-zero (or numerically silent) tail so it does not bias the integration."""
    a = np.abs(ir)
    if not a.any():
        return ir
    last = np.nonzero(a > a.max() * 1e-7)[0][-1]
    return ir[: last + 1]


def decay(ir: np.ndarray, fs: int, centre: float | None = None) -> dict:
    x = _trim_noise(_band(np.asarray(ir, float), fs, centre))
    if not np.any(x):
        return {"edt_s": None, "t20_s": None, "t30_s": None}
    db = schroeder_db(x)
    return {"edt_s": _fit(db, fs, 0.0, -10.0), "t20_s": _fit(db, fs, -5.0, -25.0), "t30_s": _fit(db, fs, -5.0, -35.0)}


def clarity(ir: np.ndarray, fs: int, onset: int | None = None) -> dict:
    """C50, C80 (dB) and D50 measured from the direct sound's arrival."""
    x = np.asarray(ir, float)
    start = int(np.argmax(np.abs(x))) if onset is None else onset
    e = x[start:] ** 2
    total = e.sum()
    if total <= 0:
        return {"c50_db": None, "c80_db": None, "d50": None}

    def ratio(ms):
        n = int(ms * fs / 1000)
        early, late = e[:n].sum(), e[n:].sum()
        return float(10 * math.log10(early / late)) if late > 0 and early > 0 else None

    return {"c50_db": ratio(50), "c80_db": ratio(80), "d50": float(e[: int(0.05 * fs)].sum() / total)}


def drr(ir: np.ndarray, fs: int, window_ms: float = 2.5) -> float | None:
    """Direct-to-reverberant ratio (dB): energy within +-window_ms of the direct peak vs the rest."""
    x = np.asarray(ir, float)
    p = int(np.argmax(np.abs(x)))
    w = int(window_ms * fs / 1000)
    d = (x[max(0, p - w): p + w + 1] ** 2).sum()
    r = (x ** 2).sum() - d
    return float(10 * math.log10(d / r)) if d > 0 and r > 0 else None


def report(ir: np.ndarray, fs: int, bands=OCTAVES) -> dict:
    """Every number for one mono IR: broadband and per octave band."""
    x = np.asarray(ir, float).reshape(-1)
    out = {"broadband": {**decay(x, fs), **clarity(x, fs), "drr_db": drr(x, fs)}, "octaves": {}}
    for c in bands:
        out["octaves"][str(c)] = decay(x, fs, c)
    return out
