# SPDX-License-Identifier: GPL-3.0-or-later
"""Integrated loudness (ITU-R BS.1770-4 / EBU R128): K-weighting, 400 ms blocks, absolute and relative gates."""

from __future__ import annotations

import numpy as np

DIALOGUE_LUFS = -27.0  # a common target for film dialogue stems before the final mix (Netflix: -27 LKFS dialog)


def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """BS.1770 K-weighting: a +4 dB high shelf then a 38 Hz high-pass (RBJ biquads, as pyloudnorm does)."""
    from scipy.signal import lfilter

    def shelf(fc, gain_db, q):
        A, w = 10 ** (gain_db / 40), 2 * np.pi * fc / sr
        al, c = np.sin(w) / (2 * q), np.cos(w)
        b = [A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * c),
             A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al)]
        a = [(A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * c),
             (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al]
        return np.array(b) / a[0], np.array(a) / a[0]

    def highpass(fc, q):
        w = 2 * np.pi * fc / sr
        al, c = np.sin(w) / (2 * q), np.cos(w)
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
        a = [1 + al, -2 * c, 1 - al]
        return np.array(b) / a[0], np.array(a) / a[0]

    b1, a1 = shelf(1500.0, 4.0, 1 / np.sqrt(2))
    b2, a2 = highpass(38.0, 0.5)
    return lfilter(b2, a2, lfilter(b1, a1, x, axis=-1), axis=-1)


def integrated(x: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS of a (channels, n) or mono signal; -inf for silence or under 400 ms."""
    x = np.atleast_2d(np.asarray(x, np.float64))
    y = _k_weight(x, sr)
    block, hop = int(0.4 * sr), int(0.1 * sr)
    if y.shape[1] < block:
        return float("-inf")
    starts = range(0, y.shape[1] - block + 1, hop)
    ms = np.array([(y[:, s:s + block] ** 2).mean(axis=1).sum() for s in starts])
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10 * np.log10(ms)
    keep = lk > -70.0
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10 * np.log10(ms[keep].mean()) - 10.0
    keep &= lk > rel
    return float(-0.691 + 10 * np.log10(ms[keep].mean())) if keep.any() else float("-inf")


def normalise(x: np.ndarray, sr: int, target: float = DIALOGUE_LUFS, ceiling_db: float = -1.0) -> tuple[np.ndarray, float]:
    """Gain a take to ``target`` LUFS without its peak going over ``ceiling_db``. Returns (audio, gain dB)."""
    x = np.atleast_2d(np.asarray(x, np.float64))
    lufs = integrated(x, sr)
    if not np.isfinite(lufs):
        return x.astype(np.float32), 0.0
    gain = target - lufs
    peak = np.abs(x).max()
    if peak > 0:
        gain = min(gain, ceiling_db - 20 * np.log10(peak))
    return (x * 10 ** (gain / 20)).astype(np.float32), float(gain)
