"""Measure the texture of a crackling sound (crumpling foil, paper, plastic) to compare with a recording.

A crackle is a stream of short clicks over a continuous rustle. This finds the clicks (onsets in the
high-passed signal), and reports how many there are per second and how they bunch, how loud they are
against the rustle underneath, and the spectrum. Run it on a real recording and on our render, and
match the numbers.

    python -m orrunfx.audio.modal.texture REAL.wav OURS.wav [--start S --seconds N]
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from scipy import signal

BANDS = (125, 250, 500, 1000, 2000, 4000, 8000, 16000)  # octave centres, Hz


def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=1) if x.ndim == 2 else x


def clicks(x: np.ndarray, rate: int, threshold: float = 4.0, min_gap: float = 0.002) -> np.ndarray:
    """Times (s) of clicks: peaks of the 1 ms envelope of the signal above 1 kHz that stand ``threshold``
    times above the running median (the rustle) around them."""
    x = _mono(x)
    hp = signal.sosfiltfilt(signal.butter(4, 1000, "highpass", fs=rate, output="sos"), x)
    n = max(1, int(round(0.001 * rate)))
    m = len(hp) // n
    if m < 3:
        return np.zeros(0)
    env = np.sqrt((hp[: m * n].reshape(m, n) ** 2).mean(axis=1))
    floor = signal.medfilt(env, 51) + 1e-12  # 51 ms running median: the rustle
    peaks, _ = signal.find_peaks(env, height=threshold * floor, distance=max(1, int(min_gap * 1000)))
    peaks = peaks[env[peaks] > 1e-3 * env.max()]  # ignore clicks 60 dB below the loudest
    return (peaks + 0.5) * n / rate


def analyse(x: np.ndarray, rate: int) -> dict:
    """Texture numbers of ``x``: click rate, bunching, click-to-rustle balance, spectrum, loudness spread."""
    x = _mono(x)
    secs = len(x) / rate
    t = clicks(x, rate)
    gaps = np.diff(t)
    n10 = max(1, int(0.01 * rate))
    m = len(x) // n10
    env = np.sqrt((x[: m * n10].reshape(m, n10) ** 2).mean(axis=1)) if m else np.zeros(1)
    active = env > env.max() * 10 ** (-40 / 20)
    db = 20 * np.log10(np.maximum(env[active], 1e-12) / env.max())
    # share of the energy above 1 kHz that sits in the clicks (1.5 ms around each) rather than the rustle
    hp = signal.sosfiltfilt(signal.butter(4, 1000, "highpass", fs=rate, output="sos"), x)
    mask = np.zeros(len(hp), bool)
    half = int(0.0015 * rate)
    for c in (t * rate).astype(int):
        mask[max(0, c - half) : c + half] = True
    total = float((hp**2).sum()) or 1e-30
    f, p = signal.welch(x, rate, nperseg=4096)
    bands = {}
    for c in BANDS:
        sel = (f >= c / np.sqrt(2)) & (f < c * np.sqrt(2))
        bands[str(c)] = float(p[sel].sum())
    ref = max(bands.values()) or 1e-30
    # clicks per 100 ms window: how evenly they come (fano factor 1 = random, >1 = bunched)
    counts = np.histogram(t, bins=max(1, int(secs / 0.1)), range=(0, secs))[0] if secs > 0 else np.zeros(1)
    return {
        "seconds": secs,
        "active_seconds": float(active.sum() * 0.01),
        "clicks": int(len(t)),
        "clicks_per_active_second": float(len(t) / max(active.sum() * 0.01, 1e-9)),
        "median_gap_ms": float(np.median(gaps) * 1000) if len(gaps) else None,
        "gap_cv": float(gaps.std() / gaps.mean()) if len(gaps) > 1 else None,  # 1 random, >1 bunched
        "fano_100ms": float(counts.var() / counts.mean()) if counts.mean() > 0 else None,
        "click_energy_share": float((hp[mask] ** 2).sum() / total),
        "level_spread_db": {"p10": float(np.percentile(db, 10)), "p50": float(np.percentile(db, 50)),
                            "p90": float(np.percentile(db, 90))} if len(db) else None,  # fmt: skip
        "centroid_hz": float((f * p).sum() / p.sum()) if p.sum() > 0 else 0.0,
        "octave_db": {k: round(10 * np.log10(max(v, 1e-30) / ref), 1) for k, v in bands.items()},
    }


def main(argv: list[str] | None = None) -> int:
    from .. import wav

    ap = argparse.ArgumentParser(prog="python -m orrunfx.audio.modal.texture", description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", help=".wav files")
    ap.add_argument("--start", type=float, default=0.0, help="seconds to skip")
    ap.add_argument("--seconds", type=float, default=0.0, help="seconds to analyse (0 = to the end)")
    a = ap.parse_args(argv)
    out = {}
    try:
        for path in a.files:
            x, rate = wav.read(path)
            x = x[int(a.start * rate) : int((a.start + a.seconds) * rate) if a.seconds > 0 else None]
            out[path] = analyse(x, rate)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
