# SPDX-License-Identifier: GPL-3.0-or-later
"""Clean up dialogue recorded at home: rumble, steady room noise and harsh esses. numpy and scipy only.

A take goes through three steps, each optional:

* ``highpass`` (Hz): a 4th-order high-pass for rumble, traffic and mic-stand thumps. 0 turns it off.
* ``denoise_db``: steady noise (fans, hum, computer hiss) is lowered by up to this many dB. The noise is measured
  from the quietest parts of the take, or from a separate ``room_tone`` recording. Each frequency bin gets a gain
  from how far it sits above the noise (a soft spectral gate), smoothed over time and frequency so it doesn't
  "warble". Speech is left alone; only the gaps and the noise under the voice are turned down.
* ``deess`` (0 to 1): the 5 to 10 kHz band is turned down at moments where it is much louder than the rest of
  the voice (sharp s, sh, t sounds). 0 turns it off.

Timing is never changed, so a cleaned take still lines up with picture. ``measure`` reports the noise floor and the
signal-to-noise ratio before and after.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULTS = {"highpass": 70.0, "denoise_db": 12.0, "deess": 0.4, "room_tone": None}
KEYS = set(DEFAULTS)
NFFT, HOP = 2048, 512


class CleanupError(ValueError):
    pass


def settings(spec: bool | dict | None) -> dict | None:
    """``True`` means the defaults; a dict overrides them; ``False``/``None`` means no cleanup."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return dict(DEFAULTS)
    if not isinstance(spec, dict):
        raise CleanupError("cleanup must be true, false or an object")
    unknown = set(spec) - KEYS
    if unknown:
        raise CleanupError(f"cleanup: unknown keys {sorted(unknown)}")
    s = {**DEFAULTS, **spec}
    try:
        s["highpass"], s["denoise_db"], s["deess"] = float(s["highpass"]), float(s["denoise_db"]), float(s["deess"])
    except (TypeError, ValueError):
        raise CleanupError("cleanup: highpass, denoise_db and deess must be numbers") from None
    if not (s["highpass"] == 0 or 20 <= s["highpass"] <= 300):
        raise CleanupError("cleanup: highpass must be 0 (off) or 20 to 300 Hz")
    if not 0 <= s["denoise_db"] <= 30:
        raise CleanupError("cleanup: denoise_db must be 0 to 30 dB")
    if not 0 <= s["deess"] <= 1:
        raise CleanupError("cleanup: deess must be 0 to 1")
    return s


def _stft(x: np.ndarray, sr: int):
    from scipy.signal import stft

    return stft(x, sr, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary="even", padded=True)


def _istft(Z: np.ndarray, sr: int, n: int) -> np.ndarray:
    from scipy.signal import istft

    _, y = istft(Z, sr, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary=True)
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def noise_profile(x: np.ndarray, sr: int) -> np.ndarray:
    """Noise power per frequency bin: the average over the quietest fifth of the frames (the gaps between words).

    Averaging whole quiet frames, not taking a low percentile per bin, matters: each bin of noise jumps around
    (exponentially distributed power), so its 10th percentile is about a tenth of its real level."""
    _, _, Z = _stft(np.asarray(x, np.float64), sr)
    p = np.abs(Z) ** 2
    if p.shape[1] < 5:
        return p.mean(1)
    e = p.sum(0)
    quiet = np.argsort(e)[: max(3, p.shape[1] // 5)]
    return p[:, quiet].mean(1)


def _smooth(a: np.ndarray, size_f: int, size_t: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter

    return uniform_filter(a, size=(size_f, size_t), mode="nearest")


def denoise(x: np.ndarray, sr: int, reduce_db: float, noise: np.ndarray | None = None) -> np.ndarray:
    if reduce_db <= 0:
        return x
    n = len(x)
    f, _, Z = _stft(x, sr)
    p = np.abs(Z) ** 2
    nz = noise if noise is not None else noise_profile(x, sr)
    nz = np.maximum(nz, 1e-20)[:, None]
    # soft gate: the floor at or under the noise, full level once a bin is 6 dB over 1.5x the noise
    snr = _smooth(p, 3, 5) / (nz * 1.5)
    floor = 10 ** (-reduce_db / 20)
    g = np.clip((np.sqrt(snr) - 1.0) / 1.0, 0.0, 1.0)
    g = floor + (1 - floor) * g
    g = _smooth(g, 5, 3)  # no musical-noise sparkle
    return _istft(Z * g, sr, n)


def deess(x: np.ndarray, sr: int, amount: float) -> np.ndarray:
    if amount <= 0 or sr < 22050:
        return x
    n = len(x)
    f, _, Z = _stft(x, sr)
    p = np.abs(Z) ** 2
    band = (f >= 5000) & (f <= min(10000, sr / 2 - 1))
    voice = (f >= 100) & (f < 5000)
    eb = p[band].sum(0) + 1e-20
    ev = p[voice].sum(0) + 1e-20
    over_db = 10 * np.log10(eb / ev)  # sibilants: band louder than the voice body
    thresh = 0.0 - 6.0 * amount  # stronger setting acts on milder esses
    cut_db = np.clip(over_db - thresh, 0, None) * (0.5 + 0.5 * amount)
    cut_db = np.minimum(cut_db, 12 * amount + 3)
    cut_db = np.convolve(cut_db, np.ones(3) / 3, mode="same")
    g = np.ones_like(p)
    g[band] = 10 ** (-cut_db / 20)[None, :]
    return _istft(Z * g, sr, n)


def highpass(x: np.ndarray, sr: int, hz: float) -> np.ndarray:
    if hz <= 0:
        return x
    from scipy.signal import butter, sosfiltfilt

    if len(x) < 30:
        return x
    return sosfiltfilt(butter(4, hz, btype="high", fs=sr, output="sos"), x)


def clean(x: np.ndarray, sr: int, spec: bool | dict | None = True, base: str | Path | None = None) -> np.ndarray:
    """Clean a take (channels, samples) or (samples,). Returns (channels, samples), same length."""
    s = settings(spec)
    x = np.atleast_2d(np.asarray(x, np.float64))
    if s is None or x.shape[1] == 0:
        return x
    noise = None
    if s["room_tone"]:
        from ..acoustics.pipeline import read_wav
        from ..foley.render import _resample

        p = Path(s["room_tone"])
        p = p if p.is_absolute() or base is None else Path(base) / p
        if not p.is_file():
            raise CleanupError(f"no room tone recording {p}")
        rt, rsr = read_wav(p)
        rt = _resample(np.atleast_2d(rt), rsr, sr).mean(0)
        if len(rt) < sr // 4:
            raise CleanupError(f"room tone {p.name} is too short: record at least a quarter of a second (2 s is best)")
        rt = highpass(rt, sr, s["highpass"])
        noise = np.mean(np.abs(_stft(rt, sr)[2]) ** 2, axis=1)
    out = []
    for ch in x:
        y = highpass(ch, sr, s["highpass"])
        if len(y) >= NFFT:  # shorter than one analysis frame: nothing to measure noise from
            y = denoise(y, sr, s["denoise_db"], noise)
            y = deess(y, sr, s["deess"])
        out.append(y)
    return np.stack(out)


def measure(x: np.ndarray, sr: int) -> dict:
    """Noise floor (dBFS, the quietest tenth of 50 ms windows), speech level (the loudest tenth) and their gap."""
    m = np.atleast_2d(np.asarray(x, np.float64)).mean(0)
    w = max(1, int(0.05 * sr))
    k = len(m) // w
    if k < 4:
        return {"noise_dbfs": None, "speech_dbfs": None, "snr_db": None}
    rms = np.sqrt(np.mean(m[: k * w].reshape(k, w) ** 2, axis=1)) + 1e-12
    db = 20 * np.log10(rms)
    lo, hi = float(np.percentile(db, 10)), float(np.percentile(db, 90))
    return {"noise_dbfs": round(lo, 1), "speech_dbfs": round(hi, 1), "snr_db": round(hi - lo, 1)}
