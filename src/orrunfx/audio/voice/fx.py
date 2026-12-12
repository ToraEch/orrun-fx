# SPDX-License-Identifier: GPL-3.0-or-later
"""The creature voice effects chain: pitch and formant shifts, then a Spotify pedalboard chain.

Formants (the size of the vocal tract) are what make a voice sound big or small, so they are shifted separately
from pitch: a large creature is lower *and* has a longer tract. Three engines, best available first:

* ``world``: WORLD vocoder (``pyworld``, MIT/BSD), when installed. Splits speech into pitch, spectral envelope and
  aperiodicity, so each can be changed cleanly. It has no Windows wheels for current Python, so it is optional.
* ``praat``: Praat's Change Gender (``praat-parselmouth``, GPL-3; wheels for every platform). PSOLA pitch plus
  resampled formants; the default.
* ``cepstral``: numpy/scipy only, a last resort: Rubber Band pitch (pedalboard) and a cepstral envelope warp.
  Its formant shifts come out weaker than asked.

``pedalboard`` (Spotify, GPL-3) adds the rest (filters, saturation, compression, chorus, a sub-octave layer for weight).

A chain is plain JSON, so a character's voice lives in the film folder, not in code::

    {"pitch_semitones": -7, "formant_ratio": 0.8, "breath": 0.15, "growl": 0.3, "sub_octave": 0.25,
     "pedalboard": [{"type": "HighpassFilter", "cutoff_frequency_hz": 60}, {"type": "Distortion", "drive_db": 6},
                    {"type": "Compressor", "threshold_db": -18, "ratio": 3}]}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Generic starting points; a character's own chain is saved next to its voice profile.
PRESETS: dict[str, dict] = {
    "neutral": {},
    "large_creature": {"pitch_semitones": -6, "formant_ratio": 0.78, "growl": 0.25, "sub_octave": 0.2,
                       "pedalboard": [{"type": "HighpassFilter", "cutoff_frequency_hz": 45},
                                      {"type": "Distortion", "drive_db": 4},
                                      {"type": "LowShelfFilter", "cutoff_frequency_hz": 180, "gain_db": 3},
                                      {"type": "Compressor", "threshold_db": -20, "ratio": 3}]},
    "small_creature": {"pitch_semitones": 5, "formant_ratio": 1.3, "breath": 0.1,
                       "pedalboard": [{"type": "HighpassFilter", "cutoff_frequency_hz": 150},
                                      {"type": "Compressor", "threshold_db": -18, "ratio": 2.5}]},
    "growl": {"pitch_semitones": -3, "formant_ratio": 0.85, "growl": 0.6,
              "pedalboard": [{"type": "Distortion", "drive_db": 10}, {"type": "Compressor", "threshold_db": -22,
                                                                       "ratio": 4}]},
    "hollow": {"formant_ratio": 0.92, "pedalboard": [{"type": "Chorus", "rate_hz": 0.6, "depth": 0.3, "mix": 0.35},
                                                      {"type": "PeakFilter", "cutoff_frequency_hz": 900,
                                                       "gain_db": -6, "q": 1.2}]},
    # a big body with a hard, resonant shell: the voice rings a few low modes, with a dry gritty crackle on top
    "stone_creature": {"pitch_semitones": -5, "formant_ratio": 0.8, "growl": 0.15, "rasp": 0.35,
                       "body": {"modes": [[180, 0.25, 1.0], [410, 0.18, 0.7], [760, 0.12, 0.5], [1350, 0.08, 0.3]],
                                "mix": 0.35},
                       "pedalboard": [{"type": "HighpassFilter", "cutoff_frequency_hz": 50},
                                      {"type": "Compressor", "threshold_db": -20, "ratio": 3}]},
    "radio": {"pedalboard": [{"type": "HighpassFilter", "cutoff_frequency_hz": 300},
                             {"type": "LowpassFilter", "cutoff_frequency_hz": 3400},
                             {"type": "Distortion", "drive_db": 8}, {"type": "Compressor", "threshold_db": -20,
                                                                     "ratio": 6}]},
}

KEYS = {"pitch_semitones", "formant_ratio", "breath", "growl", "sub_octave", "body", "rasp", "pedalboard", "gain_db",
        "_base"}


class FxError(ValueError):
    pass


def load_chain(chain: str | dict | Path) -> dict:
    """A chain from a preset name, a dict, or a JSON file. Unknown keys are refused, so typos don't pass silently."""
    if isinstance(chain, dict):
        c = dict(chain)
    elif isinstance(chain, str) and chain in PRESETS:
        c = dict(PRESETS[chain])
    else:
        p = Path(chain)
        if not p.is_file():
            raise FxError(f"no preset or file {chain!r}; presets: {sorted(PRESETS)}")
        c = json.loads(p.read_text(encoding="utf-8"))
        c.setdefault("_base", str(p.parent))
    bad = set(c) - KEYS
    if bad:
        raise FxError(f"unknown chain settings {sorted(bad)}; use {sorted(KEYS)}")
    if not -24 <= c.get("pitch_semitones", 0) <= 24:
        raise FxError("pitch_semitones must be within two octaves")
    if not 0.5 <= c.get("formant_ratio", 1.0) <= 2.0:
        raise FxError("formant_ratio must be between 0.5 and 2.0")
    if "body" in c:
        b = c["body"]
        if not isinstance(b, dict) or not (("ir" in b) ^ ("modes" in b)):
            raise FxError('body needs either "ir" (a WAV of the body\'s impulse response) or "modes" '
                          '([[hz, decay_s, gain], ...]), and an optional "mix"')
        if not 0 <= b.get("mix", 0.3) <= 1:
            raise FxError("body mix must be between 0 and 1")
        for m in b.get("modes", []):
            if len(m) != 3 or not (20 <= m[0] <= 20000 and 0.005 <= m[1] <= 10 and 0 <= m[2] <= 10):
                raise FxError(f"body mode {m}: [hz 20-20000, decay 0.005-10 s, gain 0-10]")
    for k in ("breath", "growl", "sub_octave", "rasp"):
        if not 0.0 <= c.get(k, 0.0) <= 1.0:
            raise FxError(f"{k} must be between 0 and 1")
    return c


def engine() -> str:
    for name, mod in (("world", "pyworld"), ("praat", "parselmouth")):
        try:
            __import__(mod)
            return name
        except ImportError:
            continue
    return "cepstral"


def _shift(x: np.ndarray, sr: int, pitch: float, formant: float, breath: float, growl: float) -> np.ndarray:
    e = engine()
    if e == "world":
        return _world(x, sr, pitch, formant, breath, growl)
    if e == "praat":
        return _praat(x, sr, pitch, formant, breath, growl)
    return _cepstral(x, sr, pitch, formant, breath, growl)


def _roughen(y: np.ndarray, sr: int, breath: float, growl: float) -> np.ndarray:
    """Growl: a fast irregular amplitude wobble (30 to 70 Hz). Breath: noise that follows the voice's envelope."""
    from scipy.signal import butter, sosfiltfilt

    n = len(y)
    if n < 64:
        return y
    rng = np.random.default_rng(0)
    if growl > 0:
        sos = butter(2, [30, min(70, sr / 2.5)], btype="band", fs=sr, output="sos")
        mod = sosfiltfilt(sos, rng.standard_normal(n))
        y = y * (1 + growl * 0.6 * mod / (np.abs(mod).max() + 1e-12))
    if breath > 0:
        env = sosfiltfilt(butter(2, 30, fs=sr, output="sos"), np.abs(y))
        hi = min(0.45 * sr, 9000)
        noise = sosfiltfilt(butter(2, [min(1500, hi / 2), hi], btype="band", fs=sr, output="sos"), rng.standard_normal(n))
        noise /= np.abs(noise).max() + 1e-12
        y = y + breath * 0.5 * np.clip(env, 0, None) * noise
    return y


def _praat(x: np.ndarray, sr: int, pitch: float, formant: float, breath: float, growl: float) -> np.ndarray:
    import parselmouth as pm
    from parselmouth.praat import call

    n = len(x)
    y = np.asarray(x, np.float64)
    if n >= int(0.1 * sr) and np.abs(y).max() > 1e-6:
        floor, ceiling = 40.0, 900.0
        s = pm.Sound(y, sr)
        med = call(s.to_pitch(pitch_floor=floor, pitch_ceiling=ceiling), "Get quantile", 0, 0, 0.5, "Hertz")
        new_med = med * 2 ** (pitch / 12.0) if np.isfinite(med) and med > 0 else 0.0
        if not (np.isfinite(med) and med > 0) and pitch:  # no voicing found: whole-signal resample shift instead
            import pedalboard as pb

            y = pb.PitchShift(semitones=float(pitch))(y[None, :].astype(np.float32), sr)[0].astype(np.float64)
            s = pm.Sound(y, sr)
        # Praat's PSOLA places unvoiced periods at random: seed it so a take renders the same every time
        pm.praat.run("random_initializeWithSeedUnsafelyButPredictably(5)")
        try:
            out = call(s, "Change gender", floor, ceiling, float(formant), float(new_med), 1.0, 1.0).values[0]
        finally:
            pm.praat.run("random_initializeSafelyAndUnpredictably()")
        y = np.pad(out, (0, max(0, n - len(out))))[:n]
    return _roughen(y, sr, breath, growl)


def _cepstral(x: np.ndarray, sr: int, pitch: float, formant: float, breath: float, growl: float) -> np.ndarray:
    """Pitch with Rubber Band (pedalboard), then the spectral envelope moved to the wanted formant ratio."""
    from scipy.signal import istft, stft

    n = len(x)
    y = np.asarray(x, np.float32)
    ratio = 2 ** (pitch / 12.0)
    if pitch:
        import pedalboard as pb

        y = pb.PitchShift(semitones=float(pitch))(y[None, :], sr)[0]
    warp = ratio / formant  # Rubber Band moved the envelope with the pitch; put it where it should be
    nfft, hop = 2048, 256
    y = np.pad(y, (0, max(0, 2 * nfft - len(y))))
    _, _, Z = stft(y, sr, nperseg=nfft, noverlap=nfft - hop)
    mag, ph = np.abs(Z), np.angle(Z)
    if abs(warp - 1.0) > 1e-3 or breath > 0:
        logm = np.log(mag + 1e-9)
        cep = np.fft.irfft(logm, axis=0)
        lifter = max(8, int(0.0015 * sr))  # keep quefrencies under ~1.5 ms: the envelope, not the harmonics
        cep[lifter:-lifter] = 0.0
        env = np.exp(np.fft.rfft(cep, axis=0).real)
        bins = env.shape[0]
        src = np.clip(np.arange(bins) * warp, 0, bins - 1)
        lo = np.floor(src).astype(int)
        hi = np.minimum(lo + 1, bins - 1)
        w = (src - lo)[:, None]
        env_w = env[lo] * (1 - w) + env[hi] * w
        mag = mag / env * env_w
        if breath > 0:
            rng = np.random.default_rng(1)
            mag = mag + breath * 0.3 * env_w * rng.random(mag.shape) * (mag.mean(0, keepdims=True) > 1e-6)
            ph = np.where(rng.random(mag.shape) < breath, rng.uniform(-np.pi, np.pi, mag.shape), ph)
    _, y = istft(mag * np.exp(1j * ph), sr, nperseg=nfft, noverlap=nfft - hop)
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    return _roughen(y, sr, 0.0, growl)


def _world(x: np.ndarray, sr: int, pitch: float, formant: float, breath: float, growl: float) -> np.ndarray:
    import pyworld as pw

    x = np.ascontiguousarray(x, np.float64)
    f0, t = pw.harvest(x, sr, frame_period=5.0)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)
    f0 = f0 * 2 ** (pitch / 12.0)
    if growl > 0:  # roughness: fast irregular pitch wobble on voiced frames
        rng = np.random.default_rng(0)
        f0 = f0 * (1 + growl * 0.08 * rng.standard_normal(len(f0)))
    if formant != 1.0:  # stretch the envelope along frequency: <1 = longer vocal tract
        bins = sp.shape[1]
        src = np.clip(np.arange(bins) / formant, 0, bins - 1)
        lo = np.floor(src).astype(int)
        hi = np.minimum(lo + 1, bins - 1)
        w = src - lo
        sp = sp[:, lo] * (1 - w) + sp[:, hi] * w
    if breath > 0:
        ap = np.clip(ap + breath * (1 - ap), 0, 1)
    return pw.synthesize(np.ascontiguousarray(f0), np.ascontiguousarray(sp), np.ascontiguousarray(ap), sr, 5.0)


def _body(y: np.ndarray, sr: int, spec: dict, base: str | None) -> np.ndarray:
    """Ring the voice through a body: a measured or baked impulse response, or a bank of decaying modes (for
    instance from the physical sound engine's modal analysis of a shell). Mixed with the dry voice at ``mix``."""
    from scipy.signal import fftconvolve

    n = len(y)
    if "ir" in spec:
        from ..acoustics.pipeline import read_wav
        from ..foley.render import _resample

        path = Path(spec["ir"])
        path = path if path.is_absolute() or not base else Path(base) / path
        if not path.is_file():
            raise FxError(f"no body IR {path}")
        h, hsr = read_wav(path)
        h = _resample(h, hsr, sr).mean(0)
    else:
        longest = max(m[1] for m in spec["modes"])
        t = np.arange(int(min(5 * longest, 10.0) * sr)) / sr
        h = sum(g * np.exp(-t / d * 6.9) * np.sin(2 * np.pi * f * t) for f, d, g in spec["modes"] if f < sr / 2)
    h = np.asarray(h, float)
    e = np.sqrt((h**2).sum())
    if e <= 0:
        return y
    wet = fftconvolve(y, h / e)[:n]
    rms = lambda v: np.sqrt(np.mean(v**2)) + 1e-12  # noqa: E731
    wet *= rms(y) / rms(wet)
    m = float(spec.get("mix", 0.3))
    return (1 - m) * y + m * wet


def _rasp(y: np.ndarray, sr: int, amount: float) -> np.ndarray:
    """A dry, gritty crackle that follows the voice: sparse clicks, denser when louder, band-passed to 1.5-6 kHz."""
    from scipy.signal import butter, sosfiltfilt

    n = len(y)
    if n < 64 or amount <= 0:
        return y
    env = sosfiltfilt(butter(2, 40, fs=sr, output="sos"), np.abs(y))
    env = np.clip(env / (env.max() + 1e-12), 0, 1)
    rng = np.random.default_rng(5)
    clicks = (rng.random(n) < env * 600 / sr) * rng.choice([-1.0, 1.0], n)
    hi = min(6000, 0.45 * sr)
    grit = sosfiltfilt(butter(2, [min(1500, hi / 2), hi], btype="band", fs=sr, output="sos"), clicks)
    grit /= np.abs(grit).max() + 1e-12
    return y + amount * 0.6 * np.abs(y).max() * grit * env


def _board(spec: list[dict]):
    import pedalboard as pb

    plugins = []
    for s in spec:
        s = dict(s)
        name = s.pop("type", None)
        cls = getattr(pb, str(name), None)
        if (cls is None or not isinstance(cls, type) or not issubclass(cls, pb.Plugin) or str(name).startswith("_")
                or issubclass(cls, (pb.Pedalboard, pb.Chain, pb.Mix))):
            raise FxError(f"unknown pedalboard plugin {name!r}")
        try:
            plugins.append(cls(**s))
        except TypeError as e:
            raise FxError(f"{name}: {e}") from None
    return pb.Pedalboard(plugins)


def apply(x: np.ndarray, sr: int, chain: str | dict | Path) -> np.ndarray:
    """Run a mono or (channels, n) take through the chain. Returns float32 (channels, n), same length."""
    c = load_chain(chain)
    x = np.atleast_2d(np.asarray(x, np.float64))
    n = x.shape[1]
    out = []
    for ch in x:
        y = ch
        if any(c.get(k) for k in ("pitch_semitones", "breath", "growl")) or c.get("formant_ratio", 1.0) != 1.0:
            y = _shift(ch, sr, c.get("pitch_semitones", 0.0), c.get("formant_ratio", 1.0), c.get("breath", 0.0),
                       c.get("growl", 0.0))[:n]
            y = np.pad(y, (0, n - len(y)))
        if c.get("sub_octave"):
            sub = _shift(y, sr, -12.0, 0.5, 0.0, 0.0)[:n]
            y = y + c["sub_octave"] * np.pad(sub, (0, n - len(sub))).clip(-1, 1)
        if c.get("body"):
            y = _body(y, sr, c["body"], c.get("_base"))
        if c.get("rasp"):
            y = _rasp(y, sr, c["rasp"])
        out.append(y)
    y = np.stack(out).astype(np.float32)
    if c.get("pedalboard"):
        y = _board(c["pedalboard"])(y, sr)
    if c.get("gain_db"):
        y = y * 10 ** (c["gain_db"] / 20)
    return np.asarray(y, np.float32)[:, :n]
