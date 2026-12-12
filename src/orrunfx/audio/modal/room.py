# SPDX-License-Identifier: GPL-3.0-or-later
"""A quick room for previews: the dry mix convolved with a synthetic impulse response.

This is a stand-in so stems can be judged in a space instead of bone dry. Real
set acoustics (Steam Audio baked from the Blender set) come from
``orrunfx.audio.acoustics`` (``acoustics_bake``): wherever a room is asked for,
the path of such a baked impulse-response WAV can be given instead of a preset
name, and the sound is placed in the set (stereo, binaural or ambisonic if the
IR is).
"""

from __future__ import annotations

import numpy as np
from pathlib import Path

from scipy.signal import fftconvolve

# preset: (reverb time to -60 dB in s, wet level, first reflection delay in s, brightness: decay-time ratio high/low)
ROOMS = {
    "booth": (0.25, 0.25, 0.004, 0.5),
    "room": (0.5, 0.35, 0.008, 0.6),
    "workshop": (1.2, 0.45, 0.015, 0.7),
    "hangar": (3.0, 0.55, 0.040, 0.5),
}


def is_ir_file(room: str | None) -> bool:
    return bool(room) and str(room).lower().endswith(".wav")


def check(room: str | None) -> None:
    """Raise ValueError unless ``room`` is empty, a preset, or an impulse-response WAV that exists."""
    if not room or room in ROOMS:
        return
    if is_ir_file(room):
        if not Path(room).is_file():
            raise ValueError(f"no such impulse response: {room}")
        return
    raise ValueError(f"unknown room {room!r}; choose from {sorted(ROOMS)} or give a baked impulse-response .wav")


def room_ir(room: str, rate: int = 48_000) -> np.ndarray:
    """The impulse response for ``room``: a preset's synthetic one, or a WAV file's (frames, or frames x channels)."""
    if not is_ir_file(room):
        return impulse_response(room, rate)
    from .. import wav

    check(room)
    h, sr = wav.read(room)
    if sr != rate:
        raise ValueError(f"the impulse response is {sr} Hz but the sound is {rate} Hz; bake it at {rate} Hz")
    h = np.asarray(h, dtype=np.float64)
    if h.ndim == 2 and h.shape[1] == 1:
        h = h[:, 0]
    if not np.isfinite(h).all() or h.size == 0:
        raise ValueError(f"the impulse response {room} is empty or not finite")
    return h


def impulse_response(preset: str = "room", rate: int = 48_000, seed: int = 0) -> np.ndarray:
    """Direct sound, six early reflections, then noise that dies away (faster at high pitch, as rooms do)."""
    try:
        rt60, wet, pre, bright = ROOMS[preset]
    except KeyError:
        raise KeyError(f"unknown room {preset!r}; choose from {sorted(ROOMS)}") from None
    rng = np.random.default_rng(seed)
    n = int(rate * rt60 * 1.2)
    t = np.arange(n) / rate
    noise = rng.standard_normal(n)
    low = noise * np.exp(-6.91 * t / rt60)
    high = noise * np.exp(-6.91 * t / (rt60 * bright))
    # split at ~2 kHz with a one-pole filter: lows keep the long tail, highs the short one
    a = np.exp(-2 * np.pi * 2000.0 / rate)
    lp = np.zeros(n)
    acc_l = acc_h = 0.0
    hp = np.zeros(n)
    for i in range(n):  # short (a few seconds at most); a plain loop keeps it dependency-free
        acc_l = (1 - a) * low[i] + a * acc_l
        acc_h = (1 - a) * high[i] + a * acc_h
        lp[i] = acc_l
        hp[i] = high[i] - acc_h
    tail = lp + hp
    start = int(pre * rate * 2.5)
    tail[:start] = 0.0
    tail /= np.sqrt((tail**2).sum()) + 1e-30
    ir = wet * tail
    for k in range(6):
        d = int(pre * rate * (1.0 + 0.37 * k + 0.2 * rng.random()))
        if d < n:
            ir[d] += wet * 0.6 * (0.75**k) * (1 if k % 2 == 0 else -1)
    ir[0] += 1.0  # the direct sound, untouched
    return ir


def add_room(dry: np.ndarray, preset: str = "room", rate: int = 48_000, ir: np.ndarray | None = None) -> np.ndarray:
    """``dry`` heard in the room: same length plus the reverb tail."""
    ir = room_ir(preset, rate) if ir is None else np.asarray(ir, dtype=np.float64)
    dry = np.asarray(dry, dtype=np.float64)
    if ir.ndim == 2:  # a multichannel IR (stereo, binaural, ambisonic) gives a multichannel result
        return np.stack([fftconvolve(dry, ir[:, c]) for c in range(ir.shape[1])], axis=1)
    return fftconvolve(dry, ir)
