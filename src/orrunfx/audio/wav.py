# SPDX-License-Identifier: GPL-3.0-or-later
"""WAV files for stems: 32-bit float (default, never clips) or 16/24-bit PCM, any channel count.

Written by hand (not scipy.io.wavfile) so 24-bit PCM works and writes are atomic.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48_000


def write(path: str | Path, samples, rate: int = SAMPLE_RATE, bits: int | str = "float") -> Path:
    """Write ``samples`` ((n,) mono or (n, channels)) to ``path``. Float input is full scale at +-1."""
    path = Path(path)
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] < 1:
        raise ValueError("samples must be (n,) or (n, channels)")
    if not np.all(np.isfinite(x)):
        raise ValueError("samples contain NaN or infinity")
    if not (1 <= rate <= 768_000):
        raise ValueError(f"sample rate {rate} is out of range")
    ch = x.shape[1]
    if bits == "float":
        fmt, width = 3, 4
        data = x.astype("<f4").tobytes()
    elif bits in (16, 24):
        fmt, width = 1, bits // 8
        full = 2 ** (bits - 1) - 1
        q = np.round(np.clip(x, -1.0, 1.0) * full).astype("<i4")
        data = q.astype("<i2").tobytes() if bits == 16 else q.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    else:
        raise ValueError("bits must be 'float', 16 or 24")
    block = ch * width
    fmt_chunk = struct.pack("<HHIIHH", fmt, ch, rate, rate * block, block, width * 8)
    chunks = b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk
    if fmt == 3:
        chunks += b"fact" + struct.pack("<II", 4, x.shape[0])
    pad = b"\0" if len(data) % 2 else b""
    chunks += b"data" + struct.pack("<I", len(data)) + data + pad
    body = b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(body)
    os.replace(tmp, path)
    return path


def read(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV written by :func:`write` (or any PCM 16/24/32 or float32 WAV): (samples (n, ch) float64, rate)."""
    raw = Path(path).read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path} is not a WAV file")
    pos, fmt = 12, None
    while pos + 8 <= len(raw):
        cid, size = raw[pos : pos + 4], struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        body = raw[pos + 8 : pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, rate, bits)
        elif cid == b"data":
            if fmt is None:
                raise ValueError("WAV data before fmt chunk")
            tag, ch, rate, bits = fmt
            if tag == 3 and bits == 32:
                x = np.frombuffer(body, "<f4").astype(np.float64)
            elif tag == 1 and bits == 16:
                x = np.frombuffer(body, "<i2") / 32767.0
            elif tag == 1 and bits == 24:
                b = np.frombuffer(body, np.uint8).reshape(-1, 3).astype(np.int32)
                v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
                x = np.where(v >= 1 << 23, v - (1 << 24), v) / float(2**23 - 1)
            elif tag == 1 and bits == 32:
                x = np.frombuffer(body, "<i4") / float(2**31 - 1)
            else:
                raise ValueError(f"unsupported WAV format tag {tag} with {bits} bits")
            return x.reshape(-1, ch), rate
        pos += 8 + size + (size & 1)
    raise ValueError(f"{path} has no data chunk")
