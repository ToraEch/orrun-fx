"""Image metrics for the Cycles benchmarks (linear Rec.709 float images, (h, w, 3))."""

from __future__ import annotations

import numpy as np


def relmse(img: np.ndarray, ref: np.ndarray, eps: float = 1e-2) -> float:
    """Mean squared error relative to the reference's brightness (the usual noise measure)."""
    img = np.asarray(img, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    return float(np.mean((img - ref) ** 2 / (ref**2 + eps)))


def mean_abs_rel(img: np.ndarray, ref: np.ndarray) -> float:
    """|mean(img) - mean(ref)| / mean(ref): overall brightness difference (bias, not noise)."""
    a, b = float(np.mean(img)), float(np.mean(ref))
    return abs(a - b) / max(b, 1e-12)


def channel_ratio(img: np.ndarray, ref: np.ndarray) -> list[float]:
    return [float(np.mean(img[..., c]) / max(np.mean(ref[..., c]), 1e-12)) for c in range(3)]


def flip(img: np.ndarray, ref: np.ndarray) -> float | None:
    """Mean HDR-FLIP (NVIDIA, BSD-3, ``pip install flip-evaluator``); None if it isn't installed."""
    try:
        import flip_evaluator  # noqa: PLC0415
    except ImportError:
        return None
    ref = np.ascontiguousarray(np.maximum(ref, 0), dtype=np.float32)
    img = np.ascontiguousarray(np.maximum(img, 0), dtype=np.float32)
    _, mean, _ = flip_evaluator.evaluate(ref, img, "HDR", applyMagma=False)
    return float(mean)


def furnace_error(img: np.ndarray, expected: float, mask: np.ndarray | None = None) -> float:
    """Relative error of the mean radiance against the value a furnace test must give."""
    px = img if mask is None else img[mask]
    return abs(float(np.mean(px)) - expected) / expected


def to_srgb8(img: np.ndarray, exposure: float = 0.0) -> np.ndarray:
    """Linear float image -> 8-bit sRGB, clipped (for previews only)."""
    x = np.clip(np.asarray(img, dtype=np.float64) * 2.0**exposure, 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (x * 255 + 0.5).astype(np.uint8)


def write_png(path, img8: np.ndarray) -> None:
    """Minimal PNG writer (no extra dependency)."""
    import struct  # noqa: PLC0415
    import zlib  # noqa: PLC0415

    h, w, _ = img8.shape
    raw = b"".join(b"\x00" + img8[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)
