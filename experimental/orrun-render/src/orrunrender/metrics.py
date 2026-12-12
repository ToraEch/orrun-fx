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


def srgb_to_lab(rgb: np.ndarray, white_y: float = 1.0) -> np.ndarray:
    """Linear sRGB -> CIELAB (D65 white scaled to luminance ``white_y``)."""
    from .spectral import SRGB_TO_XYZ  # noqa: PLC0415

    xyz = np.asarray(rgb, dtype=np.float64) @ SRGB_TO_XYZ.T / white_y
    wn = SRGB_TO_XYZ @ np.ones(3)
    t = xyz / wn
    d = 6 / 29
    f = np.where(t > d**3, np.cbrt(np.maximum(t, 0)), t / (3 * d * d) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference (Sharma, Wu and Dalal's formulation)."""
    l1, a1, b1 = np.moveaxis(np.asarray(lab1, dtype=np.float64), -1, 0)
    l2, a2, b2 = np.moveaxis(np.asarray(lab2, dtype=np.float64), -1, 0)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cm = (c1 + c2) / 2
    g = 0.5 * (1 - np.sqrt(cm**7 / (cm**7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dl, dc = l2 - l1, c2p - c1p
    dh = h2p - h1p
    dh = np.where(c1p * c2p == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    dhh = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))
    lm, cpm = (l1 + l2) / 2, (c1p + c2p) / 2
    hs = h1p + h2p
    hm = np.where(c1p * c2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm))
         + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.20 * np.cos(np.radians(4 * hm - 63)))
    sl = 1 + 0.015 * (lm - 50) ** 2 / np.sqrt(20 + (lm - 50) ** 2)
    sc = 1 + 0.045 * cpm
    sh = 1 + 0.015 * cpm * t
    rt = -2 * np.sqrt(cpm**7 / (cpm**7 + 25.0**7)) * np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2))))
    return np.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dhh / sh) ** 2 + rt * (dc / sc) * (dhh / sh))


def patch_means(img: np.ndarray, centres, half: int = 3) -> np.ndarray:
    return np.array([img[r - half:r + half + 1, c - half:c + half + 1].reshape(-1, 3).mean(0) for r, c in centres])
