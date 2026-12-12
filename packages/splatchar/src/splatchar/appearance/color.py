# SPDX-License-Identifier: GPL-3.0-or-later
"""Colour spaces and image files.

Albedo is stored in linear ACEScg (the package format's rule). Images come in as
8- or 16-bit sRGB PNGs, or as float ``.npy`` arrays in linear Rec.709 or ACEScg,
and go out as sRGB PNGs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# linear Rec.709 / sRGB primaries (D65) -> ACEScg (AP1, D60), Bradford adapted
REC709_TO_ACESCG = np.array(
    [
        [0.6130974024, 0.3395231462, 0.0473794514],
        [0.0701937225, 0.9163538791, 0.0134523985],
        [0.0206155929, 0.1095697729, 0.8698146342],
    ]
)
ACESCG_TO_REC709 = np.linalg.inv(REC709_TO_ACESCG)
# luminance weights of ACEScg primaries (AP1 Y row)
ACESCG_LUMA = np.array([0.2722287168, 0.6740817658, 0.0536895174])

COLORSPACES = ("srgb", "linear_rec709", "acescg")


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, np.float64), 0.0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def to_acescg(rgb: np.ndarray, colorspace: str) -> np.ndarray:
    """Any supported colour space -> linear ACEScg."""
    if colorspace == "acescg":
        return np.asarray(rgb, np.float64)
    if colorspace == "srgb":
        rgb = srgb_to_linear(rgb)
    elif colorspace != "linear_rec709":
        raise ValueError(f"unknown colour space {colorspace!r}; use one of {COLORSPACES}")
    return np.asarray(rgb, np.float64) @ REC709_TO_ACESCG.T


def acescg_to_srgb(rgb: np.ndarray) -> np.ndarray:
    return linear_to_srgb(np.asarray(rgb, np.float64) @ ACESCG_TO_REC709.T)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, np.float64) @ ACESCG_LUMA


def read_image(path: str | Path, colorspace: str | None = None) -> np.ndarray:
    """(H, W, 3) linear ACEScg float. PNG/JPEG default to sRGB, .npy to linear Rec.709."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        img = np.load(p).astype(np.float64)[..., :3]
        return to_acescg(img, colorspace or "linear_rec709")
    if p.suffix.lower() == ".hdr":
        from .lighting import read_hdr

        return to_acescg(read_hdr(p), colorspace or "linear_rec709")
    from PIL import Image

    im = Image.open(p)
    arr = np.asarray(im)
    scale = 65535.0 if arr.dtype == np.uint16 or im.mode.startswith("I;16") else 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, -1)
    return to_acescg(arr[..., :3].astype(np.float64) / scale, colorspace or "srgb")


def write_png(path: str | Path, rgb_acescg: np.ndarray, exposure: float = 1.0, alpha: np.ndarray | None = None):
    """Write linear ACEScg as an 8-bit sRGB PNG (simple clip, no tone curve)."""
    from PIL import Image

    s = np.clip(acescg_to_srgb(np.asarray(rgb_acescg) * exposure), 0, 1)
    out = (s * 255 + 0.5).astype(np.uint8)
    if alpha is not None:
        out = np.concatenate([out, (np.clip(alpha, 0, 1)[..., None] * 255 + 0.5).astype(np.uint8)], -1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(path)


def write_gray16(path: str | Path, values: np.ndarray):
    """A 16-bit greyscale PNG of values in 0..1 (depth maps for image models)."""
    from PIL import Image

    v = (np.clip(values, 0, 1) * 65535 + 0.5).astype(np.uint16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(v).save(path)
