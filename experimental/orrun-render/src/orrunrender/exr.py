"""Minimal OpenEXR writer: scanline, uncompressed, 32-bit float R, G, B (no extra dependency).

Writes the ``chromaticities`` attribute, so tools such as Blender and Nuke know whether the pixels are
linear Rec.709 or ACEScg.
"""

from __future__ import annotations

import struct

import numpy as np

from .spectral import ACESCG_CHROMATICITIES

REC709_CHROMATICITIES = (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290)


def _attr(name: str, kind: str, data: bytes) -> bytes:
    return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(data)) + data


def write_exr(path, img: np.ndarray, space: str = "acescg") -> None:
    """Save an (h, w, 3) float image. ``space`` is ``acescg`` or ``srgb`` (linear Rec.709)."""
    img = np.ascontiguousarray(img, dtype=np.float32)
    h, w, _ = img.shape
    chroma = ACESCG_CHROMATICITIES if space == "acescg" else REC709_CHROMATICITIES
    channels = b"".join(c.encode() + b"\0" + struct.pack("<iBBBBii", 2, 0, 0, 0, 0, 1, 1) for c in "BGR") + b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = (struct.pack("<ii", 20000630, 2)
              + _attr("channels", "chlist", channels)
              + _attr("chromaticities", "chromaticities", struct.pack("<8f", *chroma))
              + _attr("compression", "compression", b"\0")
              + _attr("dataWindow", "box2i", box)
              + _attr("displayWindow", "box2i", box)
              + _attr("lineOrder", "lineOrder", b"\0")
              + _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
              + _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
              + _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
              + b"\0")
    line_bytes = 3 * w * 4
    first = len(header) + 8 * h
    offsets = struct.pack(f"<{h}Q", *[first + y * (8 + line_bytes) for y in range(h)])
    with open(path, "wb") as f:
        f.write(header + offsets)
        for y in range(h):
            row = img[y]
            f.write(struct.pack("<ii", y, line_bytes))
            f.write(row[:, 2].tobytes() + row[:, 1].tobytes() + row[:, 0].tobytes())
