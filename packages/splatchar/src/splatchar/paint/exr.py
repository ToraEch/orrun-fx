# SPDX-License-Identifier: GPL-3.0-or-later
"""A small OpenEXR reader and writer in numpy and zlib (no outside library).

Paint keeps linear colour, so its texture maps are EXR. This covers the scanline files
paint and the AI painter write: NONE, ZIPS and ZIP compression, HALF and FLOAT channels.
Files with other compressions (PIZ, DWAA, ...) or tiles are read through the ``OpenEXR``
Python package when it is installed, and refused with a clear message otherwise.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

MAGIC = 20000630
_COMPRESSION = {"none": 0, "zips": 2, "zip": 3}
_LINES = {0: 1, 2: 1, 3: 16}
_PIXEL = {1: np.dtype("<f2"), 2: np.dtype("<f4"), 0: np.dtype("<u4")}


def _attr(name: str, kind: str, payload: bytes) -> bytes:
    return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(payload)) + payload


def _predict(raw: bytes) -> bytes:
    """OpenEXR's ZIP pre-pass: split even/odd bytes, then delta-code."""
    a = np.frombuffer(raw, np.uint8)
    t = np.concatenate([a[0::2], a[1::2]])
    if len(t) > 1:
        d = (t[1:].astype(np.int16) - t[:-1].astype(np.int16) + 128) & 255
        t = np.concatenate([t[:1], d.astype(np.uint8)])
    return t.tobytes()


def _unpredict(data: bytes) -> bytes:
    t = np.frombuffer(data, np.uint8).astype(np.int64)
    if len(t) > 1:
        t = np.concatenate([t[:1], t[1:] - 128])
        t = np.cumsum(t) & 255
    t = t.astype(np.uint8)
    half = (len(t) + 1) // 2
    out = np.empty(len(t), np.uint8)
    out[0::2], out[1::2] = t[:half], t[half:]
    return out.tobytes()


def write_exr(path, image: np.ndarray, channels=None, half: bool = True, compression: str = "zip") -> Path:
    """Write (H, W) or (H, W, C) float data. ``channels`` names them (default Y, RGB or RGBA)."""
    img = np.asarray(image, np.float32)
    if img.ndim == 2:
        img = img[..., None]
    h, w, c = img.shape
    if channels is None:
        channels = {1: ["Y"], 2: ["Y", "A"], 3: ["R", "G", "B"], 4: ["R", "G", "B", "A"]}.get(c)
        if channels is None:
            channels = [f"C{i}" for i in range(c)]
    if len(channels) != c:
        raise ValueError(f"{c} channels in the image but {len(channels)} names")
    comp = _COMPRESSION[compression]
    order = sorted(range(c), key=lambda i: channels[i])  # EXR stores channels sorted by name
    ptype, dt = (1, np.dtype("<f2")) if half else (2, np.dtype("<f4"))
    chl = b"".join(channels[i].encode() + b"\0" + struct.pack("<iB3xii", ptype, 0, 1, 1) for i in order) + b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = (
        struct.pack("<ii", MAGIC, 2)
        + _attr("channels", "chlist", chl)
        + _attr("compression", "compression", bytes([comp]))
        + _attr("dataWindow", "box2i", box)
        + _attr("displayWindow", "box2i", box)
        + _attr("lineOrder", "lineOrder", b"\0")
        + _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
        + _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0))
        + _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
        + b"\0"
    )
    planar = np.ascontiguousarray(img[..., order].astype(dt).transpose(0, 2, 1))  # (h, c, w) per scanline
    step = _LINES[comp]
    chunks = []
    for y in range(0, h, step):
        raw = planar[y : y + step].tobytes()
        data = raw if comp == 0 else zlib.compress(_predict(raw), 6)
        if comp and len(data) >= len(raw):
            data = raw  # the format allows storing a chunk raw when that is smaller
        chunks.append(struct.pack("<ii", y, len(data)) + data)
    pos = len(header) + 8 * len(chunks)
    table = []
    for ch in chunks:
        table.append(struct.pack("<Q", pos))
        pos += len(ch)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"".join(table) + b"".join(chunks))
    return path


def _parse_header(buf: bytes):
    magic, version = struct.unpack_from("<ii", buf, 0)
    if magic != MAGIC:
        raise ValueError("not an OpenEXR file")
    if version & 0x200 or version & 0x1000:
        return None, version, 8  # tiled or multi-part: not ours
    attrs, p = {}, 8
    while buf[p] != 0:
        e = buf.index(b"\0", p)
        name = buf[p:e].decode()
        e2 = buf.index(b"\0", e + 1)
        kind = buf[e + 1 : e2].decode()
        (size,) = struct.unpack_from("<i", buf, e2 + 1)
        attrs[name] = (kind, buf[e2 + 5 : e2 + 5 + size])
        p = e2 + 5 + size
    return attrs, version, p + 1


def _channels(payload: bytes):
    out, p = [], 0
    while payload[p] != 0:
        e = payload.index(b"\0", p)
        ptype, _, xs, ys = struct.unpack_from("<iB3xii", payload, e + 1)
        out.append((payload[p:e].decode(), ptype, xs, ys))
        p = e + 1 + 16
    return out


def read_exr(path) -> tuple[np.ndarray, list[str]]:
    """(H, W, C) float32 and the channel names, in the file's (alphabetical) order."""
    buf = Path(path).read_bytes()
    attrs, _, p = _parse_header(buf)
    comp = attrs["compression"][1][0] if attrs else None
    if attrs is None or comp not in _LINES:
        return _read_with_openexr(path)
    chans = _channels(attrs["channels"][1])
    if any(xs != 1 or ys != 1 for _, _, xs, ys in chans):
        return _read_with_openexr(path)
    x0, y0, x1, y1 = struct.unpack("<iiii", attrs["dataWindow"][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    step = _LINES[comp]
    nchunks = (h + step - 1) // step
    offsets = struct.unpack_from(f"<{nchunks}Q", buf, p)
    img = np.zeros((h, w, len(chans)), np.float32)
    row_bytes = sum(_PIXEL[t].itemsize for _, t, _, _ in chans) * w
    for off in offsets:
        y, size = struct.unpack_from("<ii", buf, off)
        data = buf[off + 8 : off + 8 + size]
        lines = min(step, y1 + 1 - y)
        if comp and size < row_bytes * lines:
            data = _unpredict(zlib.decompress(data))
        q = 0
        for li in range(lines):
            for ci, (_, t, _, _) in enumerate(chans):
                n = _PIXEL[t].itemsize * w
                img[y - y0 + li, :, ci] = np.frombuffer(data, _PIXEL[t], w, q).astype(np.float32)
                q += n
    return img, [c[0] for c in chans]


def _read_with_openexr(path):
    try:
        import OpenEXR  # BSD-3-Clause, optional
    except ImportError as e:
        raise ValueError(
            f"{path}: this EXR uses tiles or a compression paint cannot read itself "
            "(it reads NONE, ZIPS and ZIP scanline files); save it with ZIP compression, "
            "or pip install OpenEXR"
        ) from e
    with OpenEXR.File(str(path)) as f:
        ch = f.channels()
        names = sorted(ch)
        img = np.stack([np.asarray(ch[n].pixels, np.float32) for n in names], -1)
    return img, names


def read_rgb(path) -> np.ndarray:
    """An EXR as (H, W, C) with colour channels first in R, G, B, A order (Y for grey)."""
    img, names = read_exr(path)
    want = [n for n in ("R", "G", "B", "A") if n in names] or [n for n in ("Y", "A") if n in names] or names
    return img[..., [names.index(n) for n in want]]
