# SPDX-License-Identifier: GPL-3.0-or-later
"""A small textured glTF prop for tests: a box with a checker base colour, a roughness/metal stripe, flat
occlusion and a flat normal map, written as .gltf (+ .bin + PNGs) or as one .glb."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

CHECK = ((220, 40, 30), (30, 60, 220))  # the two checker colours (sRGB)


def _png(img: np.ndarray) -> bytes:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImage

    img = np.ascontiguousarray(img, np.uint8)
    h, w = img.shape[:2]
    q = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    q.save(buf, "PNG")
    return bytes(ba.data())


def box_mesh(size: float = 0.2, open_top: bool = False):
    """24 vertices (4 a face, their own UVs and normals), 12 triangles, glTF's Y-up; ``open_top`` leaves out the
    +Y face (an open box, like most game props: open edges)."""
    h = size / 2
    P, N, UV, T = [], [], [], []
    for axis in range(3):
        for sgn in (1.0, -1.0):
            if open_top and axis == 1 and sgn > 0:
                continue
            n = np.zeros(3)
            n[axis] = sgn
            u = np.zeros(3)
            u[(axis + 1) % 3] = 1.0
            v = np.cross(n, u)
            base = len(P)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                P.append(n * h + u * a * h + v * b * h)
                N.append(n)
                UV.append(((a + 1) / 2, (1 - b) / 2))
            T += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return (np.asarray(P, np.float32), np.asarray(N, np.float32), np.asarray(UV, np.float32),
            np.asarray(T, np.uint16))


def textures(res: int = 64, cells: int = 4) -> dict[str, np.ndarray]:
    y, x = np.mgrid[0:res, 0:res]
    chk = ((x * cells // res) + (y * cells // res)) % 2
    base = np.where(chk[..., None] == 0, np.array(CHECK[0], np.uint8), np.array(CHECK[1], np.uint8)).astype(np.uint8)
    mr = np.zeros((res, res, 3), np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = np.where(x < res // 2, 60, 200)  # roughness
    mr[..., 2] = np.where(y < res // 2, 0, 255)  # metal
    nrm = np.zeros((res, res, 3), np.uint8)
    nrm[...] = (128, 128, 255)
    return {"base": base, "mr": mr, "normal": nrm}


def write_prop(folder: Path, glb: bool = False, size: float = 0.2, res: int = 64, open_top: bool = False) -> Path:
    """Write the prop into ``folder``; returns the .gltf or .glb path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    P, N, UV, T = box_mesh(size, open_top)
    tex = textures(res)
    pngs = [_png(tex[k]) for k in ("base", "mr", "normal")]
    blobs = [P.tobytes(), N.tobytes(), UV.tobytes(), T.tobytes()]
    if glb:
        blobs += pngs
    views, data = [], b""
    for b in blobs:
        pad = (-len(data)) % 4
        data += b"\0" * pad
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(b)})
        data += b
    acc = [{"bufferView": 0, "componentType": 5126, "count": len(P), "type": "VEC3",
            "min": P.min(0).tolist(), "max": P.max(0).tolist()},
           {"bufferView": 1, "componentType": 5126, "count": len(N), "type": "VEC3"},
           {"bufferView": 2, "componentType": 5126, "count": len(UV), "type": "VEC2"},
           {"bufferView": 3, "componentType": 5123, "count": T.size, "type": "SCALAR"}]
    if glb:
        images = [{"bufferView": 4 + i, "mimeType": "image/png"} for i in range(3)]
    else:
        names = ("base.png", "mr.png", "normal.png")
        for nm, b in zip(names, pngs, strict=True):
            (folder / nm).write_bytes(b)
        images = [{"uri": nm} for nm in names]
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "box"}],
         "meshes": [{"name": "box", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                                    "indices": 3, "material": 0}]}],
         "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                 "metallicRoughnessTexture": {"index": 1}},
                        "normalTexture": {"index": 2}}],
         "textures": [{"source": i} for i in range(3)], "images": images,
         "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(data)}]}
    if glb:
        js = json.dumps(g).encode()
        js += b" " * ((-len(js)) % 4)
        data += b"\0" * ((-len(data)) % 4)
        out = folder / "prop.glb"
        body = struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(data), b"BIN\0") + data
        out.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
        return out
    (folder / "prop.bin").write_bytes(data)
    g["buffers"][0]["uri"] = "prop.bin"
    out = folder / "prop.gltf"
    out.write_text(json.dumps(g))
    return out


def write_scan(folder: Path, res: int = 96, n: int = 14, size: float = 0.025) -> Path:
    """A small OBJ scan with its .mtl and a skin-coloured, mottled colour map (Scan Skin Import's test input): a
    gently curved sheet, +Z up in the file's Y-up space."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:res, 0:res] / (res - 1)
    base = np.array([205.0, 150.0, 125.0])
    tex = base[None, None, :] * (1.0 + 0.08 * np.sin(xx * 9)[..., None] * np.cos(yy * 7)[..., None])
    tex = np.clip(tex + rng.normal(0, 3, tex.shape), 0, 255).astype(np.uint8)
    (folder / "scan.png").write_bytes(_png(tex))
    xs = np.linspace(-size, size, n)
    lines = ["mtllib scan.mtl", "usemtl skin"]
    for y in xs:
        lines += [f"v {x:.5f} {y:.5f} {0.02 * (x * x + y * y) / size**2:.5f}" for x in xs]
    lines += [f"vt {(x + size) / (2 * size):.5f} {1 - (y + size) / (2 * size):.5f}" for y in xs for x in xs]
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i + 1, j * n + i + 2, (j + 1) * n + i + 1, (j + 1) * n + i + 2
            lines += [f"f {a}/{a} {b}/{b} {c}/{c}", f"f {b}/{b} {d}/{d} {c}/{c}"]
    (folder / "scan.obj").write_text("\n".join(lines))
    (folder / "scan.mtl").write_text("newmtl skin\nmap_Kd scan.png\n")
    return folder / "scan.obj"
