# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint parity demo: one layer stack on a mesh (UDIM texels) and on surfels of the same shape.

Builds a rounded crate as a UV-mapped mesh (two UDIM tiles) and as surfels, links them,
applies smart materials, a hand stroke and a projected decal through the link, then renders
both side by side under the same light, plus the UDIM maps and a parity report.

    python scripts/paint_parity_demo.py --out-dir out/paint_parity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from splatchar.paint import Layer, PaintScene, TexelScene, ViewCam
from splatchar.paint.commands import paint_render
from splatchar.paint.smart import smart_material_layers
from splatchar.paint.sync import PaintLink
from splatchar.paint.texels import matrix_to_quat

FACES = [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]
ISLAND = [(0.03, 0.03), (0.52, 0.03), (0.03, 0.52), (1.03, 0.03), (1.52, 0.03), (1.03, 0.52)]


def rounded(c, size, r):
    """Cube surface points c in [-1, 1]^3 -> rounded box (half size ``size``, edge radius r)."""
    inner = np.clip(c * size, -(size - r), size - r)
    d = c * size - inner
    n = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
    return inner + r * n, n


def face_grid(axis, sign, n):
    g = (np.arange(n + 1) / n) * 2 - 1
    a, b = [k for k in range(3) if k != axis]
    GI, GJ = np.meshgrid(g, g, indexing="ij")
    c = np.zeros(GI.shape + (3,))
    c[..., axis], c[..., a], c[..., b] = sign, GI, GJ
    return c, (GI + 1) / 2, (GJ + 1) / 2


def crate_mesh(n=24, size=0.15, r=0.03):
    V, UV, F = [], [], []
    for f, (axis, sign) in enumerate(FACES):
        c, u, v = face_grid(axis, sign, n)
        p, _ = rounded(c.reshape(-1, 3), size, r)
        base = len(V and np.concatenate(V)) if V else 0
        V.append(p)
        ou, ov = ISLAND[f]
        UV.append(np.stack([ou + 0.45 * u.ravel(), ov + 0.45 * v.ravel()], 1))
        for i in range(n):
            for j in range(n):
                q = base + i * (n + 1) + j
                F += [[q, q + n + 1, q + 1], [q + 1, q + n + 1, q + n + 2]]
    V, UV, F = np.concatenate(V), np.concatenate(UV), np.array(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (fn * V[F].mean(1)).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    return V, F, UV


def crate_surfels(m=110, size=0.15, r=0.03):
    P, N = [], []
    for axis, sign in FACES:
        g = ((np.arange(m) + 0.5) / m) * 2 - 1
        a, b = [k for k in range(3) if k != axis]
        GI, GJ = np.meshgrid(g, g, indexing="ij")
        c = np.zeros(GI.shape + (3,))
        c[..., axis], c[..., a], c[..., b] = sign, GI, GJ
        p, nrm = rounded(c.reshape(-1, 3), size, r)
        P.append(p)
        N.append(nrm)
    P, N = np.concatenate(P), np.concatenate(N)
    h = np.where(np.abs(N[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    t = np.cross(h, N)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    q = matrix_to_quat(np.stack([t, np.cross(N, t), N], 2))
    sp = 2 * size / m
    return PaintScene(P, q, np.tile([0.6 * sp, 0.6 * sp, 0.0], (len(P), 1)), np.ones(len(P)), meta={"name": "crate"})


def look_at(eye, target=(0, 0, 0), w=512, h=512, fov=35.0) -> ViewCam:
    eye = np.asarray(eye, np.float64)
    f = np.asarray(target, np.float64) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    V = np.eye(4)
    V[0, :3], V[1, :3], V[2, :3] = r, u, -f
    V[:3, 3] = -V[:3, :3] @ eye
    t = 1 / np.tan(np.radians(fov) / 2)
    n, fa = 0.01, 10.0
    P = np.array([[t, 0, 0, 0], [0, t, 0, 0], [0, 0, (fa + n) / (n - fa), 2 * fa * n / (n - fa)], [0, 0, -1, 0]])
    return ViewCam(P @ V, w, h, eye, f)


def decal(size=256) -> np.ndarray:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([20, 20, size - 20, size - 20], outline=(240, 200, 40, 255), width=18)
    d.polygon([(size // 2, 50), (size - 70, size - 70), (70, size - 70)], fill=(240, 200, 40, 255))
    return np.asarray(im, np.float64) / 255.0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="out/paint_parity")
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    V, F, UV = crate_mesh()
    tx = TexelScene.from_mesh(V, F, UV, resolution=a.resolution, name="crate")
    sp = crate_surfels()
    link = PaintLink(tx, sp)
    link.share_bakes(("curvature", "ao"))  # the mesh bakes drive both
    for name in ("painted_metal_worn", "dirt_cavities"):
        for ly in smart_material_layers(name):
            link.add_layer(ly)
    # a hand stroke (red scratch) and a projected decal, through the same view on both sides
    cam = look_at([0.42, -0.55, 0.32], w=512, h=512)
    stroke = link.add_layer(Layer("Hand stroke", kind="paint"))
    path = np.stack([np.linspace(170, 340, 24), 250 + 40 * np.sin(np.linspace(0, 3, 24))], 1)
    hits = link.stroke(stroke, cam, path, "albedo", (0.55, 0.04, 0.03), radius_px=9, hardness=0.7)
    logo = link.add_layer(Layer("Decal", kind="paint"))
    img = decal()
    front = look_at([0.0, -0.6, 0.0], w=256, h=256, fov=20)
    link.project(logo, front, img[..., :3], "albedo", alpha=img[..., 3])
    tx.save(out / "crate_mesh.splatpaint.npz")
    sp.save(out / "crate_splats.splatpaint.npz")
    maps = tx.write_maps(out / "maps", fmt="png")

    shots = []
    for az, el in ((35, 25), (-35, 20), (200, 30)):
        row = []
        for nm in ("mesh", "splats"):
            p = out / f"{nm}_{az}.png"
            paint_render(str(out / f"crate_{nm}.splatpaint.npz"), str(p), azimuth=az, elevation=el, size=a.size)
            row.append(Image.open(p).convert("RGBA"))
        shots.append(row)
    W = a.size
    sheet = Image.new("RGB", (2 * W, len(shots) * W + 28), (40, 42, 46))
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), "Poly (mesh, UDIM maps)", fill=(95, 212, 180))
    d.text((W + 10, 8), "Splat (surfels)", fill=(245, 154, 200))
    for i, row in enumerate(shots):
        for j, im in enumerate(row):
            sheet.paste(im, (j * W, 28 + i * W), im)
    sheet.save(out / "parity_sheet.png")
    tiles = [Image.open(maps["albedo"][t]).convert("RGB").resize((384, 384)) for t in sorted(maps["albedo"])]
    strip = Image.new("RGB", (384 * len(tiles), 384))
    for i, t in enumerate(tiles):
        strip.paste(t, (384 * i, 0))
    strip.save(out / "udim_albedo.png")
    report = {"texels": len(tx), "surfels": len(sp), "stroke_hits": hits, "parity": link.parity(),
              "tiles": {str(k): v for k, v in tx.tiles.items()}, "layers": [ly.name for ly in tx.layers]}  # fmt: skip
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
