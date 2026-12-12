# SPDX-License-Identifier: GPL-3.0-or-later
"""Demo founders and a contact sheet, so people and agents can see a family without MHR assets or a GPU.

``demo_body`` makes a distinct, plausible body from the species base by resizing and moving its
regions (a longer nose, wider-set eyes, a heavier jaw, bigger ears, a stockier build). It is a
test and demo tool; real founders come from sculpted or fitted bodies.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .species import Species


def region_edit(species: Species, points: np.ndarray, region: str, scale=(1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0)):
    """Scale a region about its centre (per axis) and move it, feathered by its mask."""
    w = species.masks[region]
    c = (points * w[:, None]).sum(0) / max(w.sum(), 1e-12)
    d = (points - c) * (np.asarray(scale, np.float64) - 1.0) + np.asarray(offset, np.float64)
    return points + w[:, None] * d


def demo_body(species: Species, seed: int, height: float | None = None, strength: float = 1.0) -> np.ndarray:
    """A distinct body for founder demos and tests: every region resized and moved at random."""
    r = np.random.default_rng(int(seed))
    p = species.base.copy()
    for region in species.shape_traits():
        big = 1.0 if region == "face_shape" else 2.0
        if region == "build":
            s = 1.0 + strength * np.array([r.normal(0, 0.06), r.normal(0, 0.05), 0.0])
            p = region_edit(species, p, region, s)
            continue
        s = 1.0 + strength * r.normal(0, 0.06 * big, 3)
        o = strength * r.normal(0, 0.0015 * big, 3) * np.array([0.0, 1.0, 1.0])  # keep the face symmetric
        p = region_edit(species, p, region, np.clip(s, 0.6, 1.6), o)
    if height is not None:
        p[:, 2] -= p[:, 2].min()
        p *= float(height) / float(p[:, 2].max())
    return p


def lab_to_srgb(lab) -> np.ndarray:
    """CIE Lab (D65) -> display sRGB 0..1."""
    L, a, b = (np.asarray(lab, np.float64)[..., i] for i in range(3))
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200

    def finv(t):
        return np.where(t > 6 / 29, t**3, 3 * (6 / 29) ** 2 * (t - 4 / 29))

    xyz = np.stack([0.95047 * finv(fx), finv(fy), 1.08883 * finv(fz)], -1)
    m = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = np.clip(xyz @ m.T, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


def render_sheet(
    family,
    out_png: str | Path,
    members: list[str] | None = None,
    size: int = 256,
    views=("front", "side"),
    region: str = "head",
) -> dict:
    """One row per member: its head (or whole body with region="body") in each view, in its skin tone.
    Sizes are kept true between members (the camera follows each member's eyes, the extent is shared)."""
    from ..preview import rasterize, write_png

    sp = family.species
    ids = members or family.order()
    rows = []
    for mid in ids:
        pts = family.body(mid)
        vals = family.appearance(mid)
        key = sp.meta.get("display_colour") or ("skin_tone" if "skin_tone" in vals else "")
        col = lab_to_srgb(vals[key]) if key in vals else np.array([0.8, 0.7, 0.6])
        if region == "head" and "head" in sp.group_names:
            w = sp.groups[sp.group_names.index("head")]
            centre = (pts * w[:, None]).sum(0) / w.sum()
            extent = 0.16
        else:
            centre = 0.5 * (pts.min(0) + pts.max(0))
            centre[2] = 1.0
            extent = 1.05
        tiles = [rasterize([(pts, sp.faces, col)], view=v, size=size, center=centre, extent=extent) for v in views]
        rows.append(np.concatenate(tiles, 1))
    img = np.concatenate(rows, 0)
    write_png(out_png, img)
    return {"png": str(out_png), "rows": ids, "views": list(views)}
