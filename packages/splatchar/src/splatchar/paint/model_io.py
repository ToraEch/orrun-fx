# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint mode for field models (``.splatmodel.json`` recipes, ``splatchar.model``).

A recipe is the source of truth for a prop's shape, so painting works on surfels seeded
from it, with three things a scan or PLY cannot give:

- **Exact curvature**: from the field's own gradient, not from a voxel grid of splats.
- **Part masks**: each surfel knows which shape of the recipe owns it, so a layer can be
  limited to "the barrel" or "the bolts" (Substance's ID masks, without painting IDs).
- **Paint survives remodeling**: after the recipe changes, ``transfer_paint`` carries
  painted strokes and paint masks onto the new surfels by nearest rest position.

Needs scipy (the seeding does). Not part of the Blender add-on's bundled engine; the
add-on reaches it through the ``paint_*`` commands.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .colors import srgb_to_acescg
from .layers import Layer, Mask
from .scene import PaintScene


def is_recipe(path: str) -> bool:
    return str(path).endswith(".splatmodel.json")


def bake_curvature_field(recipe, positions: np.ndarray, normals: np.ndarray, edge_width: float = 0.004) -> np.ndarray:
    """Curvature in [-1, 1] from the exact field: divergence of the unit gradient, by central
    differences at the scale of ``edge_width``, sampled just outside the surface."""
    p = np.asarray(positions, np.float64) + 0.25 * edge_width * np.asarray(normals, np.float64)
    h = 0.5 * edge_width
    div = np.zeros(len(p))
    for a in range(3):
        d = np.zeros(3)
        d[a] = h
        div += (recipe.gradient(p + d)[:, a] - recipe.gradient(p - d)[:, a]) / (2 * h)
    return np.tanh(div * edge_width * 0.5)


def scene_from_recipe(
    path: str, spacing: float = 0.0, crease: bool = True, edge_width: float = 0.0
) -> tuple[PaintScene, object]:
    """Seed surfels on a field model and make a paint scene with field curvature and parts."""
    from ..model.recipe import Recipe
    from ..model.seed import seed

    r = Recipe.load(Path(path))
    lo, hi = r.bounds()
    ext = float(np.max(hi - lo))
    spacing = float(spacing) or ext / 150.0
    s = seed(r, spacing, crease=crease)
    scl = np.concatenate([s.scale, np.zeros((len(s), 1))], 1)
    albedo = np.asarray(r.material.get("albedo", (0.6, 0.6, 0.62)), np.float64)
    base = {"albedo": np.tile(srgb_to_acescg(albedo[None])[0], (len(s), 1))}
    for ch in ("roughness", "specular"):
        if ch in r.material:
            base[ch] = np.full(len(s), float(r.material[ch]))
    sc = PaintScene(
        s.center,
        s.quaternions(),
        scl,
        s.opacity,
        base=base,
        meta={
            "source": str(Path(path).resolve()),
            "kind": "model",
            "name": r.name,
            "parts": r.shape_ids(),
            "spacing": spacing,
        },
    )
    sc.bakes["part"] = s.owner.astype(np.float64)
    ew = float(edge_width) or max(2.5 * spacing, ext / 150.0)
    sc.bakes["curvature"] = bake_curvature_field(r, sc.positions, sc.normals, ew)
    return sc, r


def transfer_paint(old: PaintScene, new: PaintScene, max_distance: float | None = None) -> dict:
    """Carry layers from an old scene onto new splats of the same object (after remodeling
    or re-seeding). Fill layers and generator masks copy as they are; painted values, paint
    coverage and paint masks follow the nearest old splat with a similar normal. Splats with
    nothing near (new geometry) start unpainted."""
    from scipy.spatial import cKDTree

    k = min(8, len(old))
    d, ids = cKDTree(old.positions).query(new.positions, k)
    d, ids = d.reshape(len(new), k), ids.reshape(len(new), k)
    agree = np.einsum("nki,ni->nk", old.normals[ids], new.normals) > 0.5
    score = np.where(agree, d, np.inf)
    best = np.argmin(score, 1)
    src = ids[np.arange(len(new)), best]
    dist = score[np.arange(len(new)), best]
    ext = float(np.max(new.positions.max(0) - new.positions.min(0)))
    limit = (
        max_distance
        if max_distance is not None
        else max(3.0 * float(np.median(old.radius) + np.median(new.radius)), 0.05 * ext)
    )
    ok = np.isfinite(dist) & (dist <= limit)

    def carry(a: np.ndarray) -> np.ndarray:
        out = np.zeros((len(new),) + a.shape[1:])
        out[ok] = a[src[ok]]
        return out

    layers = []
    for lay in old.layers:
        nl = Layer(lay.name, lay.kind, lay.enabled, lay.opacity, dict(lay.channels), dict(lay.blend))
        nl.painted = {c: carry(v) for c, v in lay.painted.items()}
        nl.alpha = {c: carry(v) for c, v in lay.alpha.items()}
        nl.masks = [
            Mask(
                m.kind,
                dict(m.params),
                m.op,
                m.lo,
                m.hi,
                m.contrast,
                m.invert,
                m.opacity,
                m.enabled,
                None if m.values is None else carry(np.asarray(m.values)),
            )  # fmt: skip
            for m in lay.masks
        ]
        layers.append(nl)
    new.layers = layers
    return {"carried": int(ok.sum()), "new_unpainted": int((~ok).sum()), "max_distance_m": float(limit)}
