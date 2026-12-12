# SPDX-License-Identifier: GPL-3.0-or-later
"""Lit preview: the painted material shaded with the phase 4 skin model.

Same BRDF and lighting as rendering and fitting (``appearance.shading``: Lambert plus
GGX against nine SH coefficients and suns), evaluated once per splat toward the viewer,
so the paint can be judged under studio, sunset or overcast light. This is a thin layer
over the shared model: shadows, SSS and other renderer work land here automatically.

``appearance.lighting``, ``appearance.shading`` and ``appearance.color`` are numpy-only;
the Blender add-on bundles copies of them next to this package.
"""

from __future__ import annotations

import numpy as np

from ..appearance.lighting import Lighting
from ..appearance.shading import shading_terms

LIGHTINGS = ("studio", "sunset", "overcast", "flat")


def lighting(spec="studio", rotate_deg: float = 0.0, intensity: float = 1.0) -> Lighting:
    """A preset name or a Lighting spec dict, optionally turned about Z and scaled."""
    lt = Lighting.from_spec(spec)
    if rotate_deg:
        lt = lt.rotated_z(rotate_deg)
    if intensity != 1.0:
        lt = lt.scaled(intensity)
    return lt


def lit_radiance(
    scene,
    channels: dict,
    lt: Lighting,
    view_origin: np.ndarray | None = None,
    view_forward: np.ndarray | None = None,
) -> np.ndarray:
    """Outgoing radiance (N, 3), linear ACEScg, of every splat toward the viewer, from the
    shared shading model (``appearance.shading.shading_terms``; no second shading path).

    view_origin: eye position (perspective); otherwise view_forward gives a parallel view.
    Normals and positions are the drawn (posed, if set) placement."""
    pos = scene.draw_positions
    n = scene.to_draw(channels["normal"])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if view_origin is not None:
        v = np.asarray(view_origin, np.float64) - pos
    else:
        v = -np.broadcast_to(np.asarray(view_forward if view_forward is not None else (0, 1, 0), np.float64), pos.shape)
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    n = np.where((np.einsum("ni,ni->n", n, v) < 0)[:, None], -n, n)  # a surfel seen from behind
    D, S = shading_terms(n, v, channels["roughness"], channels["specular"], lt)
    return np.clip(channels["albedo"], 0, None) * D + S


def tonemap_srgb(radiance: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Linear ACEScg radiance to display sRGB with a gentle shoulder (no harsh clipping)."""
    from .colors import acescg_to_rec709, linear_to_srgb

    x = np.clip(acescg_to_rec709(np.asarray(radiance) * exposure), 0, None)
    x = x / (1.0 + 0.15 * x)  # soft shoulder, about neutral below 1
    return np.clip(linear_to_srgb(x * 1.15), 0, 1)


def facing_opacity(
    scene, opacity: np.ndarray, view_origin=None, view_forward=None, start: float = -0.15, end: float = -0.4
) -> np.ndarray:
    """Opacity with splats facing away from the viewer faded out.

    Blender draws surfels as flat 3D Gaussians blended without a depth pre-pass, so the far
    side of thin parts shows through the near side's soft edges. Culling back faces per view
    removes that. Only clearly back-facing splats go (facing below ``start``, gone by ``end``),
    so surfels tilted a little by posing or shading never open holes at silhouettes."""
    pos = scene.draw_positions
    n = scene.draw_normals
    if view_origin is not None:
        v = np.asarray(view_origin, np.float64) - pos
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    else:
        v = -np.broadcast_to(np.asarray(view_forward, np.float64), pos.shape)
    c = np.einsum("ni,ni->n", n, v)
    return np.asarray(opacity, np.float64) * np.clip((c - end) / (start - end), 0.0, 1.0)
