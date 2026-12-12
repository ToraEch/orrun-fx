# SPDX-License-Identifier: GPL-3.0-or-later
"""Splat density tied to skin stretch.

Three parts, all driven by the skin's deformation gradient F per triangle (the
same F that ``splats.pose`` uses to stretch each surfel, PhysGaussian's rule):

1. Build time: ``plan_density`` finds each triangle's largest principal stretch
   over a set of sample poses (elbows, knees, mouth), and ``densify`` adds
   splats there, so that at the most stretched pose the splats are no bigger than
   at rest and detail does not smear.
2. Render time, compression: ``stretch_opacity`` lowers opacity where skin is
   squashed, so piled-up surfels keep the same coverage per area instead of
   darkening fringes.
3. Render time, wrinkles: ``compression_wrinkles`` tilts shading normals into
   fine folds across the direction of compression. Wrinkles come from the
   compression map, not from extra splats.
"""

from __future__ import annotations

import numpy as np

from ..splats import SplatSet, triangle_frames


def in_plane_stretch(rest_points: np.ndarray, posed_points: np.ndarray, tris: np.ndarray):
    """Principal stretches of each triangle in its own plane.

    Returns (sigma_min (T,), sigma_max (T,), u_min (T, 2) direction of least stretch in
    the rest triangle's (t, b) frame, A (T, 3, 2) images of the rest t and b axes)."""
    R0, E0 = triangle_frames(rest_points, tris)
    _, E1 = triangle_frames(posed_points, tris)
    F = np.einsum("nij,njk->nik", E1, np.linalg.inv(E0))
    A = np.einsum("nij,njk->nik", F, R0[:, :, :2])
    C = np.einsum("nji,njk->nik", A, A)
    w, V = np.linalg.eigh(C)
    s = np.sqrt(np.maximum(w, 0))
    return s[:, 0], s[:, 1], V[:, :, 0], A


def stretch_opacity(opacity: np.ndarray, stretch: np.ndarray) -> np.ndarray:
    """Opacity under compression (stretch < 1): 1 - (1 - a)^(stretch^2) keeps coverage per
    unit area constant as surfels crowd together. Stretched skin keeps its opacity:
    its surfels grow with the skin instead."""
    a = np.clip(np.asarray(opacity, np.float64), 0, 0.999)
    s2 = np.clip(np.asarray(stretch, np.float64), 0, 1) ** 2
    return np.where(np.asarray(stretch) < 1, 1 - (1 - a) ** s2, a)


def compression_wrinkles(
    rest_points: np.ndarray,
    posed_points: np.ndarray,
    s: SplatSet,
    normals: np.ndarray,
    wavelength: float = 0.006,
    full_at: float = 0.25,
    max_tilt: float = 0.45,
) -> np.ndarray:
    """Shading normals with fine folds where the skin is compressed.

    Folds run across the direction of greatest compression with the given
    wavelength (metres, in rest space, so they stay put on the skin). Their depth
    grows with compression and is full at ``full_at`` (25% shorter). ``max_tilt``
    is the largest normal tilt in radians. Folds need at least two splats per
    wavelength to show; finer folds alias, so keep wavelength above twice the splat
    spacing."""
    smin, _, u, A = in_plane_stretch(rest_points, posed_points, s.triangle)
    comp = np.clip((1 - smin) / full_at, 0, 1)
    if not comp.any():
        return normals
    R0, _ = triangle_frames(rest_points, s.triangle)
    d0 = np.einsum("nij,nj->ni", R0[:, :, :2], u)  # rest-space compression direction
    P0 = np.asarray(rest_points, np.float64)[s.triangle]
    x0 = np.einsum("nk,nki->ni", s.barycentric, P0)
    phase = 2 * np.pi * np.einsum("ni,ni->n", x0, d0) / wavelength
    d1 = np.einsum("nij,nj->ni", A, u)
    d1 /= np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-12)
    tilt = np.tan(max_tilt * comp * np.sin(phase))
    n = normals + tilt[:, None] * d1
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def plan_density(rest_points: np.ndarray, s: SplatSet, posed_points_list, max_factor: int = 9) -> np.ndarray:
    """How many times more splats each splat's triangle needs: ceil(max principal stretch^2)
    over the sample poses, clipped to 1..max_factor. Returns a factor per splat."""
    tris = s.triangle
    worst = np.ones(len(tris))
    for posed in posed_points_list:
        _, smax, _, _ = in_plane_stretch(rest_points, posed, tris)
        worst = np.maximum(worst, smax)
    return np.clip(np.ceil(worst**2 - 1e-6), 1, max_factor).astype(np.int64)


def densify(s: SplatSet, factor: np.ndarray, seed: int = 0) -> tuple[SplatSet, np.ndarray]:
    """Replace each splat whose factor k > 1 by k smaller splats spread over the same
    area of its triangle. In-plane scales shrink by sqrt(k), so coverage stays the
    same; material is copied from the parent. Returns (new splats, parent index)."""
    factor = np.asarray(factor, np.int64)
    rng = np.random.default_rng(seed)
    parent = np.repeat(np.arange(len(s)), factor)
    k = factor[parent].astype(np.float64)
    # children jitter around the parent inside its footprint, in barycentric space
    first = np.r_[0, np.cumsum(factor)[:-1]]
    child = np.arange(len(parent)) - first[parent]
    golden = 2.39996323
    r = np.sqrt((child + 0.5) / k) * (k > 1)
    th = child * golden + rng.uniform(0, 2 * np.pi, len(s))[parent]
    # footprint radius in barycentric units, about the parent's sigma relative to its triangle size
    spread = 0.3
    du, dv = spread * r * np.cos(th), spread * r * np.sin(th)
    bary = s.barycentric[parent] + np.stack([-du - dv, du, dv], -1)
    bary = np.clip(bary, 0, None)
    bary /= bary.sum(1, keepdims=True)
    scale = s.local_scale[parent].copy()
    scale[:, :2] /= np.sqrt(k)[:, None]

    def take(a):
        return None if a is None else np.asarray(a)[parent]

    out = SplatSet(
        triangle=s.triangle[parent],
        barycentric=bary,
        offset=s.offset[parent],
        local_orientation=s.local_orientation[parent],
        local_scale=scale,
        opacity=s.opacity[parent],
        albedo=s.albedo[parent],
        roughness=take(s.roughness),
        specular=take(s.specular),
        normal=take(s.normal),
        kernel=s.kernel,
        extra={kk: np.asarray(v)[parent] for kk, v in s.extra.items()},
    )
    return out, parent
