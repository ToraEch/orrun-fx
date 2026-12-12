# SPDX-License-Identifier: GPL-3.0-or-later
"""Seed skin surfels on a body and measure how well they cover it.

Seeding is area-weighted: every square centimetre of skin gets the same number
of surfels wherever the mesh is coarse or fine, so splat density does not
inherit the polygon layout. Each surfel is an isotropic disc sized from the
mean spacing, bound to its triangle in rest space (``splats.SplatSet``).

``surface_coverage`` evaluates the splats on the skin itself rather than in a
picture: it samples points on the (posed) surface and adds up the surfels
around each one, giving the accumulated opacity (holes) and the colour the
splats reconstruct there (smearing). It needs no GPU and no camera, so the
stretch gate runs in CI; gsplat renders on a GPU add the pictures.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .splats import SplatSet, pose, quat_to_matrix, triangle_frames


def triangle_areas(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = np.asarray(points, np.float64)[tris]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


def sample_surface(
    points: np.ndarray, tris: np.ndarray, n: int, rng: np.random.Generator, density: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """n area-weighted samples: (triangle index (n,), barycentric (n, 3)). Stratified per triangle
    (each gets floor or ceil of its share), so density is even with no Poisson clumping across triangles.
    ``density`` (per triangle, relative) puts more samples where it is higher."""
    area = triangle_areas(points, tris)
    if density is not None:
        area = area * np.asarray(density, np.float64)
    share = area / area.sum() * n
    count = np.floor(share).astype(np.int64)
    rest = n - count.sum()
    if rest > 0:
        frac = share - count
        extra = rng.choice(len(tris), size=rest, replace=False, p=frac / frac.sum())
        count[extra] += 1
    tri = np.repeat(np.arange(len(tris)), count)
    r1, r2 = rng.random(len(tri)), rng.random(len(tri))
    s = np.sqrt(r1)
    bary = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    return tri, bary


def detail_density(
    points: np.ndarray, tris: np.ndarray, normals: np.ndarray, sigma0: float, k: float = 4.0, cap: float = 16.0
) -> np.ndarray:
    """Relative surfel density per triangle so that, where the surface curves tightly (eyelid
    creases, lip lines, nostrils, ears, knuckles), a surfel is no wider than the radius of
    curvature over ``k``. Curvature is the largest normal change per metre along the
    triangle's edges; ``sigma0`` is the even-density surfel size. 1 on flat skin, at most
    ``cap`` (surfels down to a quarter of the size at the default)."""
    p, n = points[tris], normals[tris]
    curv = np.zeros(len(tris))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        dn = np.linalg.norm(n[:, a] - n[:, b], axis=1)
        dp = np.maximum(np.linalg.norm(p[:, a] - p[:, b], axis=1), 1e-9)
        curv = np.maximum(curv, dn / dp)
    return np.clip((sigma0 * k * curv) ** 2, 1.0, cap)


def seed_surfels(
    points: np.ndarray,
    tris: np.ndarray,
    n: int,
    color: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    sigma_per_spacing: float = 0.75,
    opacity: float = 0.95,
    seed: int = 0,
) -> SplatSet:
    """n surfels over the body, bound to its triangles. ``color(tri_index, barycentric)`` gives linear
    albedo per surfel (default: a flat light skin tone). Sigma is ``sigma_per_spacing`` times the mean
    spacing sqrt(area / n), enough overlap that the skin reads as closed at rest."""
    tris = np.asarray(tris, np.int64)
    rng = np.random.default_rng(seed)
    ti, bary = sample_surface(points, tris, n, rng)
    spacing = np.sqrt(triangle_areas(points, tris).sum() / n)
    sigma = sigma_per_spacing * spacing
    # random spin about the normal (isotropic discs, but keeps later anisotropic edits unbiased)
    ang = rng.random(len(ti)) * np.pi
    quat = np.stack([np.cos(ang / 2), np.zeros_like(ang), np.zeros_like(ang), np.sin(ang / 2)], 1)
    albedo = color(ti, bary) if color else np.tile([0.60, 0.42, 0.34], (len(ti), 1))
    m = len(ti)
    return SplatSet(
        triangle=tris[ti],
        barycentric=bary,
        offset=np.zeros(m),
        local_orientation=quat,
        local_scale=np.stack([np.full(m, sigma), np.full(m, sigma), np.zeros(m)], 1),
        opacity=np.full(m, opacity),
        albedo=np.asarray(albedo, np.float64),
        roughness=np.full(m, 0.45),
        specular=np.full(m, 0.5),
    )


def checker_color(
    uv_of: Callable[[np.ndarray, np.ndarray], np.ndarray], cells: int = 48
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """A two-tone skin checker in the body's UVs: a test pattern whose edges show smearing."""
    light, dark = np.array([0.62, 0.44, 0.36]), np.array([0.20, 0.11, 0.08])

    def f(ti, bary):
        uv = uv_of(ti, bary)
        k = (np.floor(uv[:, 0] * cells) + np.floor(uv[:, 1] * cells)).astype(np.int64) % 2
        return np.where(k[:, None] == 1, dark, light)

    return f


def surface_coverage(
    rest_points: np.ndarray,
    posed_points: np.ndarray,
    splats: SplatSet,
    sample_tri: np.ndarray,
    sample_bary: np.ndarray,
    tris: np.ndarray,
    truth: np.ndarray | None = None,
    stretch_scales: bool = True,
    max_normal_distance: float = 0.004,
) -> dict[str, np.ndarray]:
    """Accumulated opacity and reconstructed colour of triangle-bound surfels at sample points on the posed mesh.

    stretch_scales=False keeps every surfel at its rest size (positions still follow the skin): the naive
    binding, used as a control to show the metric does catch holes."""
    pos, quat, scale, _, _ = pose(rest_points, posed_points, splats)
    if not stretch_scales:
        R1, _ = triangle_frames(posed_points, splats.triangle)
        rot = np.einsum("nij,njk->nik", R1, quat_to_matrix(splats.local_orientation))
        scale = splats.local_scale.copy()
    else:
        rot = quat_to_matrix(quat)
    P = np.asarray(posed_points, np.float64)[tris[sample_tri]]
    x = np.einsum("nk,nki->ni", sample_bary, P)
    _, Es = triangle_frames(posed_points, tris[sample_tri])
    return coverage(pos, rot, scale, splats.opacity, splats.albedo, x, Es[:, :, 2], truth, max_normal_distance)


def coverage(
    pos: np.ndarray,
    rot: np.ndarray,
    scale: np.ndarray,
    opacity: np.ndarray,
    albedo: np.ndarray,
    x: np.ndarray,
    normals: np.ndarray,
    truth: np.ndarray | None = None,
    max_normal_distance: float = 0.004,
) -> dict[str, np.ndarray]:
    """Surfels (positions, rotation matrices with z = normal, scales) evaluated at surface points x with
    normals: per point alpha (0..1), colour, and |colour - truth| (mean over RGB) if truth is given.
    Only surfels on the same sheet count (within ``max_normal_distance`` of the point's tangent plane
    and facing the same way)."""
    from scipy.spatial import cKDTree

    reach = 3.5 * float(scale[:, :2].max())
    tree = cKDTree(pos)
    alpha = np.zeros(len(x))
    color = np.zeros((len(x), 3))
    wsum = np.zeros(len(x))
    for start in range(0, len(x), 20000):  # chunks bound the memory
        sl = slice(start, start + 20000)
        nbrs = tree.query_ball_point(x[sl], reach)
        rows = np.repeat(np.arange(len(nbrs)), [len(n) for n in nbrs]) + start
        cols = np.fromiter((c for n in nbrs for c in n), np.int64, count=len(rows))
        d = x[rows] - pos[cols]
        R = rot[cols]
        a = np.einsum("ni,ni->n", d, R[:, :, 0]) / np.maximum(scale[cols, 0], 1e-12)
        b = np.einsum("ni,ni->n", d, R[:, :, 1]) / np.maximum(scale[cols, 1], 1e-12)
        h = np.einsum("ni,ni->n", d, R[:, :, 2])
        same_sheet = (np.abs(h) < max_normal_distance) & (np.einsum("ni,ni->n", normals[rows], R[:, :, 2]) > 0.3)
        g = np.where(same_sheet, opacity[cols] * np.exp(-0.5 * (a * a + b * b)), 0.0)
        g = np.minimum(g, 0.999)
        logt = np.zeros(len(x))
        np.add.at(logt, rows, np.log1p(-g))
        alpha[sl] = 1 - np.exp(logt[sl])
        np.add.at(wsum, rows, g)
        np.add.at(color, rows, g[:, None] * albedo[cols])
    color /= np.maximum(wsum[:, None], 1e-12)
    out = {"alpha": alpha, "color": color, "x": x}
    if truth is not None:
        out["error"] = np.abs(color - truth).mean(1)
    return out
