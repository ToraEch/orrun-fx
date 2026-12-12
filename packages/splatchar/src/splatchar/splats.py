# SPDX-License-Identifier: GPL-3.0-or-later
"""Splats bound to the skin, and the reference maths for posing them.

Each splat stores where it sits on the rest-pose body: a triangle of body point
indices, barycentric coordinates, and an offset along the triangle normal. Its
orientation and size are stored in that triangle's frame. Posing the body moves
the triangle; the splat follows it, and its covariance is stretched by the
triangle's deformation gradient (PhysGaussian's rule), so splats stretch with skin.

This numpy code is the executable definition of the binding in
docs/format/character-package.md. GPU versions must match it.

Skin splats are 2D Gaussian surfels (as in 2DGS and GTAvatar): they lie in the
skin, their local z scale is 0 and their normal is the triangle normal unless a
per-splat normal tilts it. Full 3D Gaussians are only for hair and fuzz.

Quaternions here are (w, x, y, z). Scales are standard deviations in metres
(not log scales), opacities are linear 0..1 (not logits).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------- quaternions
def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), EPS)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(..., 4) wxyz -> (..., 3, 3)."""
    w, x, y, z = np.moveaxis(quat_normalize(q), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotation -> (..., 4) wxyz with w >= 0."""
    m = np.asarray(m, dtype=np.float64)
    flat = m.reshape(-1, 3, 3)
    out = np.empty((len(flat), 4))
    for i, r in enumerate(flat):
        t = np.trace(r)
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
        out[i] = q
    out *= np.where(out[:, :1] < 0, -1.0, 1.0)
    return quat_normalize(out).reshape(m.shape[:-2] + (4,))


# ---------------------------------------------------------------- triangle frames
def triangle_frames(points: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frame of each triangle (p0, p1, p2): tangent along p1 - p0, normal by the
    right-hand rule, bitangent = normal x tangent. Returns (R (T,3,3) with columns
    tangent, bitangent, normal; edges E (T,3,3) with columns e1, e2, normal)."""
    p = np.asarray(points, dtype=np.float64)[np.asarray(tris)]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), EPS)
    t = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), EPS)
    b = np.cross(n, t)
    return np.stack([t, b, n], -1), np.stack([e1, e2, n], -1)


# ---------------------------------------------------------------- data
@dataclass
class SplatSet:
    """Splats bound to a body mesh. Rest-space values are what the USD prim's
    positions/orientations/scales hold, so any splat viewer shows the A-pose."""

    triangle: np.ndarray  # (N, 3) int, body point indices
    barycentric: np.ndarray  # (N, 3) float, >= 0, sums to 1
    offset: np.ndarray  # (N,) metres along the rest triangle normal
    local_orientation: np.ndarray  # (N, 4) wxyz in the rest triangle frame
    local_scale: np.ndarray  # (N, 3) standard deviations, metres; z = 0 for surfels
    opacity: np.ndarray  # (N,) 0..1
    albedo: np.ndarray  # (N, 3) linear ACEScg
    roughness: np.ndarray | None = None  # (N,)
    specular: np.ndarray | None = None  # (N,)
    normal: np.ndarray | None = None  # (N, 3) unit, triangle frame; None = (0, 0, 1)
    kernel: str = "surfel"  # "surfel" (skin) or "gaussian" (hair, fuzz)
    extra: dict[str, np.ndarray] = field(default_factory=dict)  # melanin, hemoglobin, ...

    def __len__(self) -> int:
        return len(self.triangle)


def bind(
    rest_points: np.ndarray,
    tris: np.ndarray,
    positions: np.ndarray,
    orientations: np.ndarray,
    scales: np.ndarray,
    opacity: np.ndarray,
    albedo: np.ndarray,
    **kw,
) -> SplatSet:
    """Bind world-space rest splats to given triangles (one triangle per splat)."""
    tris = np.asarray(tris, dtype=np.int64)
    R, E = triangle_frames(rest_points, tris)
    p0 = np.asarray(rest_points, dtype=np.float64)[tris[:, 0]]
    d = np.asarray(positions, dtype=np.float64) - p0
    off = np.einsum("ni,ni->n", d, E[:, :, 2])
    # barycentric of the projection: solve [e1 e2] [u v]^T = d - off n (least squares)
    proj = d - off[:, None] * E[:, :, 2]
    A = E[:, :, :2]
    uv = np.linalg.solve(np.einsum("nki,nkj->nij", A, A), np.einsum("nki,nk->ni", A, proj)[..., None])[..., 0]
    bary = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], -1)
    local = np.einsum("nji,njk->nik", R, quat_to_matrix(orientations))
    return SplatSet(
        tris,
        bary,
        off,
        matrix_to_quat(local),
        np.asarray(scales, np.float64),
        np.asarray(opacity, np.float64),
        np.asarray(albedo, np.float64),
        **kw,
    )


def rest_world(rest_points: np.ndarray, s: SplatSet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World-space rest (positions, orientations wxyz, scales)."""
    return pose(rest_points, rest_points, s)[:3]


def pose(rest_points: np.ndarray, posed_points: np.ndarray, s: SplatSet):
    """Posed splats from posed body points (same topology as rest).

    Returns (positions (N,3), orientations (N,4) wxyz, scales (N,3), covariances (N,3,3),
    stretch (N,) = sqrt of the triangle area ratio, 1 at rest)."""
    tris = s.triangle
    R0, E0 = triangle_frames(rest_points, tris)
    _, E1 = triangle_frames(posed_points, tris)
    P = np.asarray(posed_points, dtype=np.float64)[tris]
    pos = np.einsum("nk,nki->ni", s.barycentric, P) + s.offset[:, None] * E1[:, :, 2]
    # deformation gradient: rest (e1, e2, n) -> posed (e1', e2', n'); normals keep length 1
    F = np.einsum("nij,njk->nik", E1, np.linalg.inv(E0))
    rot0 = np.einsum("nij,njk->nik", R0, quat_to_matrix(s.local_orientation))
    M = np.einsum("nij,njk->nik", F, rot0 * s.local_scale[:, None, :])
    cov = np.einsum("nij,nkj->nik", M, M)
    # back to rotation + scale (eigen decomposition, sorted to follow the rest axes)
    if s.kernel == "surfel":
        # a surfel stays a disc in the skin: its two axes follow the deformed tangent plane
        uv = np.einsum("nij,njk->nik", F, rot0[:, :, :2] * s.local_scale[:, None, :2])
        # orthogonalise the two in-plane axes (polar decomposition of the 3x2 block)
        U, sv, Vt = np.linalg.svd(uv, full_matrices=False)
        axes = np.einsum("nij,njk->nik", U, Vt)
        normal = np.cross(axes[:, :, 0], axes[:, :, 1])
        rot = np.stack([axes[:, :, 0], axes[:, :, 1], normal], -1)
        sc = np.stack([np.linalg.norm(uv[:, :, 0], axis=1), np.linalg.norm(uv[:, :, 1], axis=1), np.zeros(len(uv))], -1)
        if np.allclose(posed_points, rest_points):
            return pos, matrix_to_quat(rot0), s.local_scale.copy(), cov, stretch_of(E0, E1)
        return pos, matrix_to_quat(rot), sc, cov, stretch_of(E0, E1)
    w, V = np.linalg.eigh(cov)
    V = np.where(np.linalg.det(V)[:, None, None] < 0, V * np.array([1, 1, -1.0]), V)
    scales = np.sqrt(np.maximum(w, 0))
    stretch = stretch_of(E0, E1)
    if np.allclose(posed_points, rest_points):
        # exact rest values, no eigen reordering
        return pos, matrix_to_quat(rot0), s.local_scale.copy(), cov, stretch
    return pos, matrix_to_quat(V), scales, cov, stretch


def stretch_of(E0: np.ndarray, E1: np.ndarray) -> np.ndarray:
    """sqrt of the triangle area ratio posed / rest: 1 at rest, 1.5 at 1.5x uniform stretch."""
    area0 = np.linalg.norm(np.cross(E0[:, :, 0], E0[:, :, 1]), axis=1)
    area1 = np.linalg.norm(np.cross(E1[:, :, 0], E1[:, :, 1]), axis=1)
    return np.sqrt(area1 / np.maximum(area0, EPS))
