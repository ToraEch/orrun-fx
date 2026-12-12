# SPDX-License-Identifier: GPL-3.0-or-later
"""Posing, relighting and rendering skin splats (numpy reference).

``SplatView`` holds what a renderer needs from a posed character: splat centres,
surfel axes, scales, opacities and shading normals in world space. Rendering is
shade-then-splat: each splat's outgoing radiance toward the camera is computed
with ``shading.shade`` and the colours are alpha-composited. gsplat does the same
on the GPU (``gsplat_backend``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..splats import SplatSet, pose, quat_to_matrix, triangle_frames
from .camera import Camera
from .lighting import Lighting
from .raster import SplatRaster, rasterize_surfels
from .shading import shade, shading_terms
from .stretch import compression_wrinkles, stretch_opacity


@dataclass
class SplatView:
    """Everything rendering and fitting need from posed splats. This is the boundary
    between appearance and binding: any binding (mesh triangles, a simulated skin
    sheet riding the muscle field) that can produce it works with the fit.
    ``tri_frames`` is each splat's local frame; stored shading normals live in it."""

    means: np.ndarray  # (N, 3)
    rotations: np.ndarray  # (N, 3, 3) surfel axes as columns
    scales: np.ndarray  # (N, 3)
    opacity: np.ndarray  # (N,)
    normals: np.ndarray  # (N, 3) unit shading normals
    tri_frames: np.ndarray  # (N, 3, 3) posed triangle frames (t, b, n columns)
    stretch: np.ndarray  # (N,) sqrt area ratio, 1 at rest


def splat_view(
    rest_points: np.ndarray,
    posed_points: np.ndarray | None,
    s: SplatSet,
    wrinkles: bool = True,
    fade_compression: bool = True,
) -> SplatView:
    """World-space render data of skin splats on a posed body (rest if posed_points is None)."""
    posed = rest_points if posed_points is None else posed_points
    pos, q, scl, _cov, stretch = pose(rest_points, posed, s)
    rot = quat_to_matrix(q)
    R1, _ = triangle_frames(posed, s.triangle)
    local_n = np.tile([0.0, 0.0, 1.0], (len(s), 1)) if s.normal is None else np.asarray(s.normal, np.float64)
    n = np.einsum("nij,nj->ni", R1, local_n)
    opacity = np.asarray(s.opacity, np.float64)
    if posed_points is not None:
        if wrinkles:
            n = compression_wrinkles(rest_points, posed, s, n)
        if fade_compression:
            opacity = stretch_opacity(opacity, stretch)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return SplatView(pos, rot, scl, opacity, n, R1, stretch)


def rasterize_view(cam: Camera, v: SplatView) -> SplatRaster:
    return rasterize_surfels(cam, v.means, v.rotations, v.scales, v.opacity)


def view_dirs(cam: Camera, means: np.ndarray) -> np.ndarray:
    d = cam.center - means
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def splat_radiance(cam: Camera, v: SplatView, s: SplatSet, lighting: Lighting) -> np.ndarray:
    n = v.normals
    vd = view_dirs(cam, v.means)
    # a surfel seen from behind shows its other side: flip the normal toward the viewer
    n = np.where((np.einsum("ni,ni->n", n, vd) < 0)[:, None], -n, n)
    rough = 0.45 if s.roughness is None else s.roughness
    spec = 0.5 if s.specular is None else s.specular
    return shade(s.albedo, n, vd, rough, spec, lighting)


def render(
    cam: Camera, v: SplatView, s: SplatSet, lighting: Lighting, background=(0.0, 0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """(image (H, W, 3) linear ACEScg, alpha (H, W))."""
    r = rasterize_view(cam, v)
    img = r.image(splat_radiance(cam, v, s, lighting), background)
    return img, r.alpha()


def shading_basis(cam: Camera, v: SplatView, roughness, specular, lighting: Lighting):
    """(D, S) per splat for this camera: radiance = albedo * D + S (see shading)."""
    vd = view_dirs(cam, v.means)
    n = np.where((np.einsum("ni,ni->n", v.normals, vd) < 0)[:, None], -v.normals, v.normals)
    return shading_terms(n, vd, roughness, specular, lighting)


# ---------------------------------------------------------------- posing a character
def euler_xyz(deg) -> np.ndarray:
    from ..skinning import axis_angle

    ax, ay, az = np.radians(np.asarray(deg, np.float64))
    return axis_angle([0, 0, 1], az) @ axis_angle([0, 1, 0], ay) @ axis_angle([1, 0, 0], ax)


def pose_points(ch, pose_spec: dict | None) -> np.ndarray | None:
    """Posed body points of a Character from {joint name: [x, y, z] degrees} (joint-local
    XYZ Euler on top of the rest pose), or None for the rest pose."""
    if not pose_spec:
        return None
    from ..skinning import lbs, rotate_about_joint, world_transforms

    sk = ch.skeleton
    local = rotate_about_joint(sk, {j: euler_xyz(d) for j, d in pose_spec.items()})
    return lbs(ch.body.points, sk, ch.body.joint_indices, ch.body.joint_weights, world_transforms(sk, local))
