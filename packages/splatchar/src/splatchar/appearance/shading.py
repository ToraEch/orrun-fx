# SPDX-License-Identifier: GPL-3.0-or-later
"""The skin BRDF, evaluated once per splat (shade, then splat).

Diffuse is Lambert on the albedo. Specular is GGX with Smith height-correlated
visibility and Schlick Fresnel for suns, and a split-sum approximation (Karis
2014 / Lazarov 2013) against the SH environment. ``specular`` 0.5 gives F0 =
0.04, the usual value for skin. Roughness is perceptual (alpha = roughness^2).

The outgoing radiance of a splat is linear in its albedo::

    c = albedo * D + S

where D is the diffuse factor (irradiance / pi) and S the specular radiance.
The fitting code relies on this: with roughness and specular fixed, finding the
albedo is a linear least-squares problem.

Subsurface scattering is not modelled yet; skin's softness comes from a broader
diffuse lobe later (InsideOut's layered model with melanin and haemoglobin).
"""

from __future__ import annotations

import numpy as np

from .lighting import Lighting

F0_SCALE = 0.08  # F0 = 0.08 * specular, so specular 0.5 -> 4%
MIN_ROUGHNESS = 0.04


def _dot(a, b):
    return (a * b).sum(-1)


def _norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def env_brdf(roughness, n_dot_v):
    """Split-sum environment BRDF (Karis' analytic fit): returns (scale, bias) of F0."""
    r = np.asarray(roughness)[..., None] * np.array([-1, -0.0275, -0.572, 0.022]) + np.array([1, 0.0425, 1.04, -0.04])
    a004 = np.minimum(r[..., 0] ** 2, np.exp2(-9.28 * np.asarray(n_dot_v))) * r[..., 0] + r[..., 1]
    return a004 * -1.04 + r[..., 2], a004 * 1.04 + r[..., 3]


def ggx_specular(n, v, light_dir, roughness, f0):
    """GGX BRDF value times n.l (cosine-weighted), shape (...,)."""
    h = _norm(v + light_dir)
    nl = np.clip(_dot(n, light_dir), 0.0, 1.0)
    nv = np.clip(_dot(n, v), 1e-4, 1.0)
    nh = np.clip(_dot(n, h), 0.0, 1.0)
    vh = np.clip(_dot(v, h), 0.0, 1.0)
    a = np.maximum(roughness, MIN_ROUGHNESS) ** 2
    a2 = a * a
    d = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2)
    vis = 0.5 / np.maximum(nl * np.sqrt(nv * nv * (1 - a2) + a2) + nv * np.sqrt(nl * nl * (1 - a2) + a2), 1e-9)
    f = f0 + (1 - f0) * (1 - vh) ** 5
    return d * vis * f * nl


def shading_terms(
    normals: np.ndarray, view_dirs: np.ndarray, roughness, specular, lighting: Lighting, diffuse_suns: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """(D, S), each (N, 3): radiance = albedo * D + S.

    normals: unit shading normals (N, 3); view_dirs: unit vectors from the splat to
    the camera (N, 3); roughness, specular: (N,) or scalars."""
    n, v = _norm(np.asarray(normals, np.float64)), _norm(np.asarray(view_dirs, np.float64))
    rough = np.broadcast_to(np.asarray(roughness, np.float64), n.shape[:-1])
    f0 = F0_SCALE * np.broadcast_to(np.asarray(specular, np.float64), n.shape[:-1])
    D = lighting.irradiance(n, include_suns=diffuse_suns) / np.pi
    nv = np.clip(_dot(n, v), 1e-4, 1.0)
    # environment specular: blurred SH radiance along the mirror direction, times the split-sum terms
    r = _norm(2 * nv[..., None] * n - v)
    scale, bias = env_brdf(rough, nv)
    S = lighting.radiance(r, blur=rough) * (f0 * scale + bias)[..., None]
    for s in lighting.suns:
        S = S + ggx_specular(n, v, s.direction, rough, f0)[..., None] * s.irradiance
    return D, S


def shade(albedo, normals, view_dirs, roughness, specular, lighting: Lighting) -> np.ndarray:
    D, S = shading_terms(normals, view_dirs, roughness, specular, lighting)
    return np.asarray(albedo) * D + S
