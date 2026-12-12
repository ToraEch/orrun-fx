# SPDX-License-Identifier: GPL-3.0-or-later
"""Preview renders of painted meshes: the mesh rasterized, its UDIM maps looked up per pixel.

This draws a ``TexelScene`` the way a renderer sees it (texture maps on triangles), not as
texel dots, so a preview also checks the maps: seams, padding and tile placement. Lit
mode uses the same shading model as splat previews (``appearance.shading``), so a mesh and
its splats can be compared side by side under one light.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .layers import sample_udim


def pixel_uv(sc, raster) -> tuple[np.ndarray, np.ndarray]:
    """(hit mask (H, W), uv (M, 2)) of the covered pixels of a mesh raster."""
    hit = raster.triangle >= 0
    tri = raster.triangle[hit]
    P = sc.mesh_vertices[sc.mesh_faces[tri]]
    # barycentrics from the hit positions (the raster keeps positions, not weights)
    x = raster.position[hit]
    e1, e2, d = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], x - P[:, 0]
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    d31, d32 = (d * e1).sum(1), (d * e2).sum(1)
    den = np.where(np.abs(d11 * d22 - d12 * d12) > 1e-30, d11 * d22 - d12 * d12, 1e-30)
    b1 = (d22 * d31 - d12 * d32) / den
    b2 = (d11 * d32 - d12 * d31) / den
    b = np.stack([1 - b1 - b2, b1, b2], 1)
    uv = np.einsum("nk,nkd->nd", b, sc.mesh_uv[tri])
    return hit, uv


def render_mesh(sc, channels: dict, cam, channel: str = "lit", lighting=None, exposure: float = 1.0, values=None):
    """(display sRGB (H, W, 3), alpha (H, W)). ``channel``: lit, albedo, normal, any channel,
    or ``values`` (per-texel scalars: a mask or a bake) shown in grey."""
    from ..appearance.raster import rasterize_mesh
    from ..appearance.shading import shading_terms
    from .colors import acescg_to_srgb
    from .shade import tonemap_srgb
    from .texels import vertex_normals

    V = sc.draw_mesh_vertices if hasattr(sc, "draw_mesh_vertices") else sc.mesh_vertices
    r = rasterize_mesh(cam, V, sc.mesh_faces, vertex_normals(V, sc.mesh_faces))
    hit, uv = pixel_uv(sc, r)
    probe = SimpleNamespace(uv=uv)

    def look(v):
        return sample_udim(probe, sc.to_images(v, pad=4))

    H, W = r.triangle.shape
    img = np.zeros((H, W, 3))
    if values is not None:
        g = np.clip(look(np.asarray(values, np.float64)), 0, 1)
        img[hit] = g[:, None]
    elif channel == "lit":
        n = look(channels["normal"])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        v = cam.center - r.position[hit]
        v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        D, S = shading_terms(n, v, look(channels["roughness"]), look(channels["specular"]), lighting)
        img[hit] = tonemap_srgb(np.clip(look(channels["albedo"]), 0, None) * D + S, exposure)
    elif channel == "albedo":
        img[hit] = acescg_to_srgb(np.clip(look(channels["albedo"]), 0, None))
    elif channel == "normal":
        img[hit] = look(channels["normal"]) * 0.5 + 0.5
    else:
        g = look(np.asarray(channels[channel], np.float64))
        img[hit] = np.clip(g if g.ndim == 2 else g[:, None], 0, 1)
    return np.clip(img, 0, 1), hit.astype(np.float64)
