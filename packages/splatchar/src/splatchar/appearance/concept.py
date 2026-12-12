# SPDX-License-Identifier: GPL-3.0-or-later
"""Building appearance with no photo: from AI-made views, concept art or a UV texture.

Route for an AI-made texture or concept (roadmap "Building a character with no photo",
route 3):

1. ``make_concept_kit`` renders the rest-pose body from several cameras and writes,
   per view, a normal map, a depth map and a mask (the conditioning images
   multi-view image models and ControlNet-style pipelines take), plus a
   ``captures.json`` naming the expected generated image for each view, with
   lighting ``null`` (unknown).
2. A person or an agent runs any image model on those maps with the concept as
   reference and saves one image per view under the expected names.
3. ``fit_appearance`` reads the folder like any capture set: lighting is unknown,
   so it is estimated (shared SH plus one sun) and taken out of the albedo. The
   folder's ``albedo_reference`` (optional) fixes overall brightness and tint.

Generated images often bake strong lighting. If an intrinsic-image model is
available (a delighting model run before step 3), set the captures' lighting to
``"flat"`` instead and the fit treats them as albedo-like.

``albedo_from_uv_texture`` covers polygon characters that already have a UV
albedo texture (for example InsideOut's): each splat samples the texture at its
own UV, read from the body's face-varying ``st``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .camera import Camera, orbit
from .color import to_acescg, write_gray16, write_png
from .raster import rasterize_mesh, triangulate, vertex_normals


def concept_cameras(points: np.ndarray, views: int = 4, size: int = 768, elevations=(5.0,)) -> list[Camera]:
    return orbit(points, views, size, size, elevations=elevations, fov_deg=30.0)


def make_concept_kit(
    points: np.ndarray,
    face_counts: np.ndarray,
    face_indices: np.ndarray,
    out_dir: str | Path,
    views: int = 4,
    size: int = 768,
    elevations=(5.0,),
    albedo_reference=None,
) -> dict:
    """Write condition maps and a captures.json template for image models."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tris = triangulate(face_counts, face_indices)
    vn = vertex_normals(points, tris)
    cams = concept_cameras(points, views, size, elevations)
    entries = []
    for i, cam in enumerate(cams):
        m = rasterize_mesh(cam, points, tris, vn)
        stem = f"view_{i:02d}"
        # camera-space normal map in the common OpenGL-style encoding (x right, y up, z toward the viewer)
        n_cam = m.normal @ cam.world_to_camera[:3, :3].T
        n_gl = np.stack([n_cam[..., 0], -n_cam[..., 1], -n_cam[..., 2]], -1)
        nimg = np.where(m.mask[..., None], n_gl * 0.5 + 0.5, 0.5)
        _write_srgb_raw(out / f"{stem}_normal.png", nimg)
        d = m.depth[m.mask]
        near, far = (d.min(), d.max()) if len(d) else (0.0, 1.0)
        inv = np.where(m.mask, 1 - (m.depth - near) / max(far - near, 1e-9), 0.0)  # near = white
        write_gray16(out / f"{stem}_depth.png", inv)
        _write_srgb_raw(out / f"{stem}_mask.png", np.repeat(m.mask[..., None].astype(float), 3, -1))
        entries.append(
            {
                "name": stem,
                "image": f"{stem}.png",
                "mask": f"{stem}_mask.png",
                "camera": cam.to_json(),
                "lighting": None,
                "condition": {"normal": f"{stem}_normal.png", "depth": f"{stem}_depth.png"},
            }
        )
    doc = {
        "colorspace": "srgb",
        "background": [0, 0, 0],
        "note": "Generate one image per view (same size, same framing) from the condition maps and "
        "the concept, save it under 'image', then run fit_appearance on this folder.",
        "captures": entries,
    }
    if albedo_reference is not None:
        doc["albedo_reference"] = list(map(float, albedo_reference))
    (out / "captures.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return {"folder": str(out), "views": len(cams), "size": size}


def _write_srgb_raw(path: Path, rgb01: np.ndarray):
    """Write data (normals, masks) as PNG without any colour transform."""
    from PIL import Image

    Image.fromarray((np.clip(rgb01, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)


def albedo_from_uv_texture(
    face_counts: np.ndarray,
    face_indices: np.ndarray,
    uvs: np.ndarray,
    texture: np.ndarray,
    splat_triangles: np.ndarray,
    barycentric: np.ndarray,
    colorspace: str = "srgb",
) -> np.ndarray:
    """Per-splat albedo (linear ACEScg) sampled bilinearly from a UV texture.

    ``uvs`` are face-varying (one per entry of face_indices); a splat's triangle is
    matched to the polygon that holds all three of its points."""
    tex = np.asarray(texture, np.float64)
    H, W = tex.shape[:2]
    # map each (sorted) triangle of point indices to its three face-varying uv indices
    lookup: dict[tuple, tuple] = {}
    k = 0
    for n in np.asarray(face_counts):
        f = list(face_indices[k : k + n])
        for i in range(1, n - 1):
            corners = (0, i, i + 1)
            pts = tuple(f[c] for c in corners)
            lookup[tuple(sorted(pts))] = {p: k + c for p, c in zip(pts, corners, strict=True)}
        k += n
    uv = np.zeros((len(splat_triangles), 2))
    for j, t in enumerate(np.asarray(splat_triangles)):
        m = lookup.get(tuple(sorted(t)))
        if m is None:
            raise ValueError(f"splat {j} sits on triangle {tuple(t)}, which is not a fan triangle of a body face")
        uv[j] = sum(barycentric[j, c] * uvs[m[t[c]]] for c in range(3))
    # UDIM-free 0..1 square; v up
    x = (uv[:, 0] % 1.0) * W - 0.5
    y = (1 - uv[:, 1] % 1.0) * H - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0

    def px(xx, yy):
        return tex[np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)]

    c = (
        px(x0, y0) * ((1 - fx) * (1 - fy))[:, None]
        + px(x0 + 1, y0) * (fx * (1 - fy))[:, None]
        + px(x0, y0 + 1) * ((1 - fx) * fy)[:, None]
        + px(x0 + 1, y0 + 1) * (fx * fy)[:, None]
    )
    return np.clip(to_acescg(c[:, :3], colorspace), 0, 1)


__all__ = ["make_concept_kit", "albedo_from_uv_texture", "concept_cameras", "write_png"]
