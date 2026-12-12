# SPDX-License-Identifier: GPL-3.0-or-later
"""Clean fitted skin colour: keep it inside the skin gamut and take out colour noise.

Albedo fitted from AI-painted views is noisy in a way skin never is: each view invents its
own lighting, hair and highlights, so neighbouring splats end up blue, green or purple, and
the hero test looked like an oil-slick. Real skin colour comes from two chromophores,
melanin and haemoglobin, whose absorption adds in optical density (-log reflectance), so
skin colours sit in a narrow, smooth band there (Tsumura et al. 2003, "Image-based skin
color and texture analysis/synthesis by extracting hemoglobin and melanin information").

``clean_skin_albedo`` therefore works in optical density:

1. split each splat into brightness (mean density) and chroma (the rest);
2. clamp chroma to a robust ellipse around the body's own median skin chroma, so outliers
   are pulled back into the skin band (dark splats, such as clothing or hair, are left alone);
3. smooth chroma strongly and brightness lightly over the splats' nearest neighbours, with
   edge-stopping weights so dark clothing does not bleed into skin: colour noise goes, freckles,
   moles and pores (brightness) stay.

The result is still the fitted colour, only without the noise; nothing is painted in.
"""

from __future__ import annotations

import numpy as np


def _graph(points: np.ndarray, k: int) -> np.ndarray:
    from scipy.spatial import cKDTree

    _, idx = cKDTree(points).query(points, k + 1)
    return idx[:, 1:]


def clean_skin_albedo(
    albedo: np.ndarray,
    points: np.ndarray,
    k: int = 8,
    chroma_iters: int = 40,
    luma_iters: int = 3,
    max_mahalanobis: float = 2.0,
    dark_density: float = 2.6,
    edge_density: float = 0.35,
) -> tuple[np.ndarray, dict]:
    """(cleaned albedo (N, 3), report). ``points`` are the splats' rest positions (metres).
    ``dark_density``: mean optical density above which a splat is not skin (albedo below
    ~0.07: clothing, hair) and keeps its chroma. ``edge_density`` sets the edge-stopping
    weight between neighbours of different brightness."""
    a = np.clip(np.asarray(albedo, np.float64), 1e-3, 1.0)
    od = -np.log(a)
    b = od.mean(1)
    c = od - b[:, None]
    skin = b < dark_density
    rep = {"splats": len(a), "skin_splats": int(skin.sum())}
    if skin.sum() < 10:
        return a, rep
    # robust ellipse: median centre, covariance of the central 80 %
    c0 = np.median(c[skin], 0)
    d = c[skin] - c0
    r = np.linalg.norm(d, axis=1)
    core = d[r <= np.quantile(r, 0.8)]
    cov = np.cov(core.T) + 1e-6 * np.eye(3)
    # chroma lives in the plane sum = 0: invert there
    u, s, vt = np.linalg.svd(cov)
    s = np.maximum(s, 1e-6)
    s[2] = np.inf if s[2] < 1e-5 else s[2]
    m = ((c - c0) @ vt.T) / np.sqrt(s)
    mahal = np.linalg.norm(m, axis=1)
    rep["chroma_outliers"] = round(float((mahal[skin] > max_mahalanobis).mean()), 4)
    shrink = np.where(skin & (mahal > max_mahalanobis), max_mahalanobis / np.maximum(mahal, 1e-9), 1.0)
    c = c0 + (c - c0) * shrink[:, None]
    # edge-stopping neighbourhood smoothing
    nb = _graph(np.asarray(points, np.float64), k)
    w = np.exp(-(((b[nb] - b[:, None]) / edge_density) ** 2))
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    before = float(np.linalg.norm(c[nb] - c[:, None], axis=2).mean())
    for _ in range(chroma_iters):
        c = 0.5 * c + 0.5 * np.einsum("nk,nkc->nc", w, c[nb])
    for _ in range(luma_iters):
        b = 0.5 * b + 0.5 * np.einsum("nk,nk->n", w, b[nb])
    rep["neighbour_chroma_step_before"] = round(before, 4)
    rep["neighbour_chroma_step_after"] = round(float(np.linalg.norm(c[nb] - c[:, None], axis=2).mean()), 4)
    out = np.exp(-(b[:, None] + c))
    return np.clip(out, 0.0, 1.0), rep
