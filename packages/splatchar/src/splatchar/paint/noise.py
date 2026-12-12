# SPDX-License-Identifier: GPL-3.0-or-later
"""Procedural inputs: 3D fractal value noise and triplanar image sampling.

Splats have no UVs, so procedurals are evaluated at each splat's rest position
(3D noise) or projected along the three axes and blended by the normal
(triplanar), the usual way to put tiling textures on unwrapped geometry.
"""

from __future__ import annotations

import numpy as np

_M = np.uint64(0xFFFFFFFF)


def _hash3(ix, iy, iz, seed: int) -> np.ndarray:
    """Integer lattice -> uniform [0, 1). Vectorised, stable across platforms."""
    with np.errstate(over="ignore"):
        h = (
            ix.astype(np.uint64) * np.uint64(0x8DA6B343)
            ^ iy.astype(np.uint64) * np.uint64(0xD8163841)
            ^ iz.astype(np.uint64) * np.uint64(0xCB1AB31F)
            ^ np.uint64(seed * 0x9E3779B1 & 0xFFFFFFFF)
        ) & _M
        h ^= h >> np.uint64(15)
        h = (h * np.uint64(0x2C1B3C6D)) & _M
        h ^= h >> np.uint64(12)
        h = (h * np.uint64(0x297A2D39)) & _M
        h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(1 << 24)


def value_noise(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth value noise in [0, 1] at points p (N, 3), one lattice cell per unit."""
    p = np.asarray(p, np.float64)
    i = np.floor(p)
    f = p - i
    u = f * f * (3 - 2 * f)
    i = i.astype(np.int64)
    out = np.zeros(len(p))
    for dx in (0, 1):
        wx = u[:, 0] if dx else 1 - u[:, 0]
        for dy in (0, 1):
            wy = u[:, 1] if dy else 1 - u[:, 1]
            for dz in (0, 1):
                wz = u[:, 2] if dz else 1 - u[:, 2]
                out += wx * wy * wz * _hash3(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


def fbm(p: np.ndarray, scale: float = 0.05, octaves: int = 4, roughness: float = 0.5, seed: int = 0) -> np.ndarray:
    """Fractal noise in [0, 1]; ``scale`` is the size of the largest features in metres."""
    q = np.asarray(p, np.float64) / max(float(scale), 1e-9)
    total, amp, norm = np.zeros(len(q)), 1.0, 0.0
    for o in range(int(octaves)):
        total += amp * value_noise(q * (2.0**o) + 17.31 * o, seed + 101 * o)
        norm += amp
        amp *= roughness
    v = total / norm
    # value-noise fbm clusters around 0.5; stretch it back toward the full range
    return np.clip(0.5 + (v - 0.5) * (1.6 + 0.4 * min(octaves, 4)), 0.0, 1.0)


def fbm_gradient(p: np.ndarray, scale: float = 0.05, octaves: int = 4, seed: int = 0) -> np.ndarray:
    """Finite-difference gradient of ``fbm`` (per metre), for bump normals."""
    h = 0.05 * float(scale) / (2 ** max(int(octaves) - 1, 0))
    p = np.asarray(p, np.float64)
    g = np.empty_like(p)
    for a in range(3):
        d = np.zeros(3)
        d[a] = h
        g[:, a] = (fbm(p + d, scale, octaves, seed=seed) - fbm(p - d, scale, octaves, seed=seed)) / (2 * h)
    return g


def sample_image(img: np.ndarray, uv: np.ndarray, wrap: bool = True) -> np.ndarray:
    """Bilinear sample of img (H, W, C) at uv (N, 2) in [0, 1] (u right, v down: row 0 is the top)."""
    img = np.asarray(img, np.float64)
    if img.ndim == 2:
        img = img[..., None]
    H, W = img.shape[:2]
    x = np.asarray(uv[:, 0], np.float64) * W - 0.5
    y = np.asarray(uv[:, 1], np.float64) * H - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def at(xi, yi):
        if wrap:
            xi, yi = xi % W, yi % H
        else:
            xi, yi = np.clip(xi, 0, W - 1), np.clip(yi, 0, H - 1)
        return img[yi, xi]

    return (
        at(x0, y0) * (1 - fx) * (1 - fy)
        + at(x0 + 1, y0) * fx * (1 - fy)
        + at(x0, y0 + 1) * (1 - fx) * fy
        + at(x0 + 1, y0 + 1) * fx * fy
    )


def triplanar(
    img: np.ndarray, positions: np.ndarray, normals: np.ndarray, scale: float = 0.1, sharpness: float = 4.0
) -> np.ndarray:
    """Tile an image over splats with no UVs: one projection per axis, blended by the normal.
    ``scale`` is the size of one tile in metres."""
    p = np.asarray(positions, np.float64) / max(float(scale), 1e-9)
    w = np.abs(np.asarray(normals, np.float64)) ** sharpness
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    out = 0.0
    for a, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
        out = out + w[:, a : a + 1] * sample_image(img, np.stack([p[:, i], -p[:, j]], 1))
    return out
