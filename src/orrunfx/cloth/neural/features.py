# SPDX-License-Identifier: GPL-3.0-or-later
"""What the drape network sees. Training and the app call the same functions, so they never drift apart.

Per vertex (NODE_DIM numbers):
    offset to the nearest body point (3), signed distance to the body (1), body normal there (3),
    the last step's motion (3), material (4), sewn flag, outline flag (2), progress through the drape (1)
Per directed edge (EDGE_DIM numbers):
    vector from sender to receiver (3), its length (1), flat rest length (1), strain (1), kind one-hot (3)

World "up" is +z and gravity points down it; everything else is relative (offsets, not positions), so a
garment moved across the floor looks the same to the network.
"""

from __future__ import annotations

import numpy as np

from .graph import EDGE_KINDS, MATERIAL_DIM, SEAM, BodyCloud, ClothGraph

NODE_DIM = 3 + 1 + 3 + 3 + MATERIAL_DIM + 2 + 1
EDGE_DIM = 3 + 1 + 1 + 1 + EDGE_KINDS
FAR = 0.25  # body offsets are clipped to this length [m]: past it the body no longer matters


def node_features(g: ClothGraph, body: BodyCloud, x: np.ndarray, x_prev: np.ndarray | None, phase: float) -> np.ndarray:
    x = np.asarray(x, np.float64)
    p, n, sd = body.nearest(x)
    d = x - p
    length = np.linalg.norm(d, axis=1, keepdims=True)
    d = d * np.minimum(1.0, FAR / np.maximum(length, 1e-12))
    sd = np.clip(sd, -FAR, FAR)
    v = np.zeros_like(x) if x_prev is None else x - np.asarray(x_prev, np.float64)
    out = np.empty((g.n, NODE_DIM), np.float32)
    out[:, 0:3] = d
    out[:, 3] = sd
    out[:, 4:7] = n
    out[:, 7:10] = v
    out[:, 10 : 10 + MATERIAL_DIM] = g.material
    k = 10 + MATERIAL_DIM
    out[:, k] = g.seam_flag
    out[:, k + 1] = g.border_flag
    out[:, k + 2] = phase
    return out


def edge_features(g: ClothGraph, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    s, r = g.edges[:, 0], g.edges[:, 1]
    d = x[r] - x[s]
    length = np.linalg.norm(d, axis=1)
    strain = np.where(g.kind == SEAM, 0.0, length / np.maximum(g.rest_len, 1e-9) - 1.0)
    out = np.empty((len(s), EDGE_DIM), np.float32)
    out[:, 0:3] = d
    out[:, 3] = length
    out[:, 4] = g.rest_len
    out[:, 5] = strain
    out[:, 6:] = 0.0
    out[np.arange(len(s)), 6 + g.kind] = 1.0
    return out
