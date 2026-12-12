# SPDX-License-Identifier: GPL-3.0-or-later
"""The inheritance rule for one trait of one child.

For a continuous trait (a number, a colour, body proportions or one face region's shape)::

    pick   = one parent, drawn by the parent weights            (crossover, as in StyleGene)
    mix    = (1 - sharpness) * weighted mean + sharpness * pick
    k      = gain(resemblance, heritability)
    child  = mean + k * (mix - mean) + variation * sqrt(1 - k^2) * noise

``k`` is how much of the parents' difference from the species mean the child keeps. In
real families the mid-parent regression slope is the heritability; here the default
resemblance (0.5) keeps ``0.5 + 0.5 * h`` so a family reads at a glance, resemblance 1
keeps everything (no noise), and 0 gives an unrelated member of the species. The more
heritable a region, the more of it the child keeps and the less it varies.

A choice trait (a pattern, a crown shape) is taken from the picked parent and mutates to a
random option with probability ``variation * (1 - k)``. A seed trait (a plate-layout seed)
is taken from the picked parent and mutates to a new seed the same way.

Every trait draws its random numbers from its own stream, seeded by the child's seed and the
trait name, and always draws the same numbers in the same order, so changing one control
never reshuffles another trait.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Sequence

import numpy as np


def trait_rng(seed: int, trait: str) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(trait.encode())])


def gain(resemblance: float, heritability: float) -> float:
    """Share of the parents' deviation from the species mean that the child keeps."""
    s = float(np.clip(resemblance, 0.0, 1.0))
    h = 0.5 + 0.5 * float(np.clip(heritability, 0.0, 1.0))
    return 2.0 * s * h if s <= 0.5 else h + (2.0 * s - 1.0) * (1.0 - h)


def normalise_weights(weights: Sequence[float]) -> np.ndarray:
    w = np.clip(np.asarray(weights, np.float64), 0.0, None)
    if w.sum() <= 0:
        w = np.ones(len(w))
    return w / w.sum()


def mix_weights(weights: Sequence[float], sharpness: float, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Per-parent mix weights after crossover, and the picked parent. Always draws one number."""
    w = normalise_weights(weights)
    u = rng.random()
    pick = int(min(np.searchsorted(np.cumsum(w), u, side="right"), len(w) - 1))
    sharp = float(np.clip(sharpness, 0.0, 1.0))
    m = (1.0 - sharp) * w
    m[pick] += sharp
    return m, pick


def inherit_value(
    parents: Sequence[np.ndarray],
    weights: Sequence[float],
    mean: np.ndarray | float,
    heritability: float,
    resemblance: float,
    variation: float,
    sharpness: float,
    rng: np.random.Generator,
    noise: Callable[[np.random.Generator], np.ndarray],
) -> tuple[np.ndarray, int]:
    """A continuous trait of the child, and the parent the crossover picked.

    ``noise(rng)`` returns one population-scale random deviation (the trait's spread); it is
    always called, so the stream stays in step whatever the controls are."""
    m, pick = mix_weights(weights, sharpness, rng)
    mix = sum(mi * np.asarray(p, np.float64) for mi, p in zip(m, parents, strict=True))
    k = gain(resemblance, heritability)
    eps = noise(rng)
    mean = np.asarray(mean, np.float64)
    amp = float(np.clip(variation, 0.0, 2.0)) * np.sqrt(max(0.0, 1.0 - k * k))
    return mean + k * (mix - mean) + amp * eps, pick


def inherit_discrete(
    parents: Sequence,
    weights: Sequence[float],
    heritability: float,
    resemblance: float,
    variation: float,
    rng: np.random.Generator,
    mutate: Callable[[np.random.Generator], object],
) -> tuple[object, int, bool]:
    """A choice or seed trait: the picked parent's value, or a mutation. Returns (value, pick, mutated)."""
    _, pick = mix_weights(weights, 1.0, rng)
    k = gain(resemblance, heritability)
    u = rng.random()
    candidate = mutate(rng)
    if u < float(np.clip(variation, 0.0, 1.0)) * (1.0 - k):
        return candidate, pick, True
    return parents[pick], pick, False
