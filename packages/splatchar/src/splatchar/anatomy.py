# SPDX-License-Identifier: GPL-3.0-or-later
"""Muscles as data: what anatomy.usda stores.

A muscle is a distance-field volume spanning an origin and an insertion, each a
point fixed in a joint's local frame. Its shape is a radius profile sampled
evenly from origin to insertion. Contraction keeps ``rest_volume`` constant, so
a shorter muscle gets thicker. The field itself is built by the anatomy core
(phase 2); this module only fixes what is stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PROFILES = ("fusiform", "parallel", "pennate", "convergent", "sphincter", "custom")


@dataclass
class Muscle:
    name: str  # e.g. "biceps_brachii.L"
    origin_joint: str  # Anny joint name, e.g. "shoulder01.L"
    insertion_joint: str  # e.g. "lowerarm01.L"
    origin_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)  # metres, joint-local
    insertion_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)  # metres, joint-local
    profile: str = "fusiform"
    radii: np.ndarray = field(default_factory=lambda: np.array([0.005, 0.02, 0.005]))  # metres
    rest_volume: float | None = None  # cubic metres; None = computed from the rest shape
    blend_radius: float = 0.01  # smooth-union radius with neighbours, metres
    group: str = ""  # flexor, extensor, ... for the validator's antagonist check

    def __post_init__(self):
        self.radii = np.asarray(self.radii, dtype=np.float64)
        if self.profile not in PROFILES:
            raise ValueError(f"unknown muscle profile {self.profile!r}")


def frustum_volume(radii: np.ndarray, length: float) -> float:
    """Volume of the radius profile swept along a straight line of the given length."""
    r = np.asarray(radii, dtype=np.float64)
    if len(r) < 2:
        return float(np.pi * r[0] ** 2 * length) if len(r) else 0.0
    h = length / (len(r) - 1)
    a, b = r[:-1], r[1:]
    return float(np.sum(np.pi * h / 3 * (a * a + a * b + b * b)))
