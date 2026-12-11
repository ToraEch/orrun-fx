# SPDX-License-Identifier: GPL-3.0-or-later
"""Muscles as data: what anatomy.usda stores.

A muscle is a distance-field volume spanning an origin and an insertion, each a
point fixed in a joint's local frame. Its shape is a radius profile sampled
evenly from origin to insertion. Contraction keeps ``rest_volume`` constant, so
a shorter muscle gets thicker. ``tendon_fraction`` of the rest length is tendon,
which does not stretch, so only the belly shortens and thickens.

Joints carry degrees of freedom (``JointSpec``): an axis in the joint's bind
frame and limits in degrees from the rest pose. The validator checks every
degree of freedom has muscles on both sides and limits a human could reach.
The field itself lives in ``muscles.py``; this module only fixes what is stored.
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
    group: str = ""  # flexor, extensor, ... (informational; actions are measured from geometry)
    tendon_fraction: float = 0.0  # share of the rest length that is tendon (inextensible), 0..0.9
    # via points the path bends through (a biceps over the brachialis, a deltoid over the humeral head):
    # (joint name, offset in that joint's bind frame), in order from origin to insertion
    via: list[tuple[str, tuple[float, float, float]]] = field(default_factory=list)

    def __post_init__(self):
        self.radii = np.asarray(self.radii, dtype=np.float64)
        if self.profile not in PROFILES:
            raise ValueError(f"unknown muscle profile {self.profile!r}")
        if not 0.0 <= self.tendon_fraction < 0.95:
            raise ValueError("tendon_fraction must be in [0, 0.95)")


BODY_PLANS = ("human", "creature")

# Functional joint roles. A human body plan checks limits and proportions against
# population data for these; a creature only gets the structural rules.
ROLES = (
    "girdle",  # clavicle/scapula or pelvis-like mount of a limb
    "shoulder",
    "elbow",
    "forearm",
    "wrist",
    "hip",
    "knee",
    "ankle",
    "spine",
    "neck",
    "finger",
    "toe",
    "other",
)


@dataclass
class Dof:
    """One rotational degree of freedom of a joint, relative to the rest pose."""

    name: str  # e.g. "flexion"; positive angles move the way the name says
    axis: tuple[float, float, float]  # unit axis in the joint's bind frame (right-hand rule)
    min_deg: float
    max_deg: float
    rest_deg: float = 0.0  # the anatomical-position angle of the rest pose (A-pose abduction is 45)

    def __post_init__(self):
        a = np.asarray(self.axis, np.float64)
        n = np.linalg.norm(a)
        if n < 1e-9:
            raise ValueError(f"dof {self.name!r} has a zero axis")
        self.axis = tuple((a / n).tolist())
        if self.min_deg > self.max_deg:
            raise ValueError(f"dof {self.name!r}: min > max")


@dataclass
class JointSpec:
    joint: str  # joint name in the skeleton
    role: str = "other"
    dofs: list[Dof] = field(default_factory=list)  # empty = rigid
    bone_radius: float | None = None  # metres; None = estimated from bone length
    # extra bone segments in the joint's bind frame (scapula blade, pelvis wing), pairs of points
    extra_segments: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = field(default_factory=list)

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"unknown joint role {self.role!r}")


def frustum_volume(radii: np.ndarray, length: float) -> float:
    """Volume of the radius profile swept along a straight line of the given length."""
    r = np.asarray(radii, dtype=np.float64)
    if len(r) < 2:
        return float(np.pi * r[0] ** 2 * length) if len(r) else 0.0
    h = length / (len(r) - 1)
    a, b = r[:-1], r[1:]
    return float(np.sum(np.pi * h / 3 * (a * a + a * b + b * b)))
