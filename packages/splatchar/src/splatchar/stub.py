# SPDX-License-Identifier: GPL-3.0-or-later
"""A small stand-in character so every layer can be built before the one below is real.

The stub is a left arm in A-pose: a skinned tube from shoulder to wrist on four
joints (named like Anny's), two muscles (biceps and triceps), a fat layer and one skin surfel
per triangle. Phases 1 to 4 develop against it in parallel; the real Anny body
replaces it without changing the package format.
"""

from __future__ import annotations

import numpy as np

from .anatomy import Muscle
from .package import Body, Character
from .skeleton import Skeleton
from .splats import SplatSet

SHOULDER = np.array([0.18, 0.0, 1.42])
ARM_DIR = np.array([np.sin(np.radians(45)), 0.0, -np.cos(np.radians(45))])  # A-pose: 45 degrees down
UPPER, LOWER = 0.30, 0.27
RADIUS = 0.045


def _frame(origin) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = origin
    return m


def stub_skeleton() -> Skeleton:
    elbow = SHOULDER + ARM_DIR * UPPER
    wrist = elbow + ARM_DIR * LOWER
    joints = ["root", "upperarm01.L", "lowerarm01.L", "wrist.L"]
    return Skeleton(
        joints, [-1, 0, 1, 2], np.stack([_frame((0, 0, 0)), _frame(SHOULDER), _frame(elbow), _frame(wrist)])
    )


def stub_arm(name: str = "StubArm", rings: int = 29, segments: int = 16, splats: bool = True) -> Character:
    sk = stub_skeleton()
    length = UPPER + LOWER
    # tube around the arm axis
    side = np.cross(ARM_DIR, [0.0, -1.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, ARM_DIR)
    t = np.linspace(0.0, length, rings)
    a = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    taper = RADIUS * (1.0 - 0.3 * t / length)
    pts = (
        SHOULDER
        + t[:, None, None] * ARM_DIR
        + taper[:, None, None] * (np.cos(a)[None, :, None] * side + np.sin(a)[None, :, None] * up)
    )
    points = pts.reshape(-1, 3)
    quads = []
    for r in range(rings - 1):
        for s in range(segments):
            i0, i1 = r * segments + s, r * segments + (s + 1) % segments
            quads.append([i0, i0 + segments, i1 + segments, i1])  # counter-clockwise from outside
    quads = np.array(quads)
    # skin weights: upper arm -> forearm across the elbow, forearm -> wrist near the end
    tt = np.repeat(t, segments)
    w_fore = np.clip((tt - (UPPER - 0.05)) / 0.10, 0, 1)
    w_fore = w_fore * w_fore * (3 - 2 * w_fore)
    ji = np.stack([np.full(len(points), 1), np.full(len(points), 2)], 1)
    jw = np.stack([1 - w_fore, w_fore], 1)
    body = Body(
        points=points,
        face_counts=np.full(len(quads), 4),
        face_indices=quads.ravel(),
        joint_indices=ji,
        joint_weights=jw,
        fat_thickness=np.full(len(points), 0.006),
    )
    muscles = [
        Muscle(
            "biceps_brachii.L",
            "upperarm01.L",
            "lowerarm01.L",
            origin_offset=tuple(ARM_DIR * 0.04 + np.array([0, -0.02, 0])),
            insertion_offset=tuple(ARM_DIR * 0.04 + np.array([0, -0.015, 0])),
            radii=np.array([0.005, 0.013, 0.014, 0.011, 0.004]),  # sits inside the skin with room for fat
            group="flexor",
            # rides over the front of the elbow instead of bowstringing through the crease
            via=[("upperarm01.L", tuple(ARM_DIR * (UPPER - 0.03) + np.array([0, -0.024, 0])))],
        ),
        Muscle(
            "triceps_brachii.L",
            "upperarm01.L",
            "lowerarm01.L",
            origin_offset=tuple(ARM_DIR * 0.02 + np.array([0, 0.02, 0])),
            insertion_offset=tuple(ARM_DIR * -0.01 + np.array([0, 0.02, 0])),
            radii=np.array([0.006, 0.014, 0.013, 0.009, 0.004]),
            group="extensor",
        ),
    ]
    ch = Character(
        name, body, sk, muscles, body_model="stub", measurements={"height_cm": 175.0}, source="splatchar stub arm"
    )
    if splats:
        ch.splats = splats_on_triangles(points, quads)
    return ch


def splats_on_triangles(points: np.ndarray, quads: np.ndarray, offset: float = 0.0005) -> SplatSet:
    """One surfel at the centre of each triangle of a quad mesh, lying in the skin."""
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    p = points[tris]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    size = np.sqrt(area) * 0.6
    n = len(tris)
    return SplatSet(
        triangle=tris,
        barycentric=np.full((n, 3), 1 / 3),
        offset=np.full(n, offset),
        local_orientation=np.tile([1.0, 0, 0, 0], (n, 1)),
        local_scale=np.stack([size, size, np.zeros(n)], 1),
        opacity=np.full(n, 0.95),
        albedo=np.tile([0.56, 0.38, 0.30], (n, 1)),
        roughness=np.full(n, 0.45),
        specular=np.full(n, 0.5),
        extra={"melanin": np.full(n, 0.2), "hemoglobin": np.full(n, 0.5)},
    )
