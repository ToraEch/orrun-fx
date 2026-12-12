# SPDX-License-Identifier: GPL-3.0-or-later
"""Forward kinematics and linear blend skinning (numpy reference, UsdSkel semantics)."""

from __future__ import annotations

import numpy as np

from .skeleton import Skeleton


def world_transforms(sk: Skeleton, local: np.ndarray) -> np.ndarray:
    """World matrices from parent-relative ones (J, 4, 4), column vectors."""
    out = np.empty_like(np.asarray(local, np.float64))
    for i, p in enumerate(sk.parents):
        out[i] = local[i] if p < 0 else out[p] @ local[i]
    return out


def rotate_about_joint(sk: Skeleton, rotations: dict[str, np.ndarray]) -> np.ndarray:
    """Parent-relative transforms of the rest pose with extra 3x3 rotations applied in
    each named joint's own frame. Returns (J, 4, 4)."""
    local = sk.rest_local().copy()
    for name, R in rotations.items():
        i = sk.index(name)
        M = np.eye(4)
        M[:3, :3] = R
        local[i] = local[i] @ M
    return local


def lbs(
    points: np.ndarray, sk: Skeleton, joint_indices: np.ndarray, joint_weights: np.ndarray, world: np.ndarray
) -> np.ndarray:
    """Posed points: sum_k w_k (world_k @ inverse(bind_k)) p."""
    skin = np.einsum("jab,jbc->jac", world, np.linalg.inv(sk.bind))
    p = np.c_[np.asarray(points, np.float64), np.ones(len(points))]
    M = np.einsum("pk,pkab->pab", joint_weights, skin[joint_indices])
    return np.einsum("pab,pb->pa", M, p)[:, :3]


def axis_angle(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def euler_xyz(deg) -> np.ndarray:
    """3x3 rotation from joint-local XYZ Euler angles in degrees (applied x, then y, then z)."""
    ax, ay, az = np.radians(np.asarray(deg, np.float64))
    return axis_angle([0, 0, 1], az) @ axis_angle([0, 1, 0], ay) @ axis_angle([1, 0, 0], ax)
