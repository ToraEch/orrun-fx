# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU (Warp) splat posing matches the numpy references to the format's 1e-5 m (run on the CPU)."""

from dataclasses import replace

import numpy as np
import pytest

from splatchar import splats as S
from splatchar.stub import stub_arm

wp = pytest.importorskip("warp")

from splatchar.gpu_pose import TrianglePoser  # noqa: E402


def _bent(points):
    """A smooth non-affine deformation: stretch, shear and a twist about z."""
    p = np.asarray(points, np.float64)
    c = p.mean(0)
    q = (p - c) @ np.array([[1.4, 0.1, 0.0], [0.0, 0.8, 0.05], [0.0, 0.0, 1.2]]).T
    a = 2.0 * q[:, 2]
    x = np.cos(a) * q[:, 0] - np.sin(a) * q[:, 1]
    y = np.sin(a) * q[:, 0] + np.cos(a) * q[:, 1]
    return np.c_[x, y, q[:, 2]] + c + [0.02, 0.0, 0.01]


def _same_quat(a, b):
    return np.minimum(np.abs(a - b).max(1), np.abs(a + b).max(1)).max()


@pytest.fixture(scope="module")
def arm():
    wp.config.log_level = 30
    wp.init()
    return stub_arm()


@pytest.mark.parametrize("bend", [False, True])
def test_triangle_surfels_match_numpy(arm, bend):
    rest = np.asarray(arm.body.points, np.float64)
    posed = _bent(rest) if bend else rest
    s = arm.splats
    pos, quat, scale, cov, stretch = S.pose(rest, posed, s)
    origin = rest.mean(0)
    p = TrianglePoser(rest, s, "cpu")
    p.pose(posed - origin, tuple(origin))
    assert np.abs(p.pos.numpy() - pos).max() < 1e-5
    assert _same_quat(p.quat.numpy(), quat) < 1e-4
    assert np.abs(p.scale.numpy() - scale).max() < 1e-6
    assert np.abs(p.cov.numpy() - cov).max() < 1e-3 * np.abs(cov).max()  # float32
    assert np.abs(p.stretch.numpy() - stretch).max() < 1e-4


def test_triangle_gaussians_match_numpy_covariance(arm):
    rest = np.asarray(arm.body.points, np.float64)
    s = arm.splats
    g = replace(s, kernel="gaussian", local_scale=s.local_scale + [0.0, 0.0, 0.5 * s.local_scale[0, 0]])
    posed = _bent(rest)
    pos, _, _, cov, _ = S.pose(rest, posed, g)
    p = TrianglePoser(rest, g, "cpu")
    p.pose(posed)
    assert np.abs(p.pos.numpy() - pos).max() < 1e-5
    # rebuild the covariance from the kernel's rotation and scales: it is what a renderer sees
    R = S.quat_to_matrix(p.quat.numpy().astype(np.float64))
    sc = p.scale.numpy().astype(np.float64)
    rebuilt = np.einsum("nij,nj,nkj->nik", R, sc**2, R)
    assert np.abs(rebuilt - cov).max() < 1e-2 * np.abs(cov).max()  # float32 Jacobi eigenvectors
