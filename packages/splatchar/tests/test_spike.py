# SPDX-License-Identifier: GPL-3.0-or-later
"""The 1.5x stretch gate maths, on the stub arm (the MHR run needs its assets)."""

import numpy as np

from splatchar.render import interior_holes, look_at, write_png
from splatchar.spike import STRETCH, limb_stretch, principal_stretch
from splatchar.stub import ARM_DIR, LOWER, SHOULDER, UPPER, stub_arm
from splatchar.surfels import sample_surface, seed_surfels, surface_coverage


def _arm():
    ch = stub_arm(rings=41, segments=24, splats=False)
    q = ch.body.face_indices.reshape(-1, 4)
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return ch.body.points, tris


def test_limb_stretch_reaches_1_5_in_the_middle_only():
    pts, tris = _arm()
    a, b = SHOULDER + ARM_DIR * UPPER, SHOULDER + ARM_DIR * (UPPER + LOWER)
    posed = limb_stretch(pts, a, b)
    pmax, parea = principal_stretch(pts, posed, tris)
    assert np.isclose(pmax.max(), STRETCH, atol=0.06)
    assert np.isclose(np.median(parea[pmax < 1.001]), 1.0)
    assert (pmax >= STRETCH - 0.02).sum() > 0.1 * len(tris)


def test_bound_surfels_have_no_holes_naive_ones_do():
    pts, tris = _arm()
    s = seed_surfels(pts, tris, 6000, seed=2)
    c = pts.mean(0)
    posed = c + STRETCH * (pts - c)
    st, sb = sample_surface(pts, tris, 4000, np.random.default_rng(5))
    rest = surface_coverage(pts, pts, s, st, sb, tris)
    bound = surface_coverage(pts, posed, s, st, sb, tris)
    naive = surface_coverage(pts, posed, s, st, sb, tris, stretch_scales=False)
    assert (rest["alpha"] < 0.5).mean() < 0.002
    assert (bound["alpha"] < 0.5).mean() < 0.002
    assert abs(bound["alpha"].mean() - rest["alpha"].mean()) < 1e-3  # uniform stretch keeps the same cover
    assert (naive["alpha"] < 0.5).mean() > 0.05


def test_hole_detector_and_png(tmp_path):
    a = np.ones((40, 40))
    a[:5] = 0
    assert interior_holes(a) == 0
    a[20, 20] = 0
    assert interior_holes(a) > 0
    write_png(tmp_path / "x.png", np.random.default_rng(0).random((8, 9, 3)))
    assert (tmp_path / "x.png").read_bytes()[:4] == b"\x89PNG"
    v = look_at([0, -3, 1], [0, 0, 1])
    assert np.allclose(v[:3, :3] @ [0, 1, 0], [0, 0, 1])  # looking down +Y
