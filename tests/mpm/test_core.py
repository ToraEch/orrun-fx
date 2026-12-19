# SPDX-License-Identifier: GPL-3.0-or-later
"""The MPM substep on the GPU (simkit/shaders/mpm.slang via orrunfx.mpm.core) against the numpy twin
(tests/mpm/mpm_reference.py): every material from a deformed start (so every return mapping yields), gravity, the
ground, the domain's sides, a moving rotated box taking reaction impulses; then repeatability, mass and the
block pool growing mid-call."""

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.mpm import materials as M  # noqa: E402

from mpm_reference import RefMpm  # noqa: E402

DX = 0.05
SP = DX / 2


def _device():
    from orrunfx.simkit import device

    try:
        return device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def _scene(rng):
    kinds = ["jelly", "snow", "sand", "mud", "powder_snow", "packed_snow"]
    mats = [M.resolve(k) for k in kinds]
    recs = np.stack([M.record(m, SP ** 3) for m in mats])
    xs, ms = [], []
    for j, _ in enumerate(kinds):
        g = np.mgrid[0:4, 0:4, 0:4].reshape(3, -1).T * SP + [0.25 + 0.2 * (j % 3), 0.35 + 0.3 * (j // 3), 0.1]
        xs.append(g + rng.uniform(-0.2, 0.2, g.shape) * SP)
        ms.append(np.full(len(g), j))
    x = np.concatenate(xs)
    mat = np.concatenate(ms)
    v = rng.normal(0, 0.5, x.shape)
    plast = np.array([M.plastic_start(mats[k]) for k in mat])
    F = np.eye(3) + rng.normal(0, 0.06, (len(x), 3, 3))
    box = np.zeros(24)
    box[0:3] = (0.5, 0.5, 0.12)
    ang = 0.3
    box[3:7] = (np.sin(ang / 2) / np.sqrt(2), 0.0, np.sin(ang / 2) / np.sqrt(2), np.cos(ang / 2))
    box[7:10] = (0.08, 0.06, 0.05)
    box[10:13] = (0.3, -0.2, -0.5)
    box[13:16] = (0.0, 0.0, 2.0)
    box[16] = 0.4
    box[19] = 1.0
    return mats, recs, x, v, mat, plast, F, box[None]


def test_gpu_substep_matches_numpy_twin():
    dev = _device()
    from orrunfx.mpm.core import MpmCore

    rng = np.random.default_rng(1)
    mats, recs, x, v, mat, plast, F, boxes = _scene(rng)
    nb = (6, 6, 4)
    origin = (-0.1, -0.1, -0.1)
    core = MpmCore(origin, DX, nb, recs, x, v, mat, plast, [M.wave_speed(m) for m in mats],
                   gravity=(0, 0, -9.81), ground=0.0, ground_mu=0.5, wall_mu=0.3, hi=(0.8, 0.8, 0.4), dev=dev)
    assert list(core.wall_hi) == [19, 19, 11]  # walls past hi, not at the grid's padded end
    core.write("F", F.reshape(-1, 9))
    core.set_boxes(boxes)
    ref = RefMpm(origin, DX, np.asarray(nb) * 4, recs, x.astype(np.float32), v.astype(np.float32), mat,
                 plast, (0, 0, -9.81), 0.0, 0.5, 0.3, boxes=boxes.astype(np.float32),
                 wall_hi=core.wall_hi)
    ref.F = F.astype(np.float32).astype(np.float64)
    dt = 2e-4
    for _ in range(3):
        k = core.run(dt)
        ref.box_imp[:] = 0  # a call's impulses: what the last call gave
        for _ in range(k):
            ref.step(dt / k)
    gx, gv, gF = core.read("x"), core.read("v"), core.read("F").reshape(-1, 3, 3)
    assert np.abs(gx - ref.x).max() < 1e-6
    assert np.abs(gv - ref.v).max() < 2e-4 * max(1.0, np.abs(ref.v).max())
    assert np.abs(gF - ref.F).max() < 2e-4
    dpl = np.abs(core.read("plast") - ref.pl)
    assert dpl[:, 0].max() < 2e-4
    assert dpl[:, 1].max() < 2e-3  # Cam-Clay cohesion: ln J_p's float32 noise over a 1-2 % softening strain
    imp = core.box_impulses()
    assert np.abs(ref.box_imp).max() > 0  # the box did push material
    assert np.allclose(imp, ref.box_imp, rtol=2e-3, atol=1e-6 * np.abs(ref.box_imp).max() + 1e-9)
    core.close()


def test_repeatable_and_pool_grows():
    dev = _device()
    from orrunfx.mpm.core import MpmCore

    rng = np.random.default_rng(2)
    mats, recs, x, v, mat, plast, F, boxes = _scene(rng)
    v = v * 0 + [3.0, 2.0, 4.0]  # the clumps fly apart: the pool must grow
    runs = []
    for _ in range(2):
        core = MpmCore((-0.1, -0.1, -0.1), DX, (8, 8, 8), recs, x, v, mat, plast, [M.wave_speed(m) for m in mats],
                       ground=0.0, dev=dev)
        core._alloc_pool(8)  # far too small: the first call overflows and is redone
        core._clear_table()
        for _ in range(6):
            core.run(1 / 120)
        runs.append((core.read("x"), core.read("F"), core.grows))
        core.close()
    assert runs[0][2] >= 1
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])
    assert np.isfinite(runs[0][0]).all()
