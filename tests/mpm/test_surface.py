# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM particles as a brick store (orrunfx.mpm.surface): a ball of particles reads as a ball of the same radius
(within a fifth of a spacing on average, with Yu-Turk's smoothed, stretched kernels), its outside distances stay
within the store's Lipschitz bound of the true ones, and the store
keeps a shell of bricks, not the whole inside. The GPU build matches BrickStore.from_distance over the same
distance (the host twin): the same bricks at every level, corners within one quantisation step."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


def _ball(dev, first_pad: int = 0):
    from orrunfx.mpm import materials as M
    from orrunfx.mpm.core import MpmCore
    from orrunfx.scene.scene import MpmBody
    from orrunfx.solvers.mpm import seed_body

    dx, rad = 0.04, 0.3
    sp = dx / 2
    x = seed_body(MpmBody("b", "jelly", "sphere", (-rad, -rad, 0.1), (rad, rad, 0.1 + 2 * rad)), sp)
    if first_pad:  # other bodies' particles before this one, far off to one side
        x = np.concatenate([np.full((first_pad, 3), (0.8, 0.8, 0.0)), x])
    m = M.resolve("jelly")
    core = MpmCore((-1, -1, -0.2), dx, (13, 13, 10), M.record(m, sp ** 3)[None], x, np.zeros_like(x),
                   np.zeros(len(x)), np.zeros((len(x), 2)), [M.wave_speed(m)], dev=dev)
    return core, sp, rad, len(x) - first_pad


def _device():
    from orrunfx.simkit import device

    try:
        return device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def test_gpu_build_matches_host_twin():
    from orrunfx.mpm.surface import ParticleSurface

    core, sp, rad, n = _ball(_device(), first_pad=50)
    ps = ParticleSurface(core, (-0.9, -0.9, -0.1), (0.9, 0.9, 1.0), sp, first=50, count=n)
    gpu, ref = ps.store("g"), ps.reference_store("r")
    assert len(gpu.levels) == len(ref.levels) == ps.levels
    for a, b in zip(gpu.levels, ref.levels, strict=True):
        assert len(a) == len(b) and (a.coord == b.coord).all()
        assert np.abs(a.sdf.astype(int) - b.sdf.astype(int)).max() <= 1
    assert len(gpu.levels[0]) > 100  # (the padding particles, 0.8 m off, are not part of this surface)
    lo, hi = gpu.bounds()
    assert hi[0] < 0.6
    core.close()


def test_ball_surface():
    from orrunfx.mpm.surface import LIPSCHITZ, ParticleSurface

    core, sp, rad, _ = _ball(_device())
    st = ParticleSurface(core, (-0.9, -0.9, -0.1), (0.9, 0.9, 1.0), sp).store("ball")
    d = np.random.default_rng(0).normal(size=(3000, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    c = np.array([0.0, 0.0, 0.1 + rad])
    on = st.sample_sdf(c + d * rad)
    assert abs(float(np.mean(on))) < 0.2 * sp and np.percentile(np.abs(on), 95) < 0.35 * sp
    for r in (rad + 0.5 * sp, rad + 2.5 * sp):
        out = st.sample_sdf(c + d * r)
        # outside, and not past the true distance by more than the store's Lipschitz bound lets a tracer step
        # (the stretched kernels leave rare dimples between particles: the 99th percentile)
        assert (out > 0).all() and np.percentile(out, 99) <= LIPSCHITZ * (r - rad) + 0.35 * sp, out.max()
    shell = 4 * np.pi * rad ** 2 / (8 * st.cell) ** 2  # bricks a one-brick-thick shell needs
    assert len(st.levels[0]) < 2.5 * shell
    core.close()


def test_rest_offsets_follow_the_material(tmp_path):
    """The rest offsets (a moving least-squares affine map from the particles' places to their places at rest): a
    ball moved 7 cm and spun 30 degrees reads, at its surface, the places that surface had at rest within a
    seventh of a spacing (so a texture read there sticks to the material); the store carries them as a channel."""
    from orrunfx.mpm.surface import REST_CHANNEL, ParticleSurface

    core, sp, rad, n = _ball(_device(), first_pad=20)
    x = core.read("x")
    c, t = np.array([0.0, 0.0, 0.1 + rad]), np.array([0.07, 0.0, 0.0])
    a = np.radians(30.0)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    moved = x.copy()
    moved[20:] = (x[20:] - c) @ R.T + c + t
    core.write("x", moved)
    ps = ParticleSurface(core, (-0.9, -0.9, -0.1), (0.9, 0.9, 1.0), sp, first=20, count=n)
    st = ps.store("g", rest=True)  # (builds the grid)
    assert REST_CHANNEL in st.voxel_channels and st.levels[0].voxels[REST_CHANNEL].shape[0] == len(st.levels[0])
    d = np.random.default_rng(0).normal(size=(500, 3))
    pts = c + t + d / np.linalg.norm(d, axis=1)[:, None] * rad
    err = np.linalg.norm(pts + ps.rest_offsets(pts) - ((pts - c - t) @ R + c), axis=1)
    assert np.percentile(err, 90) < 0.15 * sp, np.percentile(err, 90) / sp
    assert all(REST_CHANNEL in L.voxels for L in st.levels)  # every level holds it: the store saves and loads
    from orrunfx.unified import bricks as B

    back = B.open_store(B.save(st, tmp_path / "snow"))
    assert np.array_equal(back.levels[0].voxels[REST_CHANNEL], st.levels[0].voxels[REST_CHANNEL])
