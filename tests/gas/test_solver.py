# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas solver core: projection, advection, buoyancy, sources, sparse activation."""

import numpy as np
import pytest
import warp as wp

from orrunfx.gas.grid import HI_X, HI_Y, HI_Z, LO_X, LO_Y, LO_Z
from orrunfx.gas.solver import Channel, GasSettings, GasSolver, Source

wp.config.quiet = True
ALL = LO_X | HI_X | LO_Y | HI_Y | LO_Z | HI_Z


def solver(**kw):
    st = dict(lo=(0, 0, 0), hi=(0.8, 0.8, 0.8), dx=0.05, vorticity=0.0)
    st.update(kw)
    return GasSolver(GasSettings(**st), device="cpu")


def all_tiles(s):
    s.grid.set_tiles(np.ones(s.grid.tiles_shape, bool))


def interior(s, margin=2):
    """FLUID voxels at least ``margin`` voxels from the edge of the domain (active-voxel order mask)."""
    ijk = s.grid.voxel_coords()
    sh = np.array(s.grid.shape)
    return np.all((ijk >= margin) & (ijk < sh - margin), axis=1)


@pytest.mark.parametrize("multigrid", [True, False])
def test_projection_makes_velocity_divergence_free(multigrid):
    # walls on five sides, open top (a fully closed box only has a solution for zero net inflow)
    s = solver(closed=ALL & ~HI_Z, multigrid=multigrid, pressure_tolerance=1e-6, pressure_iterations=600)
    all_tiles(s)
    rng = np.random.default_rng(3)
    for c in "uvw":
        s.grid.set_dense(c, rng.normal(size=s.grid.shape).astype(np.float32))
    g = s.grid
    s._walls()
    before = np.abs(s.divergence()).max()
    from orrunfx.gas import ops

    wp.launch(ops.k_divergence, g.threads, [g.view, g["kind"], g["u"], g["v"], g["w"], g["expansion"], 0, g["rhs"]], device=g.device)
    info = s.pressure.solve(g["kind"], g["rhs"], g["pressure"])
    wp.launch(ops.k_subtract_gradient, g.threads, [g.view, g["kind"], g["pressure"], g["u"], g["v"], g["w"]], device=g.device)
    after = np.abs(s.divergence()).max()
    assert after < 1e-4 * before
    if multigrid:
        assert info["iterations"] <= 25  # multigrid keeps it short; plain CG needs many more
    else:
        assert info["iterations"] > 25


def test_multigrid_and_plain_cg_agree():
    out = []
    for mg in (True, False):
        s = solver(closed=LO_Z, multigrid=mg, pressure_tolerance=1e-7, pressure_iterations=800)
        all_tiles(s)
        rng = np.random.default_rng(7)
        s.grid.set_dense("rhs", rng.normal(size=s.grid.shape).astype(np.float32) * 1e-3)
        s._walls()
        s.pressure.solve(s.grid["kind"], s.grid["rhs"], s.grid["pressure"])
        out.append(s.grid.dense("pressure"))
    np.testing.assert_allclose(out[0], out[1], atol=2e-6 * np.abs(out[1]).max())


def test_advection_moves_a_blob_with_the_wind():
    s = solver(closed=0, buoyancy=0.0)
    s.channels = {"density": Channel("density")}
    all_tiles(s)
    x = (np.indices(s.grid.shape).transpose(1, 2, 3, 0) + 0.5) * 0.05
    blob = np.exp(-((x - [0.3, 0.4, 0.4]) ** 2).sum(-1) / 0.006).astype(np.float32)
    s.grid.set_dense("density", blob)
    s.grid.set_dense("u", np.full(s.grid.shape, 1.0, np.float32))
    mass0 = s.grid.dense("density").sum()
    for _ in range(5):
        s._advect(0.04)  # 0.2 m to the right in total
    d = s.grid.dense("density")
    cx = (d * x[..., 0]).sum() / d.sum()
    assert cx == pytest.approx(0.5, abs=0.01)
    assert d.sum() == pytest.approx(mass0, rel=0.03)
    assert d.max() > 0.85 * blob.max()  # MacCormack keeps the peak (first-order advection smears it)


def test_hot_smoke_rises_and_stays_above_the_floor():
    s = solver(hi=(1.6, 1.6, 1.6), vorticity=0.3)
    s.sources.append(Source(transform=(0.6, 0.6, 0.2, 0, 0, 0, 1), size=(0.1,) * 3,
                            values={"density": 1.0, "temperature": 300.0}))
    tops = []
    for _ in range(16):
        s.step(1 / 48)
        d, ijk = s.grid.values("density"), s.grid.voxel_coords()
        tops.append(ijk[d > 0.05, 2].max())
        assert ijk[d > 1e-4, 2].min() >= 0
    assert tops[-1] >= 8  # the source top is voxel 5; in 1/3 s the front climbs about 0.15 m
    assert np.all(np.diff(tops) >= 0)
    assert s.max_speed() > 0.5
    # only tiles near the smoke are active: far less than the whole domain
    assert s.grid.n_active <= 0.6 * np.prod(s.grid.tiles_shape)


def test_tiles_follow_the_smoke():
    s = solver(hi=(3.2, 0.8, 0.8), buoyancy=0.0)
    s.sources.append(Source(transform=(0.2, 0.4, 0.4, 0, 0, 0, 1), size=(0.1,) * 3, values={"density": 1.0},
                            velocity=(4.0, 0.0, 0.0)))
    for _ in range(6):
        s.step(1 / 48)
    s.sources[0].active = False
    for _ in range(24):
        s.step(1 / 48)
    tiles = s.grid.active_tiles()
    d, ijk = s.grid.values("density"), s.grid.voxel_coords()
    assert (d * ijk[:, 0]).sum() / d.sum() > 12  # the puff travels downwind (and slows as it spreads)
    assert tiles[:, 0].max() >= 3  # tiles woke up ahead of it
    assert tiles[:, 0].max() < 7  # ...and not across the whole domain


def test_tiles_sleep_when_the_smoke_fades():
    s = solver(buoyancy=0.0)
    s.channels["density"].decay = 40.0
    s.sources.append(Source(transform=(0.4, 0.4, 0.4, 0, 0, 0, 1), size=(0.1,) * 3, values={"density": 1.0}))
    s.step(1 / 48)
    assert s.grid.n_active > 0
    s.sources[0].active = False
    for _ in range(12):
        s.step(1 / 48)
    assert s.grid.n_active == 0
    assert s.step(1 / 48)["active_tiles"] == 0  # an empty domain steps for free


def test_repeatable():
    def run():
        s = solver(hi=(0.8, 0.8, 1.2))
        s.sources.append(Source(transform=(0.4, 0.4, 0.2, 0, 0, 0, 1), size=(0.12,) * 3, noise=0.6,
                                values={"density": 1.0, "temperature": 250.0}))
        for _ in range(6):
            s.step(1 / 48)
        return s.grid.dense("density")

    np.testing.assert_array_equal(run(), run())


def test_add_mode_and_box_source():
    s = solver()
    s.sources.append(Source(shape=1, transform=(0.4, 0.4, 0.4, 0, 0, 0, 1), size=(0.1, 0.1, 0.1),
                            values={"density": 2.0}, mode=1))
    s.s.buoyancy = 0.0
    s.step(0.1)
    total = s.total("density")
    # 2 units per second for 0.1 s over a 0.2 m box (0.008 m^3) -> about 0.0016
    assert total == pytest.approx(0.0016, rel=0.25)
