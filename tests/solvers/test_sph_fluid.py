# SPDX-License-Identifier: GPL-3.0-or-later
import math

import numpy as np
import pytest
import warp as wp

from orrunfx.coupling.interfaces import BoxColliders
from orrunfx.scene.scene import FluidBlock, Scene, Settings, Tank
from orrunfx.solvers.sph_fluid import SPHFluidSolver


def tank_scene(gravity=(0.0, 0.0, -9.81), depth=0.3):
    s = Scene(settings=Settings(device="cpu", gravity=gravity), tank=Tank((0, 0, 0), (0.6, 0.6, 1.0)))
    s.fluids.append(FluidBlock("water", (0, 0, 0), (0.6, 0.6, depth), spacing=0.05))
    return s


@pytest.fixture
def fluid():
    f = SPHFluidSolver(substeps=1)
    f.build(tank_scene(), "cpu")
    return f


def test_a_block_can_start_moving():
    s = Scene(settings=Settings(device="cpu", gravity=(0.0, 0.0, 0.0)), tank=Tank((0, 0, 0), (2.0, 0.6, 1.0)))
    s.fluids.append(FluidBlock("carried", (0.2, 0.1, 0.1), (0.5, 0.4, 0.3), spacing=0.05, velocity=(1.5, 0.0, 0.0)))
    f = SPHFluidSolver(substeps=1)
    f.build(s, "cpu")
    f.reset()
    assert f.v.numpy() == pytest.approx(np.tile([1.5, 0.0, 0.0], (f.n, 1)))
    # the block's own speed sets the speed of sound, so the speed limit is well above it
    assert f.vmax >= 2 * 1.5
    x0 = f.positions().mean(0)
    for _ in range(40):
        f.step(f.max_dt)
    assert f.positions().mean(0)[0] - x0[0] == pytest.approx(1.5 * 40 * f.max_dt, rel=0.05)


def test_particle_count_and_mass(fluid):
    assert fluid.n == 12 * 12 * 6
    # an interior lattice particle must have exactly the rest density
    assert fluid.mass * fluid._lattice_kernel_sum() == pytest.approx(fluid.rho0)


def test_wall_table_restores_missing_density(fluid):
    # a particle half a spacing from a wall misses exactly the ghost layer the table holds
    sp, h = fluid.spacing, fluid.h
    lat = np.arange(-3, 4) * sp
    X, Y, Z = np.meshgrid(lat, lat, lat, indexing="ij")
    r2 = X**2 + Y**2 + Z**2
    w = np.where(r2 < h * h, 315 / (64 * math.pi * h**9) * (h * h - r2) ** 3, 0.0)
    missing = w[:, :, Z[0, 0, :] < 0].sum()
    d = 0.5 * sp
    table = fluid.wall_w.numpy()
    u = d / h * (len(table) - 1)
    k = int(u)
    looked_up = table[k] * (1 - (u - k)) + table[k + 1] * (u - k)
    assert looked_up == pytest.approx(missing, rel=1e-3)


def test_density_uniform_at_rest_including_walls():
    f = SPHFluidSolver(substeps=1)
    f.build(tank_scene(gravity=(0, 0, 0)), "cpu")
    f.step(1e-6)
    x, rho = f.positions(), f.rho.numpy()
    below_surface = x[:, 2] < 0.3 - f.h
    # walls and floor included: every particle away from the free surface is near rest density
    assert np.abs(rho[below_surface] / f.rho0 - 1).max() < 0.02


def test_settles_without_gaining_energy():
    f = SPHFluidSolver(substeps=1)
    f.build(tank_scene(), "cpu")
    for _ in range(400):
        f.step(1 / 1000)
    v = np.linalg.norm(f.v.numpy(), axis=1)
    assert v.max() < 1.0
    x = f.positions()
    assert x[:, 2].max() < 0.45


def test_stays_in_tank(fluid):
    for _ in range(200):
        fluid.step(1 / 1000)
    x = fluid.positions()
    r = fluid.radius
    assert (x[:, :2] >= r - 1e-5).all() and (x[:, :2] <= 0.6 - r + 1e-5).all() and (x[:, 2] >= r - 1e-5).all()


def box(center, half, vel=(0, 0, 0)):
    return BoxColliders(
        1,
        wp.array([wp.transform(center, wp.quat_identity())], dtype=wp.transform, device="cpu"),
        wp.array([half], dtype=wp.vec3, device="cpu"),
        wp.array([wp.spatial_vector(*vel, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector, device="cpu"),
        wp.array([0], dtype=wp.int32, device="cpu"),
    )


def test_particles_pushed_out_of_box_and_reaction_opposes(fluid):
    # a box sinking into the fluid: particles leave the box, the fluid pushes the box up
    fluid.set_colliders("rigid", box((0.3, 0.3, 0.25), (0.1, 0.1, 0.1), vel=(0, 0, -1.0)))
    fluid.step(1 / 1000)
    x = fluid.positions()
    lp = np.abs(x - np.array([0.3, 0.3, 0.25]))
    assert not np.all(lp < 0.1, axis=1).any()
    batch = fluid.reaction_forces("rigid")
    assert batch.force.numpy()[0, 2] > 0


def test_reaction_is_averaged_and_reset(fluid):
    fluid.set_colliders("rigid", box((0.3, 0.3, 0.25), (0.1, 0.1, 0.1)))
    assert fluid.reaction_forces("rigid") is None  # no substeps yet
    fluid.step(1 / 1000)
    fluid.step(1 / 1000)
    assert fluid.reaction_forces("rigid") is not None
    assert fluid.reaction_forces("rigid") is None  # accumulation restarted


def test_reaction_forces_unknown_source(fluid):
    assert fluid.reaction_forces("nobody") is None


def test_reset_restores_initial_state(fluid):
    x0 = fluid.positions().copy()
    for _ in range(10):
        fluid.step(1 / 1000)
    fluid.reset()
    assert np.array_equal(fluid.positions(), x0)
    assert not fluid.v.numpy().any()


def test_build_rejects_bad_scenes():
    s = tank_scene()
    s.tank = None
    with pytest.raises(ValueError):
        SPHFluidSolver().build(s, "cpu")
    s = tank_scene()
    s.fluids.append(FluidBlock("b", (0, 0, 0), (0.1, 0.1, 0.1)))
    with pytest.raises(ValueError):
        SPHFluidSolver().build(s, "cpu")
