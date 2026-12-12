# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
import warp as wp

from orrunfx.coupling.interfaces import ForceBatch
from orrunfx.scene.scene import RigidBox, Scene, Settings, Tank
from orrunfx.solvers.rigid_newton import NewtonRigidSolver

DT = 1 / 24 / 48


def make(tank=True, **box):
    s = Scene(settings=Settings(device="cpu"), tank=Tank((0, 0, 0), (1, 1, 1)) if tank else None)
    s.rigid_boxes.append(RigidBox("crate", box.get("position", (0.5, 0.5, 0.5)), (0.1, 0.1, 0.1),
                                  density=box.get("density", 1000.0), velocity=box.get("velocity", (0, 0, 0))))  # fmt: skip
    r = NewtonRigidSolver(substeps=48)
    r.build(s, "cpu")
    return r


def run(r, n):
    for _ in range(n):
        r.step(DT)


def test_mass_from_density():
    r = make(density=500.0)
    assert r.model.body_mass.numpy()[0] == pytest.approx(500.0 * 0.2**3, rel=1e-4)


def test_falls_and_rests_on_tank_floor():
    r = make()
    run(r, 48 * 24)
    assert r.stats()["bodies"]["crate"]["position"][2] == pytest.approx(0.1, abs=0.01)


def test_rests_on_ground_plane_without_tank():
    r = make(tank=False)
    run(r, 48 * 24)
    assert r.stats()["bodies"]["crate"]["position"][2] == pytest.approx(0.1, abs=0.01)


def test_tank_walls_stop_sliding_box():
    r = make(position=(0.5, 0.5, 0.1), velocity=(3.0, 0, 0))
    run(r, 48 * 24)
    assert r.stats()["bodies"]["crate"]["position"][0] < 0.9 + 0.01


def test_applied_force_balancing_gravity_holds_box():
    r = make()
    m = r.model.body_mass.numpy()[0]
    f = wp.array([wp.vec3(0, 0, m * 9.81)], dtype=wp.vec3, device="cpu")
    t = wp.zeros(1, dtype=wp.vec3, device="cpu")
    r.apply_forces(ForceBatch(f, t))
    run(r, 48 * 12)
    assert r.stats()["bodies"]["crate"]["position"][2] == pytest.approx(0.5, abs=1e-3)


def test_initial_velocity_and_reset():
    r = make(velocity=(0, 0, 2.0))
    run(r, 24)
    assert r.stats()["bodies"]["crate"]["position"][2] > 0.5
    r.reset()
    assert r.stats()["bodies"]["crate"]["position"] == pytest.approx([0.5, 0.5, 0.5])
    assert r.state_0.body_qd.numpy()[0, 2] == pytest.approx(2.0)


def test_colliders_describe_boxes():
    r = make()
    c = r.colliders()
    assert c.count == 1
    assert np.allclose(c.half_extents.numpy(), [[0.1, 0.1, 0.1]])
    assert c.body.numpy().tolist() == [0]


def test_a_welded_box_moves_as_one_with_its_parent():
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import RigidBox, Scene, Settings

    s = Scene(settings=Settings(device="cpu"))
    s.add(RigidBox("tray", (0.0, 0.0, 1.0), (0.5, 0.3, 0.05), 2700.0, (3.0, 0.0, 0.0)))
    s.add(RigidBox("load", (0.2, 0.0, 1.2), (0.2, 0.2, 0.1), 300.0, (3.0, 0.0, 0.0), weld="tray"))
    s.add(RigidBox("post", (2.0, 0.0, 0.3), (0.2, 0.2, 0.3), 300.0))
    sim = Simulation(s)
    for _ in range(30):  # lands, slides and knocks the post over
        sim.step(1)
    q = sim.solvers["rigid"].body_transforms()
    assert np.linalg.norm(q[1, :3] - q[0, :3]) == pytest.approx(np.hypot(0.2, 0.2), abs=2e-3)
    assert q[0, 0] > 1.0  # the pair moved on together
    with pytest.raises(ValueError, match="welded"):
        s.add(RigidBox("loose", (5.0, 0.0, 0.5), (0.1, 0.1, 0.1), weld="nothing"))
        Simulation(s)
