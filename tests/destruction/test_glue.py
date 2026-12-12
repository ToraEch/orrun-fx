# SPDX-License-Identifier: GPL-3.0-or-later
"""Breakable glue: carries the real loads, holds a standing wall, breaks under impacts, and reports breaks."""

import newton
import numpy as np
import pytest
import warp as wp

from orrunfx.core.simulation import Simulation
from orrunfx.destruction.glue import Bond, GlueNetwork, colour_bonds
from orrunfx.scene.scene import Breakable, RigidBox, Scene

DT = 1.0 / 576.0


def _hanging(offset=0.2):
    """Two 10 cm cubes of water-weight: the top one glued to the world, the other glued below it, off to one side."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(0, 0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0)
    h = 0.05
    top = b.add_body(xform=wp.transform((0, 0, 1.0), wp.quat_identity()))
    b.add_shape_box(top, hx=h, hy=h, hz=h, cfg=cfg)
    low = b.add_body(xform=wp.transform((offset, 0, 1.0 - 2 * h), wp.quat_identity()))
    b.add_shape_box(low, hx=h, hy=h, hz=h, cfg=cfg)
    m = b.finalize(device="cpu")
    k = 3e10 * 4 * h * h / 0.1
    bonds = [Bond(top, -1, np.array([0, 0, 1.0 + h]), np.array([0, 0, 1.0]), area=4 * h * h, material_stiffness=k, group="g"),
             Bond(low, top, np.array([offset, 0, 1.0 - h]), np.array([0, 0, 1.0]), area=4 * h * h, material_stiffness=k,
                  group="g")]
    return m, bonds


def _run(m, glue, seconds=1.0):
    solver = newton.solvers.SolverXPBD(m, iterations=8)
    s0, s1 = m.state(), m.state()
    for _ in range(int(seconds / DT)):
        solver.step(s0, s1, m.control(), None, DT)
        glue.solve(m, s1, DT)
        s0, s1 = s1, s0
    return s0


def test_glue_carries_the_real_weight_and_bending_moment():
    m, bonds = _hanging(offset=0.2)
    glue = GlueNetwork(bonds, m.body_q.numpy(), "cpu", iterations=8, inv_mass=m.body_inv_mass.numpy(), dt=DT)
    state = _run(m, glue)
    w = 1000.0 * 0.1**3 * 9.81
    f = glue.forces()
    assert f[0, 0] == pytest.approx(2 * w, rel=0.03)  # the top bond holds both cubes (tension)
    assert f[1, 0] == pytest.approx(w, rel=0.03)
    assert f[0, 2] == pytest.approx(w * 0.2, rel=0.05)  # and the lower cube's lever arm
    assert np.abs(state.body_q.numpy()[:, :3] - m.body_q.numpy()[:, :3]).max() < 1e-3


def test_a_bond_breaks_when_its_load_passes_its_strength_and_says_why():
    m, bonds = _hanging(offset=0.0)
    w = 1000.0 * 0.1**3 * 9.81
    bonds[1].tension = 0.5 * w  # too weak to hold the lower cube
    glue = GlueNetwork(bonds, m.body_q.numpy(), "cpu", iterations=8, inv_mass=m.body_inv_mass.numpy(), dt=DT)
    state = _run(m, glue, 0.5)
    assert glue.broken_mask().tolist() == [False, True]
    (bond, step, why), = glue.break_events()
    assert bond == 1 and why == "tension" and step < 5
    assert state.body_q.numpy()[1, 2] < 0.9 - 0.5  # the lower cube fell


def test_colours_never_put_two_bonds_on_one_body():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 30, 200), rng.integers(-1, 30, 200)
    keep = a != b
    a, b = a[keep], b[keep]
    seen = np.zeros(len(a), dtype=int)
    for col in colour_bonds(a, b):
        bodies = [x for k in col for x in (a[k], b[k]) if x >= 0]
        assert len(bodies) == len(set(bodies))
        seen[col] += 1
    assert (seen == 1).all()


def _wall_scene(ram_speed=0.0, strength=1.0, glue=True, pieces=30):
    s = Scene()
    s.breakables.append(Breakable("wall", position=(0, 0, 0.5), half_extents=(0.6, 0.1, 0.5), material="concrete",
                                  pieces=pieces, impact=(0, -0.1, 0.6), strength=strength, glue=glue))
    s.rigid_boxes.append(RigidBox("ram", (0, -0.5, 0.6), (0.15, 0.15, 0.15), density=7800, velocity=(0, ram_speed, 0)))
    return s


def _broken(sim):
    return sim.stats()["rigid"]["breakables"]["wall"]["broken"]


def test_a_glued_wall_stands_still():
    sim = Simulation(_wall_scene())
    q0 = sim.solvers["rigid"].state_0.body_q.numpy()[1:, :3].copy()
    sim.step(24)
    q = sim.solvers["rigid"].state_0.body_q.numpy()[1:, :3]
    assert _broken(sim) == 0
    assert np.abs(q - q0).max() < 5e-3


def test_without_glue_the_wall_falls_apart():
    sim = Simulation(_wall_scene(glue=False))
    sim.step(24)
    st = sim.stats()["rigid"]["breakables"]["wall"]
    assert st["bonds"] == 0
    q = sim.solvers["rigid"].state_0.body_q.numpy()[1:]
    assert q[:, 2].max() < 0.95  # the top pieces dropped


@pytest.mark.slow
def test_harder_hits_break_more():
    broken = []
    for v in (3.0, 14.0):
        sim = Simulation(_wall_scene(ram_speed=v))
        sim.step(18)
        broken.append(_broken(sim))
    assert 0 < broken[0] < broken[1]
    weak = Simulation(_wall_scene(ram_speed=3.0, strength=0.05))
    weak.step(18)
    assert _broken(weak) > broken[0]


def test_break_events_come_in_time_order_with_their_failure():
    sim = Simulation(_wall_scene(ram_speed=14.0))
    sim.step(8)
    ev = sim.solvers["rigid"].glue.break_events()
    assert ev
    steps = [e[1] for e in ev]
    assert steps == sorted(steps)
    assert {e[2] for e in ev} <= {"tension", "compression", "shear", "torque"}
    sim.reset()
    assert sim.solvers["rigid"].glue.break_events() == []
    assert _broken(sim) == 0
