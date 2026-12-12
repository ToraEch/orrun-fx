# SPDX-License-Identifier: GPL-3.0-or-later
"""Coupler and scheduler with fake solvers (no physics)."""

import pytest

from orrunfx.coupling.coupler import Coupler, CouplingMode, CouplingRule
from orrunfx.coupling.scheduler import Scheduler


class FakeSolver:
    def __init__(self, name, substeps, log):
        self.name, self.substeps, self.log = name, substeps, log
        self.received_colliders = []
        self.received_forces = []

    def build(self, scene, device): ...
    def reset(self): self.log.append(f"{self.name}.reset")
    def stats(self): return {}
    def step(self, dt): self.log.append(f"{self.name}.step")
    def colliders(self): return f"{self.name}-colliders"
    def set_colliders(self, source, c): self.received_colliders.append((source, c))
    def reaction_forces(self, source): return f"{self.name}-reaction-for-{source}"
    def apply_forces(self, batch): self.received_forces.append(batch)


def make(mode, rigid_sub=4, fluid_sub=8, sync=None):
    log = []
    solvers = {"rigid": FakeSolver("rigid", rigid_sub, log), "fluid": FakeSolver("fluid", fluid_sub, log)}
    coupler = Coupler(solvers, [CouplingRule("rigid", "fluid", mode)])
    return solvers, Scheduler(solvers, coupler, fps=24, sync_steps=sync), log


def test_lagged_routes_colliders_and_forces():
    solvers, sched, log = make(CouplingMode.LAGGED)
    sched.step_frame()
    assert sched.sync_steps == 4
    assert len(solvers["fluid"].received_colliders) == 4
    assert solvers["rigid"].received_forces == ["fluid-reaction-for-rigid"] * 4
    # per sync step: rigid 1 substep then fluid 2 substeps, in registration order
    assert log[:3] == ["rigid.step", "fluid.step", "fluid.step"]
    assert log.count("rigid.step") == 4 and log.count("fluid.step") == 8


def test_one_way_sends_no_forces_back():
    solvers, sched, _ = make(CouplingMode.ONE_WAY)
    sched.step_frame()
    assert solvers["fluid"].received_colliders
    assert solvers["rigid"].received_forces == []


def test_strong_is_reserved():
    with pytest.raises(NotImplementedError):
        make(CouplingMode.STRONG)


def test_substeps_must_divide():
    with pytest.raises(ValueError):
        make(CouplingMode.LAGGED, rigid_sub=4, fluid_sub=6)


def test_clock_and_reset():
    _, sched, log = make(CouplingMode.LAGGED)
    sched.step_frame()
    sched.step_frame()
    assert sched.frame == 2 and sched.time == pytest.approx(2 / 24)
    sched.reset()
    assert sched.frame == 0 and "rigid.reset" in log


def test_timed_solvers_follow_the_clock():
    log = []

    class Timed(FakeSolver):
        substeps = 0

        def advance_to(self, t):
            self.log.append(("t", round(t, 6)))

    timed = Timed("anim", 0, log)
    timed.substeps = 0
    cloth = FakeSolver("cloth", 4, log)
    solvers = {"anim": timed, "cloth": cloth}
    sched = Scheduler(solvers, Coupler(solvers, [CouplingRule("anim", "cloth", CouplingMode.ONE_WAY)]), fps=24)
    assert sched.sync_steps == 4
    sched.step_frame()
    times = [x[1] for x in log if isinstance(x, tuple)]
    assert times == [round(i / 96, 6) for i in range(4)]
    assert len(cloth.received_colliders) == 4


def test_needs_a_solver():
    class Timed(FakeSolver):
        def advance_to(self, t): ...

    t = Timed("anim", 0, [])
    # a time-driven solver alone is enough (a character standing in an empty scene)
    assert Scheduler({"anim": t}, Coupler({"anim": t}, []), fps=24).sync_steps == 1
    with pytest.raises(ValueError):
        Scheduler({}, Coupler({}, []), fps=24)


def test_reactions_from_several_solvers_are_summed():
    import numpy as np
    import warp as wp

    from orrunfx.coupling.interfaces import ForceBatch

    def batch(v):
        return ForceBatch(wp.array([wp.vec3(*v)], dtype=wp.vec3, device="cpu"), wp.array([wp.vec3(*v)], dtype=wp.vec3, device="cpu"))

    log = []
    rigid = FakeSolver("rigid", 4, log)
    a, b = FakeSolver("fluid", 4, log), FakeSolver("cloth", 4, log)
    a.reaction_forces = lambda s: batch((1, 0, 0))
    b.reaction_forces = lambda s: batch((0, 0, -2))
    solvers = {"rigid": rigid, "fluid": a, "cloth": b}
    c = Coupler(solvers, [CouplingRule("rigid", "fluid"), CouplingRule("rigid", "cloth")])
    c.pull_forces()
    assert len(rigid.received_forces) == 1
    assert np.allclose(rigid.received_forces[0].force.numpy(), [[1, 0, -2]])
