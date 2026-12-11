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
