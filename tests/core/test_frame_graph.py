# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame graphs: a recorded frame replayed in one launch must give exactly what stepping gives.

Warp records graphs on the CPU too, so these run everywhere; the 4090 run is in docs/PERFORMANCE.md.
"""

import numpy as np
import pytest
import warp as wp

from orrunfx.coupling.coupler import Coupler, CouplingRule, sum_batches
from orrunfx.coupling.interfaces import ForceBatch
from orrunfx.coupling.scheduler import Scheduler
from orrunfx.core.simulation import Simulation
from orrunfx.scene.presets import fluid_tank_gate


def _sim(graphs: bool, repeatable: bool = False) -> Simulation:
    scene = fluid_tank_gate(spacing=0.12, device="cpu")
    scene.settings.repeatable = repeatable
    sim = Simulation(scene)
    sim.scheduler.graphs = graphs and sim.scheduler.graphs
    return sim


def _state(sim):
    return sim.solvers["rigid"].body_transforms().copy(), sim.solvers["fluid"].positions().copy()


@pytest.mark.parametrize("repeatable", [False, True])
def test_replayed_frames_match_stepped_frames(repeatable):
    direct, graphed = _sim(False, repeatable), _sim(True, repeatable)
    assert graphed.scheduler.graphs and not direct.scheduler.graphs
    direct.step(5)
    graphed.step(5)
    assert graphed.scheduler.graph_frames == 4  # frame 0 compiles and runs directly
    assert (direct.frame, direct.time) == (graphed.frame, graphed.time)
    for a, b in zip(_state(direct), _state(graphed)):
        np.testing.assert_array_equal(a, b)
    assert graphed.stats()["frame_graph"] is True


def test_reset_records_again():
    fresh, reused = _sim(True), _sim(True)
    reused.step(3)
    reused.reset()
    assert reused.scheduler.graph is None
    reused.step(4)
    fresh.step(4)
    for a, b in zip(_state(fresh), _state(reused)):
        np.testing.assert_array_equal(a, b)


def test_odd_rigid_substeps_step_directly():
    scene = fluid_tank_gate(spacing=0.12, device="cpu")
    sim = Simulation(scene, rigid_substeps=3)
    assert not sim.scheduler.graphs  # an odd number of state swaps would replay on the wrong buffers


# -- scheduler logic with fake solvers ------------------------------------------------


@wp.kernel
def _add_one(a: wp.array[float]):
    a[wp.tid()] = a[wp.tid()] + 1.0


class Counter:
    """A solver whose state is one number on the device, plus a host-side step count."""

    def __init__(self, name="rigid", substeps=2, safe=True, fail_on_capture=False):
        self.name, self.substeps = name, substeps
        self.safe, self.fail_on_capture = safe, fail_on_capture
        self.resets = 0
        self.reset()

    def reset(self):
        self.value = wp.zeros(1, dtype=float, device="cpu")
        self.resets += 1

    def graph_safe(self):
        return self.safe

    def step(self, dt):
        if self.fail_on_capture and wp.get_device("cpu").is_capturing:
            raise RuntimeError("reads back to the host")
        wp.launch(_add_one, 1, [self.value], device="cpu")


def _sched(solver, graphs=True):
    return Scheduler({solver.name: solver}, Coupler({solver.name: solver}, []), fps=24, graphs=graphs)


def test_replay_runs_every_frame():
    s = Counter(substeps=4)
    sch = _sched(s)
    with wp.ScopedDevice("cpu"):
        for _ in range(5):
            sch.step_frame()
    assert s.value.numpy()[0] == 20.0
    assert sch.frame == 5 and sch.graph_frames == 4
    assert sch.time == pytest.approx(5 / 24)


def test_failed_recording_rewinds_and_steps_directly(caplog):
    s = Counter(substeps=2, fail_on_capture=True)
    sch = _sched(s)
    with wp.ScopedDevice("cpu"):
        for _ in range(4):
            sch.step_frame()
    assert not sch.graphs and sch.graph is None
    assert s.value.numpy()[0] == 8.0  # every frame counted once, none lost or doubled
    assert sch.frame == 4
    assert "frame graph not available" in caplog.text


def test_unsafe_or_timed_solvers_step_directly():
    assert not _sched(Counter(safe=False)).graphs
    assert not _sched(Counter(), graphs=False).graphs
    assert _sched(Counter()).graphs

    class Timed:
        name, substeps = "anim", 0

        def reset(self): ...

        def advance_to(self, t): ...

        def graph_safe(self):
            return True

    c, t = Counter(), Timed()
    sch = Scheduler({"rigid": c, "anim": t}, Coupler({"rigid": c, "anim": t}, []), fps=24, graphs=True)
    assert not sch.graphs  # keyframed solvers read the clock on the host


def test_solver_without_the_hook_is_not_graphed():
    class Old:
        name, substeps = "old", 2

        def reset(self): ...

        def step(self, dt): ...

    o = Old()
    assert not Scheduler({"old": o}, Coupler({"old": o}, []), fps=24, graphs=True).graphs


def test_sum_batches_writes_into_given_buffers():
    def batch(v):
        a = wp.array([wp.vec3(*v)], dtype=wp.vec3, device="cpu")
        return ForceBatch(a, wp.clone(a))

    out = batch((0, 0, 0))
    got = sum_batches([batch((1, 0, 0)), batch((0, 2, 0))], out)
    assert got is out
    np.testing.assert_allclose(out.force.numpy(), [[1, 2, 0]])


def test_coupler_reuses_its_sum_buffers():
    def batch(v):
        a = wp.array([wp.vec3(*v)], dtype=wp.vec3, device="cpu")
        return ForceBatch(a, wp.clone(a))

    got = []

    class Src:
        name, substeps = "rigid", 2

        def colliders(self): ...

        def apply_forces(self, b):
            got.append(b)

    class Dst:
        substeps = 2

        def __init__(self, v):
            self.v = v

        def set_colliders(self, s, c): ...

        def reaction_forces(self, s):
            return batch(self.v)

    solvers = {"rigid": Src(), "fluid": Dst((1, 0, 0)), "cloth": Dst((0, 0, 3))}
    c = Coupler(solvers, [CouplingRule("rigid", "fluid"), CouplingRule("rigid", "cloth")])
    c.pull_forces()
    c.pull_forces()
    assert got[0] is got[1]
    np.testing.assert_allclose(got[1].force.numpy(), [[1, 0, 3]])


def test_fluid_reactions_reuse_their_buffers():
    sim = _sim(False)
    sim.step(1)
    fluid = sim.solvers["fluid"]
    fluid.step(1e-4)
    first = fluid.reaction_forces("rigid")
    fluid.step(1e-4)
    second = fluid.reaction_forces("rigid")
    assert first is second
    assert fluid.reaction_forces("rigid") is None  # nothing gathered since the last pull
