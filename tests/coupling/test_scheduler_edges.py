# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact step counts, order and clock of the Scheduler (pinned down after mutation testing)."""

from __future__ import annotations

import pytest

from orrunfx.coupling.scheduler import MIN_SYNC_FPS, Scheduler


class Log(list):
    pass


class Stepped:
    def __init__(self, name, substeps, log, max_dt=None, safe=True):
        self.name, self.substeps, self.log, self.safe = name, substeps, log, safe
        if max_dt is not None:
            self.max_dt = max_dt
        self.resets = 0

    def step(self, dt):
        self.log.append(("step", self.name, dt))

    def reset(self):
        self.resets += 1

    def graph_safe(self):
        return self.safe


class Timed(Stepped):
    def __init__(self, name, log):
        super().__init__(name, 0, log)

    def advance_to(self, t):
        self.log.append(("advance", self.name, t))


class Coupler:
    def __init__(self, log):
        self.log = log

    def push_colliders(self):
        self.log.append(("push",))

    def pull_forces(self):
        self.log.append(("pull",))


def sched(solvers, log, fps=24.0, **kw):
    return Scheduler({s.name: s for s in solvers}, Coupler(log), fps, **kw)


def test_min_sync_fps_is_24():
    assert MIN_SYNC_FPS == 24.0


def test_sync_steps_default_is_the_smallest_substep_count_and_must_divide_the_others():
    log = Log()
    s = sched([Stepped("a", 8, log), Stepped("b", 4, log), Timed("k", log)], log)
    assert s.sync_steps == 4
    assert [x.name for x in s.stepped] == ["a", "b"] and [x.name for x in s.timed] == ["k"]
    with pytest.raises(ValueError, match=r"solver 'a': substeps \(6\) must be a multiple of sync_steps \(4\)"):
        sched([Stepped("a", 6, log), Stepped("b", 4, log)], log)
    # time-driven solvers alone (a character standing in an empty scene) run once per frame
    assert sched([Timed("k", log)], log).sync_steps == 1
    with pytest.raises(ValueError, match="no solver to step"):
        sched([], log)
    assert sched([Stepped("a", 8, log)], log, sync_steps=2).sync_steps == 2


@pytest.mark.parametrize(("fps", "splits"), [(1000, 1), (48, 1), (24, 1), (23.9, 2), (12, 2), (8, 3), (1, 24), (2.5, 10)])
def test_frame_splits(fps, splits):
    log = Log()
    assert sched([Stepped("a", 1, log)], log, fps=fps).frame_splits() == splits


def test_solver_steps_uses_max_dt_only_when_it_needs_more_steps():
    log = Log()
    s = sched([Stepped("a", 8, log), Stepped("b", 4, log)], log)
    a = s.solvers["a"]
    assert s.solver_steps(a, 0.01) == 2
    a.max_dt = 0.001
    assert s.solver_steps(a, 0.01) == 10
    a.max_dt = 0.0025  # exactly 4 steps: no extra step from rounding
    assert s.solver_steps(a, 0.01) == 4
    a.max_dt = 1.0
    assert s.solver_steps(a, 0.01) == 2
    a.max_dt = 0  # falsy: ignored
    assert s.solver_steps(a, 0.01) == 2


def test_one_frame_runs_in_order_with_exact_dts_and_clock():
    log = Log()
    s = sched([Timed("k", log), Stepped("a", 4, log), Stepped("b", 2, log)], log, fps=24)
    s.step_frame()
    sync_dt = 1 / 24 / 2
    one_sync = [("advance", "k", 0.0), ("push",),
                ("step", "a", sync_dt / 2), ("step", "a", sync_dt / 2),
                ("step", "b", sync_dt), ("pull",)]
    assert log[:6] == one_sync
    assert log[6] == ("advance", "k", sync_dt)
    assert len(log) == 12
    assert s.frame == 1 and s.time == pytest.approx(1 / 24, abs=1e-15)
    s.step_frame()
    assert s.frame == 2 and s.time == pytest.approx(2 / 24)
    assert log[12] == ("advance", "k", pytest.approx(1 / 24))


def test_low_fps_frames_are_split():
    log = Log()
    s = sched([Stepped("a", 1, log)], log, fps=12)
    s.step_frame()
    assert [x for x in log if x[0] == "step"] == [("step", "a", 1 / 24)] * 2
    assert log.count(("push",)) == 2 and log.count(("pull",)) == 2


def test_advance_clock_matches_run_frame_exactly():
    for fps in (24, 30, 7, 60):
        la, lb = Log(), Log()
        a, b = sched([Stepped("a", 3, la)], la, fps=fps), sched([Stepped("a", 3, lb)], lb, fps=fps)
        for _ in range(5):
            a._run_frame()
            b._advance_clock()
        assert (a.frame, a.time) == (b.frame, b.time)
        assert b.frame == 5 and lb == []


def test_reset_resets_every_solver_and_the_clock():
    log = Log()
    s = sched([Timed("k", log), Stepped("a", 2, log)], log)
    s.step_frame()
    s.graph = object()
    s.reset()
    assert (s.frame, s.time, s.graph) == (0, 0.0, None)
    assert [x.resets for x in s.solvers.values()] == [1, 1]


def test_graphs_only_when_every_solver_is_safe_and_none_is_timed():
    log = Log()
    assert sched([Stepped("a", 2, log)], log, graphs=True).graphs is True
    assert sched([Stepped("a", 2, log)], log, graphs=False).graphs is False
    assert sched([Stepped("a", 2, log), Stepped("b", 2, log, safe=False)], log, graphs=True).graphs is False
    assert sched([Stepped("a", 2, log), Timed("k", log)], log, graphs=True).graphs is False
    s = sched([Stepped("b", 2, log)], log, graphs=True)
    s.solvers["c"] = type("NoFlag", (), {"substeps": 2})()
    assert s.can_graph() is False  # a solver that does not say it is safe is not


def test_failed_recording_rewinds_and_steps_directly(monkeypatch):
    import orrunfx.coupling.scheduler as S

    class Boom:
        def __enter__(self):
            raise RuntimeError("no capture on CPU")

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(S.wp, "ScopedCapture", Boom)
    log = Log()
    s = sched([Stepped("a", 2, log)], log, graphs=True)
    s.step_frame()  # frame 0 always direct
    assert s.graphs is True and s.frame == 1
    s.step_frame()  # recording fails: rewind, redo frames 0 and 1 directly
    assert s.graphs is False and s.frame == 2 and s.time == pytest.approx(2 / 24)
    assert s.solvers["a"].resets == 1 and s.graph_frames == 0
    assert sum(1 for x in log if x[0] == "step") == 2 * 3  # frame 0, then frames 0 and 1 again
    s.step_frame()
    assert s.frame == 3
