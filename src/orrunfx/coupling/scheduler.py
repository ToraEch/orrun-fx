# SPDX-License-Identifier: GPL-3.0-or-later
"""One clock for every solver.

A frame is split into ``sync_steps`` sync intervals. At the start of each
interval the coupler pushes colliders; each solver then runs its share of its
own substeps; at the end the coupler pulls reaction forces. Solver order is
fixed (the order they were registered) so runs are repeatable.

Solvers with ``substeps = 0`` are driven by time instead (keyframed
colliders): before each interval they get ``advance_to(t)``.

Frame graphs: a frame is hundreds of small kernel launches (about 2,300 for
the gate scene), and on a fast GPU launching them from Python costs more than
running them. When every solver says its frame can be replayed
(``graph_safe()``), the second frame is recorded once as a Warp graph and
every later frame replays it with one launch. The first frame always runs
directly: it compiles kernels and lets solvers create their buffers. If
recording fails, the run rewinds to the start, steps that frame again
directly and stays direct.
"""

from __future__ import annotations

import logging
import math

import warp as wp

from .coupler import Coupler

log = logging.getLogger(__name__)

MIN_SYNC_FPS = 24.0  # coupling handovers never happen less often than at 24 fps


class Scheduler:
    def __init__(
        self,
        solvers: dict,
        coupler: Coupler,
        fps: float,
        sync_steps: int | None = None,
        graphs: bool = False,
    ):
        self.solvers = solvers  # insertion-ordered
        self.coupler = coupler
        self.fps = fps
        stepped = [s for s in solvers.values() if s.substeps > 0]
        self.timed = [s for s in solvers.values() if s.substeps == 0]
        if not stepped and not self.timed:
            raise ValueError("no solver to step")
        self.sync_steps = sync_steps or (min(s.substeps for s in stepped) if stepped else 1)
        self.stepped = stepped
        for s in stepped:
            if s.substeps % self.sync_steps:
                raise ValueError(
                    f"solver {s.name!r}: substeps ({s.substeps}) must be a multiple of sync_steps ({self.sync_steps})"
                )
        self.frame = 0
        self.time = 0.0
        self.graphs = bool(graphs) and self.can_graph()
        self.graph = None  # the recorded frame, once there is one
        self.graph_frames = 0  # frames run by replaying it (for stats and tests)

    def can_graph(self) -> bool:
        """Every solver steps by substeps (no keyframed time) and can replay a recorded frame."""
        if self.timed:
            return False
        return all(getattr(s, "graph_safe", lambda: False)() for s in self.solvers.values())

    @property
    def frame_dt(self) -> float:
        return 1.0 / self.fps

    def frame_splits(self) -> int:
        """How many times each frame's sync steps are repeated: 1 at 24 fps and above, more for longer frames.

        Lagged coupling hands forces over once per sync step, so the handover rate must not drop below
        what 24 fps gives (at 1 fps a whole second of lag makes coupled bodies blow up)."""
        return max(1, math.ceil(self.frame_dt * MIN_SYNC_FPS - 1e-9))

    def solver_steps(self, s, sync_dt: float) -> int:
        """Substeps of solver ``s`` in one sync step: its own count, or more where its ``max_dt``
        needs shorter steps (fine fluid spacing, tiny rigid boxes). Only that solver pays for it."""
        n = s.substeps // self.sync_steps
        max_dt = getattr(s, "max_dt", None)
        if max_dt:
            n = max(n, math.ceil(sync_dt / max_dt - 1e-9))
        return n

    def step_frame(self) -> None:
        if not self.graphs or self.frame == 0:
            self._run_frame()
            return
        if self.graph is None and not self._record():
            return
        wp.capture_launch(self.graph)
        self._advance_clock()
        self.graph_frames += 1

    def _record(self) -> bool:
        """Record one frame as a graph. On failure rewind, redo the frame directly and stop using graphs."""
        frame, t = self.frame, self.time
        try:
            with wp.ScopedCapture() as capture:
                self._run_frame()
        except Exception as exc:  # noqa: BLE001 - any failure means "run this scene directly"
            log.warning("frame graph not available (%s); stepping directly", exc)
            self.graphs = False
            target = frame + 1
            self.reset()
            while self.frame < target:
                self._run_frame()
            return False
        # recording ran the Python side of the frame but no kernels: put the clock back, replay does both
        self.frame, self.time = frame, t
        self.graph = capture.graph
        return True

    def _advance_clock(self) -> None:
        syncs = self.sync_steps * self.frame_splits()
        sync_dt = self.frame_dt / syncs
        for _ in range(syncs):  # the same sums as _run_frame, so times match exactly
            self.time += sync_dt
        self.frame += 1

    def _run_frame(self) -> None:
        syncs = self.sync_steps * self.frame_splits()
        sync_dt = self.frame_dt / syncs
        for _ in range(syncs):
            for s in self.timed:
                s.advance_to(self.time)
            self.coupler.push_colliders()
            for s in self.stepped:
                n = self.solver_steps(s, sync_dt)
                dt = sync_dt / n
                for _ in range(n):
                    s.step(dt)
            self.coupler.pull_forces()
            self.time += sync_dt
        # time-driven solvers end the frame at its end time too, so their results (a character's skin)
        # belong to the same frame as everyone else's when it is read or cached
        for s in self.timed:
            if getattr(s, "frame_end", False):
                s.advance_to(self.time)
        self.frame += 1

    def reset(self) -> None:
        for s in self.solvers.values():
            s.reset()
        self.graph = None  # reset gives solvers new state buffers; record again after the first frame
        self.frame = 0
        self.time = 0.0
