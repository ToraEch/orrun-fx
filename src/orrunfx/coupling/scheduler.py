# SPDX-License-Identifier: GPL-3.0-or-later
"""One clock for every solver.

A frame is split into ``sync_steps`` sync intervals. At the start of each
interval the coupler pushes colliders; each solver then runs its share of its
own substeps; at the end the coupler pulls reaction forces. Solver order is
fixed (the order they were registered) so runs are repeatable.

Solvers with ``substeps = 0`` are driven by time instead (keyframed
colliders): before each interval they get ``advance_to(t)``.
"""

from __future__ import annotations

import math

from .coupler import Coupler


class Scheduler:
    def __init__(self, solvers: dict, coupler: Coupler, fps: float, sync_steps: int | None = None):
        self.solvers = solvers  # insertion-ordered
        self.coupler = coupler
        self.fps = fps
        stepped = [s for s in solvers.values() if s.substeps > 0]
        self.timed = [s for s in solvers.values() if s.substeps == 0]
        if not stepped:
            raise ValueError("no solver to step")
        self.sync_steps = sync_steps or min(s.substeps for s in stepped)
        self.stepped = stepped
        for s in stepped:
            if s.substeps % self.sync_steps:
                raise ValueError(
                    f"solver {s.name!r}: substeps ({s.substeps}) must be a multiple of sync_steps ({self.sync_steps})"
                )
        self.frame = 0
        self.time = 0.0

    @property
    def frame_dt(self) -> float:
        return 1.0 / self.fps

    def frame_splits(self) -> int:
        """How many times each frame's substeps are repeated so no solver steps past its stable limit.

        1 at normal frame rates; more when the frame is long (low fps) or a solver needs
        small steps (fine fluid spacing)."""
        k = 1
        for s in self.solvers.values():
            max_dt = getattr(s, "max_dt", None)
            if max_dt:
                k = max(k, math.ceil(self.frame_dt / s.substeps / max_dt - 1e-9))
        return k

    def step_frame(self) -> None:
        syncs = self.sync_steps * self.frame_splits()
        sync_dt = self.frame_dt / syncs
        for _ in range(syncs):
            for s in self.timed:
                s.advance_to(self.time)
            self.coupler.push_colliders()
            for s in self.stepped:
                n = s.substeps // self.sync_steps
                dt = sync_dt / n
                for _ in range(n):
                    s.step(dt)
            self.coupler.pull_forces()
            self.time += sync_dt
        self.frame += 1

    def reset(self) -> None:
        for s in self.solvers.values():
            s.reset()
        self.frame = 0
        self.time = 0.0
