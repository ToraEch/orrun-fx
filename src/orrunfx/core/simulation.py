# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds solvers from a Scene, wires the coupler and runs the clock."""

from __future__ import annotations

import warp as wp

from ..coupling.coupler import Coupler, CouplingRule
from ..coupling.scheduler import Scheduler
from ..scene.scene import Scene


def default_device(requested: str | None = None) -> str:
    # Film shots must re-run identically: make atomics reproducible run to run.
    wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN
    wp.init()
    if requested:
        return requested
    return "cuda:0" if wp.is_cuda_available() else "cpu"


@wp.kernel
def _count_bad(x: wp.array[float], bad: wp.array[wp.int32]):
    i = wp.tid()
    if not wp.isfinite(x[i]):
        wp.atomic_add(bad, 0, 1)


def nonfinite_count(arrays, device) -> int:
    """How many NaN/inf numbers the Warp arrays hold, counted on the device (one int copied back)."""
    bad = wp.zeros(1, dtype=wp.int32, device=device)
    for a in arrays:
        if a is None or a.size == 0:
            continue
        flat = a.view(dtype=float).flatten()
        wp.launch(_count_bad, flat.size, [flat, bad], device=device)
    return int(bad.numpy()[0])


class Simulation:
    def __init__(self, scene: Scene, substeps: int = 48, sync_steps: int | None = None):
        from ..solvers.rigid_newton import NewtonRigidSolver
        from ..solvers.sph_fluid import SPHFluidSolver

        self.scene = scene
        self.device = default_device(scene.settings.device)
        solvers = {}
        if scene.rigid_boxes:
            solvers["rigid"] = NewtonRigidSolver(substeps=substeps)
        if scene.fluids:
            solvers["fluid"] = SPHFluidSolver(substeps=substeps)
        for s in solvers.values():
            s.build(scene, self.device)
        rules = [CouplingRule.from_dict(r) for r in scene.coupling if r["source"] in solvers and r["target"] in solvers]
        self.solvers = solvers
        self.coupler = Coupler(solvers, rules)
        self.scheduler = Scheduler(solvers, self.coupler, scene.settings.fps, sync_steps)

    @property
    def frame(self) -> int:
        return self.scheduler.frame

    @property
    def time(self) -> float:
        return self.scheduler.time

    def step(self, frames: int = 1) -> None:
        with wp.ScopedDevice(self.device):
            for _ in range(frames):
                self.scheduler.step_frame()

    def reset(self) -> None:
        self.scheduler.reset()

    def unstable_solvers(self) -> list[str]:
        """Solvers whose state holds NaN or inf (cheap: counted on the device)."""
        out = []
        for name, s in self.solvers.items():
            arrays = s.state_arrays() if hasattr(s, "state_arrays") else []
            if arrays and nonfinite_count(arrays, self.device):
                out.append(name)
        return out

    def stats(self) -> dict:
        out = {"frame": self.frame, "time": self.time, "device": self.device}
        for name, s in self.solvers.items():
            out[name] = s.stats()
        return out
