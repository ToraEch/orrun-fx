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


class Simulation:
    def __init__(
        self,
        scene: Scene,
        substeps: int = 48,
        sync_steps: int | None = None,
        cloth_substeps: int = 48,
        cloth_backend: str = "vbd",
    ):
        from ..solvers.rigid_newton import NewtonRigidSolver
        from ..solvers.sph_fluid import SPHFluidSolver

        self.scene = scene
        self.device = default_device(scene.settings.device)
        solvers = {}
        if scene.animated_boxes:
            from ..solvers.animated import AnimatedSolver

            solvers["anim"] = AnimatedSolver()
        if scene.rigid_boxes:
            solvers["rigid"] = NewtonRigidSolver(substeps=substeps)
        if scene.fluids:
            solvers["fluid"] = SPHFluidSolver(substeps=substeps)
        if scene.garments or scene.straps or scene.hardware:
            from ..solvers.cloth_vbd import ClothSolver

            solvers["cloth"] = ClothSolver(substeps=cloth_substeps, backend=cloth_backend)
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

    def stats(self) -> dict:
        out = {"frame": self.frame, "time": self.time, "device": self.device}
        for name, s in self.solvers.items():
            out[name] = s.stats()
        return out
