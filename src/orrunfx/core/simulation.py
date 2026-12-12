# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds solvers from a Scene, wires the coupler and runs the clock."""

from __future__ import annotations

import numpy as np
import warp as wp

from ..coupling.coupler import Coupler, CouplingRule
from . import determinism
from ..coupling.scheduler import Scheduler
from ..scene.scene import AnimatedBox, Scene


def default_device(requested: str | None = None) -> str:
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
    host = 0
    for a in arrays:
        if a is None or a.size == 0:
            continue
        if isinstance(a, np.ndarray):  # solvers that keep their state on the host (ZOZO)
            host += int(np.count_nonzero(~np.isfinite(a)))
            continue
        flat = a.view(dtype=float).flatten()
        wp.launch(_count_bad, flat.size, [flat, bad], device=device)
    return int(bad.numpy()[0]) + host


def resolve_cloth_backend(scene: Scene, requested: str | None = None) -> str:
    """The cloth backend to use: the request, else the scene's setting; "auto" picks ZOZO where it fits."""
    backend = requested or scene.settings.cloth_backend
    if backend != "auto":
        return backend
    from ..solvers.cloth_zozo import available

    if any(r["target"] == "cloth" and r.get("mode") == "field" for r in scene.coupling):
        return "vbd"  # gas and wind blowing on cloth: the VBD backend samples them (ZOZO does not yet)
    sources = {r["source"] for r in scene.coupling if r["target"] == "cloth"}
    two_way = any(o.solver in sources and not isinstance(o, AnimatedBox) for o in scene.colliders())
    return "zozo" if available()[0] and not two_way else "vbd"


TINY_BOX = 0.01  # half extent [m] below which rigid boxes keep the full substep count


class Simulation:
    def __init__(
        self,
        scene: Scene,
        substeps: int = 48,
        sync_steps: int | None = None,
        rigid_substeps: int | None = 24,
        cloth_substeps: int = 48,
        cloth_backend: str | None = None,
    ):
        from ..solvers.rigid_newton import NewtonRigidSolver
        from ..solvers.sph_fluid import SPHFluidSolver

        self.scene = scene
        self.device = default_device(scene.settings.device)
        solvers = {}
        if scene.animated_boxes:
            from ..solvers.animated import AnimatedSolver

            solvers["anim"] = AnimatedSolver()
        if scene.rigid_boxes or scene.breakables:
            # XPBD rigid bodies stay stable at half the fluid's substeps (gate results within 1 cm, see
            # docs/PERFORMANCE.md) and the rigid solver is most of a frame's kernel launches.
            rs = rigid_substeps or substeps
            if scene.rigid_boxes and min(min(b.half_extents) for b in scene.rigid_boxes) < TINY_BOX:
                # boxes under ~2 cm need the fluid's full step and handover rate, or lagged contact
                # forces can spin them up (found by the extreme-settings test)
                rs = max(rs, substeps)
            solvers["rigid"] = NewtonRigidSolver(substeps=rs)
        if scene.fluids:
            solvers["fluid"] = SPHFluidSolver(substeps=substeps)
        if scene.garments or scene.straps or scene.hardware:
            from ..solvers.cloth_vbd import ClothSolver

            cloth_backend = resolve_cloth_backend(scene, cloth_backend)
            if cloth_backend == "zozo":
                from ..solvers.cloth_zozo import ZozoClothSolver

                solvers["cloth"] = ZozoClothSolver(substeps=cloth_substeps)
            else:
                solvers["cloth"] = ClothSolver(substeps=cloth_substeps, backend=cloth_backend)
        if getattr(scene, "characters", None):
            from ..solvers.character import CharacterSolver

            solvers["character"] = CharacterSolver()
        if getattr(scene, "metal_sheets", None):
            from ..solvers.metal_shell import MetalSheetSolver

            solvers["metal"] = MetalSheetSolver()
        if scene.gas_domains:
            from ..solvers.gas import GasDomainSolver

            gas = GasDomainSolver()
            # called once per coupling handover; it takes only the steps its speed needs (see solvers/gas.py)
            gas.substeps = min((s.substeps for s in solvers.values() if s.substeps > 0), default=1)
            solvers["gas"] = gas
        determinism.use(scene.settings.repeatable)  # after the solver modules are imported, before they build
        for s in solvers.values():
            s.build(scene, self.device)
        rules = [CouplingRule.from_dict(r) for r in scene.coupling if r["source"] in solvers and r["target"] in solvers]
        if "metal" in solvers and not any(r.target == "metal" for r in rules):
            # metal sheets are hit by whatever moves unless the scene says otherwise
            for src, mode in (("rigid", "lagged"), ("anim", "one_way")):
                if src in solvers:
                    rules.append(CouplingRule.from_dict({"source": src, "target": "metal", "mode": mode}))
        self.solvers = solvers
        self.coupler = Coupler(solvers, rules)
        # Frame graphs replay a recorded frame in one launch. Repeatable CUDA runs read counts back to the
        # host after every atomic launch, which a graph cannot hold, so those step directly.
        graphs = not (self.device.startswith("cuda") and scene.settings.repeatable)
        self.scheduler = Scheduler(solvers, self.coupler, scene.settings.fps, sync_steps, graphs=graphs)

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

    def close(self) -> None:
        """Release solver resources held outside Python (e.g. a ZOZO solver process)."""
        for s in self.solvers.values():
            if hasattr(s, "close"):
                s.close()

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
        out = {"frame": self.frame, "time": self.time, "device": self.device, "frame_graph": self.scheduler.graphs}
        for name, s in self.solvers.items():
            out[name] = s.stats()
        return out
