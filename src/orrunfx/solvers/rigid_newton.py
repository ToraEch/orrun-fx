# SPDX-License-Identifier: GPL-3.0-or-later
"""Rigid bodies through Newton (XPBD solver, Newton's collision pipeline).

Implements ColliderProvider (its boxes) and ForceReceiver (fluid reactions).
"""

from __future__ import annotations

import newton
import numpy as np
import warp as wp

from ..coupling.interfaces import BoxColliders, ForceBatch
from ..scene.scene import Scene
from .statics import WALL, add_static_colliders  # noqa: F401  (WALL re-exported)

# Fast or bit-exact re-runs on GPU is chosen per scene; core/determinism.py sets this module's option.
from ..core import determinism  # noqa: E402



@wp.kernel
def _write_wrench(force: wp.array[wp.vec3], torque: wp.array[wp.vec3], out: wp.array[wp.spatial_vector]):
    i = wp.tid()
    out[i] = wp.spatial_vector(force[i], torque[i])


@wp.kernel
def _copy_wrench(src: wp.array[wp.spatial_vector], dst: wp.array[wp.spatial_vector]):
    i = wp.tid()
    dst[i] = src[i]


class NewtonRigidSolver:
    def __init__(self, name: str = "rigid", substeps: int = 48, iterations: int = 8):
        self.name = name
        self.substeps = substeps
        self.iterations = iterations
        self.model = None

    # -- SolverAdapter -----------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=wp.vec3(*scene.settings.gravity))
        self._add_tank(b, scene)
        boxes = [o for o in scene.colliders() if o.solver == self.name]
        self.names = [o.name for o in boxes]
        for o in boxes:
            body = b.add_body(xform=wp.transform(o.position, wp.quat_identity()), label=o.name)
            cfg = newton.ModelBuilder.ShapeConfig(density=o.density, mu=0.5)
            b.add_shape_box(body, hx=o.half_extents[0], hy=o.half_extents[1], hz=o.half_extents[2], cfg=cfg)
        self.model = b.finalize(device=device)
        self.solver = newton.solvers.SolverXPBD(
            self.model, iterations=self.iterations, deterministic=determinism.mode()
        )
        self.pipeline = newton.CollisionPipeline(self.model, deterministic=determinism.mode())
        self.contacts = self.pipeline.contacts()
        self.control = self.model.control()
        n = self.model.body_count
        self._half = wp.array([o.half_extents for o in boxes], dtype=wp.vec3, device=device)
        self._body_idx = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=device)
        self._wrench = wp.zeros(n, dtype=wp.spatial_vector, device=device)
        self._init_vel = [o.velocity for o in boxes]
        self.reset()

    def _add_tank(self, b, scene: Scene) -> None:
        add_static_colliders(b, scene, mu=0.5)

    def reset(self) -> None:
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        if self.model.body_count:
            qd = self.state_0.body_qd.numpy()
            qd[:, :3] = np.array(self._init_vel, dtype=np.float32)
            self.state_0.body_qd.assign(qd)
        self._wrench.zero_()

    def step(self, dt: float) -> None:
        if self.model.body_count:
            wp.launch(_copy_wrench, self.model.body_count, [self._wrench, self.state_0.body_f], device=self.device)
        self.pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
        self.state_0, self.state_1 = self.state_1, self.state_0

    def graph_safe(self) -> bool:
        """A captured frame replays on fixed buffers, so it must end with state_0 where it began:
        an even number of steps (each step swaps the two states)."""
        return self.substeps % 2 == 0

    def stats(self) -> dict:
        q = self.state_0.body_q.numpy()
        return {
            "bodies": {n: {"position": q[i, :3].tolist(), "rotation": q[i, 3:].tolist()} for i, n in enumerate(self.names)}
        }

    # -- coupling ------------------------------------------------------------
    def colliders(self) -> BoxColliders | None:
        n = self.model.body_count
        if n == 0:
            return None
        return BoxColliders(n, self.state_0.body_q, self._half, self.state_0.body_qd, self._body_idx)

    def apply_forces(self, batch: ForceBatch) -> None:
        wp.launch(_write_wrench, self.model.body_count, [batch.force, batch.torque, self._wrench], device=self.device)

    # -- data out ---------------------------------------------------------------
    def body_transforms(self) -> np.ndarray:
        return self.state_0.body_q.numpy()
