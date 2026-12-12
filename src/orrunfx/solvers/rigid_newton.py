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

# Spin limit [rad/s] (~80 turns a second). Deeply overlapping light or thin boxes can make
# XPBD spin a body up until it turns NaN; real objects never spin this fast in a shot.
MAX_SPIN = 500.0


@wp.kernel
def _write_wrench(force: wp.array[wp.vec3], torque: wp.array[wp.vec3], out: wp.array[wp.spatial_vector]):
    i = wp.tid()
    out[i] = wp.spatial_vector(force[i], torque[i])


@wp.kernel
def _stabilized_wrench(
    force: wp.array[wp.vec3], torque: wp.array[wp.vec3], added: wp.array[float], mass: wp.array[float],
    g: wp.vec3, out: wp.array[wp.spatial_vector],
):
    # Lagged fluid forces on a body much lighter than the fluid it displaces overshoot and
    # blow up (the added-mass instability). Give the wetted body the inertia of the fluid it
    # drags along, m_a, for fluid forces and gravity:
    #   (m + m_a) a = F + m g
    #   (I + I_a) alpha = tau
    # Every equilibrium (a = 0) is unchanged and a dry body (m_a = 0) falls exactly as before.
    i = wp.tid()
    m = mass[i]
    ma = added[i]
    if m <= 0.0 or ma <= 0.0:
        out[i] = wp.spatial_vector(force[i], torque[i])
        return
    w = m / (m + ma)
    f = w * force[i] - (1.0 - w) * m * g
    # rotation: the dragged fluid adds inertia in the same ratio (I_a / I ~ m_a / m)
    out[i] = wp.spatial_vector(f, w * torque[i])


@wp.kernel
def _limit_spin(qd: wp.array[wp.spatial_vector], max_spin: float):
    i = wp.tid()
    v = wp.spatial_top(qd[i])
    w = wp.spatial_bottom(qd[i])
    s = wp.length(w)
    if s > max_spin:
        qd[i] = wp.spatial_vector(v, w * (max_spin / s))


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
        index = {o.name: i for i, o in enumerate(boxes)}
        for o in boxes:
            weld = getattr(o, "weld", "")
            if weld and (weld not in index or getattr(boxes[index[weld]], "weld", "")):
                raise ValueError(f"rigid box {o.name!r} is welded to {weld!r}, which is not a free rigid box")
            body = b.add_link(xform=wp.transform(o.position, wp.quat_identity()), label=o.name)
            cfg = newton.ModelBuilder.ShapeConfig(density=o.density, mu=0.5)
            b.add_shape_box(body, hx=o.half_extents[0], hy=o.half_extents[1], hz=o.half_extents[2], cfg=cfg)
        # each free box floats on a free joint; a box welded to it hangs on a fixed joint in the same articulation
        for k, o in enumerate(boxes):
            if getattr(o, "weld", ""):
                continue
            joints = [b.add_joint_free(child=k, label=f"{o.name}_free_joint")]
            for c in boxes:
                if getattr(c, "weld", "") == o.name:
                    rel = wp.vec3(*(np.array(c.position, float) - np.array(o.position, float)))
                    joints.append(b.add_joint_fixed(k, index[c.name], parent_xform=wp.transform(rel, wp.quat_identity()),
                                                    child_xform=wp.transform_identity(), collision_filter_parent=True,
                                                    label=f"{c.name}_weld"))  # fmt: skip
            b.add_articulation(joints, label=f"{o.name}_articulation")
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
        self._gravity = wp.vec3(*scene.settings.gravity)
        # substep limit for fps far below 24 (contacts need small steps); see Scheduler
        # the longest stable step: the default 24 substeps at 24 fps (lower frame rates take more steps)
        self.max_dt = 1.0 / (24.0 * 24.0)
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
        if self.model.body_count:
            wp.launch(_limit_spin, self.model.body_count, [self.state_0.body_qd, MAX_SPIN], device=self.device)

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
        return BoxColliders(n, self.state_0.body_q, self._half, self.state_0.body_qd, self._body_idx,
                            self.model.body_mass)

    def apply_forces(self, batch: ForceBatch) -> None:
        n = self.model.body_count
        if batch.added_mass is None:
            wp.launch(_write_wrench, n, [batch.force, batch.torque, self._wrench], device=self.device)
        else:
            wp.launch(_stabilized_wrench, n, [batch.force, batch.torque, batch.added_mass, self.model.body_mass,
                                              self._gravity, self._wrench], device=self.device)

    # -- data out ---------------------------------------------------------------
    def state_arrays(self) -> list:
        return [self.state_0.body_q, self.state_0.body_qd] if self.model.body_count else []

    def body_transforms(self) -> np.ndarray:
        return self.state_0.body_q.numpy()
