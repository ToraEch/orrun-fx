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

# Bit-exact re-runs on GPU: float atomics (the per-body reaction sums) are
# reduced in a fixed order. Set per module, because module options are fixed
# when the module is imported, before any global config change could apply.
wp.set_module_options({"deterministic": wp.DeterministicMode.RUN_TO_RUN})

WALL = 0.1  # half-thickness of the static tank walls [m]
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
        boxes = [o for o in scene.rigid_boxes if o.solver == self.name]
        self.names = [o.name for o in boxes]
        for o in boxes:
            body = b.add_body(xform=wp.transform(o.position, wp.quat_identity()), label=o.name)
            cfg = newton.ModelBuilder.ShapeConfig(density=o.density, mu=0.5)
            b.add_shape_box(body, hx=o.half_extents[0], hy=o.half_extents[1], hz=o.half_extents[2], cfg=cfg)
        self.model = b.finalize(device=device)
        self.solver = newton.solvers.SolverXPBD(
            self.model, iterations=self.iterations, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        self.pipeline = newton.CollisionPipeline(self.model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        self.contacts = self.pipeline.contacts()
        self.control = self.model.control()
        n = self.model.body_count
        self._half = wp.array([o.half_extents for o in boxes], dtype=wp.vec3, device=device)
        self._body_idx = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=device)
        self._wrench = wp.zeros(n, dtype=wp.spatial_vector, device=device)
        self._gravity = wp.vec3(*scene.settings.gravity)
        # substep limit for fps far below 24 (contacts need small steps); see Scheduler
        self.max_dt = 1.0 / (24.0 * 48.0)
        self._init_vel = [o.velocity for o in boxes]
        self.reset()

    def _add_tank(self, b, scene: Scene) -> None:
        if scene.tank is None:
            b.add_ground_plane()
            return
        lo, hi = np.array(scene.tank.lo), np.array(scene.tank.hi)
        c, h = (lo + hi) / 2, (hi - lo) / 2
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        walls = [
            ((c[0], c[1], lo[2] - WALL), (h[0] + 2 * WALL, h[1] + 2 * WALL, WALL)),  # floor
            ((lo[0] - WALL, c[1], c[2]), (WALL, h[1] + 2 * WALL, h[2])),
            ((hi[0] + WALL, c[1], c[2]), (WALL, h[1] + 2 * WALL, h[2])),
            ((c[0], lo[1] - WALL, c[2]), (h[0], WALL, h[2])),
            ((c[0], hi[1] + WALL, c[2]), (h[0], WALL, h[2])),
        ]
        for pos, he in walls:
            b.add_shape_box(-1, xform=wp.transform(pos, wp.quat_identity()), hx=he[0], hy=he[1], hz=he[2], cfg=cfg)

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
