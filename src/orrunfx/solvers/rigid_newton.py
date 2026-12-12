# SPDX-License-Identifier: GPL-3.0-or-later
"""Rigid bodies through Newton (XPBD solver, Newton's collision pipeline).

Implements ColliderProvider (its boxes) and ForceReceiver (fluid reactions).

Breakable solids (destruction) are broken into pieces before the shot; each piece is a body with a
convex-hull collision shape, and touching pieces are held by breakable glue (destruction/glue.py),
solved after every rigid step. Bodies are ordered: rigid boxes first, then the pieces of each
breakable in turn, so box indices never change when breakables are added.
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


BREAKABLE_ITERATIONS = 32


def D_floor(scene: Scene) -> float:
    from ..destruction.build import floor_height

    return floor_height(scene)


INTERLEAVE = True


class _GluedXPBD(newton.solvers.SolverXPBD):
    """Newton's XPBD with our glue bonds swept inside its iterations, after each pass of contact (and joint)
    corrections. Solved only after the step, glue let a heavy body push a small glued piece out of the way
    every substep (the contact saw only the piece's own mass) and a slug went through a glass pane unbroken."""

    glue = None

    def _apply_body_deltas(self, model, state_in, state_out, body_deltas, dt, rigid_contact_inv_weight=None):
        q, qd = super()._apply_body_deltas(model, state_in, state_out, body_deltas, dt, rigid_contact_inv_weight)
        if self.glue is not None:
            self.glue.sweep(model, q, qd, dt)
        return q, qd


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
        half = [list(o.half_extents) for o in boxes]
        init_vel = [o.velocity for o in boxes]
        bonds = self._add_breakables(b, scene, half, init_vel)
        bonds += self._add_joints(scene, boxes, len(bonds))
        self.model = b.finalize(device=device)
        # XPBD averages contact corrections per body (Jacobi), which hands energy and momentum to small pieces
        # pressed between a heavy body and glued neighbours; a wall breaking under a ram gained 30 % energy at 8
        # iterations and none at 32 (docs/DESTRUCTION.md "Energy"). Scenes without breakables keep the default.
        iters = max(self.iterations, BREAKABLE_ITERATIONS) if bonds or self.breakables else self.iterations
        self.solver = _GluedXPBD(self.model, iterations=iters, deterministic=determinism.mode())
        self.pipeline = newton.CollisionPipeline(self.model, deterministic=determinism.mode())
        self.contacts = self.pipeline.contacts()
        self.control = self.model.control()
        n = self.model.body_count
        self._half = wp.array(np.array(half, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)
        self._planes, self._plane_range = (None, None)
        if self.breakables:  # pieces are not boxes: hand coupled solvers their real (convex) shapes
            self._planes, self._plane_range = self._collider_planes(half, device)
        self._body_idx = wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=device)
        self._wrench = wp.zeros(n, dtype=wp.spatial_vector, device=device)
        self._gravity = wp.vec3(*scene.settings.gravity)
        # substep limit for fps far below 24 (contacts need small steps); see Scheduler
        # the longest stable step: the default 24 substeps at 24 fps (lower frame rates take more steps)
        self.max_dt = 1.0 / (24.0 * 24.0)
        self._init_vel = init_vel
        self.glue = None
        if bonds:
            from ..destruction.glue import GlueNetwork

            self.glue = GlueNetwork(bonds, self.model.body_q.numpy(), device, iterations=self.glue_iterations,
                                    inv_mass=self.model.body_inv_mass.numpy(), dt=self.max_dt)
            self.solver.glue = self.glue if INTERLEAVE else None
        self.debris = self._make_debris(scene, len(bonds), device)
        self.reset()

    glue_iterations = 8

    def _collider_planes(self, half: list, device: str):
        from ..coupling.interfaces import box_planes, hull_planes

        shapes = [box_planes(h) for h in half[: len(half) - sum(len(bb.fracture.pieces) for bb in self.breakables)]]
        for bb in self.breakables:
            shapes += [hull_planes(p.hull_vertices) for p in bb.fracture.pieces]
        flat = [pl for sh in shapes for pl in sh]
        starts = np.cumsum([0] + [len(sh) for sh in shapes[:-1]])
        rng = np.stack([starts, [len(sh) for sh in shapes]], axis=1).astype(np.int32)
        return (wp.array(np.asarray(flat, np.float32).reshape(-1, 4), dtype=wp.vec4, device=device),
                wp.array(rng, dtype=wp.vec2i, device=device))

    def _add_breakables(self, b, scene: Scene, half: list, init_vel: list) -> list:
        """Pieces of every breakable as convex-hull bodies; returns the glue bonds between them."""
        from ..destruction import build as D

        self.breakables: list = []
        bonds: list = []
        floor = D.floor_height(scene)
        for br in [x for x in scene.breakables if x.solver == self.name]:
            fr = D.break_up(br)
            mat = D.material_of(br)
            first = b.body_count
            cfg = newton.ModelBuilder.ShapeConfig(density=mat.density, mu=mat.friction, restitution=mat.restitution)
            for p in fr.pieces:
                body = b.add_body(xform=wp.transform(tuple(p.centre), wp.quat_identity()), label=f"{br.name}/{p.index}")
                mesh = newton.Mesh(p.hull_vertices.astype(np.float32), p.hull_faces.astype(np.int32).flatten(),
                                   compute_inertia=True)
                b.add_shape_convex_hull(body, mesh=mesh, cfg=cfg)
                half.append(list(0.5 * np.ptp(p.hull_vertices, axis=0)))
                init_vel.append(tuple(br.velocity))
            new = D.bonds_for(br, fr, first, floor)
            self.breakables.append(D.BuiltBreakable(br.name, first, fr, mat, range(len(bonds), len(bonds) + len(new))))
            bonds += new
        return bonds

    def _add_joints(self, scene: Scene, boxes: list, first_bond: int) -> list:
        """Bonds of the scene's joints (constraint networks) between this solver's bodies."""
        self.joints: dict[str, range] = {}
        if not getattr(scene, "joints", None):
            return []
        from ..destruction import build as D
        from ..destruction import joints as J

        parts = {o.name: [J.box_part(i, o.position, o.half_extents)] for i, o in enumerate(boxes)
                 if o in scene.rigid_boxes}
        for built in self.breakables:
            parts[built.name] = [J.hull_part(built.first_body + p.index, p.hull_vertices + p.centre)
                                 for p in built.fracture.pieces]
        bonds, ranges = J.network_bonds(scene.joints, parts, D.floor_height(scene))
        self.joints = {k: range(r.start + first_bond, r.stop + first_bond) for k, r in ranges.items()}
        return bonds

    def _make_debris(self, scene: Scene, n_bonds: int, device: str):
        """Debris chunks and dust thrown out where a breakable's glue breaks (none for joints)."""
        if not n_bonds or not any(bb for bb in self.breakables):
            return None
        from ..destruction.debris import CHUNKS_PER_BREAK, DUST_PER_BREAK, Debris, dust_share

        chunks = np.zeros(n_bonds, np.int32)
        dust = np.zeros(n_bonds, np.int32)
        size = np.zeros(n_bonds, np.float32)
        by_name = {br.name: br for br in scene.breakables}
        for bb in self.breakables:
            br = by_name[bb.name]
            piece = (bb.fracture.volume / max(len(bb.fracture.pieces), 1)) ** (1 / 3)
            r = slice(bb.bonds.start, bb.bonds.stop)
            chunks[r] = int(round(CHUNKS_PER_BREAK * br.debris))
            dust[r] = int(round(DUST_PER_BREAK * dust_share(bb.material.name) * br.dust))
            size[r] = 0.08 * piece
        if not chunks.any() and not dust.any():
            return None
        return Debris(chunks, dust, size, device, D_floor(scene), scene.settings.gravity)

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
        if self.glue is not None:
            self.glue.reset()
        if getattr(self, "debris", None) is not None:
            self.debris.reset()

    def step(self, dt: float) -> None:
        if self.model.body_count:
            wp.launch(_copy_wrench, self.model.body_count, [self._wrench, self.state_0.body_f], device=self.device)
        self.pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
        if self.glue is not None:
            self.glue.solve(self.model, self.state_1, dt)
            if self.debris is not None:
                self.debris.step(self.glue, self.model, self.state_1, dt)
        self.state_0, self.state_1 = self.state_1, self.state_0
        if self.model.body_count:
            wp.launch(_limit_spin, self.model.body_count, [self.state_0.body_qd, MAX_SPIN], device=self.device)

    def graph_safe(self) -> bool:
        """A captured frame replays on fixed buffers, so it must end with state_0 where it began:
        an even number of steps (each step swaps the two states)."""
        return self.substeps % 2 == 0

    def stats(self) -> dict:
        q = self.state_0.body_q.numpy()
        out = {
            "bodies": {n: {"position": q[i, :3].tolist(), "rotation": q[i, 3:].tolist()} for i, n in enumerate(self.names)}
        }
        if self.breakables:
            broken = self.glue.broken_mask() if self.glue is not None else np.zeros(0, bool)
            out["breakables"] = {}
            for bb in self.breakables:
                n = len(bb.fracture.pieces)
                mine = broken[bb.bonds.start:bb.bonds.stop] if len(broken) else broken
                cen = q[bb.first_body:bb.first_body + n, :3]
                out["breakables"][bb.name] = {
                    "pieces": n, "bonds": len(bb.bonds), "broken": int(mine.sum()),
                    "centre": cen.mean(axis=0).tolist(), "lowest": float(cen[:, 2].min()),
                }
        if getattr(self, "debris", None) is not None:
            out["debris"] = self.debris.counts()
        if getattr(self, "joints", None):
            broken = self.glue.broken_mask()
            out["joints"] = {k: {"bonds": len(r), "broken": int(broken[r.start:r.stop].sum())}
                             for k, r in self.joints.items()}
        return out

    def joint_points(self) -> np.ndarray:
        """World positions (M, 3) of the joint bonds that still hold (for the viewport's joint markers)."""
        if not getattr(self, "joints", None):
            return np.zeros((0, 3))
        idx = np.concatenate([np.arange(r.start, r.stop) for r in self.joints.values()]).astype(int)
        idx = idx[~self.glue.broken_mask()[idx]]
        if not len(idx):
            return np.zeros((0, 3))
        q = self.state_0.body_q.numpy()
        a = self.glue.body_a.numpy()[idx]
        loc = self.glue.anchor_a.numpy()[idx].astype(float)
        out = loc.copy()
        moving = a >= 0
        if moving.any():
            xf = q[a[moving]]
            v, w = xf[:, 3:6], xf[:, 6:7]  # rotate the anchors by each body's quaternion (x, y, z, w)
            p = loc[moving]
            t = 2.0 * np.cross(v, p)
            out[moving] = xf[:, :3] + p + w * t + np.cross(v, t)
        return out

    def joint_forces(self, name: str) -> np.ndarray:
        """Per bond of a joint, last substep: (tension N, shear N, torque N m); broken bonds read 0."""
        r = self.joints[name]
        f = self.glue.forces()[r.start:r.stop]
        return np.where(self.glue.broken_mask()[r.start:r.stop, None], 0.0, f)

    def piece_transforms(self, name: str) -> np.ndarray:
        """World transforms (x, y, z, qx, qy, qz, qw) of a breakable's pieces, in piece order."""
        for bb in self.breakables:
            if bb.name == name:
                return self.state_0.body_q.numpy()[bb.first_body:bb.first_body + len(bb.fracture.pieces)]
        raise KeyError(name)

    # -- coupling ------------------------------------------------------------
    def colliders(self) -> BoxColliders | None:
        n = self.model.body_count
        if n == 0:
            return None
        return BoxColliders(n, self.state_0.body_q, self._half, self.state_0.body_qd, self._body_idx,
                            self.model.body_mass, self._planes, self._plane_range)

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
