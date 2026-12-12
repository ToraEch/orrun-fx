# SPDX-License-Identifier: GPL-3.0-or-later
"""Breakable constraints between rigid pieces (glue, welds, bolts, hinges), solved in Warp.

Each constraint ties a point on body ``a`` to a point on body ``b`` (``b = -1``: the world) and,
for glue, also their relative rotation. It is solved as an XPBD constraint (Müller et al. 2020,
"Detailed rigid body simulation with extended position based dynamics") right after the rigid
solver's own step, with Gauss-Seidel sweeps over colour groups (constraints in one colour share no
body, so a colour is one kernel launch with no races and the result is the same on every run).

Because XPBD accumulates the constraint's Lagrange multiplier, the force a constraint carries is
known exactly: ``F = lambda / dt^2``. A constraint breaks when that force pulls apart, crushes or
shears the bond beyond its strength, or when its torque bends it beyond its bending strength. Loads
spread through the network on their own, so cracks run: a hit breaks the bonds near it, the
neighbours take the load, and the break travels until the load drops below what the bonds hold.

Kinds:

* ``glue`` (also weld, bolt, nail): locks position and rotation.
* ``hinge``: locks position and the two directions perpendicular to ``axis``; free about the axis.
* ``ball``: locks position only (a cone-twist joint without limits).
* ``spring``: position held by a spring of ``stiffness`` N/m, rotation free (soft constraints).

Kinds other than glue arrive in the constraint-network phase; their solve is here already.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp

KIND_GLUE, KIND_HINGE, KIND_BALL, KIND_SPRING, KIND_SLIDER = 0, 1, 2, 3, 4
KINDS = {"glue": KIND_GLUE, "weld": KIND_GLUE, "bolt": KIND_GLUE, "nail": KIND_GLUE, "fixed": KIND_GLUE,
         "hinge": KIND_HINGE, "ball": KIND_BALL, "spring": KIND_SPRING, "slider": KIND_SLIDER}
UNBREAKABLE = 1.0e30


@dataclass
class Bond:
    """One constraint, in world coordinates at rest (built into device arrays by GlueNetwork)."""

    a: int
    b: int  # -1: the world
    point: np.ndarray  # world anchor at rest
    normal: np.ndarray  # unit, from a towards b (for tension and shear); any unit vector for joints
    tension: float = UNBREAKABLE  # N: pulled apart along the normal
    compression: float = UNBREAKABLE  # N: crushed along the normal
    shear: float = UNBREAKABLE  # N: slid across the normal
    torque: float = UNBREAKABLE  # N m: bent or twisted
    kind: int = KIND_GLUE
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))  # hinge axis (world, at rest)
    stiffness: float = 0.0  # N/m; 0 = rigid
    group: str = ""  # the object or network it belongs to (reports)
    # glue: the bond's real stiffness (E A / L). Bonds of one group are softened together just enough to
    # converge, so loads still split between them in proportion to their real stiffness (a big facet
    # carries more than a sliver; with rigid bonds the split would follow the solve order instead).
    material_stiffness: float = 0.0
    area: float = 0.0  # bonded area [m^2]: sets the bending stiffness, k * area / 6 (0: rigid in rotation)


@wp.func
def _quat_vec(q: wp.quat):
    return wp.vec3(q[0], q[1], q[2])


@wp.func
def _inv_inertia_world(q: wp.quat, inv_i: wp.mat33):
    r = wp.quat_to_matrix(q)
    return r * inv_i * wp.transpose(r)


@wp.kernel
def _solve_colour(
    ids: wp.array[wp.int32],
    kind: wp.array[wp.int32],
    body_a: wp.array[wp.int32],
    body_b: wp.array[wp.int32],
    anchor_a: wp.array[wp.vec3],  # in a's body frame (relative to the body origin); world point if a = -1
    anchor_b: wp.array[wp.vec3],
    rest_rot: wp.array[wp.quat],  # q_a^-1 q_b at rest
    axis_a: wp.array[wp.vec3],  # hinge axis in a's frame
    axis_b: wp.array[wp.vec3],
    compliance: wp.array[float],  # m/N
    compliance_ang: wp.array[float],  # 1/(N m)
    normal_a: wp.array[wp.vec3],
    tension: wp.array[float],
    compression: wp.array[float],
    shear: wp.array[float],
    torque: wp.array[float],
    broken: wp.array[wp.int32],
    lam_lin: wp.array[wp.vec3],
    lam_ang: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    dt: float,
):
    tid = wp.tid()
    c = ids[tid]
    if broken[c] != 0:
        return
    a = body_a[c]
    b = body_b[c]
    k = kind[c]

    # positions and frames (world = infinite mass, identity frame)
    xa = wp.transform_identity()
    xb = wp.transform_identity()
    wa = float(0.0)
    wb = float(0.0)
    ia = wp.mat33(0.0)
    ib = wp.mat33(0.0)
    ca = wp.vec3(0.0)
    cb = wp.vec3(0.0)
    if a >= 0:
        xa = body_q[a]
        wa = inv_mass[a]
        ia = _inv_inertia_world(wp.transform_get_rotation(xa), inv_inertia[a])
        ca = wp.transform_point(xa, body_com[a])
    if b >= 0:
        xb = body_q[b]
        wb = inv_mass[b]
        ib = _inv_inertia_world(wp.transform_get_rotation(xb), inv_inertia[b])
        cb = wp.transform_point(xb, body_com[b])
    qa = wp.transform_get_rotation(xa)
    qb = wp.transform_get_rotation(xb)

    # ---- angular part first (glue locks all three axes, hinge two) ----
    if k == 0 or k == 1 or k == 4:
        theta = wp.vec3(0.0)
        if k != 1:
            dq = qb * wp.quat_inverse(qa * rest_rot[c])
            if dq[3] < 0.0:
                dq = -dq
            theta = 2.0 * _quat_vec(dq)
        else:
            na = wp.quat_rotate(qa, axis_a[c])
            nb = wp.quat_rotate(qb, axis_b[c])
            theta = wp.cross(na, nb)
        ang = wp.length(theta)
        if ang > 1.0e-9:
            n = theta / ang
            w = wp.dot(n, ia * n) + wp.dot(n, ib * n)
            if w > 0.0:
                at = compliance_ang[c] / (dt * dt)
                dl = (-ang - at * wp.dot(lam_ang[c], n)) / (w + at)
                # a bond never pushes harder than it can hold: the impulse is capped at its strength (it breaks
                # in _check_breaks), so a failing bond does not fling its pieces with force it never had
                la = lam_ang[c] + dl * n
                cap = torque[c] * dt * dt
                lm = wp.length(la)
                if lm > cap:
                    la = la * (cap / lm)
                p = la - lam_ang[c]
                lam_ang[c] = la
                # rotate b back by -theta, a forward
                if b >= 0:
                    rb = ib * p
                    qb = wp.normalize(qb + 0.5 * wp.quat(rb[0], rb[1], rb[2], 0.0) * qb)
                if a >= 0:
                    ra = ia * p
                    qa = wp.normalize(qa - 0.5 * wp.quat(ra[0], ra[1], ra[2], 0.0) * qa)

    # ---- positional part (all kinds) ----
    pa = anchor_a[c]
    pb = anchor_b[c]
    if a >= 0:
        pa = wp.transform_get_translation(xa) + wp.quat_rotate(qa, anchor_a[c])
    if b >= 0:
        pb = wp.transform_get_translation(xb) + wp.quat_rotate(qb, anchor_b[c])
    d = pa - pb
    if k == 4:  # a slider is free along its axis
        ax = axis_a[c]
        if a >= 0:
            ax = wp.quat_rotate(qa, ax)
        d = d - wp.dot(d, ax) * ax
    dist = wp.length(d)
    if dist > 1.0e-12:
        n = d / dist
        ra = pa - ca
        rb = pb - cb
        rna = wp.cross(ra, n)
        rnb = wp.cross(rb, n)
        w = wa + wb + wp.dot(rna, ia * rna) + wp.dot(rnb, ib * rnb)
        if w > 0.0:
            at = compliance[c] / (dt * dt)
            dl = (-dist - at * wp.dot(lam_lin[c], n)) / (w + at)
            ll = lam_lin[c] + dl * n
            nb = normal_a[c]
            if a >= 0:
                nb = wp.quat_rotate(qa, nb)
            h = dt * dt
            ln = wp.clamp(wp.dot(ll, nb), -compression[c] * h, tension[c] * h)
            ls = ll - wp.dot(ll, nb) * nb
            lsm = wp.length(ls)
            if lsm > shear[c] * h:
                ls = ls * (shear[c] * h / lsm)
            ll = ln * nb + ls
            p = ll - lam_lin[c]
            lam_lin[c] = ll
            if a >= 0:
                dra = ia * wp.cross(ra, p)
                qa = wp.normalize(qa + 0.5 * wp.quat(dra[0], dra[1], dra[2], 0.0) * qa)
                xa = wp.transform(wp.transform_get_translation(xa) + p * wa, qa)
            if b >= 0:
                drb = ib * wp.cross(rb, p)
                qb = wp.normalize(qb - 0.5 * wp.quat(drb[0], drb[1], drb[2], 0.0) * qb)
                xb = wp.transform(wp.transform_get_translation(xb) - p * wb, qb)
    if a >= 0:
        body_q[a] = wp.transform(wp.transform_get_translation(xa), qa)
    if b >= 0:
        body_q[b] = wp.transform(wp.transform_get_translation(xb), qb)


@wp.kernel
def _check_breaks(
    body_a: wp.array[wp.int32],
    normal_a: wp.array[wp.vec3],  # bond normal in a's frame (world if a = -1)
    tension: wp.array[float],
    compression: wp.array[float],
    shear: wp.array[float],
    torque: wp.array[float],
    lam_lin: wp.array[wp.vec3],
    lam_ang: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    dt: float,
    step: wp.array[wp.int32],
    broken: wp.array[wp.int32],
    broke_step: wp.array[wp.int32],
    load: wp.array[float],  # share of strength used (max over the checks), for display
    force: wp.array[wp.vec3],  # (tension, shear, torque) in the last substep: N, N, N m
    peak_force: wp.array[float],
    events: wp.array[wp.vec4i],  # (bond, step, kind of failure, 0)
    event_count: wp.array[wp.int32],
):
    c = wp.tid()
    if broken[c] != 0:
        lam_lin[c] = wp.vec3(0.0)
        lam_ang[c] = wp.vec3(0.0)
        return
    inv = 1.0 / (dt * dt)
    # lam_lin is the impulse that moved a towards b: the bond's pull on a
    f = lam_lin[c] * inv
    t = wp.length(lam_ang[c]) * inv
    n = normal_a[c]
    a = body_a[c]
    if a >= 0:
        n = wp.quat_rotate(wp.transform_get_rotation(body_q[a]), n)
    fn = wp.dot(f, n)  # > 0: the pieces pull apart (tension)
    fs = wp.length(f - fn * n)
    use = wp.max(wp.max(fn / tension[c], -fn / compression[c]), wp.max(fs / shear[c], t / torque[c]))
    load[c] = use
    force[c] = wp.vec3(fn, fs, t)
    peak_force[c] = wp.max(peak_force[c], wp.length(f))
    lam_lin[c] = wp.vec3(0.0)
    lam_ang[c] = wp.vec3(0.0)
    if use > 0.999:  # the solve caps the impulse at the strength, so a failing bond sits at 1
        broken[c] = 1
        broke_step[c] = step[0]
        why = int(0)
        if fn / tension[c] >= use:
            why = 1
        elif -fn / compression[c] >= use:
            why = 2
        elif fs / shear[c] >= use:
            why = 3
        else:
            why = 4
        k = wp.atomic_add(event_count, 0, 1)
        if k < events.shape[0]:
            events[k] = wp.vec4i(c, step[0], why, 0)


@wp.kernel
def _fix_velocity(
    q_before: wp.array[wp.transform],
    q_after: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    qd: wp.array[wp.spatial_vector],
    touched: wp.array[wp.int32],
    inv_dt: float,
):
    i = wp.tid()
    if touched[i] == 0:
        return
    x0 = q_before[i]
    x1 = q_after[i]
    c0 = wp.transform_point(x0, body_com[i])
    c1 = wp.transform_point(x1, body_com[i])
    dq = wp.transform_get_rotation(x1) * wp.quat_inverse(wp.transform_get_rotation(x0))
    if dq[3] < 0.0:
        dq = -dq
    dw = 2.0 * _quat_vec(dq) * inv_dt
    v = wp.spatial_top(qd[i]) + (c1 - c0) * inv_dt
    w = wp.spatial_bottom(qd[i]) + dw
    qd[i] = wp.spatial_vector(v, w)


@wp.kernel
def _tick(step: wp.array[wp.int32]):
    step[0] = step[0] + 1


FAILURES = {1: "tension", 2: "compression", 3: "shear", 4: "torque"}


def colour_bonds(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """Greedy colouring: bonds in one colour share no body (the world is shared freely)."""
    colours: list[list[int]] = []
    used: list[set[int]] = []
    # most connected bodies first gives fewer colours
    deg: dict[int, int] = {}
    for x in (*a, *b):
        if x >= 0:
            deg[int(x)] = deg.get(int(x), 0) + 1
    order = sorted(range(len(a)), key=lambda k: -(deg.get(int(a[k]), 0) + deg.get(int(b[k]), 0)))
    for k in order:
        bodies = {int(x) for x in (a[k], b[k]) if x >= 0}
        for col, u in zip(colours, used):
            if not bodies & u:
                col.append(k)
                u |= bodies
                break
        else:
            colours.append([k])
            used.append(set(bodies))
    return [np.array(sorted(c), dtype=np.int32) for c in colours]


def _quat_np(q):
    return np.array(q, dtype=float)  # (x, y, z, w)


def _qmul(p, q):
    px, py, pz, pw = p
    qx, qy, qz, qw = q
    return np.array([pw * qx + px * qw + py * qz - pz * qy, pw * qy - px * qz + py * qw + pz * qx,
                     pw * qz + px * qy - py * qx + pz * qw, pw * qw - px * qx - py * qy - pz * qz])


def _qinv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _qrot(q, v):
    u = np.array(q[:3])
    w = q[3]
    return 2 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * np.asarray(v) + 2 * w * np.cross(u, v)


STIFFNESS_CAP = 30.0  # bonds may be this many times stiffer than their bodies' mass over dt^2


def solver_stiffness(bonds: list[Bond], inv_mass: np.ndarray, dt: float) -> np.ndarray:
    """Stiffness each bond is solved with [N/m]: its own ``stiffness`` if set, else its material
    stiffness, scaled down per group (and capped per bond) so that bonds stay within STIFFNESS_CAP times
    their bodies' mass over dt^2."""
    k = np.array([bd.stiffness if bd.stiffness > 0 else bd.material_stiffness for bd in bonds], dtype=float)
    groups: dict[str, list[int]] = {}
    for i, bd in enumerate(bonds):
        if bd.stiffness <= 0 and bd.material_stiffness > 0:
            groups.setdefault(bd.group, []).append(i)
    for idx in groups.values():
        cap = []
        for i in idx:
            bd = bonds[i]
            w = (inv_mass[bd.a] if bd.a >= 0 else 0.0) + (inv_mass[bd.b] if bd.b >= 0 else 0.0)
            cap.append(STIFFNESS_CAP / (max(w, 1e-12) * dt * dt))
        cap = np.array(cap)
        # one scale for the group keeps its loads split by real stiffness; it is set by the typical bond, not
        # the smallest piece (a few tiny shards round an impact made a whole pane as soft as a spring), and
        # each bond is still held to its own cap
        scale = min(1.0, float(np.percentile(cap / k[idx], 25)))
        k[idx] = np.minimum(k[idx] * scale, cap)
    return k


class GlueNetwork:
    """All breakable constraints of one rigid solver, on the device."""


    def __init__(self, bonds: list[Bond], body_q0: np.ndarray, device: str, iterations: int = 6,
                 max_events: int = 65536, inv_mass: np.ndarray | None = None, dt: float = 1.0 / 576.0):
        self.bonds = bonds
        self.device = device
        self.iterations = iterations
        n = len(bonds)
        self.count = n
        a = np.array([bd.a for bd in bonds], dtype=np.int32)
        b = np.array([bd.b for bd in bonds], dtype=np.int32)
        anchor_a, anchor_b, rest, axis_a, axis_b, normal_a = [], [], [], [], [], []
        for bd in bonds:
            qa = body_q0[bd.a, 3:] if bd.a >= 0 else np.array([0, 0, 0, 1.0])
            qb = body_q0[bd.b, 3:] if bd.b >= 0 else np.array([0, 0, 0, 1.0])
            pa = body_q0[bd.a, :3] if bd.a >= 0 else np.zeros(3)
            pb = body_q0[bd.b, :3] if bd.b >= 0 else np.zeros(3)
            anchor_a.append(_qrot(_qinv(qa), bd.point - pa) if bd.a >= 0 else bd.point)
            anchor_b.append(_qrot(_qinv(qb), bd.point - pb) if bd.b >= 0 else bd.point)
            rest.append(_qmul(_qinv(qa), qb))
            axis_a.append(_qrot(_qinv(qa), bd.axis))
            axis_b.append(_qrot(_qinv(qb), bd.axis))
            normal_a.append(_qrot(_qinv(qa), bd.normal) if bd.a >= 0 else bd.normal)

        def arr(x, dtype):
            return wp.array(np.asarray(x, dtype=np.float32 if dtype is not wp.int32 else np.int32), dtype=dtype,
                            device=device)

        self.kind = arr([bd.kind for bd in bonds], wp.int32)
        self.body_a = arr(a, wp.int32)
        self.body_b = arr(b, wp.int32)
        self.anchor_a = arr(anchor_a, wp.vec3)
        self.anchor_b = arr(anchor_b, wp.vec3)
        self.rest_rot = arr(rest, wp.quat)
        self.axis_a = arr(axis_a, wp.vec3)
        self.axis_b = arr(axis_b, wp.vec3)
        self.normal_a = arr(normal_a, wp.vec3)
        im = inv_mass if inv_mass is not None else np.ones(len(body_q0))
        self.stiffness = solver_stiffness(bonds, im, dt) if bonds else np.zeros(0)
        comp = [1.0 / k if k > 0 else 0.0 for k in self.stiffness]
        self.compliance = arr(comp, float)
        comp_ang = [6.0 / (k * bd.area) if k > 0 and bd.area > 0 else 0.0 for k, bd in zip(self.stiffness, bonds)]
        self.compliance_ang = arr(comp_ang, float)
        self.tension = arr([bd.tension for bd in bonds], float)
        self.compression = arr([bd.compression for bd in bonds], float)
        self.shear = arr([bd.shear for bd in bonds], float)
        self.torque = arr([bd.torque for bd in bonds], float)
        self.broken = wp.zeros(n, dtype=wp.int32, device=device)
        self.broke_step = wp.full(n, -1, dtype=wp.int32, device=device)
        self.load = wp.zeros(n, dtype=float, device=device)
        self.force = wp.zeros(n, dtype=wp.vec3, device=device)
        self.peak_force = wp.zeros(n, dtype=float, device=device)
        self.lam_lin = wp.zeros(n, dtype=wp.vec3, device=device)
        self.lam_ang = wp.zeros(n, dtype=wp.vec3, device=device)
        self.events = wp.zeros(max_events, dtype=wp.vec4i, device=device)
        self.event_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.colours = [wp.array(c, dtype=wp.int32, device=device) for c in colour_bonds(a, b)]
        self.step_index = wp.zeros(1, dtype=wp.int32, device=device)  # substeps so far (break times)
        touched = np.zeros(len(body_q0), dtype=np.int32)
        for x in (*a, *b):
            if x >= 0:
                touched[x] = 1
        self.touched = wp.array(touched, dtype=wp.int32, device=device)
        self._q_before = wp.zeros(len(body_q0), dtype=wp.transform, device=device)

    def reset(self) -> None:
        for x in (self.broken, self.load, self.force, self.peak_force, self.lam_lin, self.lam_ang, self.event_count,
                  self.step_index):
            x.zero_()
        self.broke_step.fill_(-1)

    def sweep(self, model, body_q, body_qd, dt: float) -> None:
        """One pass over every bond, inside the rigid solver's own iterations (between its contact passes), so
        a hit on one small piece is resisted by everything it is glued to, not just by the piece. Velocities
        follow the positions as the rigid solver's own corrections do; the multipliers keep accumulating."""
        if not self.count:
            return
        wp.copy(self._q_before, body_q)
        for col in self.colours:
            wp.launch(_solve_colour, col.shape[0], [
                col, self.kind, self.body_a, self.body_b, self.anchor_a, self.anchor_b, self.rest_rot,
                self.axis_a, self.axis_b, self.compliance, self.compliance_ang, self.normal_a, self.tension,
                self.compression, self.shear, self.torque, self.broken, self.lam_lin, self.lam_ang,
                body_q, model.body_com, model.body_inv_mass, model.body_inv_inertia, dt,
            ], device=self.device)
        wp.launch(_fix_velocity, len(self._q_before), [self._q_before, body_q, model.body_com, body_qd,
                                                        self.touched, 1.0 / dt], device=self.device)

    def solve(self, model, state, dt: float) -> None:
        """Project every unbroken bond on ``state`` (after the rigid step) and update velocities."""
        if not self.count:
            return
        wp.copy(self._q_before, state.body_q)
        for _ in range(self.iterations):
            for col in self.colours:
                wp.launch(_solve_colour, col.shape[0], [
                    col, self.kind, self.body_a, self.body_b, self.anchor_a, self.anchor_b, self.rest_rot,
                    self.axis_a, self.axis_b, self.compliance, self.compliance_ang, self.normal_a, self.tension,
                    self.compression, self.shear, self.torque, self.broken, self.lam_lin, self.lam_ang,
                    state.body_q, model.body_com, model.body_inv_mass, model.body_inv_inertia, dt,
                ], device=self.device)
        wp.launch(_check_breaks, self.count, [
            self.body_a, self.normal_a, self.tension, self.compression, self.shear, self.torque, self.lam_lin,
            self.lam_ang, state.body_q, dt, self.step_index, self.broken, self.broke_step, self.load, self.force, self.peak_force, self.events,
            self.event_count,
        ], device=self.device)
        wp.launch(_fix_velocity, len(self._q_before), [self._q_before, state.body_q, model.body_com, state.body_qd,
                                                        self.touched, 1.0 / dt], device=self.device)
        wp.launch(_tick, 1, [self.step_index], device=self.device)

    def forces(self) -> np.ndarray:
        """Per bond, in the last substep: tension (N, negative = compression), shear (N), torque (N m)."""
        return self.force.numpy().astype(float)

    def broken_mask(self) -> np.ndarray:
        return self.broken.numpy().astype(bool)

    def break_events(self) -> list[tuple[int, int, str]]:
        """(bond, substep, failure) for every break so far, in the order they happened."""
        n = min(int(self.event_count.numpy()[0]), self.events.shape[0])
        ev = self.events.numpy()[:n]
        out = [(int(e[0]), int(e[1]), FAILURES.get(int(e[2]), "?")) for e in ev]
        return sorted(out, key=lambda e: (e[1], e[0]))
