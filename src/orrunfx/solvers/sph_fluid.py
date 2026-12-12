# SPDX-License-Identifier: GPL-3.0-or-later
"""Placeholder fluid: weakly compressible SPH in Warp.

Phase 1 only needs a fluid that pushes and is pushed. Production liquids
(FLIP / phase-field FLIP) replace this in phase 4.

Coupling: receives box colliders from other solvers. Particles that enter a
box are projected back to its surface and lose their inward relative
velocity; the momentum change is summed per body as the reaction force
(buoyancy, drag and splash impact all come out of this one exchange).
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from ..coupling.interfaces import BoxColliders, ForceBatch, MeshColliders
from ..scene.scene import Scene

# Fast or bit-exact re-runs on GPU is chosen per scene; core/determinism.py sets this module's option.


@wp.func
def poly6(r2: float, h: float) -> float:
    h2 = h * h
    if r2 >= h2:
        return 0.0
    d = h2 - r2
    return 315.0 / (64.0 * wp.pi * wp.pow(h, 9.0)) * d * d * d


@wp.func
def spiky_grad(r: wp.vec3, rl: float, h: float) -> wp.vec3:
    if rl >= h or rl < 1.0e-9:
        return wp.vec3(0.0)
    d = h - rl
    return (-45.0 / (wp.pi * wp.pow(h, 6.0)) * d * d / rl) * r


@wp.func
def visc_lap(rl: float, h: float) -> float:
    if rl >= h:
        return 0.0
    return 45.0 / (wp.pi * wp.pow(h, 6.0)) * (h - rl)


@wp.func
def table(tab: wp.array[float], d: float, h: float) -> float:
    # linear lookup of a wall table sampled on [0, h]
    n = tab.shape[0]
    u = wp.clamp(d / h, 0.0, 1.0) * float(n - 1)
    k = wp.min(int(u), n - 2)
    f = u - float(k)
    return tab[k] * (1.0 - f) + tab[k + 1] * f


@wp.func
def table2(tab: wp.array2d[float], d1: float, d2: float, h: float) -> float:
    # bilinear lookup of an edge table sampled on [0, h] x [0, h]
    n = tab.shape[0]
    u = wp.clamp(d1 / h, 0.0, 1.0) * float(n - 1)
    w = wp.clamp(d2 / h, 0.0, 1.0) * float(n - 1)
    i = wp.min(int(u), n - 2)
    j = wp.min(int(w), n - 2)
    fu = u - float(i)
    fw = w - float(j)
    a = tab[i, j] * (1.0 - fu) + tab[i + 1, j] * fu
    b = tab[i, j + 1] * (1.0 - fu) + tab[i + 1, j + 1] * fu
    return a * (1.0 - fw) + b * fw


@wp.func
def wall_normal(k: int) -> wp.vec3:
    # inward normal of wall k: 0 x-lo, 1 x-hi, 2 y-lo, 3 y-hi, 4 floor
    if k < 2:
        return wp.vec3(1.0 - 2.0 * float(k), 0.0, 0.0)
    if k < 4:
        return wp.vec3(0.0, 1.0 - 2.0 * float(k - 2), 0.0)
    return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def wall_dists(xi: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> wp.spatial_vector:
    # distances to floor and four walls (the top is open), packed in a 6-vector
    return wp.spatial_vector(xi[0] - lo[0], hi[0] - xi[0], xi[1] - lo[1], hi[1] - xi[1], xi[2] - lo[2], 1.0e6)


@wp.kernel
def k_density(
    grid: wp.uint64, x: wp.array[wp.vec3], mass: float, h: float, rho0: float, stiff: float,
    lo: wp.vec3, hi: wp.vec3, wall_w: wp.array[float], edge_w: wp.array2d[float],
    rho: wp.array[float], p: wp.array[float],
):
    i = wp.tid()
    xi = x[i]
    s = float(0.0)
    # tank walls act like a layer of fluid particles (ghost density)
    wd = wall_dists(xi, lo, hi)
    for k in range(5):
        if wd[k] < h:
            s += table(wall_w, wd[k], h)
            # where two walls meet, both half-space ghost layers cover the quarter-space
            # behind the edge, so it was counted twice: remove it once (inclusion-exclusion)
            for l in range(k + 1, 5):
                if wd[l] < h and (k / 2 != l / 2 or l == 4):
                    s -= table2(edge_w, wd[k], wd[l], h)
    q = wp.hash_grid_query(grid, xi, h)
    for j in q:
        d = xi - x[j]
        s += poly6(wp.dot(d, d), h)
    r = wp.max(mass * s, 1.0e-6)
    rho[i] = r
    # Tait equation, clamped to avoid tensile clumping
    p[i] = wp.max(stiff * (wp.pow(r / rho0, 7.0) - 1.0), 0.0)


@wp.kernel
def k_forces(
    grid: wp.uint64, x: wp.array[wp.vec3], v: wp.array[wp.vec3], rho: wp.array[float], p: wp.array[float],
    mass: float, h: float, mu: float, g: wp.vec3, lo: wp.vec3, hi: wp.vec3, wall_g: wp.array[float],
    edge_g: wp.array2d[float], alpha: float, c0: float,
    a: wp.array[wp.vec3],
):
    i = wp.tid()
    xi = x[i]
    acc = g
    # pressure from the walls, mirroring this particle's own pressure onto the ghost layer
    wd = wall_dists(xi, lo, hi)
    pw = 2.0 * p[i] / (rho[i] * rho[i]) * mass
    for k in range(5):
        if wd[k] < h:
            acc += pw * table(wall_g, wd[k], h) * wall_normal(k)
            for l in range(k + 1, 5):
                if wd[l] < h and (k / 2 != l / 2 or l == 4):
                    acc -= pw * table2(edge_g, wd[k], wd[l], h) * wall_normal(k)
                    acc -= pw * table2(edge_g, wd[l], wd[k], h) * wall_normal(l)
    q = wp.hash_grid_query(grid, xi, h)
    for j in q:
        if j != i:
            d = xi - x[j]
            rl = wp.length(d)
            pij = p[i] / (rho[i] * rho[i]) + p[j] / (rho[j] * rho[j])
            # Monaghan artificial viscosity: damps approaching pairs, keeps WCSPH stable
            vd = wp.dot(v[i] - v[j], d)
            if vd < 0.0:
                pij += -alpha * c0 * h * vd / (0.5 * (rho[i] + rho[j]) * (rl * rl + 0.01 * h * h))
            acc -= mass * pij * spiky_grad(d, rl, h)
            acc += mu * mass * (v[j] - v[i]) / (rho[j] * rho[i]) * visc_lap(rl, h)
    a[i] = acc


@wp.kernel
def k_integrate(
    x: wp.array[wp.vec3], v: wp.array[wp.vec3], a: wp.array[wp.vec3], dt: float, vmax: float,
    lo: wp.vec3, hi: wp.vec3, r: float,
):
    i = wp.tid()
    vi = v[i] + a[i] * dt
    sp = wp.length(vi)
    if sp > vmax:
        vi = vi * (vmax / sp)
    xi = x[i] + vi * dt
    # tank walls: clamp and kill the outward normal velocity
    for k in range(3):
        if xi[k] < lo[k] + r:
            xi[k] = lo[k] + r
            if vi[k] < 0.0:
                vi[k] = 0.0
        if xi[k] > hi[k] - r and k < 2:  # open top
            xi[k] = hi[k] - r
            if vi[k] > 0.0:
                vi[k] = 0.0
    x[i] = xi
    v[i] = vi


@wp.kernel
def k_mesh_collide(x: wp.array[wp.vec3], v: wp.array[wp.vec3], mesh: wp.uint64, r: float, mu: float):
    """Keep particles outside a deforming mesh (a character's skin), one way: the particle leaves the surface
    with the skin's velocity along the normal and keeps its slide, less Coulomb friction."""
    i = wp.tid()
    p = x[i]
    res = wp.mesh_query_point_sign_normal(mesh, p, 4.0 * r)
    if not res.result:
        return
    cp = wp.mesh_eval_position(mesh, res.face, res.u, res.v)
    d = p - cp
    dist = wp.length(d)
    n = wp.normalize(wp.mesh_eval_face_normal(mesh, res.face))
    if res.sign < 0.0:
        dist = -dist
    elif dist > 1.0e-9:
        n = d / dist
    if dist >= r:
        return
    x[i] = cp + n * r
    vs = wp.mesh_eval_velocity(mesh, res.face, res.u, res.v)
    vr = v[i] - vs
    vn = wp.dot(vr, n)
    if vn < 0.0:
        vt = vr - vn * n
        lt = wp.length(vt)
        slow = wp.max(0.0, lt + mu * vn)  # vn < 0: friction takes mu * |vn| off the slide
        if lt > 1.0e-9:
            vt = vt * (slow / lt)
        v[i] = vs + vt


@wp.kernel
def k_box_collide(
    x: wp.array[wp.vec3], v: wp.array[wp.vec3], mass: float, inv_dt: float, r: float,
    count: int, xf: wp.array[wp.transform], he: wp.array[wp.vec3], bv: wp.array[wp.spatial_vector],
    bmass: wp.array[float], body: wp.array[wp.int32], force: wp.array[wp.vec3], torque: wp.array[wp.vec3], hits: wp.array[float],
):
    i = wp.tid()
    for b in range(count):
        T = xf[b]
        c = wp.transform_get_translation(T)
        R = wp.transform_get_rotation(T)
        lp = wp.quat_rotate_inv(R, x[i] - c)
        e = he[b] + wp.vec3(r)
        if wp.abs(lp[0]) < e[0] and wp.abs(lp[1]) < e[1] and wp.abs(lp[2]) < e[2]:
            # push out through the nearest face
            ax = int(0)
            best = e[0] - wp.abs(lp[0])
            for k in range(1, 3):
                dk = e[k] - wp.abs(lp[k])
                if dk < best:
                    best = dk
                    ax = k
            n_l = wp.vec3(0.0)
            n_l[ax] = wp.sign(lp[ax])
            lp[ax] = wp.sign(lp[ax]) * e[ax]
            xn = c + wp.quat_rotate(R, lp)
            n = wp.quat_rotate(R, n_l)
            # body velocity at this point
            w = wp.spatial_bottom(bv[b])
            vb = wp.spatial_top(bv[b]) + wp.cross(w, xn - c)
            vrel = v[i] - vb
            vn = wp.dot(vrel, n)
            vnew = v[i]
            if vn < 0.0:
                # inelastic hit shared by particle and body: a body much lighter than a
                # particle hardly slows it (and gets pushed aside) instead of stopping it dead
                share = 1.0
                mb = bmass[b]
                if mb > 0.0:
                    share = mb / (mb + mass)
                vnew = v[i] - share * vn * n
            dv = vnew - v[i]
            # particle momentum gained = body momentum lost
            f = -mass * dv * inv_dt
            bi = body[b]
            wp.atomic_add(force, bi, f)
            wp.atomic_add(torque, bi, wp.cross(xn - c, f))
            wp.atomic_add(hits, bi, 1.0)
            x[i] = xn
            v[i] = vnew


@wp.kernel
def k_hull_collide(
    x: wp.array[wp.vec3], v: wp.array[wp.vec3], mass: float, inv_dt: float, r: float,
    count: int, xf: wp.array[wp.transform], planes: wp.array[wp.vec4], prange: wp.array[wp.vec2i],
    bv: wp.array[wp.spatial_vector], bmass: wp.array[float], body: wp.array[wp.int32], force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3], hits: wp.array[float], lo: wp.vec3, hi: wp.vec3,
):
    """As k_box_collide, for convex solids given by their face planes: a particle closer than its radius to
    every face is inside; it leaves through the face it is least deep behind, of the faces that let it out
    into the tank. (A thin shard lying on the floor with a particle under it: leaving through the bottom face
    puts the particle under the floor, the tank puts it back inside the shard, and it is trapped there.)"""
    i = wp.tid()
    for b in range(count):
        T = xf[b]
        c = wp.transform_get_translation(T)
        R = wp.transform_get_rotation(T)
        lp = wp.quat_rotate_inv(R, x[i] - c)
        pr = prange[b]
        depth = float(-1.0e30)
        n_l = wp.vec3(0.0, 0.0, 1.0)
        for k in range(pr[1]):
            pl = planes[pr[0] + k]
            nk = wp.vec3(pl[0], pl[1], pl[2])
            dk = wp.dot(nk, lp) - pl[3] - r  # < 0 inside the padded face
            if dk > depth:
                depth = dk
                n_l = nk
        if depth < 0.0:
            best = float(-1.0e30)
            n_b = n_l
            for k in range(pr[1]):
                pl = planes[pr[0] + k]
                nk = wp.vec3(pl[0], pl[1], pl[2])
                dk = wp.dot(nk, lp) - pl[3] - r
                xk = c + wp.quat_rotate(R, lp - dk * nk)
                ok = xk[2] >= lo[2] + 0.5 * r
                for a in range(2):
                    ok = ok and xk[a] >= lo[a] + 0.5 * r and xk[a] <= hi[a] - 0.5 * r
                if ok and dk > best:
                    best = dk
                    n_b = nk
            if best > -1.0e29:  # else no face opens into the tank: the nearest, as before
                depth = best
                n_l = n_b
            lp = lp - depth * n_l
            xn = c + wp.quat_rotate(R, lp)
            n = wp.quat_rotate(R, n_l)
            w = wp.spatial_bottom(bv[b])
            vb = wp.spatial_top(bv[b]) + wp.cross(w, xn - c)
            vrel = v[i] - vb
            vn = wp.dot(vrel, n)
            vnew = v[i]
            if vn < 0.0:
                share = 1.0
                mb = bmass[b]
                if mb > 0.0:
                    share = mb / (mb + mass)
                vnew = v[i] - share * vn * n
            dv = vnew - v[i]
            f = -mass * dv * inv_dt
            bi = body[b]
            wp.atomic_add(force, bi, f)
            wp.atomic_add(torque, bi, wp.cross(xn - c, f))
            wp.atomic_add(hits, bi, 1.0)
            x[i] = xn
            v[i] = vnew


@wp.kernel
def k_scale(f: wp.array[wp.vec3], t: wp.array[wp.vec3], s: float):
    i = wp.tid()
    f[i] = f[i] * s
    t[i] = t[i] * s


@wp.kernel
def k_added_mass(
    hits: wp.array[float], k: float, he: wp.array[wp.vec3], body: wp.array[wp.int32], r: float, spacing: float,
    rho0: float, out: wp.array[float],
):
    # Added mass of each box: the fluid in its (particle-inflated) volume, times the wetted
    # fraction of its surface (particle contacts per substep vs. a fully covered surface).
    b = wp.tid()
    e = he[b] + wp.vec3(r)
    area = 8.0 * (e[0] * e[1] + e[1] * e[2] + e[0] * e[2])
    full = wp.max(area / (spacing * spacing), 1.0)
    wet = wp.clamp(hits[body[b]] / (k * full), 0.0, 1.0)
    out[body[b]] = rho0 * 8.0 * e[0] * e[1] * e[2] * wet


class SPHFluidSolver:
    def __init__(self, name: str = "fluid", substeps: int = 48, stiffness_c: float = 5.0, alpha: float = 0.1):
        self.name = name
        self.alpha = alpha
        self.substeps = substeps
        self.stiffness_c = stiffness_c  # speed of sound = c * sqrt(2 g H)
        self._colliders: dict[str, BoxColliders] = {}
        self._reactions: dict[str, tuple[wp.array, wp.array, int]] = {}
        self._hits: dict[str, wp.array] = {}
        self._inf_mass: dict[str, wp.array] = {}
        self._out: dict[str, ForceBatch] = {}
        self._meshes: dict[str, MeshColliders] = {}  # deforming bodies (characters), one way

    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        fluids = [f for f in scene.fluids if f.solver == self.name]
        if len(fluids) != 1:
            raise ValueError("phase-1 SPH solver supports exactly one fluid block")
        f = fluids[0]
        if scene.tank is None:
            raise ValueError("phase-1 SPH solver needs a tank")
        self.spacing = f.spacing
        self.h = 2.0 * f.spacing
        self.radius = 0.5 * f.spacing
        self.rho0 = f.density
        self.mu = f.viscosity
        self.g = wp.vec3(*scene.settings.gravity)
        self.lo = wp.vec3(*scene.tank.lo)
        self.hi = wp.vec3(*scene.tank.hi)
        rng = np.random.default_rng(scene.settings.seed)
        axes = [np.arange(f.lo[k] + self.radius, f.hi[k] - self.radius + 1e-9, f.spacing) for k in range(3)]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        pts += rng.uniform(-0.01, 0.01, pts.shape) * f.spacing  # break lattice symmetry, seeded
        self._init_x = pts.astype(np.float32)
        self.n = len(pts)
        # mass so that an interior particle on the lattice has density rho0
        self.mass = self.rho0 / self._lattice_kernel_sum()
        w, gr = self._wall_tables()
        self.wall_w = wp.array(w, dtype=float, device=device)
        self.wall_g = wp.array(gr, dtype=float, device=device)
        ew, eg = self._edge_tables()
        self.edge_w = wp.array(ew, dtype=float, device=device)
        self.edge_g = wp.array(eg, dtype=float, device=device)
        # speed of sound from the deepest possible column: any gravity direction, and never
        # zero (without gravity the fluid still needs pressure to keep its volume)
        depth = max(max(b - a for a, b in zip(f.lo, f.hi, strict=True)), 4.0 * f.spacing)
        g = max(float(np.linalg.norm(scene.settings.gravity)), 9.81)
        # a block that starts moving (fluid carried in a falling vessel) hits at least that fast
        v0 = np.asarray(getattr(f, "velocity", (0.0, 0.0, 0.0)), float)
        self._init_v = v0.astype(np.float32)
        c = self.stiffness_c * max(math.sqrt(2.0 * g * depth), float(np.linalg.norm(v0)))
        self.stiff = self.rho0 * c * c / 7.0
        self.c0 = c
        self.vmax = 0.5 * c
        # largest stable substep (CFL); the scheduler adds substeps when a frame is longer
        self.max_dt = 0.25 * self.h / c
        dim = max(8, int(round(max(np.array(scene.tank.hi) - np.array(scene.tank.lo)) / self.h)))
        self.grid = wp.HashGrid(dim, dim, dim, device=device)
        self.x = wp.empty(self.n, dtype=wp.vec3, device=device)
        self.v = wp.empty(self.n, dtype=wp.vec3, device=device)
        self.a = wp.zeros(self.n, dtype=wp.vec3, device=device)
        self.rho = wp.zeros(self.n, dtype=float, device=device)
        self.p = wp.zeros(self.n, dtype=float, device=device)
        self.reset()

    def _lattice_kernel_sum(self) -> float:
        s, k = 0.0, int(math.ceil(self.h / self.spacing))
        for i in range(-k, k + 1):
            for j in range(-k, k + 1):
                for l in range(-k, k + 1):
                    r2 = (i * i + j * j + l * l) * self.spacing**2
                    if r2 < self.h**2:
                        s += 315.0 / (64.0 * math.pi * self.h**9) * (self.h**2 - r2) ** 3
        return s

    def _wall_tables(self, n: int = 33):
        """Ghost-layer sums for a flat wall: poly6 weight and spiky-gradient normal component.

        A particle at distance d from the wall sees a half-space lattice of
        ghost particles at depths (k + 0.5) * spacing behind the wall.
        """
        h, sp = self.h, self.spacing
        k = int(math.ceil(h / sp)) + 1
        lat = np.arange(-k, k + 1) * sp
        gx, gy = np.meshgrid(lat, lat, indexing="ij")
        gx, gy = gx.ravel(), gy.ravel()
        w, g = np.zeros(n), np.zeros(n)
        for t, d in enumerate(np.linspace(0.0, h, n)):
            for layer in range(k):
                dz = d + (layer + 0.5) * sp
                r2 = gx**2 + gy**2 + dz**2
                r = np.sqrt(r2)
                m = r < h
                w[t] += np.sum(315.0 / (64.0 * math.pi * h**9) * (h**2 - r2[m]) ** 3)
                # magnitude of the gradient along the wall normal (pointing into the fluid)
                g[t] += np.sum(45.0 / (math.pi * h**6) * (h - r[m]) ** 2 * dz / r[m])
        return w.astype(np.float32), g.astype(np.float32)

    def _edge_tables(self, n: int = 17):
        """Ghost sums for the quarter-space behind two perpendicular walls.

        Returns the poly6 weight and the gradient component along the first
        wall's normal; the second component is the same table transposed.
        """
        h, sp = self.h, self.spacing
        k = int(math.ceil(h / sp)) + 1
        lat = np.arange(-k, k + 1) * sp
        w, g = np.zeros((n, n)), np.zeros((n, n))
        ds = np.linspace(0.0, h, n)
        for a, d1 in enumerate(ds):
            for b, d2 in enumerate(ds):
                for i in range(k):
                    for j in range(k):
                        u = d1 + (i + 0.5) * sp
                        v = d2 + (j + 0.5) * sp
                        r2 = u * u + v * v + lat**2
                        r = np.sqrt(r2)
                        m = r < h
                        w[a, b] += np.sum(315.0 / (64.0 * math.pi * h**9) * (h**2 - r2[m]) ** 3)
                        g[a, b] += np.sum(45.0 / (math.pi * h**6) * (h - r[m]) ** 2 * u / r[m])
        return w.astype(np.float32), g.astype(np.float32)

    def reset(self) -> None:
        self.x.assign(self._init_x)
        if np.any(self._init_v):
            self.v.assign(np.tile(self._init_v, (self.n, 1)))
        else:
            self.v.zero_()
        for f, t, _ in self._reactions.values():
            f.zero_()
            t.zero_()
        self._reactions = {k: (f, t, 0) for k, (f, t, _) in self._reactions.items()}
        for h in self._hits.values():
            h.zero_()

    def step(self, dt: float) -> None:
        d = self.device
        self.grid.build(self.x, self.h)
        wp.launch(k_density, self.n, [self.grid.id, self.x, self.mass, self.h, self.rho0, self.stiff, self.lo, self.hi, self.wall_w, self.edge_w, self.rho, self.p], device=d)
        wp.launch(k_forces, self.n, [self.grid.id, self.x, self.v, self.rho, self.p, self.mass, self.h, self.mu, self.g, self.lo, self.hi, self.wall_g, self.edge_g, self.alpha, self.c0, self.a], device=d)
        wp.launch(k_integrate, self.n, [self.x, self.v, self.a, dt, self.vmax, self.lo, self.hi, self.radius], device=d)
        for src, cols in self._colliders.items():
            f, t, k = self._reactions[src]
            if cols.planes is not None:  # real convex shapes (fracture pieces)
                wp.launch(
                    k_hull_collide, self.n,
                    [self.x, self.v, self.mass, 1.0 / dt, self.radius, cols.count, cols.transform, cols.planes,
                     cols.plane_range, cols.velocity, self._collider_mass(src, cols), cols.body, f, t, self._hits[src],
                     self.lo, self.hi],
                    device=d,
                )
            else:
                wp.launch(
                    k_box_collide, self.n,
                    [self.x, self.v, self.mass, 1.0 / dt, self.radius, cols.count, cols.transform, cols.half_extents,
                     cols.velocity, self._collider_mass(src, cols), cols.body, f, t, self._hits[src]],
                    device=d,
                )
            self._reactions[src] = (f, t, k + 1)
        for m in self._meshes.values():
            wp.launch(k_mesh_collide, self.n, [self.x, self.v, m.mesh.id, self.radius, m.friction], device=d)

    def graph_safe(self) -> bool:
        """A frame of this solver can be captured and replayed: no host reads, fixed buffers."""
        return True

    def stats(self) -> dict:
        if self.n == 0:  # a block that seeds no particles (e.g. it sits entirely outside the tank)
            return {"particles": 0, "mean_density": 0.0, "surface_height": 0.0}
        x = self.x.numpy()
        rho = self.rho.numpy()
        return {
            "particles": int(self.n),
            "mean_density": float(rho.mean()),
            "surface_height": float(np.percentile(x[:, 2], 99)),
        }

    # -- coupling ------------------------------------------------------------
    def set_colliders(self, source: str, colliders: BoxColliders | MeshColliders) -> None:
        if isinstance(colliders, MeshColliders):
            self._meshes[source] = colliders
            return
        self._colliders[source] = colliders
        if source not in self._reactions:
            z = lambda: wp.zeros(colliders.count, dtype=wp.vec3, device=self.device)  # noqa: E731
            self._reactions[source] = (z(), z(), 0)
            self._hits[source] = wp.zeros(colliders.count, dtype=float, device=self.device)

    def _collider_mass(self, source: str, cols: BoxColliders) -> wp.array:
        if cols.mass is not None:
            return cols.mass
        if source not in self._inf_mass or len(self._inf_mass[source]) != cols.count:
            self._inf_mass[source] = wp.zeros(cols.count, dtype=float, device=self.device)  # 0 = immovable
        return self._inf_mass[source]

    def reaction_forces(self, source: str) -> ForceBatch | None:
        if source not in self._reactions:
            return None
        f, t, k = self._reactions[source]
        if k == 0:
            return None
        # average over the substeps since the last pull, hand out copies, restart accumulation.
        # The copies go into buffers kept per source, so a captured frame allocates nothing.
        if source not in self._out:
            self._out[source] = ForceBatch(wp.empty_like(f), wp.empty_like(t), wp.zeros(len(f), dtype=float, device=self.device))
        out = self._out[source]
        wp.launch(k_scale, len(f), [f, t, 1.0 / k], device=self.device)
        wp.copy(out.force, f)
        wp.copy(out.torque, t)
        cols, hits = self._colliders[source], self._hits[source]
        out.added_mass.zero_()  # bodies this fluid does not touch get no added mass
        wp.launch(k_added_mass, cols.count, [hits, float(k), cols.half_extents, cols.body, self.radius, self.spacing,
                                             self.rho0, out.added_mass], device=self.device)
        f.zero_()
        t.zero_()
        hits.zero_()
        self._reactions[source] = (f, t, 0)
        return out

    # -- data out ---------------------------------------------------------------
    def state_arrays(self) -> list:
        return [self.x, self.v]

    def positions(self) -> np.ndarray:
        return self.x.numpy()
