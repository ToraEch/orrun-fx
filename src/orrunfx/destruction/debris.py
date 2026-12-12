# SPDX-License-Identifier: GPL-3.0-or-later
"""Impact debris and dust (D3): small chunks and dust thrown out where glue breaks.

When a bond breaks, the crack spits out ``chunks`` small fragments (too small to be worth a rigid body: grit,
splinters, shards) and ``dust`` points. Both start at the bond, with the broken pieces' velocity there plus a
burst that grows with how hard the bond was loaded. Chunks fly ballistically, bounce off the ground with the
material's restitution and come to rest by friction. Dust is slowed by air (drag), barely falls, and fades
over its ``life``; pyro takes it as a smoke source later.

Everything runs in Warp kernels on fixed-size pools (ring buffers: the oldest particles are reused when a pool
is full), so it is deterministic and graph-capture safe. Particles do not push the pieces back (one way)."""

from __future__ import annotations

import numpy as np
import warp as wp

CHUNKS_PER_BREAK = 3
DUST_PER_BREAK = 24
# how dusty each material breaks, against concrete: glass shatters clean, plaster is all dust
DUST = {"concrete": 1.0, "brick": 1.2, "stone": 0.6, "glass": 0.0, "cast_iron": 0.05, "timber": 0.25,
        "plasterboard": 2.0, "sheet_steel": 0.0, "aluminium": 0.0, "titanium": 0.0}


def dust_share(material: str) -> float:
    return DUST.get(material, 0.5)


CHUNK_RESTITUTION = wp.constant(0.3)
CHUNK_FRICTION = wp.constant(0.6)
DUST_DRAG = wp.constant(6.0)  # 1/s: dust takes about a sixth of a second to lose its burst
DUST_GRAVITY = wp.constant(0.04)  # share of g that dust falls with (it mostly drifts)


@wp.kernel
def _emit(
    broken: wp.array[wp.int32],
    broke_step: wp.array[wp.int32],
    step: wp.array[wp.int32],
    body_a: wp.array[wp.int32],
    body_b: wp.array[wp.int32],
    anchor_a: wp.array[wp.vec3],
    peak: wp.array[float],
    strength: wp.array[float],
    n_chunks: wp.array[wp.int32],
    n_dust: wp.array[wp.int32],
    chunk_size: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    seed: int,
    cx: wp.array[wp.vec3],
    cv: wp.array[wp.vec3],
    cr: wp.array[float],
    c_alive: wp.array[wp.int32],
    c_count: wp.array[wp.int32],
    dx: wp.array[wp.vec3],
    dv: wp.array[wp.vec3],
    d_age: wp.array[float],
    d_count: wp.array[wp.int32],
):
    c = wp.tid()
    if broken[c] == 0 or broke_step[c] != step[0] - 1:  # broke in the substep just solved
        return
    a = body_a[c]
    b = body_b[c]
    x = anchor_a[c]
    va = wp.vec3(0.0)
    if a >= 0:
        xa = body_q[a]
        x = wp.transform_point(xa, anchor_a[c])
        r = x - wp.transform_point(xa, body_com[a])
        va = wp.spatial_top(body_qd[a]) + wp.cross(wp.spatial_bottom(body_qd[a]), r)
    vb = wp.vec3(0.0)
    if b >= 0:
        xb = body_q[b]
        rb = x - wp.transform_point(xb, body_com[b])
        vb = wp.spatial_top(body_qd[b]) + wp.cross(wp.spatial_bottom(body_qd[b]), rb)
    base = 0.5 * (va + vb)
    # the burst: a fraction of the relative speed, more when the bond was loaded far past its strength
    over = wp.min(peak[c] / wp.max(strength[c], 1.0e-6), 4.0)
    spread = 0.5 + 0.35 * wp.length(va - vb) + 0.4 * over
    state = wp.rand_init(seed, c)
    nc = n_chunks[c]
    if nc > 0:
        k0 = wp.atomic_add(c_count, 0, nc)
        cap = cx.shape[0]
        for i in range(nc):
            k = (k0 + i) % cap
            d = wp.sample_unit_sphere_surface(state)
            cx[k] = x + d * (0.25 * chunk_size[c])
            cv[k] = base + d * spread * wp.randf(state, 0.3, 1.0)
            cr[k] = chunk_size[c] * wp.randf(state, 0.25, 1.0)
            c_alive[k] = 1
    nd = n_dust[c]
    if nd > 0:
        k0 = wp.atomic_add(d_count, 0, nd)
        cap = dx.shape[0]
        for i in range(nd):
            k = (k0 + i) % cap
            d = wp.sample_unit_sphere_surface(state)
            dx[k] = x + d * (0.5 * chunk_size[c] * wp.randf(state))
            dv[k] = base * 0.5 + d * spread * 0.8 * wp.randf(state, 0.2, 1.0)
            d_age[k] = 0.0


@wp.kernel
def _move_chunks(x: wp.array[wp.vec3], v: wp.array[wp.vec3], r: wp.array[float], alive: wp.array[wp.int32],
                 g: wp.vec3, floor: float, dt: float):
    i = wp.tid()
    if alive[i] == 0:
        return
    vi = v[i] + g * dt
    xi = x[i] + vi * dt
    if xi[2] - r[i] < floor:
        xi = wp.vec3(xi[0], xi[1], floor + r[i])
        vz = -CHUNK_RESTITUTION * vi[2]
        if vz < 0.05:
            vz = 0.0
        h = wp.vec3(vi[0], vi[1], 0.0)
        hs = wp.length(h)
        dv = CHUNK_FRICTION * wp.abs(vi[2]) + 9.81 * CHUNK_FRICTION * dt
        if hs <= dv:
            h = wp.vec3(0.0)
        else:
            h = h * ((hs - dv) / hs)
        vi = wp.vec3(h[0], h[1], vz)
        if wp.length(vi) < 1.0e-3:
            alive[i] = 2  # at rest
    x[i] = xi
    v[i] = vi


@wp.kernel
def _move_dust(x: wp.array[wp.vec3], v: wp.array[wp.vec3], age: wp.array[float], g: wp.vec3, floor: float,
               dt: float, life: float):
    i = wp.tid()
    a = age[i]
    if a < 0.0 or a > life:
        return
    vi = v[i] * wp.exp(-DUST_DRAG * dt) + g * (DUST_GRAVITY * dt)
    xi = x[i] + vi * dt
    if xi[2] < floor:
        xi = wp.vec3(xi[0], xi[1], floor)
        vi = wp.vec3(vi[0], vi[1], 0.0)
    x[i] = xi
    v[i] = vi
    age[i] = a + dt


class Debris:
    """Pools of debris chunks and dust for one rigid solver, fed by its glue network's breaks."""

    def __init__(self, n_chunks: np.ndarray, n_dust: np.ndarray, chunk_size: np.ndarray, device: str,
                 floor_z: float, gravity, seed: int = 0, chunk_capacity: int = 20000, dust_capacity: int = 100000,
                 dust_life: float = 4.0):
        self.device = device
        self.floor = float(floor_z)
        self.g = wp.vec3(*[float(x) for x in gravity])
        self.seed = int(seed)
        self.life = float(dust_life)
        self.n_chunks = wp.array(np.asarray(n_chunks, np.int32), dtype=wp.int32, device=device)
        self.n_dust = wp.array(np.asarray(n_dust, np.int32), dtype=wp.int32, device=device)
        self.chunk_size = wp.array(np.asarray(chunk_size, np.float32), dtype=float, device=device)
        self.cx = wp.zeros(chunk_capacity, dtype=wp.vec3, device=device)
        self.cv = wp.zeros(chunk_capacity, dtype=wp.vec3, device=device)
        self.cr = wp.zeros(chunk_capacity, dtype=float, device=device)
        self.c_alive = wp.zeros(chunk_capacity, dtype=wp.int32, device=device)
        self.c_count = wp.zeros(1, dtype=wp.int32, device=device)
        self.dx = wp.zeros(dust_capacity, dtype=wp.vec3, device=device)
        self.dv = wp.zeros(dust_capacity, dtype=wp.vec3, device=device)
        self.d_age = wp.full(dust_capacity, -1.0, dtype=float, device=device)
        self.d_count = wp.zeros(1, dtype=wp.int32, device=device)

    def reset(self) -> None:
        for a in (self.cx, self.cv, self.cr, self.c_alive, self.c_count, self.dx, self.dv, self.d_count):
            a.zero_()
        self.d_age.fill_(-1.0)

    def step(self, glue, model, state, dt: float) -> None:
        wp.launch(_emit, glue.count, [
            glue.broken, glue.broke_step, glue.step_index, glue.body_a, glue.body_b, glue.anchor_a,
            glue.peak_force, glue.tension, self.n_chunks, self.n_dust, self.chunk_size, state.body_q, state.body_qd,
            model.body_com, self.seed, self.cx, self.cv, self.cr, self.c_alive, self.c_count, self.dx, self.dv,
            self.d_age, self.d_count,
        ], device=self.device)
        wp.launch(_move_chunks, self.cx.shape[0], [self.cx, self.cv, self.cr, self.c_alive, self.g, self.floor, dt],
                  device=self.device)
        wp.launch(_move_dust, self.dx.shape[0], [self.dx, self.dv, self.d_age, self.g, self.floor, dt, self.life],
                  device=self.device)

    def chunks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions (N, 3), radii (N,) and velocities of the chunks thrown so far (N = up to the pool size)."""
        alive = self.c_alive.numpy() > 0
        return self.cx.numpy()[alive], self.cr.numpy()[alive], self.cv.numpy()[alive]

    def dust(self) -> tuple[np.ndarray, np.ndarray]:
        """Positions (N, 3) of live dust and their age as a share of the dust's life (0 new, 1 gone)."""
        age = self.d_age.numpy()
        live = (age >= 0) & (age <= self.life)
        return self.dx.numpy()[live], age[live] / self.life

    def counts(self) -> dict:
        return {"chunks": int((self.c_alive.numpy() > 0).sum()),
                "resting": int((self.c_alive.numpy() == 2).sum()),
                "dust": int(((self.d_age.numpy() >= 0) & (self.d_age.numpy() <= self.life)).sum())}
