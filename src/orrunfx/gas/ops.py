# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas building blocks ("microsolvers"): advect, forces, divergence, project, dissipate, activity.

Every kernel runs over the active voxels of a ``TileGrid`` (``grid.threads`` threads) and gathers from
neighbours instead of scattering, so no float atomics: results are the same on every run and device.
Velocity is staggered (MAC): ``u`` of voxel (i, j, k) sits on its low x face, ``v`` on its low y face,
``w`` on its low z face. Scalars sit at voxel centres.

These are the pieces a smoke, fire, cloud or storm solver is built from; ``GasSolver`` chains them.
"""

from __future__ import annotations

import warp as wp

from .grid import CELL, FACE_X, FACE_Y, FACE_Z, GridView, cell_centre, face_centre, index, kind_at, outside_kind, sample, sample_range, value, velocity, voxel_of


@wp.func
def backtrace(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float), p: wp.vec3, dt: float) -> wp.vec3:
    """Where the gas at ``p`` was ``dt`` ago (second-order Runge-Kutta)."""
    v0 = velocity(g, u, v, w, p)
    mid = p - 0.5 * dt * v0
    v1 = velocity(g, u, v, w, mid)
    return p - dt * v1


@wp.func
def offset_of(axis: int) -> wp.vec3:
    if axis == 0:
        return FACE_X
    if axis == 1:
        return FACE_Y
    if axis == 2:
        return FACE_Z
    return CELL


@wp.func
def point_of(g: GridView, axis: int, i: int, j: int, k: int) -> wp.vec3:
    if axis < 3:
        return face_centre(g, axis, i, j, k)
    return cell_centre(g, i, j, k)


@wp.kernel
def k_advect(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
             src: wp.array(dtype=float), dst: wp.array(dtype=float), dt: float, axis: int):
    """Semi-Lagrangian step: dst = src carried along the velocity for ``dt``. ``axis`` 0-2 for a velocity
    component on its faces, 3 for a cell-centred scalar."""
    n, i, j, k = voxel_of(g, wp.tid())
    p = point_of(g, axis, i, j, k)
    dst[n] = sample(g, src, backtrace(g, u, v, w, p, dt), offset_of(axis))


@wp.kernel
def k_maccormack(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
                 orig: wp.array(dtype=float), fwd: wp.array(dtype=float), back: wp.array(dtype=float),
                 dst: wp.array(dtype=float), dt: float, axis: int, nonneg: int):
    """MacCormack correction: fwd + (orig - back) / 2, the forward step's own error removed (second order),
    then clamped to the values the forward step blended so it never makes new extremes."""
    n, i, j, k = voxel_of(g, wp.tid())
    p = point_of(g, axis, i, j, k)
    q = backtrace(g, u, v, w, p, dt)
    r = sample_range(g, orig, q, offset_of(axis))
    x = fwd[n] + 0.5 * (orig[n] - back[n])
    if x < r[0] or x > r[1]:
        x = fwd[n]  # the limiter falls back to first order where the correction would overshoot
    if nonneg != 0:
        x = wp.max(x, 0.0)
    dst[n] = x


@wp.kernel
def k_buoyancy(g: GridView, temp: wp.array(dtype=float), dens: wp.array(dtype=float),
               u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
               gravity: wp.vec3, ambient: float, lift: float, weight: float, dt: float):
    """Hot gas rises, heavy smoke sinks: a = -g (lift dT / (T_ambient + dT) - weight rho), ``dT`` the temperature
    above ambient [K]. ``dT / (T_ambient + dT)`` is the ideal gas's density deficit, (rho_air - rho) / rho_air:
    exact for any heat (the usual Boussinesq dT / T_ambient makes a 2000 K flame rise at 7 g instead of under
    1 g). ``lift`` is the artist's scale (1 = physical)."""
    n, i, j, k = voxel_of(g, wp.tid())
    # cell-average of the two cells either side of each face
    tx = 0.5 * (value(g, temp, i, j, k) + value(g, temp, i - 1, j, k))
    ty = 0.5 * (value(g, temp, i, j, k) + value(g, temp, i, j - 1, k))
    tz = 0.5 * (value(g, temp, i, j, k) + value(g, temp, i, j, k - 1))
    dxs = 0.5 * (value(g, dens, i, j, k) + value(g, dens, i - 1, j, k))
    dys = 0.5 * (value(g, dens, i, j, k) + value(g, dens, i, j - 1, k))
    dzs = 0.5 * (value(g, dens, i, j, k) + value(g, dens, i, j, k - 1))
    u[n] = u[n] + dt * gravity[0] * (weight * dxs - lift * tx / (ambient + wp.max(tx, 0.0)))
    v[n] = v[n] + dt * gravity[1] * (weight * dys - lift * ty / (ambient + wp.max(ty, 0.0)))
    w[n] = w[n] + dt * gravity[2] * (weight * dzs - lift * tz / (ambient + wp.max(tz, 0.0)))


@wp.kernel
def k_add_velocity(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float), dv: wp.vec3):
    n, i, j, k = voxel_of(g, wp.tid())
    u[n] = u[n] + dv[0]
    v[n] = v[n] + dv[1]
    w[n] = w[n] + dv[2]


@wp.func
def centre_velocity(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float), i: int, j: int, k: int) -> wp.vec3:
    return wp.vec3(
        0.5 * (value(g, u, i, j, k) + value(g, u, i + 1, j, k)),
        0.5 * (value(g, v, i, j, k) + value(g, v, i, j + 1, k)),
        0.5 * (value(g, w, i, j, k) + value(g, w, i, j, k + 1)),
    )


@wp.kernel
def k_curl(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
           cx: wp.array(dtype=float), cy: wp.array(dtype=float), cz: wp.array(dtype=float), mag: wp.array(dtype=float)):
    """Vorticity (how the velocity rotates) at cell centres, and its length."""
    n, i, j, k = voxel_of(g, wp.tid())
    h = 0.5 * g.inv_dx
    xp = centre_velocity(g, u, v, w, i + 1, j, k)
    xm = centre_velocity(g, u, v, w, i - 1, j, k)
    yp = centre_velocity(g, u, v, w, i, j + 1, k)
    ym = centre_velocity(g, u, v, w, i, j - 1, k)
    zp = centre_velocity(g, u, v, w, i, j, k + 1)
    zm = centre_velocity(g, u, v, w, i, j, k - 1)
    c = wp.vec3(
        (yp[2] - ym[2]) * h - (zp[1] - zm[1]) * h,
        (zp[0] - zm[0]) * h - (xp[2] - xm[2]) * h,
        (xp[1] - xm[1]) * h - (yp[0] - ym[0]) * h,
    )
    cx[n] = c[0]
    cy[n] = c[1]
    cz[n] = c[2]
    mag[n] = wp.length(c)


@wp.func
def confinement_at(g: GridView, cx: wp.array(dtype=float), cy: wp.array(dtype=float), cz: wp.array(dtype=float),
                   mag: wp.array(dtype=float), mask: wp.array(dtype=float), i: int, j: int, k: int) -> wp.vec3:
    """Vorticity confinement force (per unit eps) at a cell: N x omega * dx, N toward stronger swirl."""
    h = 0.5 * g.inv_dx
    grad = wp.vec3(
        (value(g, mag, i + 1, j, k) - value(g, mag, i - 1, j, k)) * h,
        (value(g, mag, i, j + 1, k) - value(g, mag, i, j - 1, k)) * h,
        (value(g, mag, i, j, k + 1) - value(g, mag, i, j, k - 1)) * h,
    )
    l = wp.length(grad)
    if l < 1.0e-8:
        return wp.vec3(0.0)
    nrm = grad / l
    om = wp.vec3(value(g, cx, i, j, k), value(g, cy, i, j, k), value(g, cz, i, j, k))
    return wp.cross(nrm, om) * g.dx * value(g, mask, i, j, k)


@wp.kernel
def k_confine(g: GridView, cx: wp.array(dtype=float), cy: wp.array(dtype=float), cz: wp.array(dtype=float),
              mag: wp.array(dtype=float), mask: wp.array(dtype=float),
              u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float), eps: float, dt: float):
    """Adds back the small swirls numerical diffusion eats (Fedkiw, Stam and Jensen 2001). ``mask`` scales it
    per voxel (e.g. by density or heat, so clear air stays calm)."""
    n, i, j, k = voxel_of(g, wp.tid())
    f = confinement_at(g, cx, cy, cz, mag, mask, i, j, k)
    fx = confinement_at(g, cx, cy, cz, mag, mask, i - 1, j, k)
    fy = confinement_at(g, cx, cy, cz, mag, mask, i, j - 1, k)
    fz = confinement_at(g, cx, cy, cz, mag, mask, i, j, k - 1)
    s = eps * dt
    u[n] = u[n] + s * 0.5 * (f[0] + fx[0])
    v[n] = v[n] + s * 0.5 * (f[1] + fy[1])
    w[n] = w[n] + s * 0.5 * (f[2] + fz[2])


@wp.kernel
def k_dissipate(g: GridView, f: wp.array(dtype=float), factor: float):
    n, i, j, k = voxel_of(g, wp.tid())
    f[n] = f[n] * factor


@wp.func
def open_above(g: GridView, i: int, j: int, k: int) -> bool:
    """The voxel at (i, j, k) is not stored and is not a wall: open air."""
    if index(g, i, j, k) >= 0:
        return False
    if i < 0 or j < 0 or k < 0 or i >= g.nx or j >= g.ny or k >= g.nz:
        return outside_kind(g, i, j, k) != 2
    return True


@wp.kernel
def k_kinds(g: GridView, solid: wp.array(dtype=float), kind: wp.array(dtype=wp.int32)):
    """FLUID for active voxels, SOLID where a collider covers more than half of one, AIR (pressure 0) for
    the outermost layer facing open air: that layer stores the faces its FLUID neighbours flow out through,
    so the solve and the velocity update see the same faces."""
    n, i, j, k = voxel_of(g, wp.tid())
    kind[n] = 1
    if solid[n] > 0.5:
        kind[n] = 2
    elif open_above(g, i + 1, j, k) or open_above(g, i, j + 1, k) or open_above(g, i, j, k + 1):
        kind[n] = 0


@wp.func
def face_solid(g: GridView, kind: wp.array(dtype=wp.int32), axis: int, i: int, j: int, k: int) -> bool:
    """A face is a wall when the voxel on either side of it is solid."""
    a = kind_at(g, kind, i, j, k)
    if axis == 0:
        b = kind_at(g, kind, i - 1, j, k)
    elif axis == 1:
        b = kind_at(g, kind, i, j - 1, k)
    else:
        b = kind_at(g, kind, i, j, k - 1)
    return a == 2 or b == 2


@wp.kernel
def k_enforce_solid(g: GridView, kind: wp.array(dtype=wp.int32),
                    su: wp.array(dtype=float), sv: wp.array(dtype=float), sw: wp.array(dtype=float),
                    u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float)):
    """Gas on a wall face moves with the wall (free slip comes from the projection). Stored velocities are
    relative to the wind, so a still wall holds -wind."""
    n, i, j, k = voxel_of(g, wp.tid())
    if face_solid(g, kind, 0, i, j, k):
        u[n] = su[n] - g.wind[0]
    if face_solid(g, kind, 1, i, j, k):
        v[n] = sv[n] - g.wind[1]
    if face_solid(g, kind, 2, i, j, k):
        w[n] = sw[n] - g.wind[2]


@wp.func
def upper_face(g: GridView, f: wp.array(dtype=float), n: int, i: int, j: int, k: int) -> float:
    """The velocity on a voxel's high face, stored by the next voxel. Behind a closed domain wall it is 0;
    at the open edge of the active region (only AIR voxels have such faces) the low face's value is used."""
    m = index(g, i, j, k)
    if m >= 0:
        return f[m]
    if outside_kind(g, i, j, k) == 2:
        return 0.0
    return f[n]


@wp.kernel
def k_divergence(g: GridView, kind: wp.array(dtype=wp.int32), u: wp.array(dtype=float), v: wp.array(dtype=float),
                 w: wp.array(dtype=float), expansion: wp.array(dtype=float), use_expansion: int, rhs: wp.array(dtype=float)):
    """Right-hand side of the pressure solve: -(div u - expansion) dx^2 (zero in solid voxels).
    ``expansion`` [1/s] is how fast the gas wants to grow (burning fuel), so the solve makes room for it."""
    n, i, j, k = voxel_of(g, wp.tid())
    if kind[n] != 1:
        rhs[n] = 0.0
        return
    d = (upper_face(g, u, n, i + 1, j, k) - u[n] + upper_face(g, v, n, i, j + 1, k) - v[n]
         + upper_face(g, w, n, i, j, k + 1) - w[n]) * g.inv_dx
    if use_expansion != 0:
        d = d - expansion[n]
    rhs[n] = -d * g.dx * g.dx


@wp.func
def pressure_at(g: GridView, kind: wp.array(dtype=wp.int32), p: wp.array(dtype=float), i: int, j: int, k: int) -> float:
    m = index(g, i, j, k)
    if m < 0:
        return 0.0
    if kind[m] != 1:
        return 0.0
    return p[m]


@wp.kernel
def k_subtract_gradient(g: GridView, kind: wp.array(dtype=wp.int32), p: wp.array(dtype=float),
                        u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float)):
    """u -= grad p on every face that is not a wall (air neighbours have p = 0)."""
    n, i, j, k = voxel_of(g, wp.tid())
    pc = p[n]
    if kind[n] != 1:
        pc = 0.0
    s = g.inv_dx
    if not face_solid(g, kind, 0, i, j, k):
        u[n] = u[n] - (pc - pressure_at(g, kind, p, i - 1, j, k)) * s
    if not face_solid(g, kind, 1, i, j, k):
        v[n] = v[n] - (pc - pressure_at(g, kind, p, i, j - 1, k)) * s
    if not face_solid(g, kind, 2, i, j, k):
        w[n] = w[n] - (pc - pressure_at(g, kind, p, i, j, k - 1)) * s


@wp.kernel
def k_tile_activity(g: GridView, n_fields: int, f0: wp.array(dtype=float), f1: wp.array(dtype=float),
                    f2: wp.array(dtype=float), f3: wp.array(dtype=float), out: wp.array(dtype=float)):
    """Largest |value| of up to four fields in each active tile (one thread per tile, no atomics)."""
    t = wp.tid()
    slot = g.active[t]
    m = float(0.0)
    for q in range(512):
        n = slot * 512 + q
        m = wp.max(m, wp.abs(f0[n]))
        if n_fields > 1:
            m = wp.max(m, wp.abs(f1[n]))
        if n_fields > 2:
            m = wp.max(m, wp.abs(f2[n]))
        if n_fields > 3:
            m = wp.max(m, wp.abs(f3[n]))
    out[t] = m


@wp.kernel
def k_max_speed(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float), out: wp.array(dtype=float)):
    """Largest face speed in each active tile (one thread per tile)."""
    t = wp.tid()
    slot = g.active[t]
    m = float(0.0)
    for q in range(512):
        n = slot * 512 + q
        m = wp.max(m, wp.max(wp.abs(u[n]), wp.max(wp.abs(v[n]), wp.abs(w[n]))))
    out[t] = m


@wp.kernel
def k_centre_component(g: GridView, f: wp.array(dtype=float), axis: int, out: wp.array(dtype=float)):
    """One velocity component averaged to voxel centres, wind included (for export and display)."""
    n, i, j, k = voxel_of(g, wp.tid())
    if axis == 0:
        out[n] = 0.5 * (f[n] + upper_face(g, f, n, i + 1, j, k)) + g.wind[0]
    elif axis == 1:
        out[n] = 0.5 * (f[n] + upper_face(g, f, n, i, j + 1, k)) + g.wind[1]
    else:
        out[n] = 0.5 * (f[n] + upper_face(g, f, n, i, j, k + 1)) + g.wind[2]
