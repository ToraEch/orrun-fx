# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas <-> other solvers: colliders block and stir the gas, the gas drags bodies, others sample its wind.

* ``k_rasterize_boxes``: oriented boxes (rigid bodies, keyframed props) become SOLID voxels; the faces
  around them take the box's own velocity (moving and spinning), so a falling crate pushes smoke aside and
  drags a wake behind it.
* ``k_box_drag``: the gas pushes back on each box with quadratic air drag, 1/2 rho Cd A |v| v, using the
  gas velocity around the box and the air's density at its temperature (hot air is thinner). A blast
  throws light debris; heavy wreckage barely notices.
* ``GasField``: what a cloth or particle solver needs to sample the gas velocity anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp

from .grid import CELL, GridView, cell_centre, face_centre, sample, velocity, voxel_of

AIR_DENSITY = 1.2  # kg/m^3 at ambient temperature
BOX_DRAG = 1.05  # drag coefficient of a cube face-on


@dataclass
class GasField:
    """A gas velocity field other solvers can sample (Warp arrays, read in their own kernels)."""

    view: GridView
    u: wp.array
    v: wp.array
    w: wp.array


@wp.func
def inside_box(xf: wp.transform, half: wp.vec3, p: wp.vec3) -> bool:
    q = wp.transform_point(wp.transform_inverse(xf), p)
    return wp.abs(q[0]) <= half[0] and wp.abs(q[1]) <= half[1] and wp.abs(q[2]) <= half[2]


@wp.func
def box_velocity(xf: wp.transform, qd: wp.spatial_vector, p: wp.vec3) -> wp.vec3:
    return wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), p - wp.transform_get_translation(xf))


@wp.kernel
def k_rasterize_boxes(g: GridView, count: int, xf: wp.array(dtype=wp.transform), half: wp.array(dtype=wp.vec3),
                      qd: wp.array(dtype=wp.spatial_vector), solid: wp.array(dtype=float),
                      su: wp.array(dtype=float), sv: wp.array(dtype=float), sw: wp.array(dtype=float)):
    n, i, j, k = voxel_of(g, wp.tid())
    c = cell_centre(g, i, j, k)
    for b in range(count):
        t = xf[b]
        h = half[b]
        if inside_box(t, h, c):
            solid[n] = 1.0
        # a face is a wall face when the cell on either side is inside: give it the box's velocity there
        for axis in range(3):
            below = c
            if axis == 0:
                below = c - wp.vec3(g.dx, 0.0, 0.0)
            elif axis == 1:
                below = c - wp.vec3(0.0, g.dx, 0.0)
            else:
                below = c - wp.vec3(0.0, 0.0, g.dx)
            if inside_box(t, h, c) or inside_box(t, h, below):
                vel = box_velocity(t, qd[b], face_centre(g, axis, i, j, k))
                if axis == 0:
                    su[n] = vel[0]
                elif axis == 1:
                    sv[n] = vel[1]
                else:
                    sw[n] = vel[2]


@wp.kernel
def k_box_drag(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
               temp: wp.array(dtype=float), ambient: float, xf: wp.array(dtype=wp.transform),
               half: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.spatial_vector), mass: wp.array(dtype=float),
               has_mass: int, dt: float, scale: float, force: wp.array(dtype=wp.vec3), torque: wp.array(dtype=wp.vec3)):
    """Air drag on each box from the gas flowing round it (one thread per box, no atomics)."""
    b = wp.tid()
    t = xf[b]
    h = half[b]
    c = wp.transform_get_translation(t)
    r = wp.transform_get_rotation(t)
    gap = 1.5 * g.dx
    vg = wp.vec3(0.0)
    heat = float(0.0)
    for q in range(6):
        axis = q // 2
        sgn = float(1.0)
        if q % 2 == 1:
            sgn = -1.0
        local = wp.vec3(0.0)
        local[axis] = sgn * (h[axis] + gap)
        p = c + wp.quat_rotate(r, local)
        vg = vg + velocity(g, u, v, w, p)
        heat = heat + sample(g, temp, p, CELL)
    vg = vg / 6.0
    heat = wp.max(heat / 6.0, 0.0)
    rho = 1.2 * ambient / (ambient + heat)
    vr = vg - wp.spatial_top(qd[b])
    s = wp.length(vr)
    f = wp.vec3(0.0)
    if s > 1.0e-6:
        d = vr / s
        # projected area: each face pair's area times how squarely the flow meets it
        area = float(0.0)
        for axis in range(3):
            e = wp.vec3(0.0)
            e[axis] = 1.0
            n_w = wp.quat_rotate(r, e)
            a = 4.0 * h[(axis + 1) % 3] * h[(axis + 2) % 3]
            area = area + a * wp.abs(wp.dot(n_w, d))
        f = 0.5 * rho * 1.05 * area * s * vr * scale
        if has_mass != 0:
            m = mass[b]
            if m > 0.0:
                # never more than half the impulse that would bring the body to the gas speed in one step
                cap = 0.5 * m * s / wp.max(dt, 1.0e-6)
                fl = wp.length(f)
                if fl > cap:
                    f = f * (cap / fl)
    force[b] = f
    torque[b] = wp.vec3(0.0)
