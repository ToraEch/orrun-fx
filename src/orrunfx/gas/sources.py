# SPDX-License-Identifier: GPL-3.0-or-later
"""Emitters: write smoke, heat, fuel and velocity into the grid from simple shapes.

A shape is a signed distance (sphere or box, posed by a transform so it can ride on a rigid body).
Coverage is smoothed over one voxel, so an emitter moving or resized between frames does not flicker
on voxel boundaries. Moving Perlin noise breaks the emission up.
"""

from __future__ import annotations

import warp as wp

from .grid import GridView, cell_centre, face_centre, voxel_of

SPHERE = 0
BOX = 1


@wp.func
def shape_sdf(shape: int, xf: wp.transform, size: wp.vec3, p: wp.vec3) -> float:
    q = wp.transform_point(wp.transform_inverse(xf), p)
    if shape == 0:
        return wp.length(q) - size[0]
    d = wp.vec3(wp.abs(q[0]) - size[0], wp.abs(q[1]) - size[1], wp.abs(q[2]) - size[2])
    outside = wp.length(wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0)))
    inside = wp.min(wp.max(d[0], wp.max(d[1], d[2])), 0.0)
    return outside + inside


@wp.func
def coverage(g: GridView, shape: int, xf: wp.transform, size: wp.vec3, p: wp.vec3,
             noise: float, noise_freq: float, seed: int, time: float) -> float:
    c = wp.clamp(0.5 - shape_sdf(shape, xf, size, p) * g.inv_dx, 0.0, 1.0)
    if c > 0.0 and noise > 0.0:
        state = wp.rand_init(seed)
        q = p * noise_freq + wp.vec3(0.0, 0.0, -1.3 * time * noise_freq)
        nz = 0.5 + 0.5 * wp.noise(state, wp.vec4(q[0], q[1], q[2], 0.7 * time))
        c = c * wp.clamp(1.0 - noise + 2.0 * noise * nz, 0.0, 1.0)
    return c


@wp.kernel
def k_emit_scalar(g: GridView, f: wp.array(dtype=float), shape: int, xf: wp.transform, size: wp.vec3,
                  amount: float, mode: int, dt: float, noise: float, noise_freq: float, seed: int, time: float):
    """mode 0 ("max"): f = max(f, amount * coverage); mode 1 ("add"): f += amount * coverage * dt."""
    n, i, j, k = voxel_of(g, wp.tid())
    c = coverage(g, shape, xf, size, cell_centre(g, i, j, k), noise, noise_freq, seed, time)
    if c <= 0.0:
        return
    if mode == 0:
        f[n] = wp.max(f[n], amount * c)
    else:
        f[n] = f[n] + amount * c * dt


@wp.kernel
def k_emit_velocity(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
                    shape: int, xf: wp.transform, size: wp.vec3, vel: wp.vec3, spin: wp.vec3):
    """Inside the source the gas takes the source's velocity (its push plus the body's motion and spin)."""
    n, i, j, k = voxel_of(g, wp.tid())
    centre = wp.transform_get_translation(xf)
    for axis in range(3):
        p = face_centre(g, axis, i, j, k)
        c = wp.clamp(0.5 - shape_sdf(shape, xf, size, p) * g.inv_dx, 0.0, 1.0)
        if c > 0.0:
            target = vel + wp.cross(spin, p - centre) - g.wind  # stored relative to the wind
            if axis == 0:
                u[n] = wp.lerp(u[n], target[0], c)
            elif axis == 1:
                v[n] = wp.lerp(v[n], target[1], c)
            else:
                w[n] = wp.lerp(w[n], target[2], c)
