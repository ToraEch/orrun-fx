# SPDX-License-Identifier: GPL-3.0-or-later
"""Combustion: fuel burns where it is hot enough, releasing heat, flame, soot and expansion.

Per voxel and step, with T the temperature above ambient [K]:

* burning starts at ``ignition`` and reaches full rate ``ignition_range`` kelvin above it;
* ``burn = fuel * (1 - exp(-burn_rate * ramp * dt))`` (exact for a first-order reaction, so no step size
  can burn more fuel than there is);
* the temperature rises by ``heat`` kelvin per unit fuel burned, up to ``max_temperature``;
* soot (density) grows by ``soot`` per unit burned, flame by ``flame`` per unit burned (flame then fades
  with its own lifetime: the visible fire);
* the gas expands at ``expansion * burn / dt`` [1/s]: the pressure solve pushes the surroundings away, which
  is what makes fireballs billow and explosions blast.

Turbulence (``k_turbulence``) adds moving divergence-free swirl where it is hot, the flicker and break-up real flames
have below the grid's own resolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import warp as wp

from .grid import GridView, face_centre, value, voxel_of


@dataclass
class Combustion:
    ignition: float = 350.0  # K above ambient where fuel starts to burn
    ignition_range: float = 150.0  # K above ignition for the full rate
    burn_rate: float = 8.0  # 1/s at full rate
    heat: float = 1600.0  # K per unit fuel burned
    max_temperature: float = 2200.0  # K above ambient
    soot: float = 0.4  # density per unit fuel burned
    flame: float = 4.0  # flame per unit fuel burned
    expansion: float = 1.2  # volume growth per unit fuel burned

    def __call__(self, solver, dt: float) -> None:
        g = solver.grid
        solver.uses_expansion = True
        wp.launch(k_combust, g.threads, [g.view, g["fuel"], g["temperature"], g["density"], g["flame"], g["expansion"],
                                         self.ignition, max(self.ignition_range, 1e-3), self.burn_rate, self.heat,
                                         self.max_temperature, self.soot, self.flame, self.expansion, dt],
                  device=solver.device)


@wp.kernel
def k_combust(g: GridView, fuel: wp.array(dtype=float), temp: wp.array(dtype=float), dens: wp.array(dtype=float),
              flame: wp.array(dtype=float), expansion: wp.array(dtype=float), ignition: float, ramp_k: float,
              rate: float, heat: float, tmax: float, soot: float, flame_gain: float, grow: float, dt: float):
    n, i, j, k = voxel_of(g, wp.tid())
    f = fuel[n]
    if f <= 0.0:
        return
    ramp = wp.clamp((temp[n] - ignition) / ramp_k, 0.0, 1.0)
    if ramp <= 0.0:
        return
    burn = f * (1.0 - wp.exp(-rate * ramp * dt))
    fuel[n] = f - burn
    temp[n] = wp.min(temp[n] + heat * burn, wp.max(tmax, temp[n]))
    dens[n] = dens[n] + soot * burn
    flame[n] = flame[n] + flame_gain * burn
    expansion[n] = expansion[n] + grow * burn / dt


@dataclass
class Turbulence:
    """Moving divergence-free swirl noise added where the gas is hot (or everywhere, ``heat_scale`` 0)."""

    strength: float = 1.0  # m/s^2 per unit mask
    size: float = 0.25  # metres per swirl
    speed: float = 1.0  # how fast the pattern changes
    heat_scale: float = 1.0 / 300.0  # mask = clamp(temperature * heat_scale + flame, 0, 1)
    seed: int = 0

    def __call__(self, solver, dt: float) -> None:
        if self.strength <= 0.0:
            return
        g = solver.grid
        flame = g["flame"] if "flame" in solver.channels else g["temperature"]
        has_flame = 1 if "flame" in solver.channels else 0
        wp.launch(k_turbulence, g.threads, [g.view, g["temperature"], flame, has_flame, g["u"], g["v"], g["w"],
                                            self.strength, 1.0 / max(self.size, 1e-4), self.speed, self.heat_scale,
                                            self.seed, solver.time, dt], device=solver.device)


@wp.func
def heat_mask(g: GridView, temp: wp.array(dtype=float), flame: wp.array(dtype=float), has_flame: int,
              heat_scale: float, i: int, j: int, k: int) -> float:
    if heat_scale <= 0.0:
        return 1.0
    m = value(g, temp, i, j, k) * heat_scale
    if has_flame != 0:
        m = m + value(g, flame, i, j, k)
    return wp.clamp(m, 0.0, 1.0)


@wp.kernel
def k_turbulence(g: GridView, temp: wp.array(dtype=float), flame: wp.array(dtype=float), has_flame: int,
                 u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float), strength: float,
                 freq: float, speed: float, heat_scale: float, seed: int, time: float, dt: float):
    n, i, j, k = voxel_of(g, wp.tid())
    state = wp.rand_init(seed)
    for axis in range(3):
        a = i
        b = j
        c = k
        if axis == 0:
            a = i - 1
        elif axis == 1:
            b = j - 1
        else:
            c = k - 1
        m = 0.5 * (heat_mask(g, temp, flame, has_flame, heat_scale, i, j, k)
                   + heat_mask(g, temp, flame, has_flame, heat_scale, a, b, c))
        if m > 0.0:
            p = face_centre(g, axis, i, j, k) * freq
            cn = wp.curlnoise(state, wp.vec4(p[0], p[1], p[2], time * speed), wp.uint32(2), 2.0, 0.5)
            dv = strength * m * dt * cn[axis]
            if axis == 0:
                u[n] = u[n] + dv
            elif axis == 1:
                v[n] = v[n] + dv
            else:
                w[n] = w[n] + dv


def flame_decay(lifetime: float) -> float:
    """Decay rate [1/s] of the flame channel for a visible flame ``lifetime`` [s]."""
    return 1.0 / max(lifetime, 1e-3) if math.isfinite(lifetime) else 0.0
