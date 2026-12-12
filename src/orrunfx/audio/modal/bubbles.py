# SPDX-License-Identifier: GPL-3.0-or-later
"""Liquid sound: air bubbles caught by splashing water ring as tiny damped oscillators.

Almost all the sound of water is bubbles. A bubble of radius ``r`` rings at its
Minnaert frequency (about 3.3 kHz x mm / r) for a few milliseconds, and its pitch
rises a little as it nears the surface. A pour, a splash or a drip is thousands of
them.

1. :class:`BubbleRecorder` reads the fluid particles once per frame (a Warp kernel over
   the solver's own neighbour grid) and scores each one for trapped air in the style of
   Ihmsen et al. 2012: neighbours rushing towards each other (folding water) and fast
   moving water near the surface trap air. Scores become a bubble count per frame.
2. Each new bubble gets a radius from the power law measured under breaking waves
   (Deane and Stokes 2002: r^-3/2 below the 1 mm Hinze scale, r^-10/3 above), a random
   time within the frame, and a position.
3. :func:`render_bubbles` rings every bubble in a Warp kernel: Minnaert pitch with the
   surface-tension correction, damping from van den Doel 2005, a rising chirp, and a
   level from the bubble's volume pulsation.

Bodies plunging into the water add one large cavity bubble (the "plop") and a burst of
small ones sized by their kinetic energy (:func:`entry_bubbles`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp

RHO_WATER = 1000.0
GAMMA_AIR = 1.4
P0 = 101_325.0  # Pa
SIGMA_WATER = 0.0728  # N/m
R_MIN, R_MAX, R_HINZE = 1.5e-4, 1.2e-2, 1.0e-3  # m


def minnaert_hz(r, p0: float = P0, rho: float = RHO_WATER, sigma: float = SIGMA_WATER, gamma: float = GAMMA_AIR):
    """Resonance of an air bubble of radius ``r`` (m) in water, with surface tension."""
    r = np.asarray(r, dtype=np.float64)
    s = 2.0 * sigma / r
    return np.sqrt(np.maximum(3.0 * gamma * (p0 + s) - s, 0.0) / rho) / (2.0 * np.pi * r)


def bubble_decay(r):
    """Amplitude decay rate (1/s) of a bubble's ring: van den Doel 2005, d = 0.13/r + 0.0072 r^-3/2 (r in m)."""
    r = np.asarray(r, dtype=np.float64)
    return 0.13 / r + 0.0072 * r**-1.5


def sample_radii(n: int, rng: np.random.Generator, r_min: float = R_MIN, r_max: float = R_MAX) -> np.ndarray:
    """Radii from the two-slope power law of bubbles under breaking water (Deane and Stokes 2002)."""
    if n <= 0:
        return np.zeros(0)
    # inverse-CDF sampling on a fine log grid of the piecewise density
    r = np.geomspace(r_min, r_max, 2048)
    pdf = np.where(r < R_HINZE, (r / R_HINZE) ** -1.5, (r / R_HINZE) ** (-10.0 / 3.0))
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(r))])
    cdf /= cdf[-1]
    return np.interp(rng.random(n), cdf, r)


@dataclass
class Bubbles:
    """Bubbles as plain arrays: birth time (s), radius (m), position (world, m)."""

    time: np.ndarray = field(default_factory=lambda: np.zeros(0))
    radius: np.ndarray = field(default_factory=lambda: np.zeros(0))
    position: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    excitation: np.ndarray = field(default_factory=lambda: np.zeros(0))  # initial wall displacement / radius

    def __len__(self) -> int:
        return len(self.time)

    def extend(self, other: "Bubbles") -> "Bubbles":
        return Bubbles(*(np.concatenate([getattr(self, k), getattr(other, k)]) for k in ("time", "radius", "position", "excitation")))

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("time", "radius", "position", "excitation")}

    @classmethod
    def from_dict(cls, d: dict) -> "Bubbles":
        return cls(np.asarray(d["time"], float), np.asarray(d["radius"], float),
                   np.asarray(d["position"], float).reshape(-1, 3), np.asarray(d["excitation"], float))  # fmt: skip


# -- trapped-air potential (device) ---------------------------------------------------------


@wp.kernel
def _air_potential(
    grid: wp.uint64, x: wp.array[wp.vec3], v: wp.array[wp.vec3], h: float, surface_neighbours: float,
    pot: wp.array[float], neigh: wp.array[float],
):  # fmt: skip
    i = wp.tid()
    xi = x[i]
    vi = v[i]
    ta = float(0.0)
    count = float(0.0)
    q = wp.hash_grid_query(grid, xi, h)
    for j in q:
        if j == i:
            continue
        d = xi - x[j]
        r = wp.length(d)
        if r >= h or r < 1.0e-9:
            continue
        w = 1.0 - r / h
        count = count + 1.0
        dv = vi - v[j]
        s = wp.length(dv)
        if s > 1.0e-6:
            # water moving towards its neighbours (folding over itself) traps air; sliding past does not
            ta = ta + s * (1.0 - wp.dot(dv / s, d / r)) * w
    pot[i] = ta
    neigh[i] = count


@dataclass
class EntrainmentSettings:
    rate: float = 4000.0  # bubbles per second per particle at full trapped-air and energy scores
    ta_min: float = 3.0  # m/s of folding motion below which no air is caught
    ta_max: float = 20.0
    ke_min: float = 0.5  # J/kg (v^2/2): water slower than 1 m/s does not trap air (and SPH settling stays silent)
    ke_max: float = 8.0
    surface_fraction: float = 0.75  # a particle with fewer neighbours than this fraction of the interior is at the surface
    excitation: float = 0.01  # initial wall displacement as a fraction of the radius (Longuet-Higgins: ~0.01)
    max_per_frame: int = 20_000
    seed: int = 0


class BubbleRecorder:
    """Turns an SPH fluid's motion into bubbles, one frame at a time. Call ``record(time, dt)`` after each frame."""

    def __init__(self, fluid, settings: EntrainmentSettings | None = None):
        self.fluid = fluid
        self.cfg = settings or EntrainmentSettings()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.bubbles = Bubbles()
        dev = fluid.device
        self._pot = wp.zeros(fluid.n, dtype=float, device=dev)
        self._neigh = wp.zeros(fluid.n, dtype=float, device=dev)
        self._interior = None

    def scores(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(trapped-air score, kinetic-energy score, is-surface) per particle, scores in [0, 1]."""
        f, c = self.fluid, self.cfg
        if self._pot.shape[0] != f.n:  # particle counts can change (baked liquids from other solvers)
            self._pot = wp.zeros(f.n, dtype=float, device=f.device)
            self._neigh = wp.zeros(f.n, dtype=float, device=f.device)
        f.grid.build(f.x, f.h)
        wp.launch(_air_potential, f.n, [f.grid.id, f.x, f.v, f.h, c.surface_fraction, self._pot, self._neigh], device=f.device)
        pot, neigh = self._pot.numpy(), self._neigh.numpy()
        if self._interior is None:
            self._interior = float(np.percentile(neigh, 90)) or 1.0  # the first frame is the calm block
        v = f.v.numpy()
        ke = 0.5 * (v * v).sum(1)
        ta = np.clip((pot - c.ta_min) / (c.ta_max - c.ta_min), 0.0, 1.0)
        ks = np.clip((ke - c.ke_min) / (c.ke_max - c.ke_min), 0.0, 1.0)
        surface = neigh < c.surface_fraction * self._interior
        return ta, ks, surface

    def record(self, time: float, dt: float) -> Bubbles:
        """Bubbles born during the frame that ended at ``time`` (lasting ``dt``)."""
        ta, ks, surface = self.scores()
        expected = self.cfg.rate * ta * ks * surface * dt
        counts = self.rng.poisson(expected)
        total = int(counts.sum())
        if total > self.cfg.max_per_frame:  # keep the loudest-scoring ones' share
            counts = np.floor(counts * self.cfg.max_per_frame / total).astype(int)
            total = int(counts.sum())
        if total == 0:
            return Bubbles()
        idx = np.repeat(np.arange(len(counts)), counts)
        pos = self.fluid.x.numpy()[idx].astype(np.float64)
        b = Bubbles(time - dt + self.rng.random(total) * dt, sample_radii(total, self.rng), pos,
                    np.full(total, self.cfg.excitation))  # fmt: skip
        self.bubbles = self.bubbles.extend(b)
        return b


def entry_bubbles(time: float, position, speed: float, mass: float, size: float, rng: np.random.Generator,
                  excitation: float = 0.01) -> Bubbles:  # fmt: skip
    """A body plunging into water: one cavity bubble about a third of its size, and small ones by energy.

    The cavity pinches off a moment after entry (~ size / speed); the small bubbles spread over that time.
    """
    if speed <= 0 or size <= 0:
        return Bubbles()
    pinch = float(np.clip(size / max(speed, 1e-3), 0.005, 0.2))
    big = float(np.clip(size / 3.0, R_HINZE, 0.03))
    energy = 0.5 * mass * speed * speed
    n_small = int(min(rng.poisson(200.0 * energy), 5000))
    times = np.concatenate([[time + pinch], time + rng.random(n_small) * pinch])
    radii = np.concatenate([[big], sample_radii(n_small, rng)])
    pos = np.repeat(np.asarray(position, dtype=np.float64)[None], n_small + 1, axis=0)
    exc = np.concatenate([[min(0.2, excitation * 3.0)], np.full(n_small, excitation)])
    return Bubbles(times, radii, pos, exc)


# -- rendering -------------------------------------------------------------------------------


@wp.kernel
def _ring_bubbles(
    t0: wp.array[float], f0: wp.array[float], decay: wp.array[float], chirp: wp.array[float], amp: wp.array[float],
    rate: float, n_samples: int, out: wp.array[float],
):  # fmt: skip
    b = wp.tid()
    start = t0[b] * rate
    i0 = int(wp.ceil(start))
    if i0 >= n_samples:
        return
    if i0 < 0:
        i0 = 0
    # ring until 60 dB down
    length = int(6.91 / decay[b] * rate) + 1
    w0 = 2.0 * wp.pi * f0[b]
    for k in range(length):
        i = i0 + k
        if i >= n_samples:
            return
        t = float(i) / rate - t0[b]
        # frequency rises linearly: f(t) = f0 (1 + chirp t); phase is its integral
        phase = w0 * (t + 0.5 * chirp[b] * t * t)
        wp.atomic_add(out, i, amp[b] * wp.exp(-decay[b] * t) * wp.sin(phase))


def bubble_pressure_amplitude(r, excitation, distance: float = 1.0, rho: float = RHO_WATER):
    """Peak pressure (Pa) at ``distance`` of a bubble whose wall swings by ``excitation * r``.

    A pulsating sphere is a monopole: p = rho * (volume acceleration) / (4 pi distance), and
    the volume acceleration of a wall swinging by e*r at angular frequency w is 4 pi r^2 * e r * w^2.
    Heard in air above the water the level is much lower; ``water_to_air`` in the renderer handles that.
    """
    r = np.asarray(r, dtype=np.float64)
    w = 2 * np.pi * minnaert_hz(r)
    return rho * r**3 * np.asarray(excitation) * w * w / distance


def render_bubbles(bubbles: Bubbles, n_samples: int, rate: int = 48_000, distance: float = 1.0,
                   water_to_air: float = 0.03, chirp: float = 0.1, device: str = "cpu") -> np.ndarray:  # fmt: skip
    """Pressure (Pa) of all the bubbles, heard in the air ``distance`` m away.

    ``water_to_air`` is the fraction of the underwater pressure that reaches a listener above the
    surface (sound crossing the water-air boundary loses most of its level; this one number stands
    in for that and is tuned by ear). ``chirp`` is the pitch rise per unit decay (van den Doel's xi).
    """
    out = wp.zeros(max(n_samples, 1), dtype=float, device=device)
    if len(bubbles) == 0 or n_samples <= 0:
        return out.numpy()[:n_samples]
    r = bubbles.radius
    f0 = minnaert_hz(r)
    keep = (f0 < 0.45 * rate) & (bubbles.time < n_samples / rate)
    if not keep.any():
        return out.numpy()[:n_samples]
    d = bubble_decay(r)
    a = bubble_pressure_amplitude(r, bubbles.excitation, distance) * water_to_air
    f32 = lambda x: wp.array(np.ascontiguousarray(x[keep], dtype=np.float32), dtype=float, device=device)  # noqa: E731
    wp.launch(_ring_bubbles, int(keep.sum()),
              [f32(bubbles.time), f32(f0), f32(d), f32(chirp * d), f32(a), float(rate), int(n_samples), out],
              device=device)  # fmt: skip
    return out.numpy()
