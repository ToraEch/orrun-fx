# SPDX-License-Identifier: GPL-3.0-or-later
"""A sparse gas solver built from the building blocks in ``ops``.

One step: wake tiles where gas is (or is about to be) -> emit from sources -> advect velocity and every
scalar channel (MacCormack, second order) -> reactions (combustion, plugged in by ``reactions``) ->
forces (buoyancy, vorticity confinement, extra forces) -> walls -> pressure projection (MGPCG, with the
expansion reactions ask for) -> dissipation.

Nothing in here is smoke-specific beyond the defaults: channels are named scalar fields, reactions and
forces are callables, so a cloud, storm or spell solver is another ``GasSolver`` with other channels.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import warp as wp
from scipy import ndimage

from . import ops
from .grid import HI_X, HI_Y, HI_Z, LO_X, LO_Y, LO_Z, TileGrid
from .pressure import PressureSolver
from .sources import BOX, SPHERE, k_emit_scalar, k_emit_velocity

SIDES = {"-x": LO_X, "+x": HI_X, "-y": LO_Y, "+y": HI_Y, "-z": LO_Z, "+z": HI_Z}


@dataclass
class Channel:
    """A scalar the gas carries (density, temperature, fuel...)."""

    name: str
    decay: float = 0.0  # 1/s: exponential fade toward 0
    threshold: float = 1.0e-3  # tiles holding more than this stay active
    nonneg: bool = True


@dataclass
class Source:
    """An emitter in solver terms (see ``scene.GasSource`` for the artist-facing one)."""

    shape: int = SPHERE
    transform: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)  # position, quaternion xyzw
    size: tuple = (0.2, 0.2, 0.2)
    values: dict = field(default_factory=dict)  # channel -> amount
    velocity: tuple = (0.0, 0.0, 0.0)
    spin: tuple = (0.0, 0.0, 0.0)
    mode: int = 0  # 0 max, 1 add
    noise: float = 0.0
    noise_size: float = 0.25
    active: bool = True
    seed: int = 0
    attach: str = ""  # body it rides on (the adapter moves it)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        p = np.array(self.transform[:3], dtype=np.float64)
        r = float(self.size[0]) if self.shape == SPHERE else float(np.linalg.norm(self.size))
        return p - r, p + r


@dataclass
class GasSettings:
    lo: tuple = (-1.0, -1.0, 0.0)
    hi: tuple = (1.0, 1.0, 3.0)
    dx: float = 0.05
    closed: int = LO_Z
    gravity: tuple = (0.0, 0.0, -9.81)
    ambient: float = 293.15
    buoyancy: float = 1.0
    smoke_weight: float = 0.0
    vorticity: float = 0.3
    wind: tuple = (0.0, 0.0, 0.0)  # background air velocity [m/s]; everything is carried by it
    pad: int = 1  # tiles kept active around busy ones
    pressure_tolerance: float = 1.0e-4
    pressure_iterations: int = 200
    multigrid: bool = True
    maccormack: bool = True
    seed: int = 0


class GasSolver:
    def __init__(self, settings: GasSettings, channels: list[Channel] | None = None, device: str = "cpu"):
        self.s = settings
        self.device = device
        self.grid = TileGrid(settings.lo, settings.hi, settings.dx, device=device, capacity=64, closed=settings.closed,
                             wind=settings.wind)
        g = self.grid
        self.channels: dict[str, Channel] = {}
        for name in ("u", "v", "w", "u2", "v2", "w2", "solid", "su", "sv", "sw", "pressure", "rhs", "expansion", "tmp_a", "tmp_b",
                     "tmp_c", "cx", "cy", "cz", "cmag", "conf_mask"):
            g.add_field(name)
        g.add_field("kind", wp.int32)
        for c in channels or [Channel("density"), Channel("temperature", threshold=0.5)]:
            self.add_channel(c)
        self.pressure = PressureSolver(g, settings.pressure_tolerance, settings.pressure_iterations,
                                       multigrid=settings.multigrid)
        self.sources: list[Source] = []
        self.reactions: list[Callable[[GasSolver, float], None]] = []  # e.g. combustion
        self.forces: list[Callable[[GasSolver, float], None]] = []  # extra forces (turbulence, fields)
        self.colliders: list[Callable[[GasSolver], None]] = []  # rasterize solids into solid/su/sv/sw
        self.uses_expansion = False
        self.time = 0.0
        self.steps = 0
        self.last = {}

    # -- setup --------------------------------------------------------------
    def add_channel(self, c: Channel) -> None:
        self.channels[c.name] = c
        self.grid.add_field(c.name)

    def __getitem__(self, name: str) -> wp.array:
        return self.grid[name]

    def reset(self) -> None:
        self.grid.set_tiles(np.zeros(self.grid.tiles_shape, dtype=bool))
        self.grid.zero()
        self.time = 0.0
        self.steps = 0

    # -- topology -------------------------------------------------------------
    def wanted_tiles(self) -> np.ndarray:
        g = self.grid
        busy = np.zeros(g.tiles_shape, dtype=bool)
        n = g.n_active
        if n:
            out = wp.zeros(n, dtype=float, device=self.device)
            tiles = g.active_tiles()
            keep = np.zeros(n, dtype=bool)
            for c in self.channels.values():
                f = g[c.name]
                wp.launch(ops.k_tile_activity, n, [g.view, 1, f, f, f, f, out], device=self.device)
                keep |= out.numpy() > c.threshold
            busy[tuple(tiles[keep].T)] = True
        for src in self.sources:
            if src.active:
                lo, hi = src.bounds()
                t = g.tiles_in_box(lo, hi)
                if len(t):
                    busy[tuple(t.T)] = True
        if self.s.pad > 0 and busy.any():
            busy = ndimage.binary_dilation(busy, structure=np.ones((3, 3, 3), bool), iterations=self.s.pad)
        return busy

    def update_tiles(self) -> dict:
        return self.grid.set_tiles(self.wanted_tiles())

    # -- step -----------------------------------------------------------------
    def max_speed(self) -> float:
        g = self.grid
        if not g.n_active:
            return 0.0
        out = wp.zeros(g.n_active, dtype=float, device=self.device)
        wp.launch(ops.k_max_speed, g.n_active, [g.view, g["u"], g["v"], g["w"], out], device=self.device)
        return float(out.numpy().max())

    def step(self, dt: float) -> dict:
        self.update_tiles()
        g = self.grid
        n = g.threads
        if n == 0:
            self.time += dt
            self.steps += 1
            self.last = {"active_tiles": 0, "pressure_iterations": 0}
            return self.last
        d = self.device
        self._emit(dt)
        self._advect(dt)
        g["expansion"].zero_()
        for r in self.reactions:
            r(self, dt)
        self._forces(dt)
        self._walls()
        wp.launch(ops.k_divergence, n, [g.view, g["kind"], g["u"], g["v"], g["w"], g["expansion"],
                                        int(self.uses_expansion), g["rhs"]], device=d)
        info = self.pressure.solve(g["kind"], g["rhs"], g["pressure"])
        wp.launch(ops.k_subtract_gradient, n, [g.view, g["kind"], g["pressure"], g["u"], g["v"], g["w"]], device=d)
        wp.launch(ops.k_enforce_solid, n, [g.view, g["kind"], g["su"], g["sv"], g["sw"], g["u"], g["v"], g["w"]], device=d)
        for c in self.channels.values():
            if c.decay > 0.0:
                wp.launch(ops.k_dissipate, n, [g.view, g[c.name], math.exp(-c.decay * dt)], device=d)
        self.time += dt
        self.steps += 1
        self.last = {"active_tiles": g.n_active, "pressure_iterations": info["iterations"],
                     "pressure_residual": info["residual"]}
        return self.last

    def _emit(self, dt: float) -> None:
        g, d = self.grid, self.device
        for src in self.sources:
            if not src.active:
                continue
            xf = wp.transform(wp.vec3(*src.transform[:3]), wp.quat(*src.transform[3:]))
            size = wp.vec3(*src.size)
            freq = 1.0 / max(src.noise_size, 1e-4)
            for name, amount in src.values.items():
                if name in self.channels and amount != 0.0:
                    wp.launch(k_emit_scalar, g.threads, [g.view, g[name], src.shape, xf, size, float(amount), src.mode,
                                                         dt, src.noise, freq, src.seed, self.time], device=d)
            if any(src.velocity) or any(src.spin):
                wp.launch(k_emit_velocity, g.threads, [g.view, g["u"], g["v"], g["w"], src.shape, xf, size,
                                                       wp.vec3(*src.velocity), wp.vec3(*src.spin)], device=d)

    def _advect_field(self, name: str, axis: int, u, v, w, dt: float, nonneg: bool, out) -> None:
        g, d, n = self.grid, self.device, self.grid.threads
        src = g[name]
        if not self.s.maccormack:
            wp.launch(ops.k_advect, n, [g.view, u, v, w, src, out, dt, axis], device=d)
            return
        fwd, back = g["tmp_a"], g["tmp_b"]
        wp.launch(ops.k_advect, n, [g.view, u, v, w, src, fwd, dt, axis], device=d)
        wp.launch(ops.k_advect, n, [g.view, u, v, w, fwd, back, -dt, axis], device=d)
        wp.launch(ops.k_maccormack, n, [g.view, u, v, w, src, fwd, back, out, dt, axis, int(nonneg)], device=d)

    def _advect(self, dt: float) -> None:
        g = self.grid
        u, v, w = g["u"], g["v"], g["w"]
        # velocity: every component carried by the old velocity, into fresh buffers, then swapped in
        for axis, name in enumerate(("u", "v", "w")):
            self._advect_field(name, axis, u, v, w, dt, False, g[name + "2"])
        for c in self.channels.values():
            out = g["tmp_c"]
            self._advect_field(c.name, 3, u, v, w, dt, c.nonneg, out)
            wp.copy(g[c.name], out)
        for name in ("u", "v", "w"):
            g.fields[name], g.fields[name + "2"] = g.fields[name + "2"], g.fields[name]

    def _forces(self, dt: float) -> None:
        g, d, n, s = self.grid, self.device, self.grid.threads, self.s
        if "temperature" in self.channels or "density" in self.channels:
            temp = g["temperature"] if "temperature" in self.channels else g["tmp_a"]
            dens = g["density"] if "density" in self.channels else g["tmp_b"]
            if "temperature" not in self.channels:
                temp.zero_()
            if "density" not in self.channels:
                dens.zero_()
            wp.launch(ops.k_buoyancy, n, [g.view, temp, dens, g["u"], g["v"], g["w"], wp.vec3(*s.gravity),
                                          max(s.ambient, 1.0), s.buoyancy, s.smoke_weight, dt], device=d)
        if s.vorticity > 0.0:
            self._confinement_mask()
            wp.launch(ops.k_curl, n, [g.view, g["u"], g["v"], g["w"], g["cx"], g["cy"], g["cz"], g["cmag"]], device=d)
            wp.launch(ops.k_confine, n, [g.view, g["cx"], g["cy"], g["cz"], g["cmag"], g["conf_mask"], g["u"], g["v"],
                                         g["w"], s.vorticity, dt], device=d)
        for f in self.forces:
            f(self, dt)

    def _confinement_mask(self) -> None:
        """Where swirls get boosted: everywhere there is smoke or heat (clear air stays calm)."""
        g = self.grid
        m = g["conf_mask"]
        names = [c for c in ("density", "temperature", "flame") if c in self.channels]
        if not names:
            m.fill_(1.0)
            return
        wp.launch(_k_mask, g.threads, [g.view, g[names[0]], g[names[1]] if len(names) > 1 else g[names[0]],
                                       1.0, 1.0 / 50.0, m], device=self.device)

    def _walls(self) -> None:
        g = self.grid
        g["solid"].zero_()
        g["su"].zero_()
        g["sv"].zero_()
        g["sw"].zero_()
        for c in self.colliders:
            c(self)
        wp.launch(ops.k_kinds, g.threads, [g.view, g["solid"], g["kind"]], device=self.device)
        wp.launch(ops.k_enforce_solid, g.threads, [g.view, g["kind"], g["su"], g["sv"], g["sw"], g["u"], g["v"], g["w"]],
                  device=self.device)

    # -- read-out -------------------------------------------------------------
    def divergence(self) -> np.ndarray:
        """Velocity divergence [1/s] in FLUID voxels (tests and diagnostics), active-voxel order."""
        g = self.grid
        wp.launch(ops.k_divergence, g.threads, [g.view, g["kind"], g["u"], g["v"], g["w"], g["expansion"], 0, g["tmp_a"]],
                  device=self.device)
        rhs = g.values("tmp_a")
        return -rhs / (g.dx * g.dx)

    def total(self, name: str) -> float:
        """Sum of a channel times voxel volume (e.g. smoke mass)."""
        return float(self.grid.values(name).astype(np.float64).sum() * self.grid.dx**3)


@wp.kernel
def _k_mask(g: ops.GridView, a: wp.array(dtype=float), b: wp.array(dtype=float), sa: float, sb: float,
            out: wp.array(dtype=float)):
    n, i, j, k = ops.voxel_of(g, wp.tid())
    out[n] = wp.clamp(wp.max(a[n] * sa, b[n] * sb), 0.0, 1.0)
