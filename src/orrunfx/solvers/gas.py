# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas solver adapter: a scene's GasDomain and GasSources on the shared clock.

The gas takes as few steps per frame as its speed allows (CFL), not one per coupling handover: when it
shares the clock with a rigid solver handing over 24 times a frame, the gas still steps 1 to 8 times,
on handovers spread evenly through the frame, so frames end with the gas exactly at frame time.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import warp as wp

from ..gas.combustion import Combustion, Turbulence, flame_decay
from ..coupling.interfaces import BoxColliders, ForceBatch
from ..gas.coupling import GasField, k_box_drag, k_rasterize_boxes
from ..gas.solver import SIDES, Channel, GasSettings, GasSolver, Source
from ..gas.sources import BOX, SPHERE
from ..scene.scene import GasDomain, GasSource, Scene

MIN_SYNC_FPS = 24.0


def _divisor_at_least(n: int, total: int) -> int:
    for d in range(max(1, n), total + 1):
        if total % d == 0:
            return d
    return total


class GasDomainSolver:
    def __init__(self, name: str = "gas"):
        self.name = name
        self.substeps = 1  # handovers it is called on; Simulation matches the other solvers' count
        self.max_dt = None
        self.gas: GasSolver | None = None
        self._colliders: dict[str, BoxColliders] = {}
        self._out: dict[str, ForceBatch] = {}
        self._dt = 1.0 / 24.0

    # -- build ---------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        domains = [d for d in scene.gas_domains if d.solver == self.name]
        if len(domains) != 1:
            raise ValueError(f"gas solver {self.name!r} needs exactly one gas domain, found {len(domains)}")
        dom: GasDomain = domains[0]
        self.domain = dom
        self.device = device
        self.fps = scene.settings.fps
        closed = 0
        for side in dom.closed:
            if side not in SIDES:
                raise ValueError(f"gas domain {dom.name!r}: unknown side {side!r} (use -x, +x, -y, +y, -z, +z)")
            closed |= SIDES[side]
        st = GasSettings(lo=tuple(dom.lo), hi=tuple(dom.hi), dx=dom.voxel_size, closed=closed,
                         gravity=tuple(scene.settings.gravity), ambient=dom.ambient, buoyancy=dom.buoyancy,
                         smoke_weight=dom.smoke_weight, vorticity=dom.vorticity, wind=tuple(dom.wind),
                         seed=scene.settings.seed)
        channels = [Channel("density", decay=dom.dissipation), Channel("temperature", decay=dom.cooling, threshold=0.5)]
        self.scene_sources: list[GasSource] = [s for s in scene.gas_sources if s.solver == self.name]
        self.burns = any(s.fuel > 0.0 for s in self.scene_sources)
        if self.burns:
            channels += [Channel("fuel"), Channel("flame", decay=flame_decay(dom.flame_lifetime))]
        self.gas = GasSolver(st, channels, device=device)
        if self.burns:
            self.gas.reactions.append(Combustion(ignition=dom.ignition, burn_rate=dom.burn_rate, heat=dom.heat,
                                                 max_temperature=dom.max_temperature, soot=dom.soot,
                                                 expansion=dom.expansion))
        # who each source can ride on: collider index by solver, in the order those solvers build them
        self._bodies = {}
        for i, b in enumerate([b for b in scene.rigid_boxes if b.solver == "rigid"]):
            self._bodies[b.name] = ("rigid", i)
        for i, b in enumerate([b for b in scene.animated_boxes if b.solver == "anim"]):
            self._bodies[b.name] = ("anim", i)
        for s in self.scene_sources:
            if s.attach_to and s.attach_to not in self._bodies:
                raise ValueError(f"gas source {s.name!r} rides on {s.attach_to!r}, which is not a rigid or animated box")
        self.gas.colliders.append(self._rasterize)
        if dom.turbulence > 0.0:
            self.gas.forces.append(Turbulence(strength=dom.turbulence, size=dom.turbulence_size,
                                              seed=scene.settings.seed))
        self.reset()

    def _sources(self, frame: int) -> list[Source]:
        out = []
        for i, s in enumerate(self.scene_sources):
            if s.shape not in ("sphere", "box"):
                raise ValueError(f"gas source {s.name!r}: shape must be sphere or box")
            active = frame >= s.start and (s.end < 0 or frame < s.end)
            size = (s.size[0],) * 3 if s.shape == "sphere" else tuple(s.size)
            out.append(Source(shape=SPHERE if s.shape == "sphere" else BOX,
                              transform=(*s.center, 0.0, 0.0, 0.0, 1.0), size=size, attach=s.attach_to,
                              values={"density": s.density, "temperature": s.temperature, "fuel": s.fuel},
                              velocity=tuple(s.velocity), mode=0 if s.mode == "max" else 1, noise=s.noise,
                              noise_size=s.noise_size, active=active, seed=self.gas.s.seed * 7919 + i))
        return out

    def reset(self) -> None:
        self.gas.reset()
        self._calls = 0
        self._acc = 0.0
        self.frame = 0
        self.steps_last_frame = 0
        self._steps_this_frame = 0
        self.gas.sources = self._sources(0)
        self._plan_frame()

    # -- clock -----------------------------------------------------------------
    def calls_per_frame(self) -> int:
        """How often the scheduler calls ``step`` in a frame when ``max_dt`` is not set."""
        frame_dt = 1.0 / self.fps
        return self.substeps * max(1, math.ceil(frame_dt * MIN_SYNC_FPS - 1e-9))

    def _plan_frame(self) -> None:
        """Steps for the coming frame from the fastest gas now (CFL). Planned at the end of the previous
        frame, so the scheduler sees ``max_dt`` before the frame starts."""
        frame_dt = 1.0 / self.fps
        speed = self.gas.max_speed() + float(np.linalg.norm(self.domain.wind))
        n = math.ceil(speed * frame_dt / max(self.domain.cfl * self.domain.voxel_size, 1e-9) - 1e-9)
        n = min(max(n, 1), max(1, self.domain.max_steps))
        calls = self.calls_per_frame()
        if n <= calls:
            self._n = _divisor_at_least(n, calls)  # steps fall evenly on the handovers
            self.max_dt = None
            self._every = calls // self._n
            self._total_calls = calls
        else:
            self._n = calls * math.ceil(n / calls)
            self.max_dt = frame_dt / self._n  # the scheduler splits each handover into n / calls calls
            self._every = 1
            self._total_calls = self._n

    def step(self, dt: float) -> None:
        self._calls += 1
        self._acc += dt
        self._dt = dt
        if self._calls % self._every == 0:
            self._ride()
            self.gas.step(self._acc)
            self._acc = 0.0
            self._steps_this_frame += 1
        if self._calls >= self._total_calls:
            self._calls = 0
            self._acc = 0.0
            self.frame += 1
            self.steps_last_frame = self._steps_this_frame
            self._steps_this_frame = 0
            self.gas.sources = self._sources(self.frame)
            self._plan_frame()

    # -- coupling ----------------------------------------------------------------
    def set_colliders(self, source: str, colliders: BoxColliders) -> None:
        self._colliders[source] = colliders

    def _rasterize(self, gas: GasSolver) -> None:
        g = gas.grid
        for cols in self._colliders.values():
            if cols.count:
                wp.launch(k_rasterize_boxes, g.threads, [g.view, cols.count, cols.transform, cols.half_extents,
                                                         cols.velocity, g["solid"], g["su"], g["sv"], g["sw"]],
                          device=self.device)

    def _ride(self) -> None:
        """Move sources that ride on bodies to where their body is now, with its velocity and spin."""
        cache = {}
        for s, src in zip(self.scene_sources, self.gas.sources, strict=True):
            if not s.attach_to:
                continue
            solver, i = self._bodies[s.attach_to]
            cols = self._colliders.get(solver)
            if cols is None:
                continue  # no coupling rule brings that solver's bodies here yet
            if solver not in cache:
                cache[solver] = (cols.transform.numpy(), cols.velocity.numpy())
            q, qd = cache[solver]
            p, r = np.array(q[i, :3], float), np.array(q[i, 3:], float)
            off = _rotate(r, np.array(s.center, float))
            src.transform = (*(p + off), *r)
            src.velocity = tuple(np.array(s.velocity, float) + qd[i, :3])
            src.spin = tuple(float(x) for x in qd[i, 3:])

    def reaction_forces(self, source: str) -> ForceBatch | None:
        """Air drag of the gas on the bodies of ``source`` (lagged two-way coupling)."""
        cols = self._colliders.get(source)
        if cols is None or not cols.count:
            return None
        out = self._out.get(source)
        if out is None or out.force.shape[0] != cols.count:
            out = self._out[source] = ForceBatch(wp.zeros(cols.count, dtype=wp.vec3, device=self.device),
                                                 wp.zeros(cols.count, dtype=wp.vec3, device=self.device))
        g = self.gas.grid
        if (g.n_active == 0 and not any(self.domain.wind)) or self.domain.drag <= 0.0:
            out.force.zero_()
            return out
        mass = cols.mass if cols.mass is not None else wp.zeros(cols.count, dtype=float, device=self.device)
        wp.launch(k_box_drag, cols.count, [g.view, g["u"], g["v"], g["w"], g["temperature"], float(self.domain.ambient),
                                           cols.transform, cols.half_extents, cols.velocity, mass,
                                           int(cols.mass is not None), float(self._dt), float(self.domain.drag),
                                           out.force, out.torque], device=self.device)
        return out

    def velocity_field(self) -> GasField | None:
        g = self.gas.grid
        return GasField(g.view, g["u"], g["v"], g["w"])

    def graph_safe(self) -> bool:
        return False  # tiles wake and sleep between steps (host bookkeeping)

    # -- read-out --------------------------------------------------------------
    def stats(self) -> dict:
        g = self.gas.grid
        last = self.gas.last
        return {
            "active_tiles": g.n_active,
            "active_voxels": g.voxels,
            "steps_last_frame": self.steps_last_frame,
            "pressure_iterations": last.get("pressure_iterations", 0),
            "smoke": self.gas.total("density"),
            **({"fuel": self.gas.total("fuel"), "flame": self.gas.total("flame"),
                "max_temperature": self.max_value("temperature")} if self.burns else {}),
        }

    def max_value(self, channel: str) -> float:
        v = self.gas.grid.values(channel)
        return float(v.max()) if v.size else 0.0

    def preview(self, max_points: int = 40_000, threshold: float = 0.02):
        """Voxels worth drawing in the viewport: centres (N, 3), smoke density (N,) and heat 0..1 (N,), where
        heat is the flame (or, without fire, temperature over 600 K). Thinned evenly past ``max_points``."""
        g = self.gas.grid
        if not g.n_active:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        dens = g.values("density")
        heat = (np.clip(g.values("flame"), 0.0, 1.0) if "flame" in self.gas.channels
                else np.clip(g.values("temperature") / 600.0, 0.0, 1.0))
        keep = np.flatnonzero((dens > threshold) | (heat > threshold))
        if len(keep) > max_points:
            keep = keep[:: -(-len(keep) // max_points)]
        centres = g.origin + (g.voxel_coords()[keep] + 0.5) * g.dx
        return centres.astype(np.float32), dens[keep].astype(np.float32), heat[keep].astype(np.float32)

    def state_arrays(self) -> list:
        g = self.gas.grid
        return [g[n] for n in ("u", "v", "w", *self.gas.channels)]

    def write_vdb(self, path: str | Path) -> Path:
        """This frame's gas as one OpenVDB file: density, temperature (kelvin above ambient), fuel and flame when
        it burns, velocity."""
        from ..gas.vdb import grids_from_tilegrid, write_vdb

        names = {c: c for c in self.gas.channels}
        names["velocity"] = "velocity"
        grids = grids_from_tilegrid(self.gas.grid, names)
        for gr in grids:
            gr.metadata["orrunfx_ambient"] = float(self.domain.ambient)
        return write_vdb(path, grids)


def _rotate(q, v):
    """Rotate vector v by quaternion q (x, y, z, w)."""
    u, w = q[:3], q[3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)
