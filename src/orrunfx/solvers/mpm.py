# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM Lite in the simulation: sand, snow, mud and jelly bodies (``MpmBody``) in an ``MpmDomain``, simulated on
the sims' Vulkan device by ``orrunfx.mpm.core`` (docs/MPM.md).

Coupling (rules added by Simulation unless the scene says otherwise):
- rigid -> mpm, lagged: boxes and fracture pieces push the material, and its reaction (impulses summed over the
  handover, over its length) goes back to the bodies as forces: a crate sinks into mud, a wall of sand holds a
  box;
- anim -> mpm, field -> mpm, character -> mpm, one way: animated boxes, field parts (read as bricks, no mesh) and
  characters' skin (footprints) push it;
- cloth -> mpm, lagged (surface rule): the garments are a mesh the material stays out of, and what it presses on
  each cloth point goes back as a force (sand poured on a tarp).
The tank is five static boxes; without one, the ground (z = 0) holds the material when the domain says so.

Called once per coupling handover (``substeps`` = the others' count, set by Simulation); each call takes the
substeps the explicit limit needs (orrunfx.mpm.core). Nothing here is Warp but the force batches handed back.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from ..mpm import materials as M
from ..scene.scene import MpmBody, MpmDomain, Scene

WALL = 0.05  # tank wall thickness [m], as the rigid solver's statics
SKIN_EXTRA = 0.0  # extra contact skin round meshes [m] on top of their own


def seed_body(b: MpmBody, spacing: float) -> np.ndarray:
    """Particle places of a body: one at a random place (``seed``) in each cell of a lattice ``spacing`` apart
    through its box (or the ball inside it). Fully random within the cell: with a quarter-spacing jitter the
    lattice's layers and rows survived a collapse as rings and grid lines in the sand (4090 shots, 2026-12-16)."""
    lo, hi = np.asarray(b.lo, np.float64), np.asarray(b.hi, np.float64)
    n = np.maximum(np.floor((hi - lo) / spacing).astype(np.int64), 1)
    if int(np.prod(n)) > 200_000_000:
        raise ValueError(f"MPM body {b.name!r}: {int(np.prod(n)):,} particles; use a bigger domain cell")
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    x = lo + (hi - lo - n * spacing) / 2 + (g.astype(np.float64) + 0.5) * spacing
    rng = np.random.default_rng(int(b.seed))
    x += rng.uniform(-0.5, 0.5, x.shape) * spacing
    if b.shape == "sphere":
        c, r = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-9)
        x = x[(((x - c) / r) ** 2).sum(1) <= 1.0]
    elif b.shape != "box":
        raise ValueError(f"MPM body {b.name!r}: shape {b.shape!r} (box or sphere)")
    return x


def auto_domain(scene: Scene) -> MpmDomain:
    """The domain a scene without one gets: the tank (up to 2 m over it), else the bodies' box widened by 1 m
    each side and 1 m over them, on the ground."""
    if scene.tank is not None:
        lo, hi = np.asarray(scene.tank.lo, float), np.asarray(scene.tank.hi, float)
        return MpmDomain("__mpm_domain", tuple(lo - 0.1), tuple(hi + [0.1, 0.1, 2.0]), ground=False)
    los = np.array([b.lo for b in scene.mpm_bodies], float)
    his = np.array([b.hi for b in scene.mpm_bodies], float)
    lo, hi = los.min(0) - 1.0, his.max(0) + 1.0
    lo[2] = min(0.0, los.min(0)[2]) - 0.1
    return MpmDomain("__mpm_domain", tuple(lo), tuple(hi))


def tank_boxes(scene: Scene, mu: float) -> np.ndarray:
    """The tank's floor and walls as static box records (feel nothing)."""
    if scene.tank is None:
        return np.zeros((0, 24), np.float32)
    lo, hi = np.array(scene.tank.lo, float), np.array(scene.tank.hi, float)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    walls = [((c[0], c[1], lo[2] - WALL), (h[0] + 2 * WALL, h[1] + 2 * WALL, WALL)),
             ((lo[0] - WALL, c[1], c[2]), (WALL, h[1] + 2 * WALL, h[2])),
             ((hi[0] + WALL, c[1], c[2]), (WALL, h[1] + 2 * WALL, h[2])),
             ((c[0], lo[1] - WALL, c[2]), (h[0], WALL, h[2])),
             ((c[0], hi[1] + WALL, c[2]), (h[0], WALL, h[2]))]
    out = np.zeros((len(walls), 24), np.float32)
    for i, (p, e) in enumerate(walls):
        out[i, 0:3], out[i, 6], out[i, 7:10], out[i, 16] = p, 1.0, e, mu
    return out


GRAIN_SPREAD = 0.6  # particle spacings: the ball round each particle its render grains stay in
GRAIN_RADIUS = 0.15  # particle spacings: a drawn grain (Newton's look: about an eighth; finer reads as sand)
OPENED = 0.03  # ln J_p a crumb's particle has dilated by: broken and come apart, not only cracked in place
BROKEN_ON = 0.15  # cohesion below which a snow particle that has come apart shows as crumbs (until it closes up)
SNOW_SURFACE = 1.0  # spacings: snow's skin reaches over the gaps of dilated, broken snow (0.7 left it
# pitted like pumice on the 4090: snow that came apart and sintered back sits ~1.3 spacings apart)
GRAINED_SURFACE = 0.2  # particle spacings: a grained body's surface sits this far out, under its outer grains


class MpmSolver:
    """The scene's MPM bodies in its (first) MPM domain."""

    def __init__(self, name: str = "mpm"):
        self.name = name
        self.substeps = 1  # handovers it is called on; Simulation matches the other solvers' count
        self.max_dt = None
        self.core = None

    @property
    def c(self):
        """The GPU core (after build)."""
        core = self.core
        assert core is not None, "build() the MPM solver first"
        return core

    # -- building ---------------------------------------------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        from ..mpm.core import MpmCore

        self.device = device
        self.scene = scene
        self.bodies: list[MpmBody] = [b for b in scene.mpm_bodies if b.solver == self.name]
        doms = [d for d in scene.mpm_domains if d.solver == self.name]
        dom = doms[0] if doms else auto_domain(scene)
        self.domain = dom
        dx = float(dom.cell)
        if not dx > 0:
            raise ValueError(f"MPM domain {dom.name!r}: cell must be more than 0")
        spacing = dx / 2.0
        lo, hi = np.asarray(dom.lo, np.float64), np.asarray(dom.hi, np.float64)
        if (hi <= lo).any():
            raise ValueError(f"MPM domain {dom.name!r}: hi must be above lo on every axis")
        origin = lo - 3.0 * dx  # the sides' wall nodes sit just outside the box
        nb = np.ceil((hi - lo + 6.0 * dx) / (4.0 * dx)).astype(np.int64)
        xs, vs, mats, slots, plast, recs, waves, hard = [], [], [], [], [], [], [], []
        self.ranges: dict[str, tuple[int, int]] = {}
        n0 = 0
        for b in self.bodies:
            m = M.resolve(b.material, **{k: getattr(b, k) for k in M.OVERRIDES})
            x = seed_body(b, spacing)
            inside = ((x > lo) & (x < hi)).all(1)
            if not inside.all():
                raise ValueError(f"MPM body {b.name!r} reaches outside the MPM domain {dom.name!r}")
            slot = len(recs)
            recs.append(M.record(m, spacing ** 3))
            waves.append(M.wave_speed(m))
            hard.append(m.kind in M.SNOW_KINDS)
            mats.append(m)
            xs.append(x)
            vs.append(np.broadcast_to(np.asarray(b.velocity, np.float64), x.shape))
            slots.append(np.full(len(x), slot, np.uint32))
            plast.append(M.plastic_starts(m, x, int(b.seed)))
            self.ranges[b.name] = (n0, n0 + len(x))
            n0 += len(x)
        self.materials = mats
        cat = (lambda a, w, dt: np.concatenate(a).astype(dt) if a else np.zeros((0, w), dt))
        x, v = cat(xs, 3, np.float32), cat(vs, 3, np.float32)
        ground = 0.0 if (dom.ground and scene.tank is None and lo[2] <= 0.0) else None
        mu = float(dom.friction)
        self.start_lnjp = cat(plast, 2, np.float32).reshape(-1, 2)[:, 0].copy()  # (crumbs: where it opened up)
        self.core = MpmCore(origin, dx, nb, np.stack(recs) if recs else np.zeros((1, 16), np.float32), x, v,
                            np.concatenate(slots) if slots else np.zeros(0, np.uint32),
                            cat(plast, 2, np.float32).reshape(-1, 2), waves or [1.0], hard or [False],
                            gravity=scene.settings.gravity, ground=ground, ground_mu=mu, wall_mu=mu, hi=hi)
        self.static_boxes = tank_boxes(scene, mu)
        self._t = SimpleNamespace(boxes={}, fields=None, meshes={}, surface=None, dt=0.0, pushed=None)
        self.reset()

    def reset(self) -> None:
        self.c.reset()
        self.time = 0.0
        self.frame_calls = 0
        self._t.dt = 0.0

    # -- coupling in ------------------------------------------------------------------------------------------------
    def set_colliders(self, source: str, colliders) -> None:
        from ..coupling.interfaces import BoxColliders, FieldColliders, MeshColliders

        if isinstance(colliders, BoxColliders):
            self._t.boxes[source] = _box_records(colliders)
        elif isinstance(colliders, FieldColliders):
            self._t.fields = colliders
        elif isinstance(colliders, MeshColliders):
            m = colliders.mesh
            pts = m.points.numpy()
            vel = m.velocities.numpy() if m.velocities is not None else np.zeros_like(pts)
            self._t.meshes[source] = (pts, m.indices.numpy().reshape(-1, 3), vel,
                                      np.full(m.indices.shape[0] // 3, colliders.thickness, np.float32),
                                      float(colliders.friction))
        else:
            raise TypeError(f"MPM: colliders of type {type(colliders).__name__} from {source!r}")
        self._t.pushed = None

    def set_surface(self, source: str, surface) -> None:
        """A cloth solver's garments (``surface()``: points, velocities, triangles, thickness per triangle): a mesh
        the material stays out of; what it presses on each point is ``surface_forces``."""
        pts, vel, tris, thick = surface
        self._t.surface = (source, np.asarray(pts), np.asarray(tris).reshape(-1, 3), np.asarray(vel),
                           np.asarray(thick, np.float32).reshape(-1))

    def _push(self) -> None:
        """Hand every collider to the core (once per handover)."""
        t = self._t
        recs, src = [self.static_boxes], [None] * len(self.static_boxes)
        planes, nplanes = [], 0
        for s, (b, pl) in t.boxes.items():
            b = b.copy()
            has = b[:, 18] > 0
            b[has, 17] += nplanes
            planes.append(pl)
            nplanes += len(pl)
            recs.append(b)
            src += [s] * len(b)
        boxes = np.concatenate(recs) if recs else np.zeros((0, 24), np.float32)
        self.c.set_boxes(boxes, np.concatenate(planes) if planes else None)
        self._box_src = src
        meshes = list(t.meshes.values())
        feel = sum(len(m[0]) for m in meshes)
        if t.surface is not None:
            _, pts, tris, vel, thick = t.surface
            meshes.append((pts, tris, vel, thick, 0.5))
        if meshes:
            P, T, V, H = [], [], [], []
            off = 0
            for pts, tris, vel, thick, _ in meshes:
                P.append(pts)
                T.append(tris + off)
                V.append(vel)
                H.append(np.broadcast_to(np.asarray(thick, np.float32) + SKIN_EXTRA, (len(tris),)))
                off += len(pts)
            self.c.set_mesh(np.concatenate(P), np.concatenate(T), np.concatenate(V), np.concatenate(H),
                               float(np.mean([m[4] for m in meshes])), feel_from=feel)
        else:
            self.c.set_mesh(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), 0.0, 0.5)
        f = t.fields
        if f is not None and f.count and f.bricks is not None:
            if getattr(t, "field_version", None) != f.version or getattr(t, "simbricks", None) is None:
                from ..simkit.bricks import SimBricks

                t.simbricks = SimBricks(self.c.dev, f.bricks())
                t.field_version = f.version
            q, qd = f.transform.numpy(), f.velocity.numpy()
            lo, hi = f.lower.numpy(), f.upper.numpy()
            parts = np.zeros((f.count, 24), np.float32)
            parts[:, 0:7], parts[:, 7:13] = q, qd
            parts[:, 13] = np.arange(f.count)
            parts[:, 14], parts[:, 15] = f.thickness, f.friction
            parts[:, 16:19], parts[:, 19:22] = lo - self.c.dx, hi + self.c.dx
            self.c.set_parts(t.simbricks, parts)
        t.pushed = True

    # -- stepping ---------------------------------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        if self._t.pushed is None:
            self._push()
        self.c.run(dt)
        for g in (getattr(self._t, "grains", None) or {}).values():
            g.update(dt)
        self._t.dt = dt
        self._t.pushed = None  # colliders move: hand them over again next call
        self.time += dt
        self.frame_calls += 1

    def graph_safe(self) -> bool:
        return False  # its work runs on the Slang device, not in a Warp graph

    # -- coupling out -----------------------------------------------------------------------------------------------
    def reaction_forces(self, source: str):
        """Forces and torques (about each body's centre) the material gave the bodies of ``source`` over the last
        call, as a Warp force batch on the simulation device."""
        import warp as wp

        from ..coupling.interfaces import ForceBatch

        rec = self._t.boxes.get(source)
        if rec is None or self._t.dt <= 0:
            return None
        imp = self.c.box_impulses()
        src = np.array([s == source for s in getattr(self, "_box_src", [])], bool)
        if not len(imp) or not src.any():
            return None
        body = rec[0][:, 20].astype(np.int64)
        n = int(body.max()) + 1 if len(body) else 0
        f = np.zeros((n, 3), np.float32)
        tq = np.zeros((n, 3), np.float32)
        np.add.at(f, body, imp[src, :3] / self._t.dt)
        np.add.at(tq, body, imp[src, 3:] / self._t.dt)
        return ForceBatch(wp.array(f, dtype=wp.vec3, device=self.device), wp.array(tq, dtype=wp.vec3, device=self.device))

    def surface_forces(self, source: str) -> np.ndarray | None:
        """Two way with cloth: the mean force [N] the material pressed on each cloth point over the last call."""
        s = self._t.surface
        if s is None or s[0] != source or self._t.dt <= 0:
            return None
        imp = self.c.mesh_impulses()
        if not len(imp):
            return None
        return (imp[self.c.feel_from:] / self._t.dt).astype(np.float32)

    # -- results ----------------------------------------------------------------------------------------------------
    def positions(self, name: str | None = None) -> np.ndarray:
        x = self.c.read("x")
        if name is None:
            return x
        a, b = self.ranges[name]
        return x[a:b]

    def velocities(self, name: str | None = None) -> np.ndarray:
        v = self.c.read("v")
        if name is None:
            return v
        a, b = self.ranges[name]
        return v[a:b]

    def colours(self) -> np.ndarray:
        """(n, 3) each particle's material colour (linear RGB), for the viewport."""
        out = np.zeros((self.c.n, 3), np.float32)
        for b, m in zip(self.bodies, self.materials, strict=True):
            a, e = self.ranges[b.name]
            out[a:e] = m.colour
        return out

    def surface_stores(self) -> dict:
        """Each body's surface now as a brick store built on the GPU (orrunfx.mpm.surface): name -> store, made
        once per call of the solver (the viewport and film trace them; caches and exports read them)."""
        from ..mpm.surface import ParticleSurface

        t = self._t
        if getattr(t, "surface_makers", None) is None:
            d = self.domain
            t.surface_makers = {}
            for b, m in zip(self.bodies, self.materials, strict=True):
                a, e = self.ranges[b.name]
                grained = m.grains and not m.grains_broken  # (crumbs over a whole skin: the skin keeps its place)
                t.surface_makers[b.name] = ParticleSurface(self.c, d.lo, d.hi, 0.5 * self.c.dx, first=a, count=e - a,
                                                           radius=m.skin_radius or (GRAINED_SURFACE if grained else
                                                           SNOW_SURFACE if m.kind == "cam_clay" else None),
                                                           kernel=m.skin_kernel or None)
        if getattr(t, "surface_key", None) != self.frame_calls:
            t.surface_stores = {name: mk.store(name, rest=True) for name, mk in t.surface_makers.items()}
            t.surface_key = self.frame_calls
        return t.surface_stores

    def grain_view(self, cap: int = 0) -> dict:
        """Render grains of each grained body (sand): name -> (positions (m, 3), shades (m,), grain radius), every
        k-th past ``cap`` in all. The grains start on the first call and move with every step after it."""
        from ..mpm.grains import RenderGrains

        t = self._t
        if getattr(t, "grains", None) is None:
            sp = 0.5 * self.c.dx
            t.grains = {}
            for b, m in zip(self.bodies, self.materials, strict=True):
                a, e = self.ranges[b.name]
                if m.grains and e > a:
                    t.grains[b.name] = RenderGrains(self.c, a, e - a, m.grains, GRAIN_SPREAD * sp, seed=len(t.grains))
        total = sum(g.n * g.k for g in t.grains.values())
        step = max(1, -(-total // cap)) if cap else 1
        sp = 0.5 * self.c.dx
        out = {}
        for name, g in t.grains.items():
            pos, shade = g.read(step)
            m = self.materials[[b.name for b in self.bodies].index(name)]
            if m.grains_broken:  # crumbs: only the grains of particles that broke (hysteresis: no flicker)
                a, e = self.ranges[name]
                pl = self.c.read("plast")[a:e]
                coh, opened = pl[:, 1], pl[:, 0] - self.start_lnjp[a:e]  # (ln J_p up: it has dilated, opened up)
                shown = getattr(t, "broken", {}).get(name)
                if shown is None:
                    shown = np.zeros(e - a, bool)
                # once broken apart a crumb stays a crumb while it stays apart: healing (sintering at rest)
                # glues crumbs where they lie, it does not close the gaps between them into a skin
                shown = np.where(shown, opened > 0.5 * OPENED, (coh < BROKEN_ON) & (opened > OPENED))
                t.broken = {**getattr(t, "broken", {}), name: shown}
                keep = np.repeat(shown, g.k)[::step]
                pos, shade = pos[keep], shade[keep]
            out[name] = (pos, shade, (m.grain_size or GRAIN_RADIUS) * sp * step ** (1.0 / 3.0))
        return out

    def particle_radius(self) -> float:
        return 0.25 * self.c.dx

    def stats(self) -> dict:
        c = self.c
        return {"particles": int(c.n), "bodies": len(self.bodies), "cell": c.dx, "blocks": c.active_blocks(),
                "pool": int(c.cap), "substeps": int(c.last_substeps), "max_speed": float(c.max_speed),
                "pool_grows": int(c.grows)}

    def state_arrays(self) -> list:
        return []  # not Warp: unstable_solvers reads nonfinite() instead

    def nonfinite(self) -> int:
        x = self.c.read("x")
        return int((~np.isfinite(x)).any(1).sum())

    def close(self) -> None:
        if self.core is not None:
            self.c.close()
            self.core = None


def _box_records(c) -> tuple[np.ndarray, np.ndarray]:
    """BoxColliders as the core's box records (+ their planes), with each collider's body index at [20]."""
    n = int(c.count)
    q = c.transform.numpy().reshape(n, 7)
    h = c.half_extents.numpy().reshape(n, 3)
    qd = c.velocity.numpy().reshape(n, 6)
    body = c.body.numpy().reshape(n)
    out = np.zeros((n, 24), np.float32)
    out[:, 0:7], out[:, 7:10] = q, h
    out[:, 10:13], out[:, 13:16] = qd[:, 0:3], qd[:, 3:6]
    out[:, 16] = 0.5
    mass = c.mass.numpy().reshape(n) if c.mass is not None else np.zeros(n)
    out[:, 19] = (mass > 0).astype(np.float32)  # immovable colliders take nothing back
    out[:, 20] = body
    planes = np.zeros((0, 4), np.float32)
    if c.planes is not None and c.plane_range is not None:
        planes = c.planes.numpy().reshape(-1, 4).astype(np.float32)
        rng = c.plane_range.numpy().reshape(n, 2)
        out[:, 17], out[:, 18] = rng[:, 0], rng[:, 1]
    return out, planes


def default_rules(solvers: dict, rules: list) -> list[dict]:
    """Coupling the scene gets unless it names its own for the MPM solver (see the module docstring)."""
    have = {(r.source, r.target) for r in rules}
    out = []
    if not any(r.target == "mpm" for r in rules):
        for src, mode in (("rigid", "lagged"), ("anim", "one_way"), ("field", "one_way"), ("character", "one_way"),
                          ("cloth", "lagged")):
            if src in solvers and (src, "mpm") not in have:
                out.append({"source": src, "target": "mpm", "mode": mode})
    return out


def check_scene(scene: Scene) -> None:
    """Refuse MPM bodies the solver could not build, before anything is allocated (validate_scene calls it)."""
    from ..core.validate import MAX_PARTICLES

    doms = {d.solver: d for d in scene.mpm_domains}
    total: dict[str, int] = {}
    for b in scene.mpm_bodies:
        dom = doms.get(b.solver)
        cell = float(dom.cell) if dom is not None else auto_domain(scene).cell
        if not cell > 0:
            raise ValueError(f"MPM domain of {b.name!r}: cell must be more than 0")
        n = int(np.prod(np.maximum(np.floor((np.asarray(b.hi, float) - np.asarray(b.lo, float)) / (cell / 2)), 1)))
        total[b.solver] = total.get(b.solver, 0) + n
        if total[b.solver] > MAX_PARTICLES:
            raise ValueError(f"MPM body {b.name!r} brings its solver to ~{total[b.solver]:,} particles; the limit is "
                             f"{MAX_PARTICLES:,} (use a bigger domain cell or smaller bodies)")
    for b in scene.mpm_bodies:
        if b.material not in M.PRESETS:
            raise ValueError(f"MPM body {b.name!r}: material {b.material!r} (one of {', '.join(M.PRESETS)})")
        if any(not math.isfinite(v) for v in (*b.lo, *b.hi, *b.velocity)):
            raise ValueError(f"MPM body {b.name!r}: box and velocity must be finite")
