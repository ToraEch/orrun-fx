# SPDX-License-Identifier: GPL-3.0-or-later
"""Sound from any animation of rigid objects: the engine behind the Blender bridge.

Blender (or any tool) bakes its rigid-body simulation into a *sound bake*: each object's mesh, how
it moves frame by frame, its mass and its material. This module turns that into sound with the
same engine Orrun FX uses for its own simulations:

1. **Events from motion.** An object's centre moves smoothly in free fall. When it hits something its
   velocity jumps. The jump, less what gravity did in that frame, is the contact impulse; the
   object nearest along the impulse is what it hit, and the gap closing between frames says when
   within the frame. Objects that stay touching while they move slide or roll.
2. **Modes from meshes.** Solid parts are filled with tetrahedra; parts tagged as thin sheet
   (``form`` "shell") are solved as shells with their ``thickness``.
3. **Rendering** is :func:`orrunfx.audio.modal.render.render`: one stem per sounding object, a mix, a
   preview room or a baked set, ``events.json`` and ``report.json`` (read by the film sound assembly).

The bake file is a plain ``.npz`` so the Blender add-on can write it with only numpy:

* ``fps``, ``frame_start``, ``gravity`` (3,)
* ``names`` (objects,) and, per object ``i``: ``v{i}`` vertices (n, 3) in the object's frame with its
  scale applied, ``f{i}`` triangles (m, 3), ``m{i}`` matrices (frames, 4, 4) rotation and translation
  only, and ``meta`` a JSON list of ``{"name", "dynamic", "mass", "material", "form", "thickness"}``.

A bake can also hold one liquid as particles per frame (Mantaflow FLIP particles, or any particle
system): ``liquid_name``, ``lq_n`` (frames,) particle counts, ``lq_x`` and ``lq_v`` (sum, 3) world
positions and velocities, ``lq_spacing`` (0: measured). Splashing particles trap air bubbles
(:mod:`.bubbles`, the same scoring as Orrun FX's own fluids) and objects plunging in make a plop.

``python -m orrunfx.audio.modal.bridge BAKE.npz --out DIR`` renders a bake.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from ..events import EventList, SoundEvent
from . import materials as M

FORMS = ("solid", "shell")
FORMAT = "orrunfx-sound-bake-1"


@dataclass
class BakedObject:
    name: str
    vertices: np.ndarray  # (n, 3) in the object's frame, scale applied, m
    faces: np.ndarray  # (m, 3) triangles
    matrices: np.ndarray  # (frames, 4, 4) object to world, rotation and translation
    dynamic: bool = True  # moved by the simulation (Blender: Active); static objects are still hit and can ring
    mass: float = 0.0  # kg; 0 = from the material's density and the mesh's volume
    material: str = "auto"  # acoustic material, or auto (steel for dynamic, concrete for static)
    form: str = "solid"  # "solid" or "shell" (sheet metal: thin, meshed as its mid-surface)
    thickness: float = 0.0  # m, for shells

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64).reshape(-1, 3)
        self.matrices = np.ascontiguousarray(self.matrices, dtype=np.float64).reshape(-1, 4, 4)
        if len(self.vertices) < 3 or len(self.faces) < 1:
            raise ValueError(f"{self.name}: a sounding object needs a mesh (at least one triangle)")
        if self.faces.min() < 0 or self.faces.max() >= len(self.vertices):
            raise ValueError(f"{self.name}: a triangle names a vertex that does not exist")
        if not (np.isfinite(self.vertices).all() and np.isfinite(self.matrices).all()):
            raise ValueError(f"{self.name}: vertices and matrices must be finite")
        if self.form not in FORMS:
            raise ValueError(f"{self.name}: form must be one of {FORMS}")
        if self.form == "shell" and not self.thickness > 0:
            raise ValueError(f"{self.name}: a shell needs a thickness")
        if self.mass < 0:
            raise ValueError(f"{self.name}: mass must not be negative")

    def world(self, frame: int) -> np.ndarray:
        m = self.matrices[frame]
        return self.vertices @ m[:3, :3].T + m[:3, 3]

    def to_local(self, frame: int, point) -> np.ndarray:
        m = self.matrices[frame]
        return m[:3, :3].T @ (np.asarray(point, dtype=np.float64) - m[:3, 3])

    def dir_to_local(self, frame: int, d) -> np.ndarray:
        return self.matrices[frame][:3, :3].T @ np.asarray(d, dtype=np.float64)

    def size(self) -> float:
        return float(np.linalg.norm(np.ptp(self.vertices, axis=0)))

    def volume(self) -> float:
        """Signed-tetrahedron volume of the closed mesh (0 for open sheets)."""
        p = self.vertices[self.faces]
        return float(abs(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()) / 6.0)

    def area(self) -> float:
        p = self.vertices[self.faces]
        return float(0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())

    def centroid(self) -> np.ndarray:
        return 0.5 * (self.vertices.min(0) + self.vertices.max(0))


@dataclass
class LiquidBake:
    """A liquid as particles, frame by frame (the count may change as it pours in or drains)."""

    name: str
    counts: np.ndarray  # (frames,) particles in each frame
    x: np.ndarray  # (sum of counts, 3) world positions, m
    v: np.ndarray  # (sum of counts, 3) world velocities, m/s
    spacing: float = 0.0  # m between neighbouring particles; 0 = measure it

    def __post_init__(self):
        self.counts = np.asarray(self.counts, dtype=np.int64).reshape(-1)
        self.x = np.ascontiguousarray(self.x, dtype=np.float64).reshape(-1, 3)
        self.v = np.ascontiguousarray(self.v, dtype=np.float64).reshape(-1, 3)
        if len(self.counts) < 2:
            raise ValueError(f"{self.name}: a liquid needs at least two frames")
        if self.counts.min(initial=0) < 0 or self.counts.sum() != len(self.x) or len(self.x) != len(self.v):
            raise ValueError(f"{self.name}: particle counts do not add up to the positions and velocities given")
        if not (np.isfinite(self.x).all() and np.isfinite(self.v).all()):
            raise ValueError(f"{self.name}: particle positions and velocities must be finite")
        if self.spacing < 0 or not np.isfinite(self.spacing):
            raise ValueError(f"{self.name}: spacing must be 0 (measure) or positive")
        self._start = np.concatenate([[0], np.cumsum(self.counts)])

    def frame(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self._start[k], self._start[k + 1]
        return self.x[a:b], self.v[a:b]

    def measured_spacing(self) -> float:
        """Median distance to the nearest neighbour, in the frame with the most particles."""
        if self.spacing > 0:
            return float(self.spacing)
        from scipy.spatial import cKDTree

        x, _ = self.frame(int(np.argmax(self.counts)))
        if len(x) < 2:
            return 0.04
        d, _ = cKDTree(x).query(x, k=2)
        return float(max(np.median(d[:, 1]), 1e-4))


@dataclass
class BakedScene:
    objects: list[BakedObject]
    fps: float = 24.0
    frame_start: int = 1
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    liquid: LiquidBake | None = None

    def __post_init__(self):
        if not self.fps > 0:
            raise ValueError("fps must be positive")
        if not self.objects and self.liquid is None:
            raise ValueError("the bake has no objects")
        frames = {len(o.matrices) for o in self.objects} | ({len(self.liquid.counts)} if self.liquid else set())
        if len(frames) != 1:
            raise ValueError(f"every object (and the liquid) needs the same number of frames; got {sorted(frames)}")
        names = [o.name for o in self.objects]
        if len(set(names)) != len(names):
            raise ValueError("object names must be unique")
        if self.liquid is not None and self.liquid.name in names:
            raise ValueError(f"the liquid's name {self.liquid.name!r} is also an object's")

    @property
    def frames(self) -> int:
        return len(self.objects[0].matrices) if self.objects else len(self.liquid.counts)

    @property
    def seconds(self) -> float:
        return (self.frames - 1) / self.fps

    def save(self, path: str | Path) -> Path:
        arrays = {"format": np.array(FORMAT), "fps": np.array(self.fps), "frame_start": np.array(self.frame_start),
                  "gravity": np.array(self.gravity, dtype=np.float64),
                  "names": np.array([o.name for o in self.objects]),
                  "meta": np.array(json.dumps([{k: getattr(o, k) for k in ("name", "dynamic", "mass", "material", "form",
                                                                            "thickness")} for o in self.objects]))}  # fmt: skip
        for i, o in enumerate(self.objects):
            arrays[f"v{i}"], arrays[f"f{i}"], arrays[f"m{i}"] = o.vertices, o.faces, o.matrices
        if self.liquid is not None:
            q = self.liquid
            arrays.update(liquid_name=np.array(q.name), lq_n=q.counts, lq_x=q.x, lq_v=q.v, lq_spacing=np.array(q.spacing))
        path = Path(path)
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> BakedScene:
        with np.load(path, allow_pickle=False) as d:
            if "format" in d.files and str(d["format"]) != FORMAT:
                raise ValueError(f"{path} is a {d['format']} file; this Orrun FX reads {FORMAT}")
            missing = {"fps", "meta"} - set(d.files)
            if missing:
                raise ValueError(f"{path} is not a sound bake: it lacks {sorted(missing)}")
            meta = json.loads(str(d["meta"]))
            objs = [BakedObject(m["name"], d[f"v{i}"], d[f"f{i}"], d[f"m{i}"], bool(m.get("dynamic", True)),
                                float(m.get("mass", 0.0)), str(m.get("material", "auto")), str(m.get("form", "solid")),
                                float(m.get("thickness", 0.0))) for i, m in enumerate(meta)]  # fmt: skip
            liquid = None
            if "lq_n" in d.files:
                liquid = LiquidBake(str(d["liquid_name"]) if "liquid_name" in d.files else "liquid", d["lq_n"],
                                    d["lq_x"], d["lq_v"], float(d["lq_spacing"]) if "lq_spacing" in d.files else 0.0)  # fmt: skip
            return cls(objs, float(d["fps"]), int(d["frame_start"]) if "frame_start" in d.files else 1,
                       tuple(float(g) for g in d["gravity"]) if "gravity" in d.files else (0.0, 0.0, -9.81), liquid)  # fmt: skip


# ---------------------------------------------------------------------------------------------
# events from motion
# ---------------------------------------------------------------------------------------------


@dataclass
class MotionSettings:
    impact_speed: float = 0.1  # m/s closing speed below which a touch is not a hit
    contact_gap: float = 0.0  # m; 0 = 2 % of the smaller object's size, at least 5 mm
    slide_speed: float = 0.05  # m/s
    roll_ratio: float = 0.3  # slip below this share of the speed: rolling
    roundness: float = 0.9  # only objects this round about their spin axis roll (a box tipping over does not)
    min_duration: float = 0.08  # s, shortest slide or roll
    surface_samples: int = 4000  # points per object used to find what touches what


def material_name(o: BakedObject) -> str:
    if o.material and o.material != "auto":
        M.acoustic(o.material)  # unknown names fail early
        return o.material
    return "steel" if o.dynamic else "concrete"


def mass_of(o: BakedObject) -> float:
    if o.mass > 0:
        return o.mass
    rho = M.acoustic(material_name(o)).density
    if o.form == "shell":
        return rho * o.thickness * o.area()
    return rho * max(o.volume(), 1e-9)


def _surface_points(o: BakedObject, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Points on the surface and the triangle each lies on: vertices, triangle centres, and samples inside
    big triangles when the mesh is coarse (a ground plane), so nearest-point searches start close."""
    p = o.vertices[o.faces]
    vert_tri = np.zeros(len(o.vertices), dtype=np.int64)
    vert_tri[o.faces[::-1].ravel()] = np.repeat(np.arange(len(o.faces))[::-1], 3)  # some triangle at each vertex
    pts, tri = [o.vertices, p.mean(axis=1)], [vert_tri, np.arange(len(o.faces))]
    k = n - len(o.vertices) - len(o.faces)
    if k > 0:
        rng = np.random.default_rng(0)
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        t = rng.choice(len(p), k, p=area / area.sum())
        a, b = rng.random(k), rng.random(k)
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        pts.append(p[t, 0] + a[:, None] * (p[t, 1] - p[t, 0]) + b[:, None] * (p[t, 2] - p[t, 0]))
        tri.append(t)
    pts, tri = np.vstack(pts), np.concatenate(tri)
    if len(pts) > n:
        keep = np.random.default_rng(0).choice(len(pts), n, replace=False)
        pts, tri = pts[keep], tri[keep]
    return pts, tri


def roundness(points: np.ndarray, axis) -> float:
    """How round the outline of ``points`` is seen along ``axis``: smallest over largest outer radius in 36
    angle bins (1 for a disc or ball, 0.71 for a square box, less for a plank). Only round things roll."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    p = points - 0.5 * (points.min(0) + points.max(0))
    p = p - np.outer(p @ a, a)
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(a, u)
    x, y = p @ u, p @ w
    r = np.hypot(x, y)
    bins = ((np.arctan2(y, x) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    outer = np.zeros(36)
    np.maximum.at(outer, bins, r)
    filled = outer[outer > 0]
    if len(filled) < 30 or filled.max() <= 0:
        return 0.0
    return float(filled.min() / filled.max())


def closest_on_triangle(p, a, b, c) -> np.ndarray:
    """The point of triangle abc nearest p (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    denom = 1.0 / (va + vb + vc)
    return a + ab * (vb * denom) + ac * (vc * denom)


def _bounce(c, v, g, dt, pre: int, post: int, fps: float):
    """One instantaneous bounce between free-flight steps ``pre`` and ``post``: (time, velocity before, after).

    Each free flight is the parabola through the two frames of its step. The bounce is where the two
    parabolas cross (along the change of velocity), inside the frames between the steps.
    """
    t_pre, t_post = pre * dt, post * dt  # start frames of the two steps

    def p(t):  # position on the parabola before
        return c[pre] + v[pre] * (t - t_pre) + 0.5 * g * (t - t_pre) * (t - t_pre - dt)

    def q(t):
        return c[post] + v[post] * (t - t_post) + 0.5 * g * (t - t_post) * (t - t_post - dt)

    change = (v[post] - v[pre]) - g * (t_post - t_pre)
    if np.linalg.norm(change) < 1e-12:
        return None
    n = change / np.linalg.norm(change)
    lo, hi = (pre + 1) * dt, post * dt
    # (p - q) . n is linear in t: solve it from two points
    d_lo, d_hi = (p(lo) - q(lo)) @ n, (p(hi) - q(hi)) @ n
    t_c = lo if abs(d_hi - d_lo) < 1e-15 else lo + (hi - lo) * float(np.clip(d_lo / (d_lo - d_hi), 0.0, 1.0))
    v_pre = v[pre] + g * (t_c - t_pre - 0.5 * dt)
    v_post = v[post] + g * (t_c - t_post - 0.5 * dt)
    return t_c, v_pre, v_post


def events_from_motion(scene: BakedScene, cfg: MotionSettings | None = None) -> EventList:
    """Impacts, slides and rolls of every moving object, with what they touched."""
    cfg = cfg or MotionSettings()
    objs = scene.objects
    F, fps, dt = scene.frames, scene.fps, 1.0 / scene.fps
    g = np.asarray(scene.gravity, dtype=np.float64)
    names = [o.name for o in objs]
    mats = {o.name: material_name(o) for o in objs}
    masses = {o.name: mass_of(o) for o in objs}
    surf = {o.name: _surface_points(o, cfg.surface_samples) for o in objs}
    sizes = {o.name: max(o.size(), 1e-3) for o in objs}
    world_cache: dict[tuple[str, int], tuple] = {}

    def world(o, f):
        """World sample points of o at frame f and their search tree (made once for objects that never move)."""
        from scipy.spatial import cKDTree

        key = (o.name, f if o.dynamic else -1)
        if key not in world_cache:
            m = o.matrices[max(key[1], 0)]
            pts = surf[o.name][0] @ m[:3, :3].T + m[:3, 3]
            moving = [k for k in world_cache if k[1] >= 0]
            if len(moving) > 64:  # frames are visited in order: keep memory flat
                del world_cache[moving[0]]
            world_cache[key] = (pts, cKDTree(pts))
        return world_cache[key]

    def tri_world(o, f, t):
        m = o.matrices[f]
        return o.vertices[o.faces[t]] @ m[:3, :3].T + m[:3, 3]

    def nearest(o, f, exclude=()):
        """(gap, other, point on o, point on other) for the object nearest o at frame f."""
        found = candidates(o, f, exclude)
        return found[0] if found else None

    def candidates(o, f, exclude=()):
        """(gap, other, point on o, point on other) for every object within reach of o at frame f, nearest first."""
        out = []
        mine, _ = world(o, f)
        lo, hi = mine.min(0), mine.max(0)
        for other in objs:
            if other is o or other.name in exclude:
                continue
            theirs, tree = world(other, f)
            reach = sizes[o.name]
            if np.any(theirs.min(0) > hi + reach) or np.any(theirs.max(0) < lo - reach):
                continue
            d, j = tree.query(mine)
            i = int(np.argmin(d))
            # refine on the surfaces themselves: the nearest point of the partner's triangle, then of o's
            tb, ta = surf[other.name][1][j[i]], surf[o.name][1][i]
            pb = closest_on_triangle(mine[i], *tri_world(other, f, tb))
            pa = closest_on_triangle(pb, *tri_world(o, f, ta))
            pb = closest_on_triangle(pa, *tri_world(other, f, tb))
            gap = float(min(d[i], np.linalg.norm(pa - pb)))
            out.append((gap, other, pa, pb))
        return sorted(out, key=lambda x: x[0])

    events: list[SoundEvent] = []
    contacts: dict[str, list[tuple[float, float]]] = {n: [] for n in names}
    hits_by_pair: dict[tuple[str, str], list[float]] = {}
    velocity = {}  # dynamic object -> per-step centre velocity
    for o in objs:
        if o.dynamic and F >= 2:
            cc = np.einsum("fij,j->fi", o.matrices[:, :3, :3], o.centroid()) + o.matrices[:, :3, 3]
            velocity[o.name] = np.diff(cc, axis=0) * fps

    def velocity_at(other, t):
        """Centre velocity of ``other`` at time ``t`` (0 for static objects)."""
        if other.name not in velocity:
            return np.zeros(3)
        vv = velocity[other.name]
        s_ = int(np.clip(np.floor(t * fps + 1e-9) - 1, 0, len(vv) - 1))  # the last step wholly before t
        return vv[s_] + g * (t - (s_ + 0.5) * dt)

    def _impact(o, t_c, v_pre, v_post, f, resting=False):
        change = v_post - v_pre
        if np.linalg.norm(change) < 1e-12:
            return
        n = change / np.linalg.norm(change)  # from what was hit into o
        # what it hit: near o on the frames either side of the moment of contact, and on the side the push
        # came from (a neighbour beside a box landing on the floor is close too, but it did not push it up)
        tol = (cfg.contact_gap or max(0.005, 0.02 * sizes[o.name])) + float(np.linalg.norm(v_pre)) * dt
        frames_ = sorted({int(np.clip(np.floor(t_c * fps + 1e-9), 0, F - 1)), int(np.clip(np.ceil(t_c * fps - 1e-9), 0, F - 1))})
        best = {}
        for ff in frames_:
            for gap, other, pa, pb in candidates(o, ff):
                d = pb - pa
                facing = gap < 1e-3 or float(d @ -n) >= 0.5 * float(np.linalg.norm(d))
                if gap <= tol and facing and (other.name not in best or gap < best[other.name][0]):
                    best[other.name] = (gap, other, pa, pb, ff)
        if not best:
            return  # nothing there to hit: an animated push, not a contact
        gap, other, pa, pb, f = min(best.values(), key=lambda x: x[0])
        closing = float(-((v_pre - velocity_at(other, t_c)) @ n))
        if closing < cfg.impact_speed:
            return
        if resting and closing < 2.0 * float(np.linalg.norm(g)) * dt:  # the support force of resting contact
            return
        key = (min(o.name, other.name), max(o.name, other.name))
        if any(abs(t_c - t0) < 1.5 * dt for t0 in hits_by_pair.get(key, [])):
            return  # the other side of a hit between two moving objects
        hits_by_pair.setdefault(key, []).append(t_c)
        point = 0.5 * (pa + pb)
        events.append(SoundEvent(
            float(t_c), "impact", o.name, other.name, mats[o.name], mats[other.name], tuple(point), tuple(n),
            float(masses[o.name] * (change @ n)), closing, float(np.linalg.norm(v_pre - (v_pre @ n) * n)), 0.0,
            tuple(o.to_local(f, point)), tuple(o.dir_to_local(f, n)),
            tuple(other.to_local(f, point)), tuple(other.dir_to_local(f, -n)),
        ))  # fmt: skip

    for o in objs:
        if not o.dynamic or F < 3:
            continue
        c_loc = o.centroid()
        c = np.einsum("fij,j->fi", o.matrices[:, :3, :3], c_loc) + o.matrices[:, :3, 3]
        v = np.diff(c, axis=0) * fps  # (F-1,) velocity over each frame step
        # angular velocity over each step, from the relative rotation
        R = o.matrices[:, :3, :3]
        rel = np.einsum("fji,fjk->fik", R[:-1], R[1:])  # R_f^T R_{f+1}, in the body frame
        skew = 0.5 * np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]], 1)
        angle = np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))  # the log map:
        scale = np.where(angle > 1e-6, angle / np.maximum(np.sin(angle), 1e-12), 1.0)  # exact for big turns per frame
        w_body = skew * scale[:, None] * fps
        w = np.einsum("fij,fj->fi", R[:-1], w_body)
        gap_tol = cfg.contact_gap or max(0.005, 0.02 * sizes[o.name])
        touching = np.zeros(F, bool)
        partner: list = [None] * F
        for f in range(F):
            hit = nearest(o, f)
            if hit is not None and hit[0] <= gap_tol + 0.5 * np.linalg.norm(v[min(f, F - 2)]) * dt:
                touching[f] = True
                partner[f] = hit
        # impacts. jump[k] is the velocity change around frame k that gravity does not explain. A bounce inside
        # the step from frame s to s + 1 shows as jumps at s and s + 1, with free flight on both sides.
        jump = np.zeros((F, 3))
        jump[1:-1] = v[1:] - v[:-1] - g * dt
        big = np.linalg.norm(jump, axis=1) > 0.25 * cfg.impact_speed
        k = 1
        while k < F - 1:
            if not big[k]:
                k += 1
                continue
            end = k
            while end + 1 < F - 1 and big[end + 1]:
                end += 1
            if end - k <= 1 and k >= 2 and end <= F - 3:
                hit = _bounce(c, v, g, dt, k - 1, end, fps)  # one bounce between free flights
                if hit is not None:
                    t_c, v_pre, v_post = hit
                    _impact(o, t_c, v_pre, v_post, int(round(t_c * fps)))
            else:  # touching for a while (resting, sliding, pushed): look for knocks inside the run
                for f in range(k, end + 1):
                    _impact(o, (f - 0.5) * dt, v[f - 1], v[f] - g * dt, f, resting=True)
            k = end + 1
        # slides and rolls: runs of frames touching the same thing while moving across it
        run = None

        def close(run):
            dur = (run["last"] - run["first"] + 1) * dt
            if dur < cfg.min_duration:
                return
            if run["kind"] == "roll":
                spin = sum(o.dir_to_local(f, 0.5 * (w[f] + w[f - 1])) for f in run["frames"])
                if roundness(surf[o.name][0], spin) < cfg.roundness:
                    return  # a box rocking or tipping over: its knocks are impacts, not a rolling rumble
            f0 = run["first"]
            gap, other, pa, pb = partner[f0]
            n = run["n"]
            point = 0.5 * (pa + pb)
            speeds = np.array(run["speeds"])
            track = tuple((float(f * dt), float(s), float(fn)) for f, s, fn in zip(run["frames"], speeds, run["forces"],
                                                                                   strict=True))  # fmt: skip
            events.append(SoundEvent(
                f0 * dt, run["kind"], o.name, other.name, mats[o.name], mats[other.name], tuple(point), tuple(n),
                float(np.sum(run["forces"]) * dt), 0.0, float(speeds.mean()), float(dur),
                tuple(o.to_local(f0, point)), tuple(o.dir_to_local(f0, n)),
                tuple(other.to_local(f0, point)), tuple(other.dir_to_local(f0, -n)), track,
            ))  # fmt: skip

        for f in range(1, F - 1):
            kind = None
            if touching[f]:
                gap, other, pa, pb = partner[f]
                support = v[f] - v[f - 1] - g * dt
                n = support / np.linalg.norm(support) if np.linalg.norm(support) > 1e-9 else -g / np.linalg.norm(g)
                vel = 0.5 * (v[f] + v[f - 1])
                vt = vel - (vel @ n) * n
                # from the centre straight down to the surface it touches (the partner's surface: a coarse mesh of
                # o itself would put the arm short and add a false slip from the spin)
                contact_arm = ((pb - c[f]) @ n) * n
                slip_v = vt + np.cross(0.5 * (w[f] + w[f - 1]), contact_arm)
                slip_v -= (slip_v @ n) * n
                move, slip = float(np.linalg.norm(vt)), float(np.linalg.norm(slip_v))
                if slip > cfg.slide_speed:
                    kind = "slide"
                elif move > cfg.slide_speed and slip < cfg.roll_ratio * move:
                    kind = "roll"
                force = masses[o.name] * max(float(support @ n), 0.0) * fps
            if run is not None and (kind != run["kind"] or partner[f] is None or partner[f][1] is not run["other"]):
                close(run)
                run = None
            if kind is None:
                continue
            if run is None:
                run = {"kind": kind, "first": f, "last": f, "other": partner[f][1], "n": n, "speeds": [], "forces": [],
                       "frames": []}  # fmt: skip
            run["last"] = f
            run["speeds"].append(slip if kind == "slide" else move)
            run["forces"].append(force)
            run["frames"].append(f)
        if run is not None:
            close(run)
        # contact intervals, for contact damping
        start = None
        for f in range(F):
            if touching[f] and start is None:
                start = f
            if (not touching[f] or f == F - 1) and start is not None:
                end = f if touching[f] else f - 1
                contacts[o.name].append((start * dt, (end + 1) * dt))
                if partner[start] is not None and partner[start][1].name in contacts:
                    contacts[partner[start][1].name].append((start * dt, (end + 1) * dt))
                start = None
    events.sort(key=lambda e: (e.time, e.a, e.b, e.kind))
    return EventList(events, fps, contacts=contacts)


# ---------------------------------------------------------------------------------------------
# liquids
# ---------------------------------------------------------------------------------------------

REFERENCE_SPACING = 0.04  # m: the particle spacing the bubble rate is set for (Orrun FX's own fluid default)


class _Particles:
    """One frame of baked liquid, shaped like the SPH solver as far as :class:`.bubbles.BubbleRecorder` reads it."""

    def __init__(self, spacing: float, extent: np.ndarray, device: str):
        import warp as wp

        wp.init()
        self.h, self.device = 2.0 * spacing, device
        dims = [int(np.clip(np.ceil(e / self.h), 8, 128)) for e in extent]
        self.grid = wp.HashGrid(*dims, device=device)
        self.n, self.x, self.v = 0, None, None

    def set(self, x: np.ndarray, v: np.ndarray):
        import warp as wp

        self.n = len(x)
        self.x = wp.array(x.astype(np.float32), dtype=wp.vec3, device=self.device)
        self.v = wp.array(v.astype(np.float32), dtype=wp.vec3, device=self.device)


def _liquid_top(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, spacing: float) -> float | None:
    """Height of the liquid under an object's footprint (None if there is hardly any there)."""
    m = (x[:, 0] >= lo[0]) & (x[:, 0] <= hi[0]) & (x[:, 1] >= lo[1]) & (x[:, 1] <= hi[1])
    if m.sum() < 5:
        return None
    return float(np.percentile(x[m, 2], 95)) + 0.5 * spacing


def liquid_sound(scene: BakedScene, seed: int = 0, device: str = "cpu", splash_speed: float = 0.2, settings=None):
    """Bubbles of the baked liquid, plus a plop and a splash event for each object plunging in.

    Returns ``(bubbles, splash events)``. Times are seconds from the bake's first frame. ``settings``
    (EntrainmentSettings) defaults to the library's; its rate is per particle at REFERENCE_SPACING.
    """
    from .bubbles import BubbleRecorder, Bubbles, EntrainmentSettings, entry_bubbles

    q = scene.liquid
    if q is None or q.counts.max(initial=0) == 0:
        return Bubbles(), []
    sp = q.measured_spacing()
    cfg = replace(settings) if settings is not None else EntrainmentSettings(seed=seed)
    # air is caught at the surface, in a layer about one particle deep: keep bubbles per unit of surface the same
    # whatever the particle size (rate per particle ~ spacing^2). Finer liquids still resolve more folding.
    cfg.rate *= (sp / REFERENCE_SPACING) ** 2
    ext = np.ptp(q.x, axis=0) + 4 * sp
    parts = _Particles(sp, ext, device)
    rec = None
    dt = 1.0 / scene.fps
    for k in range(1, scene.frames):
        x, v = q.frame(k)
        if len(x) < 8:
            continue
        parts.set(x, v)
        if rec is None:
            rec = BubbleRecorder(parts, cfg)
        rec._interior = None  # the interior neighbour count of this frame (liquids pour in and drain)
        rec.record(k * dt, dt)
    water = rec.bubbles if rec is not None else Bubbles()
    rng = np.random.default_rng(seed + 1)
    splashes = []
    for o in scene.objects:
        if not o.dynamic:
            continue
        was_in = None
        for k in range(scene.frames):
            w = o.world(k)
            lo, hi = w.min(0), w.max(0)
            top = _liquid_top(q.frame(k)[0], lo, hi, sp)
            inside = bool(top is not None and lo[2] < top)
            if was_in is False and inside:
                w0 = o.world(k - 1)
                vz = (lo[2] - w0.min(0)[2]) / dt
                if vz < -splash_speed:
                    # when the bottom crossed the surface within the frame
                    frac = float(np.clip((w0.min(0)[2] - top) / max(w0.min(0)[2] - lo[2], 1e-9), 0.0, 1.0))
                    t = (k - 1 + frac) * dt
                    pos = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), top)
                    speed, mass = float(-vz), mass_of(o)
                    water = water.extend(entry_bubbles(t, pos, speed, mass, float(np.ptp(o.vertices, axis=0).min()), rng))
                    splashes.append(SoundEvent(t, "splash", o.name, q.name, material_name(o), "water", pos, (0.0, 0.0, 1.0),
                                               mass * speed, speed, 0.0))  # fmt: skip
            was_in = inside
    return water, splashes


# ---------------------------------------------------------------------------------------------
# modes and rendering
# ---------------------------------------------------------------------------------------------


@dataclass
class BridgeSettings:
    motion: MotionSettings = field(default_factory=MotionSettings)
    max_modes: int = 64
    voxels: int = 16  # cells along a solid's longest side, at most
    max_voxels: int = 512  # cells in a solid's bounding box, at most (quadratic tets: a few across already bend well)
    shell_cells: int = 0  # 0: shells use their own triangles
    static_sound: bool = True  # static objects (floors, tables) ring too


def voxel_size(vertices, cfg: BridgeSettings) -> float:
    """Cell size for a solid: ``voxels`` along its longest side, coarser if the box would exceed ``max_voxels``,
    but never thicker than its thinnest side (a slab keeps one layer)."""
    ext = np.ptp(np.asarray(vertices, float), axis=0)
    h = max(ext.max() / cfg.voxels, float(np.cbrt(np.prod(np.maximum(ext, 1e-9)) / cfg.max_voxels)))
    return float(min(h, max(ext.min(), 1e-9)))


def object_model(o: BakedObject, cfg: BridgeSettings, rate: int, device: str = "cpu"):
    """The modal model of one baked object (in its own frame), or None if it cannot ring."""
    from . import shell, tetmesh
    from .model import compute_cached

    mat = M.acoustic(material_name(o))
    if o.form == "shell":
        mesh = shell.ShellMesh(o.vertices, o.faces)
        return shell.compute_cached(mesh, mat, o.thickness, cfg.max_modes, 0.45 * rate, spread=True)
    mesh = tetmesh.voxelize(o.vertices, o.faces, voxel_size(o.vertices, cfg))
    if len(mesh.tets) == 0:
        return None
    return compute_cached(mesh, mat, cfg.max_modes, 0.45 * rate, device)


def render_bake(scene: BakedScene, out_dir: str | Path, s=None, cfg: BridgeSettings | None = None,
                device: str = "cpu") -> dict:  # fmt: skip
    """Render a sound bake: one stem per sounding object, mix, events and report (like render_sound)."""
    from .render import SoundSettings, render, write_stems

    s = s or SoundSettings()
    cfg = cfg or BridgeSettings()
    t0 = time.perf_counter()
    events = events_from_motion(scene, cfg.motion)
    t1 = time.perf_counter()
    involved = {e.a for e in events} | ({e.b for e in events} if cfg.static_sound else set())
    models, masses, skipped = {}, {}, []
    for o in scene.objects:
        if o.name not in involved:
            continue
        m = object_model(o, cfg, s.rate, device)
        if m is None or m.count == 0:
            skipped.append(o.name)
            continue
        models[o.name] = m
        if o.dynamic:
            masses[o.name] = mass_of(o)
    events_for = EventList([e for e in events if e.a in models or e.b in models], events.fps, contacts=events.contacts)
    # an event whose moving side cannot ring still rings what it hit: swap so the ringing side is a
    swapped = []
    for e in events_for:
        if e.a not in models and e.b in models and e.local_b is not None:
            e = SoundEvent(e.time, e.kind, e.b, e.a, e.material_b, e.material_a, e.position,
                           tuple(-np.asarray(e.normal)), e.impulse, e.normal_speed, e.tangential_speed, e.duration,
                           e.local_b, e.normal_local_b, e.local_a, e.normal_local_a, e.track)  # fmt: skip
        swapped.append(e)
    events_for.events = swapped
    t2 = time.perf_counter()
    duration = scene.seconds + s.tail
    stems = render(events_for, models, masses, s, duration, device) if models else {}
    water, splashes = liquid_sound(scene, device=device) if scene.liquid is not None and s.liquid else (None, [])
    if water is not None and len(water):
        from .bubbles import render_bubbles

        n = max([len(x) for x in stems.values()] + [int(np.ceil(duration * s.rate)),
                                                     int(np.ceil((water.time.max(initial=0.0) + 0.5) * s.rate))])  # fmt: skip
        stems = {k: np.pad(v, (0, n - len(v))) for k, v in stems.items()}
        stems[scene.liquid.name] = render_bubbles(water, n, s.rate, s.distance, s.water_to_air, device=device)
    events.events = sorted(list(events.events) + splashes, key=lambda e: e.time)
    t3 = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files, gain = write_stems(stems, out, s.rate, s.bits) if stems else ({}, 1.0)
    if s.room and stems:
        from .. import wav
        from .room import add_room

        wet = add_room(np.sum(list(stems.values()), axis=0), s.room, s.rate)
        files["mix_room"] = str(wav.write(out / "mix_room.wav", wet * gain, s.rate, s.bits))
    events.to_json(out / "events.json")
    events.to_csv(out / "events.csv")
    if water is not None:
        (out / "bubbles.json").write_text(json.dumps(water.to_dict()), encoding="utf-8")
    report = {
        "files": sorted(Path(p).name for p in files.values()), "gain": gain, "seconds": duration,
        "fps": scene.fps, "frame_start": scene.frame_start,
        "stems": {n: Path(p).name for n, p in files.items() if n not in ("mix", "mix_room")},
        "events": len(events), "impacts": len(events.of_kind("impact")), "slides": len(events.of_kind("slide")),
        "rolls": len(events.of_kind("roll")), "splashes": len(splashes), "bubbles": len(water) if water is not None else 0,
        "materials": {o.name: material_name(o) for o in scene.objects},
        "silent": skipped, "modes": {n: m.count for n, m in models.items()},
        "peak_pa": {n: float(np.abs(x).max(initial=0.0)) for n, x in stems.items()},
        "timing": {"events": t1 - t0, "modes": t2 - t1, "render": t3 - t2}, "device": device,
        "settings": {"rate": s.rate, "room": s.room, "motion": asdict(cfg.motion), "max_modes": cfg.max_modes},
    }  # fmt: skip
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    from .render import SoundSettings

    p = argparse.ArgumentParser(description="Render a sound bake (from the Blender add-on) to stems.")
    p.add_argument("bake")
    p.add_argument("--out", required=True)
    p.add_argument("--room", default="", help="booth, room, workshop, hangar, or a baked impulse-response .wav")
    p.add_argument("--max-modes", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--tail", type=float, default=2.0, help="seconds of ringing after the last frame")
    a = p.parse_args(argv)
    from .room import check

    try:
        check(a.room)
        scene = BakedScene.load(a.bake)
        report = render_bake(scene, a.out, SoundSettings(room=a.room or None, tail=a.tail),
                             BridgeSettings(max_modes=a.max_modes), a.device)  # fmt: skip
    except (ValueError, KeyError, OSError) as e:
        print(f"error: {e.args[0] if e.args else e}", file=sys.stderr)
        return 2
    json.dump(report, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
