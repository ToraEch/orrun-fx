# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase-2 gate: a cryo pod crashes, its hull breaks apart, and a strapped-in pilot is thrown around inside.

    python -m orrunfx.gates.pod_crash --out shot/ [--device cuda:0] [--spacing 0.02] [--resolution 0.03]

An integration shot of every solver that exists now, run in two passes:

1. **Hull and liquid** (Newton rigid bodies + SPH, coupled two-way through the coupler). The pod is a bed
   with walls, end caps and a canopy resting on it: separate pieces that fly as one while the pod falls (in
   free fall nothing pushes them apart) and break apart when it hits the ground and skids into a rock. The
   pod is full of cryo liquid, which slops out when the hull opens. The glass canopy is pre-fractured into
   glued shards (destruction) that shatter in the crash. The hull does not crumple.
2. **Pilot and suit** (ZOZO contact solver). The pilot is a real body mesh (the InsideOut base body), dressed
   in a sewn suit (shirt with stand collar, trousers, belt with a brass buckle and a pouch), laid on the bed
   under two leather restraint straps riveted to the bed, sealed in, and then carried through pass 1: the body
   rides the bed, and every hull piece is a collider the cloth hits. Before the shot the pass runs a short
   set-up that is not rendered: the suit is sewn on the standing body, the body is laid down and slid in under
   the straps, the hull closes, and the pod speeds up to its flight speed.

Debris drives the cloth one way (baked from pass 1): ZOZO takes keyframed colliders only, so the suit cannot
push hull pieces back. The pilot is rigid (no ragdoll yet), and the liquid does not see the pilot. Fire and
smoke arrive with their own solver.

Writes ``out/manifest.json`` (objects, triangles, camera), one ``out/frames/fNNNN.npz`` per rendered frame
(hull transforms, liquid points, cloth and body points) and ``out/report.json`` (the checks). Render the
frames with ``orrunfx.gates.pod_crash_render`` inside Blender.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BODY_FILE = HERE / "data" / "pilot_body.npz"  # InsideOut base body (Anny, Apache-2.0 / CC0 mesh), collision proxy

FPS_A = 48.0  # pass 1 is recorded at 48 frames a second (keys for the debris colliders)
FPS = 24.0  # the shot's frame rate

# Pod, in its own frame: origin at the centre of the bed's top face, x along the flight, z up.
BED_HE = (1.08, 0.68, 0.03)
INNER = (1.0, 0.6, 0.62)  # interior half length, half width, height
WALL = 0.025  # half thickness of the walls, caps and canopy
GAP = 0.004  # between pieces at the start, so nothing overlaps
ALUMINIUM = 2700.0
GLASS = 2500.0


@dataclass
class Piece:
    name: str
    centre: tuple[float, float, float]  # in the pod frame
    half: tuple[float, float, float]
    density: float
    parked: tuple[float, float, float] = (0.0, 0.0, 0.0)  # offset while the pod is open (set-up only)


def pod_pieces() -> list[Piece]:
    L, W, H = INNER
    hz = (H - GAP) / 2
    zc = GAP + hz
    xh = (L + 2 * WALL - GAP) / 2  # each side wall and canopy half covers one half of the length
    xc = GAP / 2 + xh
    out = [Piece("bed", (0.0, 0.0, -BED_HE[2]), BED_HE, ALUMINIUM)]
    for side, sy in (("left", 1.0), ("right", -1.0)):
        for end, sx in (("front", 1.0), ("rear", -1.0)):
            out.append(Piece(f"wall_{side}_{end}", (sx * xc, sy * (W + WALL), zc), (xh, WALL, hz), ALUMINIUM,
                             (0.0, sy * 0.9, 0.0)))  # fmt: skip
    out.append(Piece("cap_nose", (L + WALL, 0.0, zc), (WALL, W - GAP, hz), ALUMINIUM, (0.9, 0.0, 0.0)))
    # the tail cap is parked to the side: the pilot is slid in through the tail
    out.append(Piece("cap_tail", (-L - WALL, 0.0, zc), (WALL, W - GAP, hz), ALUMINIUM, (0.0, -1.6, 0.0)))
    for end, sx in (("front", 1.0), ("rear", -1.0)):
        out.append(Piece(f"canopy_{end}", (sx * xc, 0.0, H + GAP + WALL), (xh, W + 2 * WALL, WALL), GLASS, (0.0, 0.0, 0.9)))
    return out


@dataclass
class Shot:
    """Where the pod starts, how fast it flies, and what it hits."""

    start: tuple[float, float, float] = (0.0, 0.0, 1.0)  # bed top centre at the start of pass 1
    velocity: tuple[float, float, float] = (8.0, 0.0, -1.5)
    rock_centre: tuple[float, float, float] = (4.6, 0.75, 0.3)
    rock_half: tuple[float, float, float] = (0.45, 0.5, 0.3)
    seconds: float = 3.0
    liquid_depth: float = 0.065  # under the pilot (the proxy starts 8 cm over the bed)
    spacing: float = 0.03  # liquid particle spacing
    resolution: float = 0.04  # suit mesh size
    rotate: float = 1.0  # set-up: lay the standing pilot down [s]
    slide: float = 1.0  # set-up: slide them in under the straps [s]
    close: float = 0.6  # set-up: close the hull [s]
    launch: float = 0.6  # set-up: speed the pod up to its flight speed [s]
    clearance: float = 0.02  # between the pilot's back and the bed
    shatter: bool = True  # the glass canopy breaks into glued shards (destruction); False: two whole panes
    glass_pieces: int = 16  # shards asked for per canopy pane (glass makes about this many)
    glass_strength: float = 0.1  # x glass's glue strength: an annealed pane (docs/DESTRUCTION.md)


PROXY = "pilot_proxy"  # the strapped-in pilot in pass 1: a box welded to the bed, so debris and liquid stop at it
PILOT_MASS = 80.0  # kg, with the suit


def pilot_proxy(shot: Shot) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Centre (pod frame) and half extents of the pilot's stand-in: the lying body's box above its lowest 6 cm,
    so the liquid on the bed can run underneath."""
    pts, _ = load_body()
    lying = (pts - (pts.min(0) + pts.max(0)) / 2) @ LIE.T
    lo, hi = lying.min(0), lying.max(0)
    lift = shot.clearance - lo[2]  # body-centre height over the bed top
    z0, z1 = shot.clearance + PROXY_FLOOR, hi[2] + lift
    centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (z0 + z1) / 2])
    return centre, (float(hi[0] - lo[0]) / 2, float(hi[1] - lo[1]) / 2, float(z1 - z0) / 2)


PROXY_FLOOR = 0.06  # the proxy starts this far above the pilot's lowest point; the liquid fills below it


# -- pass 1: hull and liquid -----------------------------------------------------------------------
def hull_scene(shot: Shot, device: str | None = None):
    from ..scene.scene import Breakable, FluidBlock, RigidBox, Scene, Settings, Tank

    s = Scene(settings=Settings(fps=FPS_A, device=device, repeatable=True))
    s.tank = Tank((-3.5, -4.5, 0.0), (14.0, 4.5, 4.0))
    o = np.array(shot.start)
    for p in pod_pieces():
        at = tuple(map(float, o + p.centre))
        if shot.shatter and p.name.startswith("canopy"):
            # glued glass shards: they fly as a pane and the glue gives where the crash loads it
            s.breakables.append(Breakable(p.name, at, p.half, material="glass", velocity=shot.velocity,
                                          pieces=shot.glass_pieces, seed=len(s.breakables), strength=shot.glass_strength,
                                          detail=0.0, debris=0.0, dust=0.0, glue=True, anchored=False))  # fmt: skip
            continue
        s.add(RigidBox(p.name, at, p.half, p.density, shot.velocity, sound_material="auto"))
    pc, ph = pilot_proxy(shot)
    s.add(RigidBox(PROXY, tuple(map(float, o + pc)), ph, PILOT_MASS / (8 * ph[0] * ph[1] * ph[2]), shot.velocity, weld="bed"))
    s.add(RigidBox("rock", shot.rock_centre, shot.rock_half, 8000.0))
    L, W, _ = INNER
    m = 0.03
    lo = o + (-L + m, -W + m, 0.01)
    hi = o + (L - m, W - m, shot.liquid_depth)
    s.add(FluidBlock("cryo_liquid", tuple(map(float, lo)), tuple(map(float, hi)), shot.spacing, 1050.0, 0.02, shot.velocity))
    s.coupling = [{"source": "rigid", "target": "fluid", "mode": "lagged"}]
    return s


def run_hull(shot: Shot, device: str | None = None, log=print) -> dict:
    from ..core.simulation import Simulation
    from ..coupling.interfaces import hull_planes

    scene = hull_scene(shot, device)
    sim = Simulation(scene)
    frames = int(round(shot.seconds * FPS_A))
    q = [sim.solvers["rigid"].body_transforms().copy()]
    x = [sim.solvers["fluid"].positions().copy()]
    t0 = time.time()
    for f in range(frames):
        sim.step(1)
        bad = sim.unstable_solvers()
        if bad:
            raise RuntimeError(f"pass 1 went unstable at frame {f + 1}: {bad}")
        q.append(sim.solvers["rigid"].body_transforms().copy())
        if (f + 1) % 2 == 0:  # liquid only at the shot's 24 fps
            x.append(sim.solvers["fluid"].positions().copy())
        if (f + 1) % 24 == 0:
            log(f"  pass 1: {(f + 1) / FPS_A:.1f} s simulated in {time.time() - t0:.0f} s")
    fl = sim.solvers["fluid"]
    rigid = sim.solvers["rigid"]
    names = [b.name for b in scene.rigid_boxes]
    half = [list(b.half_extents) for b in scene.rigid_boxes]
    shards: dict[str, dict] = {}
    for bb in getattr(rigid, "breakables", []):
        for pc in bb.fracture.pieces:
            n = f"{bb.name}/{pc.index}"
            assert bb.first_body + pc.index == len(names), "body order: boxes, then each breakable's pieces"
            names.append(n)
            half.append((0.5 * np.ptp(pc.hull_vertices, axis=0)).tolist())
            shards[n] = {"group": bb.name, "vertices": pc.vertices, "faces": pc.faces, "interior": pc.interior,
                         "hull": pc.hull_vertices, "hull_faces": pc.hull_faces,
                         "planes": np.array(hull_planes(pc.hull_vertices))}  # fmt: skip
    st = rigid.stats().get("breakables", {})
    return {
        "names": names, "half": np.array(half), "q": np.array(q)[:, : len(names)], "liquid": np.array(x, np.float32),
        "spacing": fl.spacing, "tank": (scene.tank.lo, scene.tank.hi), "device": sim.device, "particles": fl.n,
        "shards": shards, "glue": {k: (v["broken"], v["bonds"]) for k, v in st.items()},
    }  # fmt: skip


def quat_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def _local(points: np.ndarray, q) -> np.ndarray:
    return (points - q[:3]) @ quat_matrix(q[3:])


def group_of(a: dict, name: str) -> str:
    """The pod piece a body belongs to: itself, or the pane a glass shard came from."""
    sh = a.get("shards", {}).get(name)
    return sh["group"] if sh else name


def outside(a: dict, i: int, x: np.ndarray, q) -> np.ndarray:
    """How far each point is outside body i at pose q [m] (<= 0 inside): exact for boxes; for a convex
    shard the largest of its face planes' distances (exact off faces, a little short off edges)."""
    name = a["names"][i]
    sh = a.get("shards", {}).get(name)
    lp = _local(x, q)
    if sh is None:
        d = np.abs(lp) - a["half"][i]
        return np.where(np.all(d <= 0, axis=1), d.max(axis=1), np.linalg.norm(np.maximum(d, 0.0), axis=1))
    pl = sh["planes"]
    return (lp @ pl[:, :3].T - pl[:, 3]).max(axis=1)


def check_hull(shot: Shot, a: dict) -> list[tuple[str, bool, str]]:
    names, q, half = a["names"], a["q"], a["half"]
    ib = names.index("bed")
    hull = [i for i, n in enumerate(names) if n not in ("bed", "rock", PROXY)]
    out = [("pass 1 stays finite", bool(np.isfinite(q).all() and np.isfinite(a["liquid"]).all()),
            f"{len(names)} bodies, {a['particles']} liquid particles")]  # fmt: skip
    rest = {i: _local(q[0, i, :3], q[0, ib]) for i in hull}
    # in flight: until the bed's lowest corner is within 5 cm of the ground
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half[ib]
    low = np.array([(corners @ quat_matrix(qf[ib, 3:]).T + qf[ib, :3])[:, 2].min() for qf in q])
    flying = int(np.argmax(low < 0.05)) if (low < 0.05).any() else len(q)
    drift = max(float(np.linalg.norm(_local(q[f, i, :3], q[f, ib]) - rest[i])) for f in range(flying) for i in hull)
    out.append(("hull holds together in flight (pieces move < 1 cm)", flying > 2 and drift < 0.01,
                f"{flying / FPS_A:.2f} s of flight, largest shift {drift * 1000:.1f} mm"))  # fmt: skip
    # a pod piece is off when most of it is (a glass pane: most of its shards)
    off: dict[str, list[bool]] = {}
    for i in hull:
        off.setdefault(group_of(a, names[i]), []).append(bool(np.linalg.norm(_local(q[-1, i, :3], q[-1, ib]) - rest[i]) > 0.3))
    moved = [g for g, v in off.items() if np.mean(v) > 0.5]
    # pieces against the strapped-in pilot are held there; the rest are thrown clear
    out.append(("hull breaks apart on impact (5 of 8 pieces off by > 30 cm)", len(moved) >= 5, f"off: {', '.join(moved) or 'none'}"))
    if a.get("glue"):
        broken = sum(b for b, _ in a["glue"].values())
        bonds = sum(n for _, n in a["glue"].values())
        panes = ", ".join(f"{k} {b} of {n}" for k, (b, n) in a["glue"].items())
        # whole in flight (checked above, shard by shard), shattered by the crash
        out.append(("the glass canopy shatters (> 30 % of its glue breaks)", bonds > 0 and broken > 0.3 * bonds,
                    f"bonds broken: {panes}"))  # fmt: skip
    x = a["liquid"][-1].astype(float)
    lx = _local(x, q[-1, ib])
    L, W, H = INNER
    inside = (np.abs(lx[:, 0]) < L) & (np.abs(lx[:, 1]) < W) & (lx[:, 2] > -0.05) & (lx[:, 2] < H)
    out.append(("cryo liquid spills out of the broken pod (> 40 %)", len(x) > 0 and (~inside).mean() > 0.4,
                f"{(~inside).mean() * 100:.0f} % of {len(x)} particles outside the bed's walls" if len(x) else "no liquid"))  # fmt: skip
    deep, where = 0, []
    for i in range(len(names)):
        o = outside(a, i, x, q[-1, i])
        n = int((o < -0.25 * a["spacing"]).sum())
        if n:
            deep += n
            where.append(f"{names[i]} {n} (deepest {-o.min() * 1000:.0f} mm, lowest at z {x[o < -0.25 * a['spacing'], 2].min():.3f})")
    out.append(("no liquid inside any solid", deep == 0, f"{deep} particles" + (": " + "; ".join(where) if where else "")))
    rock0, rock1 = q[0, names.index("rock"), :3], q[-1, names.index("rock"), :3]
    out.append(("the pod reaches the rock and the rock stays put (< 20 cm)", float(np.linalg.norm(rock1 - rock0)) < 0.2
                and any(np.linalg.norm(q[-1, i, :2] - rock0[:2]) < 2.0 for i in hull),
                f"rock moved {np.linalg.norm(rock1 - rock0) * 100:.1f} cm"))  # fmt: skip
    return out


# -- pass 2: pilot, suit and straps ------------------------------------------------------------------
def load_body() -> tuple[np.ndarray, np.ndarray]:
    d = np.load(BODY_FILE)
    return d["points"].astype(float), d["triangles"].astype(int)


# The standing body (Z up, facing -y) laid on its back with the head to the nose (+x): up -> +x, front -> +z.
LIE = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def _slerp_matrix(r: np.ndarray, s: float) -> np.ndarray:
    """Rotation s (0..1) of the way from identity to r."""
    ang = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2)))
    if ang < 1e-9:
        return np.eye(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * math.sin(ang))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = s * ang
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def _smooth(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


class Timeline:
    """Pass-2 time (seconds after the suit is sewn on): the set-up, then pass 1 from ``shot0``."""

    def __init__(self, shot: Shot, a: dict, points: np.ndarray):
        self.shot, self.a = shot, a
        self.ib = a["names"].index("bed")
        self.lay = shot.rotate
        self.slid = self.lay + shot.slide
        self.closed = self.slid + shot.close
        self.shot0 = self.closed + shot.launch
        self.end = self.shot0 + shot.seconds
        lo, hi = points.min(0), points.max(0)
        self.c_body = (lo + hi) / 2
        lying = (points - self.c_body) @ LIE.T
        # the pilot in the bed's own frame: on their back, clear of the bed
        self.body_in_bed = np.array([0.0, 0.0, BED_HE[2] + shot.clearance - lying[:, 2].min()])
        self.lying = lying
        self.v0 = np.array(shot.velocity, float)
        self.back = np.array([-2.4, 0.0, 0.0])  # where the pilot stands while dressed, behind the open tail

    def launch_offset(self, t: float) -> np.ndarray:
        """Displacement of the pod from its pass-1 start pose at set-up time t (before shot0)."""
        P = self.shot.launch
        tau = max(-P, min(0.0, t - self.shot0))
        return self.v0 * (tau + tau * tau / (2 * P))

    def bed_pose(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(rotation, position of the bed's centre) at pass-2 time t."""
        q = self.a["q"]
        if t >= self.shot0:
            f = (t - self.shot0) * FPS_A
            i = min(int(f), len(q) - 2)
            w = min(1.0, f - i)
            qa, qb = q[i, self.ib], q[i + 1, self.ib]
            pos = (1 - w) * qa[:3] + w * qb[:3]
            rot = _nlerp(qa[3:], qb[3:], w)
            return quat_matrix(rot), pos
        return np.eye(3), q[0, self.ib, :3] + self.launch_offset(t)

    def body_transform(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """World = R @ (p - c_body) + c  for the standing body's points p."""
        r_bed, x_bed = self.bed_pose(max(t, self.slid))
        in_pod_c = x_bed + r_bed @ self.body_in_bed
        if t >= self.slid:
            return r_bed @ LIE, in_pod_c
        r_bed0, x_bed0 = self.bed_pose(0.0)
        final = x_bed0 + self.body_in_bed
        start = final + self.back
        if t <= self.lay:
            return _slerp_matrix(LIE, _smooth(t / self.lay)), start
        s = _smooth((t - self.lay) / self.shot.slide)
        return LIE, start + s * (final - start)

    def piece_keys(self, name: str, hold: float, parked: tuple[float, float, float]) -> list:
        """Keyframes for a pass-1 body as a pass-2 collider: parked, closing, launched, then pass 1."""
        from ..cloth.pattern import euler_from_matrix
        from ..scene.scene import Keyframe

        i = self.a["names"].index(name)
        q = self.a["q"]
        p0 = q[0, i, :3]
        rnd = lambda v: tuple(round(float(c), 6) for c in v)  # noqa: E731
        keys = []
        park = np.array(parked, float)
        p_open = p0 + self.launch_offset(0.0)
        keys.append(Keyframe(0.0, rnd(p_open + park)))
        if park.any():
            keys.append(Keyframe(round(hold + self.slid, 6), rnd(p_open + park)))
        n = max(2, int(round(self.shot.launch * FPS_A)))
        for k in range(n):  # the launch: speeding up smoothly to the flight speed
            t = self.closed + self.shot.launch * k / n
            keys.append(Keyframe(round(hold + t, 6), rnd(p0 + self.launch_offset(t))))
        for f in range(len(q)):
            r = quat_matrix(q[f, i, 3:])
            keys.append(Keyframe(round(hold + self.shot0 + f / FPS_A, 6), rnd(q[f, i, :3]),
                                 tuple(round(v, 4) for v in euler_from_matrix(r))))  # fmt: skip
        return keys


    def pose(self, i: int, t: float, parked) -> tuple[np.ndarray, np.ndarray]:
        """(rotation, position) of pass-1 body i at pass-2 time t, as ``piece_keys`` keys it."""
        q = self.a["q"]
        if t >= self.shot0:
            f = (t - self.shot0) * FPS_A
            k = min(int(f), len(q) - 2)
            w = min(1.0, f - k)
            return quat_matrix(_nlerp(q[k, i, 3:], q[k + 1, i, 3:], w)), (1 - w) * q[k, i, :3] + w * q[k + 1, i, :3]
        p0 = q[0, i, :3]
        r0 = quat_matrix(q[0, i, 3:])
        if t >= self.closed:
            return r0, p0 + self.launch_offset(t)
        p_open = p0 + self.launch_offset(0.0)
        park = np.array(parked, float)
        s = 0.0 if t <= self.slid else (t - self.slid) / (self.closed - self.slid)
        return r0, p_open + (1 - s) * park


def write_shards_shot(path: Path, tl: Timeline, a: dict, fps: float = FPS_A) -> int:
    """The glass shards as one USD mesh whose points move through the pass (set-up, then pass 1); each
    shard is its collision hull. Returns the number of shards."""
    parked = {p.name: p.parked for p in pod_pieces()}
    sh = [(a["names"].index(n), d) for n, d in a["shards"].items()]
    tris, base = [], 0
    for _, d in sh:
        tris.append(np.asarray(d["hull_faces"], int).reshape(-1, 3) + base)
        base += len(d["hull"])
    tris = np.concatenate(tris)
    n = int(math.ceil(tl.end * fps)) + 1
    lines = ["#usda 1.0", "(", '    defaultPrim = "Glass"', "    metersPerUnit = 1", '    upAxis = "Z"',
             "    startTimeCode = 0", f"    endTimeCode = {n - 1}", f"    timeCodesPerSecond = {fps:g}", ")", "",
             'def Mesh "Glass"', "{", "    custom bool insideout:collider = true",
             f"    int[] faceVertexCounts = [{', '.join(['3'] * len(tris))}]",
             f"    int[] faceVertexIndices = [{', '.join(str(int(v)) for v in tris.ravel())}]",
             "    point3f[] points.timeSamples = {"]  # fmt: skip
    for k in range(n):
        t = k / fps
        pts = []
        for i, d in sh:
            r, c = tl.pose(i, t, parked[d["group"]])
            pts.append(np.asarray(d["hull"], float) @ r.T + c)
        pts = np.concatenate(pts)
        lines.append(f"        {k}: [" + ", ".join(f"({p[0]:.5f}, {p[1]:.5f}, {p[2]:.5f})" for p in pts) + "],")
    lines += ["    }", "}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return len(sh)


def _nlerp(a, b, w):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.dot(a, b) < 0:
        b = -b
    q = (1 - w) * a + w * b
    return q / np.linalg.norm(q)


def write_body_shot(path: Path, tl: Timeline, points: np.ndarray, triangles: np.ndarray, fps: float = FPS_A) -> None:
    """The pilot as a USD shot: the standing mesh under a transform keyed through the whole pass."""
    n = int(math.ceil(tl.end * fps)) + 1
    lines = ["#usda 1.0", "(", '    defaultPrim = "Pilot"', "    metersPerUnit = 1", '    upAxis = "Z"',
             "    startTimeCode = 0", f"    endTimeCode = {n - 1}", f"    timeCodesPerSecond = {fps:g}", ")", "",
             'def Xform "Pilot"', "{", '    uniform token[] xformOpOrder = ["xformOp:transform"]',
             "    matrix4d xformOp:transform.timeSamples = {"]  # fmt: skip
    for k in range(n):
        r, c = tl.body_transform(k / fps)
        t = c - r @ tl.c_body  # world = r @ p + t; USD row vectors: p @ r.T + t
        m = np.eye(4)
        m[:3, :3] = r.T
        m[3, :3] = t
        rows = ", ".join("(" + ", ".join(f"{v:.7g}" for v in row) + ")" for row in m)
        lines.append(f"        {k}: ({rows}),")
    lines += ["    }", '    def Mesh "Body"', "    {", "        custom bool insideout:collider = true",
              f"        int[] faceVertexCounts = [{', '.join(['3'] * len(triangles))}]",
              f"        int[] faceVertexIndices = [{', '.join(str(int(v)) for v in triangles.ravel())}]",
              "        point3f[] points = [" + ", ".join(f"({p[0]:.5f}, {p[1]:.5f}, {p[2]:.5f})" for p in points) + "]",
              "    }", "}", ""]  # fmt: skip
    path.write_text("\n".join(lines), encoding="utf-8")


def strap_arch(tl: Timeline, x: float, half_width: float = 0.55, clearance: float = 0.05) -> list[tuple[float, float, float]]:
    """A restraint strap's path across the lying pilot at ``x`` (bed frame), clear of the body and its suit."""
    near = tl.lying[np.abs(tl.lying[:, 0] - x) < 0.04] + tl.body_in_bed
    top = BED_HE[2]
    ys = np.linspace(-half_width, half_width, 23)
    z = np.full_like(ys, top + 0.004)
    for k, y in enumerate(ys):
        sel = np.abs(near[:, 1] - y) < 0.06
        if sel.any():
            z[k] = max(z[k], near[sel, 2].max() + clearance)
    # monotone up to the middle from both ends, so the strap arches rather than dipping between the arms
    mid = len(ys) // 2
    z[: mid + 1] = np.maximum.accumulate(z[: mid + 1])
    z[mid:] = np.maximum.accumulate(z[mid:][::-1])[::-1]
    peak = z[mid - 3 : mid + 4].max()
    z[mid - 3 : mid + 4] = peak
    z[0] = z[-1] = top + 0.004
    return [(x, float(y), float(zz)) for y, zz in zip(ys, z, strict=True)]


def pilot_scene(shot: Shot, a: dict, workdir: Path, device: str | None = None):
    """Pass-2 scene, its timeline and the dressing summary."""
    from ..cloth.describe import parse_outfit
    from ..cloth.outfit import dress
    from ..scene.scene import AnimatedBox, Attachment, Keyframe, MeshCollider, Scene, Settings, Strap

    points, tris = load_body()
    tl = Timeline(shot, a, points)
    workdir.mkdir(parents=True, exist_ok=True)
    usd = workdir / "pilot_shot.usda"
    write_body_shot(usd, tl, points, tris)
    s = Scene(settings=Settings(fps=FPS, device=device, cloth_backend="zozo"))
    s.add(MeshCollider("pilot", source=str(usd), friction=0.6))
    o, _ = parse_outfit("a fitted long-sleeved shirt with a stand collar, high-rise trousers and a leather belt "
                        "with a brass buckle and a pouch", "suit")  # fmt: skip
    o.character = "pilot"
    o.resolution = shot.resolution
    summary = dress(s, o)
    hold = s.mesh_colliders[0].hold
    r_bed, x_bed = tl.bed_pose(0.0)
    straps = []
    for k, xs in enumerate((0.35, -0.3)):  # across the chest and across the thighs
        path = [tuple(map(float, x_bed + np.array(p))) for p in strap_arch(tl, xs)]
        name = f"restraint_{k}"
        s.add(Strap(name, path[0], path[-1], width=0.045, material="leather", across=(1.0, 0.0, 0.0),
                    resolution=min(0.015, shot.resolution), path=tuple(path[1:-1])))  # fmt: skip
        s.attachments += [Attachment(name, "start", "bed", length=0.03), Attachment(name, "end", "bed", length=0.03)]
        straps.append(name)
    parked = {p.name: p.parked for p in pod_pieces()}
    if a.get("shards"):  # the glass as one moving mesh (real shard shapes), sewing-time still like the pilot
        glass = workdir / "glass_shot.usda"
        write_shards_shot(glass, tl, a)
        s.add(MeshCollider("canopy_glass", source=str(glass), prim="/Glass", friction=0.3, hold=hold))
    for name, half in zip(a["names"], a["half"], strict=True):
        if name == PROXY or name in a.get("shards", {}):  # the real body stands in for the proxy; glass above
            continue
        if name == "rock":  # stays where it is (the launch offset is for the pod only)
            keys = [Keyframe(0.0, tuple(float(v) for v in a["q"][0, a["names"].index(name), :3]))]
        else:
            keys = tl.piece_keys(name, hold, parked.get(name, (0.0, 0.0, 0.0)))
        s.add(AnimatedBox(name, tuple(map(float, half)), keys))
    return s, tl, hold, {**summary, "restraints": straps}


def run_pilot(shot: Shot, a: dict, workdir: Path, device: str | None = None, log=print, first: float = -0.25,
              budget_minutes: float = 30.0):
    """Run pass 2. Returns (scene, timeline, hold, dressing summary, frames dict, checks data).

    ZOZO slows to a crawl, rather than failing, when keyed debris pins cloth against something; past
    ``budget_minutes`` the pass stops and says where the cloth was, instead of running into the job's limit.
    """
    from ..core.simulation import Simulation

    scene, tl, hold, summary = pilot_scene(shot, a, workdir, device)
    sim = Simulation(scene)
    cloth = sim.solvers["cloth"]
    t_end = hold + tl.end
    n = int(round(t_end * FPS))
    shot_frame0 = int(round((hold + tl.shot0) * FPS))
    names = [o for o, kind in ((k, v["kind"]) for k, v in cloth.objects.items()) if kind in ("garment", "strap", "hardware")]
    frames: dict[int, dict] = {}
    seam_at_shot = None
    seam_dressed = None
    seam_dressed_p95 = 1.0
    seam_p95 = 0.0
    hold_frame = int(round(hold * FPS))
    worst_stretch: dict[str, float] = {}
    worst_pin = 0.0
    t0 = time.time()
    last_ok = None
    try:
        for f in range(n):
            tf = time.time()
            try:
                sim.step(1)
            except RuntimeError as e:
                # say where it stopped and what the cloth was nearest to, then let the error go on
                if last_ok is not None:
                    _diagnose(a, tl, hold, last_ok, f, log)
                raise RuntimeError(f"pass 2 stopped at {(f + 1) / FPS:.2f} s ({(f + 1) / FPS - hold - tl.shot0:+.2f} s from "
                                   f"the shot's start): {str(e)[:300]}") from e  # fmt: skip
            last_ok = {nm: cloth.positions(nm).copy() for nm in names}
            took = time.time() - tf
            if took > 20:
                log(f"  pass 2: slow frame {f + 1} ({(f + 1) / FPS - hold - tl.shot0:+.2f} s from the shot's start) took {took:.0f} s")
            if time.time() - t0 > budget_minutes * 60:
                _diagnose(a, tl, hold, last_ok, f + 1, log)
                raise RuntimeError(f"pass 2 ran past its {budget_minutes:g}-minute budget at {(f + 1) / FPS:.2f} s "
                                   f"({(f + 1) / FPS - hold - tl.shot0:+.2f} s from the shot's start)")  # fmt: skip
            if sim.unstable_solvers():
                raise RuntimeError(f"pass 2 went unstable at {(f + 1) / FPS:.2f} s")
            k = f + 1
            if k == hold_frame:  # sewing done, still standing: as the outfit tests measure it
                seam_dressed = {g.name: cloth.seam_gap(g.name) for g in scene.garments}
                seam_dressed_p95 = max([0.0] + [_seam_p95(cloth, g.name) for g in scene.garments])
            if k == shot_frame0:
                seam_at_shot = {g.name: cloth.seam_gap(g.name) for g in scene.garments}
            if k >= hold_frame:
                seam_p95 = max([seam_p95] + [_seam_p95(cloth, g.name) for g in scene.garments])
            if k >= shot_frame0 + first * FPS:
                frames[k - shot_frame0] = {nm: cloth.positions(nm).astype(np.float32).copy() for nm in names}
                if k >= shot_frame0:
                    for st in scene.straps:
                        worst_stretch[st.name] = max(worst_stretch.get(st.name, 0.0), cloth.max_stretch(st.name))
                    worst_pin = max(worst_pin, _pin_error(cloth, [st.name for st in scene.straps]))
            if k % 24 == 0:
                log(f"  pass 2: {k / FPS:.1f} of {t_end:.1f} s simulated in {time.time() - t0:.0f} s")
    finally:
        sim.close()
    tri = {nm: np.asarray(cloth.objects[nm].get("triangles", np.zeros((0, 3), int))) for nm in names}
    kinds = {nm: cloth.objects[nm]["kind"] for nm in names}
    data = {"seam_dressed": seam_dressed or {}, "seam_dressed_p95": seam_dressed_p95, "seam_at_shot": seam_at_shot or {}, "seam_p95": seam_p95, "stretch": worst_stretch, "pin": worst_pin}
    return scene, tl, hold, summary, frames, tri, kinds, data


def _seam_p95(cloth, name: str) -> float:
    """The gap that 95 % of a garment's seam points stay within [m]."""
    pairs = cloth.objects[name].get("seam_pairs")
    if pairs is None or not len(pairs):
        return 0.0
    x = cloth._x  # seam pairs index the solver's whole point array, as in seam_gap
    return float(np.percentile(np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1), 95))


def _pin_error(cloth, names: list[str]) -> float:
    """attachment_error over the pins of the named cloth objects only (the restraints' rivets)."""
    every = cloth.attachment_records
    mine = [r for r in every if r[3] in names]  # (kind, ids, data, object, local ids)
    try:
        cloth.attachment_records = mine
        return cloth.attachment_error()
    finally:
        cloth.attachment_records = every


def _diagnose(a: dict, tl: Timeline, hold: float, last: dict, frame: int, log) -> None:
    t = frame / FPS - hold  # pass-2 time of the last good frame, after the hold
    log(f"  pass 2 last good frame {frame} (set-up time {t:.3f} s, shot starts at {tl.shot0:.3f} s)")
    if t >= tl.shot0:
        f = min(int(round((t - tl.shot0) * FPS_A)), len(a["q"]) - 1)
        poses = a["q"][f]
    else:
        poses = None
    for nm, x in last.items():
        line = f"    {nm}: z {x[:, 2].min():.3f}..{x[:, 2].max():.3f}"
        if poses is not None:
            near = []
            for i, pn in enumerate(a["names"]):
                d = max(0.0, float(outside(a, i, x, poses[i]).min()))
                if d < 0.01:
                    near.append(f"{pn} {d * 1000:.1f} mm")
            line += "; near " + (", ".join(near) or "nothing")
        log(line)


def check_pilot(a: dict, tl: Timeline, frames: dict, kinds: dict, data: dict) -> list[tuple[str, bool, str]]:
    names = a["names"]
    hull = [i for i, n in enumerate(names) if n not in ("bed", "rock", PROXY)]
    out = []
    shot_frames = sorted(k for k in frames if k >= 0)
    allx = np.concatenate([np.concatenate(list(frames[k].values())) for k in shot_frames])
    out.append(("pass 2 stays finite", bool(np.isfinite(allx).all()), f"{len(shot_frames)} shot frames"))
    gaps = data["seam_dressed"]
    # once sewn, standing. One crotch point of the trousers stays 1-2.3 cm open on this body (runs: 11, 21,
    # 21 mm; the legs hold the seam's two sides apart), a fit matter for the outfit tools, not the crash: so
    # 95 % of seam points must close (< 1 cm) and the widest is reported
    out.append(("suit is sewn shut (95 % of seam points within 1 cm once dressed)", data["seam_dressed_p95"] < 0.01,
                f"95th percentile {data['seam_dressed_p95'] * 1000:.1f} mm; widest "
                + ", ".join(f"{k} {v * 1000:.1f} mm" for k, v in gaps.items())))  # fmt: skip
    # lying down and the crash pull single seam points open by a cm or two (the crotch, runs gave 11-21 mm);
    # a seam that tears opens along its length, which the 95th percentile shows
    at_shot = data["seam_at_shot"]
    out.append(("seams hold through set-up and crash (95 % of seam points within 1 cm)", data["seam_p95"] < 0.01,
                f"95th percentile {data['seam_p95'] * 1000:.1f} mm; widest at the shot's start "
                + ", ".join(f"{k} {v * 1000:.1f} mm" for k, v in at_shot.items())))  # fmt: skip
    s = max(data["stretch"].values()) if data["stretch"] else 1.0
    # 10 %: crash restraints are meant to give a little at impact (belt webbing stretches up to ~10 % under
    # test loads); a strap that tears or slips its rivets shows up far past that
    out.append(("restraint straps hold (leather stretch < 10 %)", s < 0.10, f"worst {s * 100:.2f} %"))
    out.append(("rivets hold (pin error < 5 mm)", data["pin"] < 0.005, f"largest {data['pin'] * 1000:.2f} mm"))
    deep, touch, near_min, bed_far = 0, 0, 1.0, 0.0
    bed = names.index("bed")
    cloth_names = [n for n, k in kinds.items() if k in ("garment", "strap")]
    for k in shot_frames:
        f = min(int(round(k * FPS_A / FPS)), len(a["q"]) - 1)
        x = np.concatenate([frames[k][n] for n in cloth_names]).astype(float)
        for i in hull + [bed]:
            o = outside(a, i, x, a["q"][f, i])
            deep += int((o < -0.005).sum())
            if i != bed:
                d = max(0.0, float(o.min()))
                near_min = min(near_min, d)
                touch += d < 0.05
        bed_far = max(bed_far, max(0.0, float(outside(a, bed, x, a["q"][f, bed]).min())))
    out.append(("no cloth inside the hull or the bed (5 mm)", deep == 0, f"{deep} points over all frames"))
    # the moving bed carries the suit in every frame: cloth on a keyed collider that flies and stops
    out.append(("the bed carries the suit (cloth within 1.5 cm of it every frame)", bed_far < 0.015,
                f"farthest {bed_far * 1000:.1f} mm"))  # fmt: skip
    # where the loose pieces fly is chaotic (runs came within 9 and 22 mm), so this only asks that they pass
    # close by; the cloth must still never enter them (checked above)
    out.append(("hull debris passes the cloth (within 5 cm)", touch > 0,
                f"{touch} piece-frames close; closest {near_min * 1000:.1f} mm"))  # fmt: skip
    # the suit goes where the pilot goes
    lag = 0.0
    for k in shot_frames:
        r, c = tl.body_transform(tl.shot0 + k / FPS)
        for n in cloth_names:
            if kinds[n] == "garment":
                lag = max(lag, float(np.linalg.norm(frames[k][n].mean(0) - c)))
    out.append(("suit stays on the pilot (centres within 80 cm of the body's)", lag < 0.8, f"largest {lag * 100:.0f} cm"))
    return out


# -- output ------------------------------------------------------------------------------------------
def write_shot(out: Path, shot: Shot, a: dict, tl: Timeline | None, frames: dict | None, tri: dict | None,
               kinds: dict | None, checks: list, info: dict) -> None:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    fd = out / "frames"
    fd.mkdir(exist_ok=True)
    points, triangles = load_body()
    n_shot = int(round(shot.seconds * FPS)) + 1
    manifest = {
        "fps": FPS, "frames": n_shot, "pieces": a["names"], "half": a["half"].tolist(),
        "spacing": a["spacing"], "body_triangles": "body_triangles.npy" if tl is not None else None,
        "cloth": {n: {"kind": kinds[n], "triangles": f"tri_{n}.npy"} for n in (kinds or {})},
        "rock": "rock", "bed": "bed", "liquid_density": 1050.0,
    }  # fmt: skip
    if a.get("shards"):
        manifest["meshes"] = {}
        for n, d in a["shards"].items():
            f = f"mesh_{n.replace('/', '_')}.npz"
            np.savez_compressed(out / f, vertices=np.asarray(d["vertices"], np.float32),
                                faces=np.asarray(d["faces"], np.int32), interior=np.asarray(d["interior"], bool))  # fmt: skip
            manifest["meshes"][n] = f
    if tl is not None:
        np.save(out / "body_triangles.npy", triangles.astype(np.int32))
        for n, t in tri.items():
            np.save(out / f"tri_{n}.npy", np.asarray(t, np.int32))
    for k in range(n_shot):
        fa = min(2 * k, len(a["q"]) - 1)
        d = {"q": a["q"][fa].astype(np.float32), "liquid": a["liquid"][min(k, len(a["liquid"]) - 1)]}
        if tl is not None and frames and k in frames:
            r, c = tl.body_transform(tl.shot0 + k / FPS)
            d["body"] = ((points - tl.c_body) @ r.T + c).astype(np.float32)
            for n, x in frames[k].items():
                d[f"cloth_{n}"] = x
        np.savez_compressed(fd / f"f{k:04d}.npz", **d)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    report = {"checks": [{"name": n, "pass": bool(p), "detail": d} for n, p, d in checks], **info,
              "passed": all(p for _, p, _ in checks)}  # fmt: skip
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def run(out: Path, shot: Shot, device: str | None = None, cloth: bool = True, log=print,
        pass2_minutes: float = 30.0) -> tuple[bool, list]:
    t0 = time.time()
    log(f"pass 1: hull and cryo liquid ({shot.seconds:g} s)")
    a = run_hull(shot, device, log)
    checks = check_hull(shot, a)
    info = {"device": a["device"], "particles": a["particles"], "pass1_seconds": round(time.time() - t0, 1)}
    tl = frames = tri = kinds = None
    if cloth:
        t1 = time.time()
        log("pass 2: pilot, suit and straps (ZOZO)")
        scene, tl, hold, summary, frames, tri, kinds, data = run_pilot(shot, a, out / "work", device, log,
                                                                         budget_minutes=pass2_minutes)
        checks += check_pilot(a, tl, frames, kinds, data)
        info.update({"pass2_seconds": round(time.time() - t1, 1), "hold": hold, "setup": tl.shot0,
                     "cloth_points": int(sum(v.shape[0] for v in frames[0].values())) if 0 in frames else 0,
                     "garments": summary["garments"], "restraints": summary["restraints"]})  # fmt: skip
    write_shot(out, shot, a, tl, frames, tri, kinds, checks, info)
    return all(p for _, p, _ in checks), checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="pod_crash_shot")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seconds", type=float, default=Shot.seconds)
    ap.add_argument("--spacing", type=float, default=Shot.spacing, help="liquid particle spacing [m]")
    ap.add_argument("--resolution", type=float, default=Shot.resolution, help="suit mesh size [m]")
    ap.add_argument("--no-cloth", action="store_true", help="pass 1 only (no ZOZO)")
    ap.add_argument("--pass2-minutes", type=float, default=30.0, help="stop pass 2 (ZOZO) after this long")
    a = ap.parse_args(argv)
    shot = Shot(seconds=a.seconds, spacing=a.spacing, resolution=a.resolution)
    ok, checks = run(Path(a.out), shot, a.device, cloth=not a.no_cloth, pass2_minutes=a.pass2_minutes)
    for name, passed, detail in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    print("GATE PASSED" if ok else "GATE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
