# SPDX-License-Identifier: GPL-3.0-or-later
"""Character solver: anatomical characters (packages/splatchar) inside an Orrun FX simulation.

Each character owns a :class:`splatchar.flesh.solver.FleshSolver`: the anatomy field (bones, muscles,
fat), the skin sheet sliding over it and any rigid implants. The skeleton follows the character's pose
keys; the solver runs one flesh frame per scene frame, at the scene's frame rate, with the flesh
solver's own substeps (fat jiggle and skin slide are stiff, and they never couple back).

It is a time-driven solver (``substeps = 0``): the scheduler calls :meth:`advance_to` and the
character catches up to that time. Other solvers do not push it (one way, like keyframed colliders).

Colliders (phase M3): the simulated skin, as one Warp mesh refit every frame, is a
:class:`MeshColliders` for fluids (rule character -> fluid, one way). Rigid bodies couple the other
way round (rule rigid -> character, lagged): the character takes their boxes and hands back contact
forces from the skin, so a box can land and rest on a shoulder. Cloth reads the character's posed skin
through :func:`character_frames` (ZOZO: the whole shot, deforming; VBD: a character that holds still).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from ..coupling.interfaces import BoxColliders, ForceBatch, MeshColliders
from ..scene.scene import Character, Scene

FPS_TOLERANCE = 1e-6


def _smooth(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def pose_at(c: Character, t: float) -> dict[str, np.ndarray]:
    """The character's pose at time ``t``: ``{joint: [x, y, z] degrees}`` blended smoothly between keys."""
    if not c.keys:
        return {}
    keys = c.keys
    if t <= keys[0].time:
        return {j: np.asarray(v, float) for j, v in keys[0].pose.items()}
    if t >= keys[-1].time:
        return {j: np.asarray(v, float) for j, v in keys[-1].pose.items()}
    i = next(i for i in range(1, len(keys)) if keys[i].time >= t)
    a, b = keys[i - 1], keys[i]
    w = _smooth((t - a.time) / (b.time - a.time))
    out = {}
    for j in set(a.pose) | set(b.pose):
        va = np.asarray(a.pose.get(j, (0.0, 0.0, 0.0)), float)
        vb = np.asarray(b.pose.get(j, (0.0, 0.0, 0.0)), float)
        out[j] = (1.0 - w) * va + w * vb
    return out


def load_character(c: Character):
    """The splatchar Character of a scene character, read from its package (cached by path and file time)."""
    import os

    from splatchar.package import read_character

    path = os.path.abspath(c.package)
    key = (path, os.path.getmtime(path))
    ch = _PACKAGES.get(key)
    if ch is None:
        ch = read_character(path)
        if len(_PACKAGES) > 8:
            _PACKAGES.clear()
        _PACKAGES[key] = ch
    return ch


_PACKAGES: dict = {}


def check_character(c: Character) -> dict:
    """Read the package and check the keys name its joints. Returns a short summary; raises ValueError."""
    import os

    if not os.path.isfile(c.package):
        raise ValueError(f"character {c.name!r}: no package at {c.package!r} (make one with char_create_mhr_character)")
    try:
        ch = load_character(c)
    except Exception as e:  # noqa: BLE001 - any read failure is the package's fault, report it
        raise ValueError(f"character {c.name!r}: cannot read {c.package!r}: {e}") from None
    joints = set(ch.skeleton.joints)
    for k in c.keys:
        unknown = sorted(set(k.pose) - joints)
        if unknown:
            raise ValueError(f"character {c.name!r}: no joints named {unknown[:5]} in {ch.name}")
    from splatchar.flesh.solver import FleshSettings

    try:
        FleshSettings.preset(c.tier, **c.flesh)
    except TypeError as e:
        raise ValueError(f"character {c.name!r}: unknown flesh setting ({e})") from None
    return {"character": ch.name, "joints": len(joints), "skin_points": _skin_count(ch),
            "muscles": len(ch.muscles), "sheet": ch.sheet is not None}  # fmt: skip


def _skin_count(ch) -> int:
    return len(ch.sheet.rest) if getattr(ch, "sheet", None) is not None else len(ch.body.points)


@dataclass
class _Run:
    obj: Character
    ch: object
    flesh: object
    frame: int = 0
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    world: np.ndarray | None = None  # this frame's joint world matrices
    triangles: np.ndarray | None = None  # (T, 3) body mesh triangles
    near: np.ndarray | None = None  # (V, K) sheet particles that carry each body vertex (sheet skins only)
    near_w: np.ndarray | None = None  # (V, K) their weights


SHEET_NEIGHBOURS = 4


def _carry_by_sheet(run: _Run) -> None:
    """For a skin-sheet character: which sheet particles move each body-mesh vertex, and how much."""
    from scipy.spatial import cKDTree

    rest = np.asarray(run.ch.sheet.rest, float)
    d, i = cKDTree(rest).query(np.asarray(run.ch.body.points, float), k=SHEET_NEIGHBOURS)
    w = 1.0 / np.maximum(d, 1e-5)
    run.near, run.near_w = i, w / w.sum(axis=1, keepdims=True)


# contact of rigid boxes on the skin: each box is felt at 26 points (corners, edge middles, face centres)
BOX_SAMPLES = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                        if (x, y, z) != (0, 0, 0)], np.float32)  # fmt: skip
CONTACT_HZ = 25.0  # a resting box bobs on the skin at about this rate
CONTACT_DAMPING = 0.7  # of critical
SKIN_THICKNESS = 0.002  # metres of contact skin around the surface
SKIN_FRICTION = 0.6


@wp.kernel
def _box_contacts(
    mesh: wp.uint64,
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    half: wp.array[wp.vec3],
    mass: wp.array[float],
    samples: wp.array[wp.vec3],
    thickness: float,
    omega: float,
    zeta: float,
    mu: float,
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
):
    b, k = wp.tid()
    m = mass[b]
    if m <= 0.0:
        return
    tf = q[b]
    c = wp.transform_get_translation(tf)
    p = wp.transform_point(tf, wp.cw_mul(samples[k], half[b]))
    res = wp.mesh_query_point_sign_normal(mesh, p, 0.05)
    if not res.result:
        return
    cp = wp.mesh_eval_position(mesh, res.face, res.u, res.v)
    n = wp.normalize(wp.mesh_eval_face_normal(mesh, res.face))
    depth = thickness - wp.dot(p - cp, n)  # how far the sample is inside the contact skin
    if res.sign < 0.0:
        depth = thickness + wp.length(p - cp)
    if depth <= 0.0:
        return
    # a point's share of the box: about four points carry a resting box
    mk = m * 0.25
    stiff = mk * omega * omega
    damp = 2.0 * zeta * mk * omega
    w = wp.spatial_bottom(qd[b])  # (linear at the centre, angular), as BoxColliders carry it
    v = wp.spatial_top(qd[b]) + wp.cross(w, p - c)
    vs = wp.mesh_eval_velocity(mesh, res.face, res.u, res.v)
    vr = v - vs
    vn = wp.dot(vr, n)
    fn = stiff * depth - damp * vn
    if fn <= 0.0:
        return
    vt = vr - vn * n
    ft = -damp * vt
    lt = wp.length(ft)
    if lt > mu * fn:
        ft = ft * (mu * fn / lt)
    f = fn * n + ft
    wp.atomic_add(force, b, f)
    wp.atomic_add(torque, b, wp.cross(p - c, f))


class CharacterSolver:
    name = "character"
    substeps = 0  # time-driven: advance_to
    frame_end = True  # also advanced at each frame's end, so a cached frame holds that frame's skin

    def __init__(self):
        self.runs: list[_Run] = []
        self.fps = 24.0
        self.device = "cpu"
        self.mesh: wp.Mesh | None = None
        self._boxes: dict[str, BoxColliders] = {}
        self._out: dict[str, ForceBatch] = {}

    def build(self, scene: Scene, device: str) -> None:
        from splatchar.flesh.solver import FleshSettings, FleshSolver

        self.fps = float(scene.settings.fps)
        self.device = device
        self.runs = []
        for c in scene.characters:
            ch = load_character(c)
            settings = FleshSettings.preset(c.tier, **{**c.flesh, "fps": self.fps})
            sol = FleshSolver(settings)
            sol.build(ch, device, sheet=getattr(ch, "sheet", None))
            run = _Run(c, ch, sol, offset=np.asarray(c.position, float))
            from ..scene.usd_character import triangulate

            run.triangles = triangulate(ch.body.face_counts, ch.body.face_indices)
            if getattr(ch, "sheet", None) is not None:
                _carry_by_sheet(run)
            self._pose(run, 0.0)
            sol.step_frame()  # frame 0: settles on the first pose with no jump
            self.runs.append(run)
        self._build_mesh()

    # -- the skin as one collision mesh ------------------------------------------------------------
    def _all_skin(self) -> np.ndarray:
        return np.concatenate([self.skin_mesh(r.obj.name)[0] for r in self.runs]).astype(np.float32)

    def _build_mesh(self) -> None:
        self.mesh, self._boxes, self._out = None, {}, {}
        if not self.runs:
            return
        tris, base = [], 0
        for r in self.runs:
            tris.append(r.triangles + base)
            base += len(r.ch.body.points)
        pts = self._all_skin()
        self._skin_prev = pts
        self.mesh = wp.Mesh(
            points=wp.array(pts, dtype=wp.vec3, device=self.device),
            indices=wp.array(np.concatenate(tris).astype(np.int32).ravel(), dtype=int, device=self.device),
            velocities=wp.zeros(len(pts), dtype=wp.vec3, device=self.device),
        )

    def _refit(self) -> None:
        if self.mesh is None:
            return
        pts = self._all_skin()
        self.mesh.points.assign(pts)
        self.mesh.velocities.assign((pts - self._skin_prev) * self.fps)
        self._skin_prev = pts
        self.mesh.refit()

    def colliders(self) -> MeshColliders | None:
        """The skin of every character, for fluids (and anything else that takes a deforming mesh)."""
        if self.mesh is None:
            return None
        return MeshColliders(self.mesh, SKIN_THICKNESS, SKIN_FRICTION)

    def set_colliders(self, source: str, colliders) -> None:
        """Rigid boxes that land on the skin (rule rigid -> character, lagged)."""
        if isinstance(colliders, BoxColliders):
            self._boxes[source] = colliders

    def reaction_forces(self, source: str) -> ForceBatch | None:
        """Contact forces of the skin on the boxes from ``source``: springs and dampers on the samples of each
        box inside the skin, with Coulomb friction. The skin itself does not give way (one way)."""
        cols = self._boxes.get(source)
        if cols is None or self.mesh is None or cols.count == 0:
            return None
        out = self._out.get(source)
        if out is None or out.force.shape[0] != cols.count:
            z = lambda: wp.zeros(cols.count, dtype=wp.vec3, device=self.device)  # noqa: E731
            out = self._out[source] = ForceBatch(z(), z())
            self._samples = wp.array(BOX_SAMPLES, dtype=wp.vec3, device=self.device)
        out.force.zero_()
        out.torque.zero_()
        if cols.mass is None:
            return None
        dev = self.device
        q = cols.transform if cols.transform.device == dev else cols.transform.to(dev)
        qd = cols.velocity if cols.velocity.device == dev else cols.velocity.to(dev)
        half = cols.half_extents if cols.half_extents.device == dev else cols.half_extents.to(dev)
        mass = cols.mass if cols.mass.device == dev else cols.mass.to(dev)
        wp.launch(_box_contacts, (cols.count, len(BOX_SAMPLES)),
                  [self.mesh.id, q, qd, half, mass, self._samples, SKIN_THICKNESS, 2.0 * math.pi * CONTACT_HZ,
                   CONTACT_DAMPING, SKIN_FRICTION, out.force, out.torque], device=dev)  # fmt: skip
        return out

    def _pose(self, run: _Run, t: float) -> None:
        from splatchar.flesh.pose import world_from_spec

        run.world = world_from_spec(run.ch, pose_at(run.obj, t))
        run.flesh.set_pose(run.world)

    def advance_to(self, t: float) -> None:
        """Run flesh frames until each character has reached time ``t`` (whole frames, at the scene's fps)."""
        target = math.floor(t * self.fps + FPS_TOLERANCE)
        moved = False
        for run in self.runs:
            while run.frame < target:
                run.frame += 1
                self._pose(run, run.frame / self.fps)
                run.flesh.step_frame()
                moved = True
        if moved:
            self._refit()

    def step(self, dt: float) -> None:  # pragma: no cover - time-driven, never stepped by substeps
        raise RuntimeError("the character solver is driven by advance_to")

    def reset(self) -> None:
        for run in self.runs:
            run.flesh.reset()
            run.frame = 0
            self._pose(run, 0.0)
            run.flesh.step_frame()
        self._build_mesh()

    def graph_safe(self) -> bool:
        return False

    # -- results -----------------------------------------------------------------------------------
    def skin(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Posed skin points and normals (P, 3) of one character, world space, metres."""
        run = self._run(name)
        return run.flesh.points() + run.offset, run.flesh.normals()

    def skin_faces(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(face_counts, face_indices) of the skin mesh (the body mesh's polygons)."""
        run = self._run(name)
        return np.asarray(run.ch.body.face_counts), np.asarray(run.ch.body.face_indices)

    def skin_mesh(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The simulated skin as a triangle mesh: points (V, 3) world metres and triangles (T, 3), on the body
        mesh's topology. Colliders, caches and the viewport read the skin through this.

        With a body-mesh skin the points are the simulated particles. With a skin sheet (meshless) the body
        mesh is skinned and each vertex moved by the slide, sag and jiggle of its nearest sheet particles
        (their offset from the skinned anchors). The Poly track's mesh carried by the sheet replaces that."""
        run = self._run(name)
        if run.near is None:
            return run.flesh.points() + run.offset, run.triangles
        from splatchar.skinning import lbs

        body = run.ch.body
        if body.joint_indices is not None and run.world is not None:
            base = lbs(body.points, run.ch.skeleton, body.joint_indices, body.joint_weights, run.world)
        else:
            base = np.asarray(body.points, float)
        moved = run.flesh.points() - run.flesh.anchors()
        return base + np.einsum("vk,vkc->vc", run.near_w, moved[run.near]) + run.offset, run.triangles

    def surfels(self, name: str) -> dict[str, np.ndarray]:
        """The character's skin surfels posed on its simulated skin: ``centres`` (N, 3) world metres,
        ``normals`` (N, 3), ``radii`` (N, 2) metres along the disc's two axes, ``albedo`` (N, 3) linear,
        ``opacity`` (N,). Empty arrays when the package has no splats."""
        run = self._run(name)
        s = run.ch.splats
        if s is None or len(s) == 0:
            z = np.zeros((0, 3))
            return {"centres": z, "normals": z, "radii": np.zeros((0, 2)), "albedo": z, "opacity": np.zeros(0)}
        from splatchar.splats import SplatSet, pose, quat_to_matrix

        pts = run.flesh.points()
        if isinstance(s, SplatSet):
            pos, quat, scale = pose(run.ch.body.points, pts, s)[:3]
        else:
            from splatchar.sheet import pose_sheet_splats

            pos, quat, scale, _ = pose_sheet_splats(run.ch.sheet, pts, run.flesh.normals(), s)
        return {"centres": pos + run.offset, "normals": quat_to_matrix(quat)[:, :, 2], "radii": scale[:, :2],
                "albedo": np.asarray(s.albedo, float), "opacity": np.asarray(s.opacity, float)}  # fmt: skip

    def _run(self, name: str) -> _Run:
        run = next((r for r in self.runs if r.obj.name == name), None)
        if run is None:
            raise KeyError(name)
        return run

    def state_arrays(self) -> list:
        return [r.flesh.x for r in self.runs] + [r.flesh.v for r in self.runs]

    def stats(self) -> dict:
        out = {}
        for r in self.runs:
            s = r.flesh.stats()
            tris = len(r.triangles)
            out[r.obj.name] = {"frame": r.frame, "tier": r.obj.tier, "output": r.obj.output,
                               "particles": s["particles"], "triangles": tris,
                               "surfels": len(r.ch.splats) if r.ch.splats is not None else 0,
                               "max_slide_m": s["max_slide_m"], "kinetic_energy": s["kinetic_energy"]}  # fmt: skip
        return {"characters": out}


def character_frames(c: Character, fps: float, device: str, after: float = 1.0):
    """A character's simulated skin through its whole shot, for cloth that needs the body ahead of time
    (ZOZO takes moving colliders as keyframes): (times (K,), frames (K, V, 3), triangles (T, 3), friction).
    Runs from 0 to the last key plus ``after`` seconds (the skin settling); one frame if it never moves."""
    import copy

    from ..scene.scene import Scene

    scene = Scene()
    scene.settings.fps = fps
    one = copy.deepcopy(c)
    scene.characters = [one]
    solver = CharacterSolver()
    solver.build(scene, device)
    last = c.keys[-1].time if len(c.keys) > 1 else 0.0
    n = int(math.ceil((last + after) * fps)) if last > 0 else 0
    frames = [solver.skin_mesh(c.name)[0]]
    for f in range(1, n + 1):
        solver.advance_to(f / fps)
        frames.append(solver.skin_mesh(c.name)[0])
    tris = solver.runs[0].triangles
    return np.arange(len(frames)) / fps, np.stack(frames), np.asarray(tris), SKIN_FRICTION
