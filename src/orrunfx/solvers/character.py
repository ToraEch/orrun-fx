# SPDX-License-Identifier: GPL-3.0-or-later
"""Character solver: anatomical characters (packages/splatchar) inside an Orrun FX simulation.

Each character owns a :class:`splatchar.flesh.solver.FleshSolver`: the anatomy field (bones, muscles,
fat), the skin sheet sliding over it and any rigid implants. The skeleton follows the character's pose
keys; the solver runs one flesh frame per scene frame, at the scene's frame rate, with the flesh
solver's own substeps (fat jiggle and skin slide are stiff, and they never couple back).

It is a time-driven solver (``substeps = 0``): the scheduler calls :meth:`advance_to` and the
character catches up to that time. Other solvers do not push it (one way, like keyframed colliders).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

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


class CharacterSolver:
    name = "character"
    substeps = 0  # time-driven: advance_to
    frame_end = True  # also advanced at each frame's end, so a cached frame holds that frame's skin

    def __init__(self):
        self.runs: list[_Run] = []
        self.fps = 24.0
        self.device = "cpu"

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

    def _pose(self, run: _Run, t: float) -> None:
        from splatchar.flesh.pose import world_from_spec

        run.world = world_from_spec(run.ch, pose_at(run.obj, t))
        run.flesh.set_pose(run.world)

    def advance_to(self, t: float) -> None:
        """Run flesh frames until each character has reached time ``t`` (whole frames, at the scene's fps)."""
        target = math.floor(t * self.fps + FPS_TOLERANCE)
        for run in self.runs:
            while run.frame < target:
                run.frame += 1
                self._pose(run, run.frame / self.fps)
                run.flesh.step_frame()

    def step(self, dt: float) -> None:  # pragma: no cover - time-driven, never stepped by substeps
        raise RuntimeError("the character solver is driven by advance_to")

    def reset(self) -> None:
        for run in self.runs:
            run.flesh.reset()
            run.frame = 0
            self._pose(run, 0.0)
            run.flesh.step_frame()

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
