"""Posed skin for callers that want positions, not a solver: rendering, appearance fitting,
export. Two entry points, both on the character's skin (its ``sheet`` when it has one,
else its body mesh points):

- :func:`pose_skin` gives the settled skin at one pose. It eases in from the rest pose over
  ``ramp_s`` and holds until the skin stops moving, so slide and fat sag are in the result
  but jiggle is not.
- :func:`simulate_skin` runs an animation: one result per frame, jiggle included.

Poses are the appearance commands' format, ``{joint name: [x, y, z] degrees}`` (joint-local
XYZ Euler on top of the rest pose), or posed joint world matrices (J, 4, 4).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from .solver import FleshSettings, FleshSolver

__all__ = ["PosedSkin", "pose_skin", "simulate_skin", "world_from_spec"]


@dataclass
class PosedSkin:
    """Skin particle positions and normals (P, 3), metres, world space. For a character
    with a skin sheet these index ``ch.sheet`` (pass them to the sheet binding as
    ``posed_points`` / ``posed_normals``); otherwise they index ``ch.body.points``."""

    points: np.ndarray
    normals: np.ndarray
    frames: int = 0
    settled: bool = True


def world_from_spec(ch, pose_spec: dict | None, amount: float = 1.0) -> np.ndarray:
    """Joint world matrices for ``{joint: [x, y, z] degrees}``, scaled by ``amount`` (0 = rest)."""
    from ..appearance.render import euler_xyz
    from ..skinning import rotate_about_joint, world_transforms

    sk = ch.skeleton
    spec = pose_spec or {}
    local = rotate_about_joint(sk, {j: euler_xyz(np.asarray(d, np.float64) * amount) for j, d in spec.items()})
    return world_transforms(sk, local)


def _solver(ch, settings, device, implants=None) -> FleshSolver:
    if isinstance(settings, dict):
        settings = FleshSettings(**settings)
    sol = FleshSolver(settings or FleshSettings())
    sol.build(ch, device, sheet=getattr(ch, "sheet", None), implants=implants)
    return sol


def _result(sol: FleshSolver, frames: int, settled: bool) -> PosedSkin:
    return PosedSkin(sol.points(), sol.normals(), frames, settled)


def pose_skin(
    ch,
    pose: dict | np.ndarray | None,
    activation: dict[str, float] | None = None,
    settings: FleshSettings | dict | None = None,
    device: str | None = None,
    ramp_s: float = 0.5,
    max_hold_s: float = 3.0,
    settle_speed: float = 1e-3,
    implants: list | None = None,
) -> PosedSkin:
    """Settled skin at one pose. ``pose`` is ``{joint: [x, y, z] degrees}``, world matrices
    (J, 4, 4), or None/empty for the rest pose. With world matrices there is no ease-in
    (the solver's first frame starts on the target), so prefer the dict form for big poses.
    Settled means the fastest particle moves slower than ``settle_speed`` m/s. ``implants``:
    rigid :class:`.implants.Implant` parts the skin is pinned around and cannot pass through."""
    sol = _solver(ch, settings, device, implants)
    fps = sol.settings.fps
    if pose is None or (isinstance(pose, dict) and not pose):
        sol.set_pose(world_from_spec(ch, None), activation)
        sol.step_frame()
        return _result(sol, 1, True)
    if isinstance(pose, dict):
        ramp = max(int(round(ramp_s * fps)), 1)
        for f in range(ramp + 1):
            t = f / ramp
            sol.set_pose(world_from_spec(ch, pose, t * t * (3 - 2 * t)), activation)
            sol.step_frame()
        frames = ramp + 1
    else:
        frames = 0
    world = world_from_spec(ch, pose) if isinstance(pose, dict) else np.asarray(pose, np.float64)
    for _ in range(max(int(round(max_hold_s * fps)), 1)):
        sol.set_pose(world, activation)
        sol.step_frame()
        frames += 1
        if float(np.linalg.norm(sol.velocities(), axis=1).max()) < settle_speed:
            return _result(sol, frames, True)
    return _result(sol, frames, False)


def simulate_skin(
    ch,
    poses: Iterable[dict | np.ndarray],
    activations: Iterable[dict[str, float] | None] | None = None,
    settings: FleshSettings | dict | None = None,
    device: str | None = None,
    implants: list | None = None,
) -> Iterator[PosedSkin]:
    """One :class:`PosedSkin` per frame of an animation (at ``settings.fps``), jiggle and
    slide included. The first frame starts at rest on its target. ``implants`` as in
    :func:`pose_skin`."""
    sol = _solver(ch, settings, device, implants)
    acts = iter(activations) if activations is not None else None
    for f, pose in enumerate(poses):
        world = world_from_spec(ch, pose) if isinstance(pose, dict) else np.asarray(pose, np.float64)
        sol.set_pose(world, next(acts, None) if acts is not None else None)
        sol.step_frame()
        yield _result(sol, f + 1, False)
