# SPDX-License-Identifier: GPL-3.0-or-later
"""Standard interfaces every solver adapter implements.

Solvers never talk to each other directly. They expose what they offer
(colliders, reaction forces, fields) and accept what others send, and the
Coupler moves data between them at sync points. All data are Warp arrays on
the simulation device, so nothing is copied to the host in the hot path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import warp as wp


@dataclass
class BoxColliders:
    """Oriented boxes another solver must not penetrate.

    Deforming meshes (a character's skin) come as :class:`MeshColliders`.
    ``body`` maps each collider to the owning solver's body index so reaction
    forces can be routed back.
    """

    count: int
    transform: wp.array  # wp.transform, world pose of the box centre
    half_extents: wp.array  # wp.vec3
    velocity: wp.array  # wp.spatial_vector, (linear at centre, angular), world frame
    body: wp.array  # wp.int32, body index in the source solver
    mass: wp.array | None = None  # float per collider; None or 0 = immovable (infinite mass)


@dataclass
class MeshColliders:
    """Deforming triangle meshes other solvers must stay outside of: characters' skin.

    One Warp mesh holds every body (``mesh.points`` and ``mesh.velocities`` are refit by the source each
    frame), so a consumer needs one BVH query per point: ``wp.mesh_query_point_sign_normal`` gives the
    closest point and whether a point is inside, ``wp.mesh_eval_velocity`` the surface's velocity there.
    Immovable: nothing pushes these bodies back (one way). ``thickness`` [m] is a skin of contact
    around the surface; ``friction`` the Coulomb coefficient against it.
    """

    mesh: wp.Mesh
    thickness: float = 0.002
    friction: float = 0.5

    @property
    def count(self) -> int:
        return 1


@dataclass
class ForceBatch:
    """World-frame forces and torques about each body's centre of mass.

    Indexed by the receiving solver's body index.
    """

    force: wp.array  # wp.vec3
    torque: wp.array  # wp.vec3
    # Optional (float per body): mass of fluid that has to move with the body when it accelerates
    # (the "added mass" of its wetted part). Receivers use it to keep light or tiny bodies stable.
    added_mass: wp.array | None = None


@runtime_checkable
class ColliderProvider(Protocol):
    def colliders(self) -> BoxColliders | None: ...


@runtime_checkable
class ColliderConsumer(Protocol):
    def set_colliders(self, source: str, colliders: BoxColliders) -> None: ...


@runtime_checkable
class ForceEmitter(Protocol):
    def reaction_forces(self, source: str) -> ForceBatch | None:
        """Forces this solver pushes back onto the colliders received from ``source``."""
        ...


@runtime_checkable
class ForceReceiver(Protocol):
    def apply_forces(self, batch: ForceBatch) -> None: ...


@runtime_checkable
class FieldEmitter(Protocol):
    """Velocity fields such as wind, smoke or water flow (the gas solver gives a ``gas.coupling.GasField``)."""

    def velocity_field(self): ...


@runtime_checkable
class FieldConsumer(Protocol):
    """Takes a velocity field to feel (cloth in wind and smoke); wired by a coupling rule in "field" mode."""

    def set_velocity_field(self, source: str, field) -> None: ...


@runtime_checkable
class SolverAdapter(Protocol):
    name: str
    substeps: int  # substeps per frame

    def build(self, scene, device: str) -> None: ...

    def step(self, dt: float) -> None: ...

    def reset(self) -> None: ...

    def stats(self) -> dict: ...
