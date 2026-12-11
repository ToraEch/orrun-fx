# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared scene description.

The scene is the single source of truth that every solver adapter builds from.
It holds plain Python data (no GPU arrays): settings, static colliders and
simulated objects, each tagged with the solver that owns it. Solver adapters
turn their objects into Warp arrays when the simulation is built.

Phase 1 stores scenes as JSON; USD comes later.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

Vec3 = tuple[float, float, float]


@dataclass
class Settings:
    fps: float = 24.0
    gravity: Vec3 = (0.0, 0.0, -9.81)  # Z up, metres
    seed: int = 0
    device: str | None = None  # None = best available ("cuda:0" on RTX, else "cpu")


@dataclass
class Tank:
    """Axis-aligned open-top container: floor plus four walls.

    Every solver treats it as a static collider.
    """

    lo: Vec3 = (0.0, 0.0, 0.0)
    hi: Vec3 = (1.0, 1.0, 1.0)


@dataclass
class RigidBox:
    name: str
    position: Vec3
    half_extents: Vec3
    density: float = 1000.0  # kg/m^3
    velocity: Vec3 = (0.0, 0.0, 0.0)
    solver: str = "rigid"


@dataclass
class FluidBlock:
    """Axis-aligned block of fluid filled with particles at the given spacing."""

    name: str
    lo: Vec3
    hi: Vec3
    spacing: float = 0.04
    density: float = 1000.0
    viscosity: float = 0.01
    solver: str = "fluid"


@dataclass
class Scene:
    settings: Settings = field(default_factory=Settings)
    tank: Tank | None = None
    rigid_boxes: list[RigidBox] = field(default_factory=list)
    fluids: list[FluidBlock] = field(default_factory=list)
    # Coupling rules: {"source": solver, "target": solver, "mode": "one_way" | "lagged" | "strong"}
    coupling: list[dict[str, str]] = field(default_factory=list)
    # Timeline markers for shot notes: {"frame": int, "name": str, "note": str}, sorted by frame
    markers: list[dict[str, Any]] = field(default_factory=list)
    # Node editor layout: node id -> [x, y]. View-only; it never changes the simulation.
    node_layout: dict[str, list[float]] = field(default_factory=dict)
    # The procedural node graph this scene is cooked from (see core/nodegraph.py), as plain data.
    # When present it is the source of truth: tank, objects and coupling above are its cooked result.
    graph: dict[str, Any] | None = None

    # -- object access ----------------------------------------------------
    def object_names(self) -> list[str]:
        return [o.name for o in self.rigid_boxes] + [f.name for f in self.fluids]

    def find(self, name: str) -> RigidBox | FluidBlock:
        for obj in [*self.rigid_boxes, *self.fluids]:
            if obj.name == name:
                return obj
        raise KeyError(f"no object named {name!r}")

    def add(self, obj: RigidBox | FluidBlock) -> None:
        if obj.name in self.object_names():
            raise ValueError(f"object {obj.name!r} already exists")
        if isinstance(obj, RigidBox):
            self.rigid_boxes.append(obj)
        elif isinstance(obj, FluidBlock):
            self.fluids.append(obj)
        else:
            raise TypeError(type(obj))

    def remove(self, name: str) -> None:
        obj = self.find(name)
        if isinstance(obj, RigidBox):
            self.rigid_boxes.remove(obj)
        else:
            self.fluids.remove(obj)

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scene:
        def t(v):
            return tuple(v) if isinstance(v, list) else v

        def fix(d):
            return {k: t(v) for k, v in d.items()}

        return cls(
            settings=Settings(**fix(data.get("settings", {}))),
            tank=Tank(**fix(data["tank"])) if data.get("tank") else None,
            rigid_boxes=[RigidBox(**fix(b)) for b in data.get("rigid_boxes", [])],
            fluids=[FluidBlock(**fix(f)) for f in data.get("fluids", [])],
            coupling=list(data.get("coupling", [])),
            markers=[dict(m) for m in data.get("markers", [])],
            node_layout={k: list(v) for k, v in data.get("node_layout", {}).items()},
            graph=json.loads(json.dumps(data["graph"])) if data.get("graph") else None,
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Scene:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
