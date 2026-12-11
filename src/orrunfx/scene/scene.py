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
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields, is_dataclass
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
        # Never changes self (the UI thread may be drawing it). The graph is plain JSON data: the C
        # encoder copies a 10k-node graph many times faster than walking it in Python.
        return {f.name: (json.loads(json.dumps(self.graph)) if self.graph is not None else None)
                if f.name == "graph" else _plain(getattr(self, f.name)) for f in fields(self)}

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
        """Write the scene as JSON, atomically: a crash or kill mid-save leaves the previous file intact."""
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
        atomic_write_text(Path(path), text)

    @classmethod
    def load(cls, path: str | Path) -> Scene:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


_FIELDS: dict[type, tuple[str, ...]] = {}


def _plain(v):
    """dataclasses.asdict, several times faster: tuples of numbers are immutable and shared, not copied."""
    t = type(v)
    if t in (int, float, str, bool, type(None)):
        return v
    if t is tuple:
        for x in v:
            if type(x) not in (int, float):
                return tuple(_plain(x) for x in v)
        return v
    if t is list:
        return [_plain(x) for x in v]
    if t is dict:
        return {k: _plain(x) for k, x in v.items()}
    names = _FIELDS.get(t)
    if names is None:
        if not is_dataclass(v):
            return v
        names = _FIELDS[t] = tuple(f.name for f in fields(v))
    return {n: _plain(getattr(v, n)) for n in names}


def atomic_write_text(path: Path, text: str) -> None:
    """Write to a temporary file next to ``path``, flush it to disk, then rename it over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
