# SPDX-License-Identifier: GPL-3.0-or-later
"""The command API.

Every front end (the Qt app, scripts, the MCP server) changes the engine only
through these commands. Each command takes and returns plain JSON-friendly
data, so the MCP server can expose them one-to-one.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

from ..scene import presets
from ..scene.scene import FluidBlock, RigidBox, Scene, Settings, Tank
from .cache import CacheRecorder
from .simulation import Simulation

KINDS = {"rigid_box": RigidBox, "fluid_block": FluidBlock}
PRESETS = {"fluid_tank_gate": presets.fluid_tank_gate}


class CommandError(ValueError):
    pass


def _coerce(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


class Engine:
    """Holds one scene and, once built, its running simulation."""

    def __init__(self, scene: Scene | None = None):
        self.scene = scene or Scene()
        self.sim: Simulation | None = None
        self.recorder: CacheRecorder | None = None

    # -- scene editing -----------------------------------------------------------
    def new_scene(self, preset: str | None = None, **options) -> dict:
        """Start an empty scene, or one of the presets (see list_presets)."""
        if preset is None:
            self.scene = Scene()
        elif preset in PRESETS:
            self.scene = PRESETS[preset](**options)
        else:
            raise CommandError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        self._invalidate()
        return self.describe_scene()

    def list_presets(self) -> list[str]:
        return sorted(PRESETS)

    def set_settings(self, **values) -> dict:
        valid = {f.name for f in fields(Settings)}
        for k, v in values.items():
            if k not in valid:
                raise CommandError(f"unknown setting {k!r}; valid: {sorted(valid)}")
            setattr(self.scene.settings, k, _coerce(v))
        self._invalidate()
        return self.describe_scene()["settings"]

    def set_tank(self, lo: list[float], hi: list[float]) -> dict:
        self.scene.tank = Tank(tuple(lo), tuple(hi))
        self._invalidate()
        return {"lo": list(lo), "hi": list(hi)}

    def create_object(self, kind: str, name: str, **params) -> dict:
        """Add an object. kind: rigid_box (position, half_extents, density, velocity) or
        fluid_block (lo, hi, spacing, density, viscosity)."""
        if kind not in KINDS:
            raise CommandError(f"unknown kind {kind!r}; choose from {sorted(KINDS)}")
        try:
            obj = KINDS[kind](name=name, **{k: _coerce(v) for k, v in params.items()})
        except TypeError as e:
            raise CommandError(str(e)) from None
        try:
            self.scene.add(obj)
        except ValueError as e:
            raise CommandError(str(e)) from None
        self._invalidate()
        return self.get_object(name)

    def delete_object(self, name: str) -> dict:
        self._find(name)
        self.scene.remove(name)
        self._invalidate()
        return {"deleted": name}

    def get_object(self, name: str) -> dict:
        obj = self._find(name)
        kind = next(k for k, cls in KINDS.items() if isinstance(obj, cls))
        return {"kind": kind, **{f.name: _listify(getattr(obj, f.name)) for f in fields(obj)}}

    def set_param(self, name: str, param: str, value: Any) -> dict:
        obj = self._find(name)
        if param == "name" or param not in {f.name for f in fields(obj)}:
            raise CommandError(f"{name!r} has no settable parameter {param!r}")
        setattr(obj, param, _coerce(value))
        self._invalidate()
        return self.get_object(name)

    def get_param(self, name: str, param: str) -> Any:
        return self.get_object(name)[param]

    def set_coupling(self, source: str, target: str, mode: str = "lagged") -> list[dict]:
        """Couple two solvers. mode: one_way, lagged (two-way, one step late) or strong (not yet)."""
        if mode not in ("one_way", "lagged", "strong"):
            raise CommandError(f"unknown coupling mode {mode!r}")
        self.scene.coupling = [r for r in self.scene.coupling if (r["source"], r["target"]) != (source, target)]
        self.scene.coupling.append({"source": source, "target": target, "mode": mode})
        self._invalidate()
        return list(self.scene.coupling)

    def describe_scene(self) -> dict:
        d = self.scene.to_dict()
        d["built"] = self.sim is not None
        return d

    def save_scene(self, path: str) -> dict:
        self.scene.save(path)
        return {"saved": str(Path(path))}

    def load_scene(self, path: str) -> dict:
        self.scene = Scene.load(path)
        self._invalidate()
        return self.describe_scene()

    # -- running -------------------------------------------------------------------
    def build(self) -> dict:
        """Build the simulation from the scene without stepping (frame 0)."""
        self._ensure_sim()
        return self.get_scene_stats()

    def step(self, frames: int = 1) -> dict:
        """Advance the simulation, building it first if the scene changed."""
        if frames < 1:
            raise CommandError("frames must be at least 1")
        sim = self._ensure_sim()
        for _ in range(frames):
            sim.step()
            if self.recorder:
                self.recorder.record(sim)
        return self.get_scene_stats()

    def reset(self) -> dict:
        if self.sim:
            self.sim.reset()
        if self.recorder:
            self.recorder.clear()
        return self.get_scene_stats()

    def get_scene_stats(self) -> dict:
        if self.sim is None:
            return {"built": False, "objects": self.scene.object_names()}
        return {"built": True, **self.sim.stats()}

    # -- caches --------------------------------------------------------------------
    def start_recording(self) -> dict:
        """Record every following frame so it can be exported with export_cache."""
        self.recorder = CacheRecorder()
        if self.sim:
            self.recorder.record(self.sim)
        return {"recording": True}

    def export_cache(self, path: str) -> dict:
        """Write recorded frames as USD (.usda): rigid bodies as xforms, fluid as points."""
        if not self.recorder or not self.recorder.frames:
            raise CommandError("nothing recorded; call start_recording before step")
        return self.recorder.write_usda(path, self.scene)

    # -- helpers -----------------------------------------------------------------
    def _find(self, name: str):
        try:
            return self.scene.find(name)
        except KeyError as e:
            raise CommandError(str(e)) from None

    def _invalidate(self) -> None:
        self.sim = None

    def _ensure_sim(self) -> Simulation:
        if self.sim is None:
            if not self.scene.object_names():
                raise CommandError("scene is empty")
            self.sim = Simulation(self.scene)
            if self.recorder:
                self.recorder.clear()
                self.recorder.record(self.sim)
        return self.sim


def _listify(v):
    return list(v) if isinstance(v, tuple) else v


# Commands exposed to front ends and agents, in display order.
COMMANDS = [
    "new_scene", "list_presets", "set_settings", "set_tank", "create_object", "delete_object",
    "get_object", "set_param", "get_param", "set_coupling", "describe_scene", "save_scene",
    "load_scene", "build", "step", "reset", "get_scene_stats", "start_recording", "export_cache",
]  # fmt: skip
