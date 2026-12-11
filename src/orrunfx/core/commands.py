# SPDX-License-Identifier: GPL-3.0-or-later
"""The command API.

Every front end (the Qt app, scripts, the MCP server) changes the engine only
through these commands. Each command takes and returns plain JSON-friendly
data, so the MCP server can expose them one-to-one.
"""

from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from ..scene import presets
from ..cloth import materials
from ..scene.scene import (
    AnimatedBox,
    Attachment,
    FluidBlock,
    Garment,
    Hardware,
    RigidBox,
    Scene,
    Settings,
    Strap,
    Tank,
    animated_box_from_dict,
    garment_from_dict,
)
from .cache import CacheRecorder
from .simulation import Simulation

KINDS = {
    "rigid_box": RigidBox,
    "fluid_block": FluidBlock,
    "garment": Garment,
    "strap": Strap,
    "hardware": Hardware,
    "animated_box": AnimatedBox,
}
# kinds whose parameters hold nested objects (panels, seams, keyframes)
_BUILDERS = {"garment": garment_from_dict, "animated_box": animated_box_from_dict}
PRESETS = {"fluid_tank_gate": presets.fluid_tank_gate, "cloth_gate": presets.cloth_gate}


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
        """Add an object. kind:
        rigid_box (position, half_extents, density, velocity);
        fluid_block (lo, hi, spacing, density, viscosity);
        garment (panels: [{name, outline: [[u, v], ...], position, rotation, wrap_radius, material}],
        seams: [{a, a_edge, b, b_edge, reverse, stiffness}], resolution);
        strap (start, end, width, material, across, resolution);
        hardware (position, half_extents, rotation, material, density, velocity);
        animated_box (half_extents, keys: [{time, position, rotation}]).
        Materials: see list_materials. Pin parts with attach."""
        if kind not in KINDS:
            raise CommandError(f"unknown kind {kind!r}; choose from {sorted(KINDS)}")
        try:
            if kind in _BUILDERS:
                obj = _BUILDERS[kind]({"name": name, **params})
            else:
                obj = KINDS[kind](name=name, **{k: _coerce(v) for k, v in params.items()})
            _check_materials(obj)
        except (TypeError, KeyError) as e:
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
        return {"kind": kind, **{k: _listify(v) for k, v in asdict(obj).items()}}

    def set_param(self, name: str, param: str, value: Any) -> dict:
        obj = self._find(name)
        if param == "name" or param not in {f.name for f in fields(obj)}:
            raise CommandError(f"{name!r} has no settable parameter {param!r}")
        if isinstance(obj, Garment | AnimatedBox) and param in ("panels", "seams", "keys"):
            fresh = (garment_from_dict if isinstance(obj, Garment) else animated_box_from_dict)({"name": name, param: value})
            value = getattr(fresh, param)
        else:
            value = _coerce(value)
        old = getattr(obj, param)
        setattr(obj, param, value)
        try:
            _check_materials(obj)
        except KeyError as e:
            setattr(obj, param, old)
            raise CommandError(str(e)) from None
        self._invalidate()
        return self.get_object(name)

    def get_param(self, name: str, param: str) -> Any:
        return self.get_object(name)[param]

    def attach(
        self, object: str, where: str, target: str = "world", stiffness: float | None = None, length: float = 0.0
    ) -> list[dict]:
        """Pin part of a strap ("start" / "end") or garment ("panel:edge" or "panel:edge:k") to
        "world", a hardware piece, or a collider (rigid_box / animated_box). stiffness in N/m; omit for a hard pin.
        length (straps): also pin the strap within this distance of the end (a riveted patch, not a hinge)."""
        obj = self._find(object)
        if not isinstance(obj, Garment | Strap):
            raise CommandError(f"{object!r} is not a garment or strap")
        if target != "world":
            self._find(target)
        self.scene.attachments.append(Attachment(object, where, target, stiffness, length))
        self._invalidate()
        return [asdict(a) for a in self.scene.attachments]

    def detach(self, object: str, where: str | None = None) -> list[dict]:
        """Remove the attachments of an object (all, or only those at ``where``)."""
        self.scene.attachments = [
            a for a in self.scene.attachments if not (a.object == object and (where is None or a.where == where))
        ]
        self._invalidate()
        return [asdict(a) for a in self.scene.attachments]

    def list_materials(self) -> dict:
        """The physical material library: sheet materials (cloth, leather, webbing) and rigid ones (metals)."""
        return materials.library()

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
    if isinstance(v, tuple | list):
        return [_listify(x) for x in v]
    if isinstance(v, dict):
        return {k: _listify(x) for k, x in v.items()}
    return v


def _check_materials(obj) -> None:
    if isinstance(obj, Garment):
        for p in obj.panels:
            materials.sheet(p.material)
    elif isinstance(obj, Strap):
        materials.sheet(obj.material)
    elif isinstance(obj, Hardware):
        materials.rigid(obj.material)


# Commands exposed to front ends and agents, in display order.
COMMANDS = [
    "new_scene", "list_presets", "set_settings", "set_tank", "create_object", "delete_object",
    "get_object", "set_param", "get_param", "attach", "detach", "list_materials", "set_coupling", "describe_scene", "save_scene",
    "load_scene", "build", "step", "reset", "get_scene_stats", "start_recording", "export_cache",
]  # fmt: skip
