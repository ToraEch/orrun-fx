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
from . import params as P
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
PRESETS = presets.PRESETS
UNDO_LIMIT = 200


class CommandError(ValueError):
    pass


def _coerce(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def _validate_box(kind: str, values: dict) -> None:
    for k, v in values.items():
        try:
            P.validate(kind, k, v)
        except ValueError as e:
            raise CommandError(str(e)) from None
    lo, hi = values.get("lo"), values.get("hi")
    if lo is not None and hi is not None and any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise CommandError(f"hi {list(hi)} must be above lo {list(lo)} on every axis")


class Engine:
    """Holds one scene and, once built, its running simulation.

    Every command that changes the scene is undoable: the engine keeps the
    scene as it was before each change (scenes are small plain data).
    """

    def __init__(self, scene: Scene | None = None):
        self.scene = scene or Scene()
        self.sim: Simulation | None = None
        self.recorder: CacheRecorder | None = None
        self._undo: list[tuple[str, dict]] = []
        self._redo: list[tuple[str, dict]] = []

    # -- undo -----------------------------------------------------------------------
    def _checkpoint(self, label: str) -> None:
        self._undo.append((label, self.scene.to_dict()))
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()

    def undo(self) -> dict:
        """Undo the last scene change. Returns what was undone and the scene."""
        if not self._undo:
            raise CommandError("nothing to undo")
        label, data = self._undo.pop()
        self._redo.append((label, self.scene.to_dict()))
        changed = self._restore(data)
        return {"undone": label, "resimulate": changed, "scene": self.describe_scene()}

    def redo(self) -> dict:
        """Redo the last undone scene change."""
        if not self._redo:
            raise CommandError("nothing to redo")
        label, data = self._redo.pop()
        self._undo.append((label, self.scene.to_dict()))
        changed = self._restore(data)
        return {"redone": label, "resimulate": changed, "scene": self.describe_scene()}

    def _restore(self, data: dict) -> bool:
        def sim_part(d):
            return {k: v for k, v in d.items() if k not in ("markers", "node_layout")}

        changed = sim_part(data) != sim_part(self.scene.to_dict())  # view-only edits keep the sim
        self.scene = Scene.from_dict(data)
        if changed:  # marker-only changes keep the cooked simulation
            self._invalidate()
        elif self.sim is not None:
            self.sim.scene = self.scene
        return changed

    def get_history(self) -> dict:
        """Labels of the undo and redo stacks, oldest first."""
        return {"undo": [lab for lab, _ in self._undo], "redo": [lab for lab, _ in reversed(self._redo)]}

    def describe_params(self, kind: str | None = None) -> dict:
        """Labels, units, hard limits and slider ranges of every parameter (or one kind's)."""
        kinds = [kind] if kind else list(P.SPECS)
        for k in kinds:
            if k not in P.SPECS:
                raise CommandError(f"unknown kind {k!r}; choose from {sorted(P.SPECS)}")
        return {k: {n: s.to_dict() for n, s in P.SPECS[k].items()} for k in kinds}

    # -- scene editing -----------------------------------------------------------
    def new_scene(self, preset: str | None = None, **options) -> dict:
        """Start an empty scene, or one of the presets (see list_presets)."""
        if preset is not None and preset not in PRESETS:
            raise CommandError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        scene = Scene() if preset is None else PRESETS[preset].build(**options)
        self._checkpoint(f"new scene ({preset})" if preset else "new scene")
        self.scene = scene
        self._invalidate()
        return self.describe_scene()

    def list_presets(self) -> list[str]:
        return list(PRESETS)

    def describe_presets(self) -> list[dict]:
        """Every preset with its display label and a one-line description."""
        return [{"name": n, "label": p.label, "description": p.description} for n, p in PRESETS.items()]

    def set_settings(self, **values) -> dict:
        valid = {f.name for f in fields(Settings)}
        for k, v in values.items():
            if k not in valid:
                raise CommandError(f"unknown setting {k!r}; valid: {sorted(valid)}")
        _validate_box("settings", {k: v for k, v in values.items() if k in ("fps", "gravity")})
        self._checkpoint("change settings")
        for k, v in values.items():
            setattr(self.scene.settings, k, _coerce(v))
        self._invalidate()
        return self.describe_scene()["settings"]

    def set_tank(self, lo: list[float], hi: list[float]) -> dict:
        _validate_box("tank", {"lo": lo, "hi": hi})
        self._checkpoint("change tank")
        self.scene.tank = Tank(tuple(lo), tuple(hi))
        self._invalidate()
        return {"lo": list(lo), "hi": list(hi)}

    def create_object(self, kind: str, name: str, **params) -> dict:
        """Add an object. kind:
        rigid_box (position, half_extents, density, velocity);
        fluid_block (lo, hi, spacing, density, viscosity);
        garment (panels: [{name, outline: [[u, v], ...], position, rotation, wrap_radius, material}],
        seams: [{a, a_edge, b, b_edge, reverse, stiffness}], resolution, sew_time);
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
        _validate_box(kind, {k: v for k, v in params.items() if P.spec(kind, k)})
        if name in self.scene.object_names():
            raise CommandError(f"object {name!r} already exists")
        self._checkpoint(f"create {name}")
        try:
            self.scene.add(obj)
        except ValueError as e:
            raise CommandError(str(e)) from None
        self._invalidate()
        return self.get_object(name)

    def delete_object(self, name: str) -> dict:
        self._find(name)
        self._checkpoint(f"delete {name}")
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
        kind = next(k for k, cls in KINDS.items() if isinstance(obj, cls))
        candidate = {param: value}
        if param in ("lo", "hi"):
            candidate = {"lo": obj.lo, "hi": obj.hi, param: value}
        _validate_box(kind, candidate)
        if isinstance(obj, Garment | AnimatedBox) and param in ("panels", "seams", "keys"):
            fresh = (garment_from_dict if isinstance(obj, Garment) else animated_box_from_dict)({"name": name, param: value})
            value = getattr(fresh, param)
        else:
            value = _coerce(value)
        if param == "material":
            try:
                _check_materials(type(obj)(**{**{f.name: getattr(obj, f.name) for f in fields(obj)}, "material": value}))
            except KeyError as e:
                raise CommandError(str(e)) from None
        self._checkpoint(f"set {name}.{param}")
        setattr(obj, param, value)
        self._invalidate()
        return self.get_object(name)

    def translate_object(self, name: str, offset: list[float]) -> dict:
        """Move an object's start (rigid box position, or both fluid corners) by offset (x, y, z), in one undo step."""
        obj = self._find(name)
        if len(offset) != 3 or not all(isinstance(v, (int, float)) for v in offset):
            raise CommandError("offset needs 3 numbers (x, y, z)")
        kind = next(k for k, cls in KINDS.items() if isinstance(obj, cls))
        keys = {"rigid_box": ("position",), "fluid_block": ("lo", "hi"), "hardware": ("position",), "strap": ("start", "end")}
        if kind not in keys:
            raise CommandError(f"{kind} objects cannot be moved this way yet")
        moved = {k: tuple(a + b for a, b in zip(getattr(obj, k), offset, strict=True)) for k in keys[kind]}
        _validate_box(kind, moved)
        self._checkpoint(f"move {name}")
        for k, v in moved.items():
            setattr(obj, k, v)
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
        self._checkpoint(f"attach {object} {where} to {target}")
        self.scene.attachments.append(Attachment(object, where, target, stiffness, length))
        self._invalidate()
        return [asdict(a) for a in self.scene.attachments]

    def detach(self, object: str, where: str | None = None) -> list[dict]:
        """Remove the attachments of an object (all, or only those at ``where``)."""
        self._checkpoint(f"detach {object}")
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
        self._checkpoint(f"couple {source} → {target}")
        self.scene.coupling = [r for r in self.scene.coupling if (r["source"], r["target"]) != (source, target)]
        self.scene.coupling.append({"source": source, "target": target, "mode": mode})
        self._invalidate()
        return list(self.scene.coupling)

    # -- markers (timeline notes; they do not change the simulation) --------------------
    def add_marker(self, frame: int, name: str = "", note: str = "") -> list[dict]:
        """Add a named marker with an optional note at a frame, or rename the one there."""
        if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
            raise CommandError("frame must be a whole number, 0 or more")
        self._checkpoint(f"marker at {frame}")
        self.scene.markers = [m for m in self.scene.markers if m["frame"] != frame]
        self.scene.markers.append({"frame": frame, "name": str(name), "note": str(note)})
        self.scene.markers.sort(key=lambda m: m["frame"])
        return self.list_markers()

    def remove_marker(self, frame: int) -> list[dict]:
        if all(m["frame"] != frame for m in self.scene.markers):
            raise CommandError(f"no marker at frame {frame}")
        self._checkpoint(f"remove marker at {frame}")
        self.scene.markers = [m for m in self.scene.markers if m["frame"] != frame]
        return self.list_markers()

    def list_markers(self) -> list[dict]:
        return [dict(m) for m in self.scene.markers]

    def remove_coupling(self, source: str, target: str) -> list[dict]:
        """Remove the coupling rule from source to target."""
        if not any((r["source"], r["target"]) == (source, target) for r in self.scene.coupling):
            raise CommandError(f"no coupling from {source} to {target}")
        self._checkpoint(f"uncouple {source} → {target}")
        self.scene.coupling = [r for r in self.scene.coupling if (r["source"], r["target"]) != (source, target)]
        self._invalidate()
        return list(self.scene.coupling)

    def describe_graph(self) -> dict:
        """The scene as a node graph: object, collider, solver and output nodes, and the wires between them."""
        from .graph import scene_graph

        return scene_graph(self.scene)

    def set_node_layout(self, positions: dict) -> dict:
        """Place nodes in the node editor: {node id: [x, y]}. Layout only; the simulation is kept."""
        valid = {n["id"] for n in self.describe_graph()["nodes"]}
        for k, v in positions.items():
            if k not in valid:
                raise CommandError(f"no node {k!r}; nodes are {sorted(valid)}")
            if len(v) != 2 or not all(isinstance(c, (int, float)) for c in v):
                raise CommandError("a position is [x, y]")
        self._checkpoint("move nodes")
        self.scene.node_layout.update({k: [float(v[0]), float(v[1])] for k, v in positions.items()})
        return dict(self.scene.node_layout)

    def describe_scene(self) -> dict:
        d = self.scene.to_dict()
        d["built"] = self.sim is not None
        return d

    def save_scene(self, path: str) -> dict:
        self.scene.save(path)
        return {"saved": str(Path(path))}

    def load_scene(self, path: str) -> dict:
        scene = Scene.load(path)
        self._checkpoint(f"load {Path(path).name}")
        self.scene = scene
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
    "new_scene", "list_presets", "describe_presets", "set_settings", "set_tank", "create_object", "delete_object",
    "get_object", "set_param", "translate_object", "get_param", "attach", "detach", "list_materials", "set_coupling", "describe_scene", "save_scene",
    "load_scene", "build", "step", "reset", "get_scene_stats", "start_recording", "export_cache",
    "remove_coupling", "describe_graph", "set_node_layout",
    "undo", "redo", "get_history", "describe_params", "add_marker", "remove_marker", "list_markers",
]  # fmt: skip
