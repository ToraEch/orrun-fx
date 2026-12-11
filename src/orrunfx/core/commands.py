# SPDX-License-Identifier: GPL-3.0-or-later
"""The command API.

Every front end (the Qt app, scripts, the MCP server) changes the engine only
through these commands. Each command takes and returns plain JSON-friendly
data, so the MCP server can expose them one-to-one.
"""

from __future__ import annotations

import functools
import json
import time
import zlib
from dataclasses import fields
from pathlib import Path
from typing import Any

from ..scene import presets
from ..scene.scene import FluidBlock, RigidBox, Scene, Settings, Tank
from . import params as P
from . import validate as V
from .cache import CacheRecorder
from .simulation import Simulation

KINDS = {"rigid_box": RigidBox, "fluid_block": FluidBlock}
PRESETS = presets.PRESETS
UNDO_LIMIT = 200


MAX_SCENE_BYTES = 64 * 1024 * 1024
AUTOSAVE_SIM_SECONDS = 5.0


class CommandError(ValueError):
    pass


class InternalError(CommandError):
    """An unexpected failure inside a command (a bug). The scene is left as it was."""


def _guarded(mutates: bool):
    """Make a command all-or-nothing.

    Bad arguments become CommandError. If the command fails half way (a bug),
    the scene and undo history are put back exactly as they were and the
    failure is reported as InternalError instead of crashing the caller.
    After a change the whole scene is validated, so no command can leave an
    out-of-limit or unsaveable scene behind.
    """

    def wrap(method):
        @functools.wraps(method)
        def run(self, *args, **kwargs):
            if not mutates:
                try:
                    return method(self, *args, **kwargs)
                except CommandError:
                    raise
                except Exception as e:
                    raise InternalError(f"internal error in {method.__name__}: {type(e).__name__}: {e}") from e
            if self._before is not None:  # a command calling another command
                return method(self, *args, **kwargs)
            before = self._before = _freeze(self.scene)
            state = (self.sim, self.recorder, list(self._undo), list(self._redo))
            try:
                result = method(self, *args, **kwargs)
                V.validate_scene(self.scene, self._valid)
                self._after_change()
                return result
            except Exception as e:
                self.scene = Scene.from_dict(_thaw(before))
                self.sim, self.recorder, self._undo, self._redo = state
                if self.sim is not None:
                    self.sim.scene = self.scene
                if isinstance(e, CommandError):
                    raise
                if isinstance(e, ValueError):  # a limit caught by the final scene check
                    raise CommandError(str(e)) from None
                raise InternalError(f"internal error in {method.__name__}: {type(e).__name__}: {e}") from e
            finally:
                self._before = None

        return run

    return wrap


def _freeze(scene: Scene) -> bytes:
    """Compact snapshot of a scene for the undo stack (a 10k-object scene is ~200 KB, not ~20 MB)."""
    # the C JSON encoder walks the dataclasses directly (vars), much faster than to_dict first
    return zlib.compress(json.dumps(scene, default=vars, separators=(",", ":"), allow_nan=False).encode(), 1)


def _thaw(snap: bytes) -> dict:
    return json.loads(zlib.decompress(snap))


def _check(fn, *args):
    """Run a validate.* check, turning its ValueError into CommandError."""
    try:
        return fn(*args)
    except ValueError as e:
        raise CommandError(str(e)) from None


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
        self._undo: list[tuple[str, bytes]] = []  # (label, frozen scene before the change)
        self._redo: list[tuple[str, bytes]] = []
        self._before: bytes | None = None  # frozen scene at the start of the running command
        self._valid: set = set()  # objects already validated (see validate.validate_scene)
        self.autosave_path: Path | None = None
        self._autosaved_at = 0.0

    # -- undo -----------------------------------------------------------------------
    def _checkpoint(self, label: str) -> None:
        self._undo.append((label, self._before if self._before is not None else _freeze(self.scene)))
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()

    @_guarded(mutates=True)
    def undo(self) -> dict:
        """Undo the last scene change. Returns what was undone and the scene."""
        if not self._undo:
            raise CommandError("nothing to undo")
        label, data = self._undo.pop()
        self._redo.append((label, _freeze(self.scene)))
        changed = self._restore(data)
        return {"undone": label, "resimulate": changed, "scene": self.describe_scene()}

    @_guarded(mutates=True)
    def redo(self) -> dict:
        """Redo the last undone scene change."""
        if not self._redo:
            raise CommandError("nothing to redo")
        label, data = self._redo.pop()
        self._undo.append((label, _freeze(self.scene)))
        changed = self._restore(data)
        return {"redone": label, "resimulate": changed, "scene": self.describe_scene()}

    def _restore(self, snap: bytes) -> bool:
        def sim_part(d):
            return {k: v for k, v in d.items() if k not in ("markers", "node_layout")}

        data = _thaw(snap)
        changed = sim_part(data) != sim_part(_thaw(_freeze(self.scene)))  # view-only edits keep the sim
        self.scene = Scene.from_dict(data)
        if changed:  # marker-only changes keep the cooked simulation
            self._invalidate()
        elif self.sim is not None:
            self.sim.scene = self.scene
        return changed

    @_guarded(mutates=False)
    def get_history(self) -> dict:
        """Labels of the undo and redo stacks, oldest first."""
        return {"undo": [lab for lab, _ in self._undo], "redo": [lab for lab, _ in reversed(self._redo)]}

    @_guarded(mutates=False)
    def describe_params(self, kind: str | None = None) -> dict:
        """Labels, units, hard limits and slider ranges of every parameter (or one kind's)."""
        kinds = [_check(V.check_choice, kind, P.SPECS, "kind")] if kind is not None else list(P.SPECS)
        return {k: {n: s.to_dict() for n, s in P.SPECS[k].items()} for k in kinds}

    # -- scene editing -----------------------------------------------------------
    @_guarded(mutates=True)
    def new_scene(self, preset: str | None = None, **options) -> dict:
        """Start an empty scene, or one of the presets (see list_presets)."""
        if preset is not None:
            _check(V.check_choice, preset, PRESETS, "preset")
        if "spacing" in options:
            _check(P.validate, "fluid_block", "spacing", options["spacing"])
        if "seed" in options:
            _check(V.check_int, options["seed"], "seed", 0, V.MAX_SEED)
        if "device" in options:
            _check(V.check_device, options["device"])
        try:
            scene = Scene() if preset is None else PRESETS[preset].build(**options)
        except TypeError as e:
            raise CommandError(f"preset {preset!r} does not take those options: {e}") from None
        _check(V.validate_scene, scene)
        self._checkpoint(f"new scene ({preset})" if preset else "new scene")
        self.scene = scene
        self._invalidate()
        return self.describe_scene()

    @_guarded(mutates=False)
    def list_presets(self) -> list[str]:
        return list(PRESETS)

    @_guarded(mutates=False)
    def describe_presets(self) -> list[dict]:
        """Every preset with its display label and a one-line description."""
        return [{"name": n, "label": p.label, "description": p.description} for n, p in PRESETS.items()]

    @_guarded(mutates=True)
    def set_settings(self, **values) -> dict:
        valid = {f.name for f in fields(Settings)}
        for k in values:
            _check(V.check_choice, k, valid, "setting")
        _validate_box("settings", {k: v for k, v in values.items() if k in ("fps", "gravity")})
        if "seed" in values:
            _check(V.check_int, values["seed"], "seed", 0, V.MAX_SEED)
        if "device" in values:
            _check(V.check_device, values["device"])
        self._checkpoint("change settings")
        for k, v in values.items():
            setattr(self.scene.settings, k, _coerce(v))
        self._invalidate()
        return self.describe_scene()["settings"]

    @_guarded(mutates=True)
    def set_tank(self, lo: list[float], hi: list[float]) -> dict:
        _check(V.check_box, lo, hi, "tank")
        self._checkpoint("change tank")
        self.scene.tank = Tank(tuple(lo), tuple(hi))
        self._invalidate()
        return {"lo": list(lo), "hi": list(hi)}

    @_guarded(mutates=True)
    def create_object(self, kind: str, name: str, **params) -> dict:
        """Add an object. kind: rigid_box (position, half_extents, density, velocity) or
        fluid_block (lo, hi, spacing, density, viscosity)."""
        _check(V.check_choice, kind, KINDS, "kind")
        _check(V.check_name, name)
        _check(V.check_object_params, kind, params)
        try:
            obj = KINDS[kind](name=name, **{k: _coerce(v) for k, v in params.items()})
        except TypeError as e:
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

    @_guarded(mutates=True)
    def delete_object(self, name: str) -> dict:
        self._find(name)
        self._checkpoint(f"delete {name}")
        self.scene.remove(name)
        self._invalidate()
        return {"deleted": name}

    @_guarded(mutates=False)
    def get_object(self, name: str) -> dict:
        obj = self._find(name)
        kind = next(k for k, cls in KINDS.items() if isinstance(obj, cls))
        return {"kind": kind, **{f.name: _listify(getattr(obj, f.name)) for f in fields(obj)}}

    @_guarded(mutates=True)
    def set_param(self, name: str, param: str, value: Any) -> dict:
        obj = self._find(name)
        kind = next(k for k, cls in KINDS.items() if isinstance(obj, cls))
        if not isinstance(param, str) or param not in P.SPECS[kind]:
            raise CommandError(f"{name!r} has no settable parameter {param!r}; valid: {sorted(P.SPECS[kind])}")
        candidate = {param: value}
        if param in ("lo", "hi"):
            candidate = {"lo": obj.lo, "hi": obj.hi, param: value}
        _validate_box(kind, candidate)
        self._checkpoint(f"set {name}.{param}")
        setattr(obj, param, _coerce(value))
        self._invalidate()
        return self.get_object(name)

    @_guarded(mutates=True)
    def translate_object(self, name: str, offset: list[float]) -> dict:
        """Move an object's start (rigid box position, or both fluid corners) by offset (x, y, z), in one undo step."""
        obj = self._find(name)
        if not isinstance(offset, (list, tuple)) or len(offset) != 3 or not all(V.is_number(v) for v in offset):
            raise CommandError("offset needs 3 finite numbers (x, y, z)")
        kind = next(k for k, cls in KINDS.items() if isinstance(obj, cls))
        moved = {k: tuple(a + b for a, b in zip(getattr(obj, k), offset, strict=True))
                 for k in (("position",) if kind == "rigid_box" else ("lo", "hi"))}
        _validate_box(kind, moved)
        self._checkpoint(f"move {name}")
        for k, v in moved.items():
            setattr(obj, k, v)
        self._invalidate()
        return self.get_object(name)

    @_guarded(mutates=False)
    def get_param(self, name: str, param: str) -> Any:
        return self.get_object(name)[param]

    @_guarded(mutates=True)
    def set_coupling(self, source: str, target: str, mode: str = "lagged") -> list[dict]:
        """Couple two solvers. mode: one_way, lagged (two-way, one step late) or strong (not yet)."""
        _check(V.check_choice, mode, V.COUPLING_MODES, "coupling mode")
        _check(V.check_choice, source, V.SOLVERS, "solver")
        _check(V.check_choice, target, V.SOLVERS, "solver")
        if source == target:
            raise CommandError("a solver cannot be coupled to itself")
        self._checkpoint(f"couple {source} → {target}")
        self.scene.coupling = [r for r in self.scene.coupling if (r["source"], r["target"]) != (source, target)]
        self.scene.coupling.append({"source": source, "target": target, "mode": mode})
        self._invalidate()
        return list(self.scene.coupling)

    # -- markers (timeline notes; they do not change the simulation) --------------------
    @_guarded(mutates=True)
    def add_marker(self, frame: int, name: str = "", note: str = "") -> list[dict]:
        """Add a named marker with an optional note at a frame, or rename the one there."""
        _check(V.check_int, frame, "frame", 0, 10**9)
        self._checkpoint(f"marker at {frame}")
        self.scene.markers = [m for m in self.scene.markers if m["frame"] != frame]
        self.scene.markers.append({"frame": frame, "name": str(name), "note": str(note)})
        self.scene.markers.sort(key=lambda m: m["frame"])
        return self.list_markers()

    @_guarded(mutates=True)
    def remove_marker(self, frame: int) -> list[dict]:
        if all(m["frame"] != frame for m in self.scene.markers):
            raise CommandError(f"no marker at frame {frame}")
        self._checkpoint(f"remove marker at {frame}")
        self.scene.markers = [m for m in self.scene.markers if m["frame"] != frame]
        return self.list_markers()

    @_guarded(mutates=False)
    def list_markers(self) -> list[dict]:
        return [dict(m) for m in self.scene.markers]

    @_guarded(mutates=True)
    def remove_coupling(self, source: str, target: str) -> list[dict]:
        """Remove the coupling rule from source to target."""
        if not any((r["source"], r["target"]) == (source, target) for r in self.scene.coupling):
            raise CommandError(f"no coupling from {source} to {target}")
        self._checkpoint(f"uncouple {source} → {target}")
        self.scene.coupling = [r for r in self.scene.coupling if (r["source"], r["target"]) != (source, target)]
        self._invalidate()
        return list(self.scene.coupling)

    @_guarded(mutates=False)
    def describe_graph(self) -> dict:
        """The scene as a node graph: object, collider, solver and output nodes, and the wires between them."""
        from .graph import scene_graph

        return scene_graph(self.scene)

    @_guarded(mutates=True)
    def set_node_layout(self, positions: dict) -> dict:
        """Place nodes in the node editor: {node id: [x, y]}. Layout only; the simulation is kept."""
        if not isinstance(positions, dict):
            raise CommandError("positions is {node id: [x, y]}")
        valid = {n["id"] for n in self.describe_graph()["nodes"]}
        for k, v in positions.items():
            if k not in valid:
                raise CommandError(f"no node {k!r}; nodes are {sorted(valid)}")
            _check(V.check_vec, v, "a node position [x, y]", 2)
        self._checkpoint("move nodes")
        self.scene.node_layout.update({k: [float(v[0]), float(v[1])] for k, v in positions.items()})
        return dict(self.scene.node_layout)

    @_guarded(mutates=False)
    def describe_scene(self) -> dict:
        d = self.scene.to_dict()
        d["built"] = self.sim is not None
        return d

    @_guarded(mutates=False)
    def save_scene(self, path: str) -> dict:
        """Save the scene as JSON. The write is atomic: a crash mid-save keeps the old file."""
        p = _path(path)
        try:
            self.scene.save(p)
        except OSError as e:
            raise CommandError(f"could not save {p}: {e.strerror or e}") from None
        return {"saved": str(p)}

    @_guarded(mutates=True)
    def load_scene(self, path: str) -> dict:
        """Load a scene saved by save_scene. A damaged or hand-edited file is refused with the reason."""
        p = _path(path)
        try:
            if p.stat().st_size > MAX_SCENE_BYTES:
                raise CommandError(f"{p.name} is larger than {MAX_SCENE_BYTES // 2**20} MB; not a scene file")
            data = json.loads(p.read_text(encoding="utf-8"))
        except OSError as e:
            raise CommandError(f"could not read {p}: {e.strerror or e}") from None
        except (ValueError, RecursionError) as e:  # bad UTF-8, bad JSON, absurd nesting
            raise CommandError(f"{p.name} is not a valid scene file: {str(e)[:200]}") from None
        scene = _check(scene_from_data, data)
        self._checkpoint(f"load {p.name}")
        self.scene = scene
        self._invalidate()
        return self.describe_scene()

    # -- running -------------------------------------------------------------------
    @_guarded(mutates=False)
    def build(self) -> dict:
        """Build the simulation from the scene without stepping (frame 0)."""
        self._ensure_sim()
        return self.get_scene_stats()

    @_guarded(mutates=False)
    def step(self, frames: int = 1) -> dict:
        """Advance the simulation, building it first if the scene changed."""
        _check(V.check_int, frames, "frames", 1, V.MAX_STEP_FRAMES)
        sim = self._ensure_sim()
        for _ in range(frames):
            sim.step()
            bad = sim.unstable_solvers()
            if bad:
                frame = sim.frame
                self._invalidate()  # never hand out or cache a broken state; the next step rebuilds
                raise CommandError(f"the {' and '.join(bad)} simulation became unstable (NaN) at frame {frame}; "
                                   "check for overlapping objects or extreme settings")
            if self.recorder:
                self.recorder.record(sim)
            if self.autosave_path is not None and time.monotonic() - self._autosaved_at > AUTOSAVE_SIM_SECONDS:
                self._write_autosave()
        return self.get_scene_stats()

    @_guarded(mutates=False)
    def reset(self) -> dict:
        if self.sim:
            self.sim.reset()
        if self.recorder:
            self.recorder.clear()
        return self.get_scene_stats()

    @_guarded(mutates=False)
    def get_scene_stats(self) -> dict:
        if self.sim is None:
            return {"built": False, "objects": self.scene.object_names()}
        return {"built": True, **self.sim.stats()}

    # -- caches --------------------------------------------------------------------
    @_guarded(mutates=False)
    def start_recording(self) -> dict:
        """Record every following frame so it can be exported with export_cache."""
        self.recorder = CacheRecorder()
        if self.sim:
            self.recorder.record(self.sim)
        return {"recording": True}

    @_guarded(mutates=False)
    def export_cache(self, path: str) -> dict:
        """Write recorded frames as USD (.usda): rigid bodies as xforms, fluid as points."""
        if not self.recorder or not self.recorder.frames:
            raise CommandError("nothing recorded; call start_recording before step")
        p = _path(path)
        try:
            return self.recorder.write_usda(p, self.scene)
        except OSError as e:
            raise CommandError(f"could not write {p}: {e.strerror or e}") from None

    # -- autosave (crash recovery) ------------------------------------------------------------
    def enable_autosave(self, path: str | Path) -> None:
        """Keep a crash-recovery copy of the scene at ``path``.

        It is rewritten atomically after every change (so a crash or a kill, even
        mid-write, always leaves the last good copy) and, while simulating, at most
        every AUTOSAVE_SIM_SECONDS with the cooked frame. Recover with Engine.recover.
        """
        self.autosave_path = Path(path)
        self._write_autosave()

    def disable_autosave(self, delete: bool = True) -> None:
        """Stop autosaving (on a clean exit), deleting the recovery file by default."""
        if self.autosave_path and delete:
            self.autosave_path.unlink(missing_ok=True)
        self.autosave_path = None

    @classmethod
    def recover(cls, path: str | Path) -> Engine:
        """An engine holding the scene from an autosave file; ``recovered_frame`` is the frame it had cooked to."""
        p = Path(path)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as e:
            raise CommandError(f"cannot read the autosave {p}: {e}") from None
        if not isinstance(data, dict) or data.get("orrunfx_autosave") != 1:
            raise CommandError(f"{p.name} is not an orrun-fx autosave")
        engine = cls(_check(scene_from_data, data.get("scene")))
        frame = data.get("frame")
        engine.recovered_frame = frame if isinstance(frame, int) and not isinstance(frame, bool) and frame >= 0 else 0
        engine.enable_autosave(p)
        return engine

    def _after_change(self) -> None:
        if self.autosave_path is not None:
            self._write_autosave()

    def _write_autosave(self) -> None:
        from ..scene.scene import atomic_write_text

        doc = {"orrunfx_autosave": 1, "saved_at": time.time(), "frame": self.sim.frame if self.sim else 0,
               "scene": self.scene.to_dict()}
        try:
            atomic_write_text(self.autosave_path, json.dumps(doc, separators=(",", ":"), allow_nan=False))
        except OSError:
            pass  # a full disk must not stop the user working; the previous autosave stays intact
        self._autosaved_at = time.monotonic()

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
            try:
                self.sim = Simulation(self.scene)
            except (ValueError, TypeError, NotImplementedError) as e:  # solver refused this scene
                raise CommandError(f"cannot build the simulation: {e}") from None
            if self.recorder:
                self.recorder.clear()
                self.recorder.record(self.sim)
        return self.sim


def _path(path: Any) -> Path:
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise CommandError(f"path must be a file path, got {path!r}")
    return Path(path)


def scene_from_data(data: Any) -> Scene:
    """Build a Scene from untrusted JSON data (a file, an agent). Raises ValueError with the reason."""
    if not isinstance(data, dict):
        raise ValueError("a scene file holds a JSON object")
    try:
        scene = Scene.from_dict(data)
    except (TypeError, KeyError, AttributeError, ValueError) as e:
        raise ValueError(f"not a valid scene: {e}") from None
    V.validate_scene(scene)
    return scene


def _listify(v):
    return list(v) if isinstance(v, tuple) else v


# Commands exposed to front ends and agents, in display order.
COMMANDS = [
    "new_scene", "list_presets", "describe_presets", "set_settings", "set_tank", "create_object", "delete_object",
    "get_object", "set_param", "translate_object", "get_param", "set_coupling", "describe_scene", "save_scene",
    "load_scene", "build", "step", "reset", "get_scene_stats", "start_recording", "export_cache",
    "remove_coupling", "describe_graph", "set_node_layout",
    "undo", "redo", "get_history", "describe_params", "add_marker", "remove_marker", "list_markers",
]  # fmt: skip
