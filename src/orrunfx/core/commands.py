# SPDX-License-Identifier: GPL-3.0-or-later
"""The command API.

Every front end (the Qt app, scripts, the MCP server) changes the engine only
through these commands. Each command takes and returns plain JSON-friendly
data, so the MCP server can expose them one-to-one.
"""

from __future__ import annotations

import copy
import functools
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from dataclasses import asdict, fields
from pathlib import Path
from collections.abc import Callable
from typing import Any

from ..audio.commands import (
    ACOUSTICS_COMMANDS,
    ASSEMBLY_COMMANDS,
    FOLEY_COMMANDS,
    VOICE_COMMANDS,
    AudioCommands,
)
from ..audio.modal.commands import SOUND_COMMANDS, SoundCommands
from ..cloth.commands import PATTERN_COMMANDS, PatternCommands
from ..fields.commands import FIELD_COMMANDS, FIELD_READS, FieldCommands, FieldGestureCommands
from ..fields.edit_commands import EDIT_COMMANDS, EDIT_READS, FieldEditCommands
from ..sculpt.commands import SCULPT_COMMANDS, SCULPT_READS, SculptCommands
from ..unified.commands import BRICK_COMMANDS, BRICK_READS, BrickCommands
from ..paint.commands import PAINT_COMMANDS, PAINT_READS, PaintCommands
from ..scene.compose_commands import COMPOSE_COMMANDS, COMPOSE_READS, ComposeCommands
from ..rig.commands import RIG_COMMANDS, RIG_READS, RigCommands
from ..hair.commands import HAIR_COMMANDS, HairCommands
from .network_commands import NETWORK_EDIT_COMMANDS, NETWORK_READS, NetworkEditCommands
from ..character.commands import CHAR_COMMANDS, CharacterCommands
from ..scene import presets
from ..cloth import materials
from ..cloth.pattern import check_path
from ..scene.scene import (
    POSE_BLENDS,
    AnimatedBox,
    Attachment,
    Breakable,
    Character,
    FieldCollider,
    FluidBlock,
    Garment,
    MpmBody,
    MpmDomain,
    Hardware,
    RigidBox,
    Scene,
    GasDomain,
    GasSource,
    HairObject,
    Settings,
    Strap,
    MeshCollider,
    MetalSheet,
    Snap,
    animated_box_from_dict,
    character_from_dict,
    garment_from_dict,
    hardware_from_dict,
    retry_sharing,
    mesh_collider_from_dict,
    breakable_from_dict,
    joint_from_dict,
)
from ..scene.scene import _plain
from . import nodegraph as G
from . import params as P
from . import progress
from . import validate as V
from . import checkpoint as sim_checkpoint
from .cache import CacheRecorder
from .simulation import Simulation
from .health import HEALTH_COMMANDS, HealthCommands
from .net_commands import NET_COMMANDS, NET_READS, NetCommands
from .zone_commands import ZONE_COMMANDS, ZONE_READS, ZoneCommands
from .render_commands import RENDER_COMMANDS, RenderCommands
from .vision import VISION_COMMANDS, VisionCommands
from .script_commands import SCRIPT_COMMANDS, SCRIPT_READS, ScriptCommands

KINDS = {
    "rigid_box": RigidBox,
    "breakable": Breakable,
    "fluid_block": FluidBlock,
    "garment": Garment,
    "strap": Strap,
    "hardware": Hardware,
    "animated_box": AnimatedBox,
    "mesh_collider": MeshCollider,
    "snap": Snap,
    "character": Character,
    "metal_sheet": MetalSheet,
    "gas_domain": GasDomain,
    "gas_source": GasSource,
    "mpm_domain": MpmDomain,
    "mpm_body": MpmBody,
}
# Every kind of object a scene can hold, for naming the kind of one found by name. Field colliders and hair are
# made by graph nodes only (field_collider command, Hair Object node), so create_object does not offer them;
# looking them up in KINDS alone raised StopIteration (ui-stress seed 27411).
OBJECT_KINDS = {**KINDS, "field_collider": FieldCollider, "hair": HairObject}


def _kind_of(obj) -> str:
    return next(k for k, cls in OBJECT_KINDS.items() if isinstance(obj, cls))


GRAPH_SOLVER = {"rigid_box": "rigid", "fluid_block": "fluid", "gas_domain": "gas", "gas_source": "gas", "mpm_domain": "mpm",
                "mpm_body": "mpm"}
# kinds whose parameters hold nested objects (panels, seams, keyframes)
SCENE_SOLVERS = ("cloth", "anim", "character", "metal")  # solvers whose coupling rules live in the scene, not the graph
CLOTH_KINDS = ("garment", "strap", "hardware", "animated_box", "mesh_collider", "snap", "character", "metal_sheet")  # scene objects outside the node graph (for now)
_BUILDERS = {
    "garment": garment_from_dict, "animated_box": animated_box_from_dict, "hardware": hardware_from_dict,
    "mesh_collider": mesh_collider_from_dict, "character": character_from_dict,
}  # fmt: skip
PRESETS = presets.PRESETS
TANK_SOLVERS = ("rigid", "fluid")  # solvers a tank is wired into (the gas has its own domain box)
UNDO_LIMIT = 200


MAX_SCENE_BYTES = 64 * 1024 * 1024
AUTOSAVE_SIM_SECONDS = 5.0
# A recovery copy up to this size (the last one written) is written before the command returns, so every finished
# edit is on disk, however slow the disk's flush is (Windows: tens of ms). A bigger scene's copy (thousands of
# objects) is written on the autosave thread instead (B17), newest first, so edits never wait on its JSON and the
# disk; the scene itself is still copied on the engine thread.
AUTOSAVE_SYNC_BYTES = 512 * 1024
CHECKPOINT_SECONDS = 30.0  # while recording to a file: save the whole sim state at most this often (core/checkpoint.py)


def _rotate_versions(p: Path, keep: int) -> None:
    """scene.orrun -> scene.orrun1 -> scene.orrun2 ... (Blender's Save Versions), keeping ``keep`` copies."""
    for i in range(keep, 1, -1):
        older = p.with_name(f"{p.name}{i - 1}")
        if older.exists():
            os.replace(older, p.with_name(f"{p.name}{i}"))
    shutil.copy2(p, p.with_name(f"{p.name}1"))


class CommandError(ValueError):
    pass


class InternalError(CommandError):
    """An unexpected failure inside a command (a bug). The scene is left as it was."""


_HINTS: dict = {}


def _type_ok(v, t) -> bool:
    """Whether ``v`` fits the annotation ``t`` (the plain types JSON and MCP can carry)."""
    import types
    import typing

    if t is typing.Any or t is inspect.Parameter.empty:
        return True
    origin = typing.get_origin(t)
    if origin in (typing.Union, types.UnionType):
        return any(_type_ok(v, a) for a in typing.get_args(t))
    if t is type(None):
        return v is None
    if t is float:
        return V.is_number(v)
    if t is int:
        return isinstance(v, int) and not isinstance(v, bool)
    if t is bool:
        return isinstance(v, bool)
    if t is Path or t is str:  # file arguments may be Path objects when called from Python
        return isinstance(v, str | os.PathLike)
    if origin in (list, tuple):
        if not isinstance(v, list | tuple):
            return False
        args = [a for a in typing.get_args(t) if a is not Ellipsis]
        return not args or all(_type_ok(x, args[0]) for x in v)
    if origin is dict:
        if not isinstance(v, dict):
            return False
        args = typing.get_args(t)
        return not args or all(_type_ok(k, args[0]) and _type_ok(x, args[1]) for k, x in v.items())
    if isinstance(t, type):
        return isinstance(v, t)
    return True


def _check_types(method, args, kwargs) -> None:
    """Refuse arguments of the wrong type before the command runs, naming the argument and what it takes."""
    import typing

    hints = _HINTS.get(method)
    if hints is None:
        try:
            hints = typing.get_type_hints(method)
        except Exception:  # noqa: BLE001 - an annotation that cannot be resolved is simply not checked
            hints = {}
        hints.pop("return", None)
        _HINTS[method] = hints
    sig = inspect.signature(method)
    try:
        bound = sig.bind_partial(None, *args, **kwargs)
    except TypeError:
        bound = None
    for name, value in (bound.arguments if bound else kwargs).items():
        if name in FILE_ARGS and _is_device(value):
            raise CommandError(f"{method.__name__}: {name} {value!r:.80} names a device, not a file or folder")
    try:
        bound = sig.bind(None, *args, **kwargs)
    except TypeError as e:
        raise CommandError(f"bad arguments for {method.__name__}: {e}") from None
    for name, value in bound.arguments.items():
        p = sig.parameters[name]
        if p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL) or name not in hints:
            continue
        if not _type_ok(value, hints[name]):
            t = hints[name]
            want = t.__name__ if isinstance(t, type) else str(t).replace("typing.", "")
            raise CommandError(f"{method.__name__}: {name} must be {want}, got {value!r:.80}")


# arguments that name a file or folder: a device there (Windows "con", /dev/zero) would block or never end
FILE_ARGS = frozenset({"path", "assembly", "blend", "folder", "frames_file", "data_dir", "save_dir", "out",
                       "out_dir", "output"})
_WIN_DEVICES = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"{d}{i}" for d in ("COM", "LPT")
                                                                              for i in range(10))})


def _is_device(value: Any) -> bool:
    """Does this path name a device (a console, a pipe, /dev/zero) rather than a file or folder? Reading the
    Windows console "con" waits for keyboard input forever (the command fuzzer hung on it, issue 463)."""
    import stat

    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    if os.name == "nt" and Path(value).name.split(".")[0].rstrip(" ").upper() in _WIN_DEVICES:
        return True
    try:
        mode = os.stat(value).st_mode
    except (OSError, ValueError):
        return False  # missing or unreadable: the command reports that itself
    return not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))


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
            if self._before is None:  # only at the outer call: commands calling commands are trusted
                _check_types(method, args, kwargs)
            if not mutates:
                try:
                    return method(self, *args, **kwargs)
                except CommandError:
                    raise
                except Exception as e:
                    raise InternalError(f"internal error in {method.__name__}: {type(e).__name__}: {e}") from e
            if self._before is not None:  # a command calling another command
                return method(self, *args, **kwargs)
            before = self._before = self._snap()
            state = (self.scene, self.sim, self.recorder, list(self._undo), list(self._redo), self._report)
            self.last_broken = None
            try:
                result = method(self, *args, **kwargs)
                V.validate_scene(self.scene, self._valid)
                self._after_change()
                broken = getattr(self, "last_broken", None)  # set by _edit/_adopt inside the call
                if broken and isinstance(result, dict):  # kept, but a node no longer cooks: say which
                    result = {**result, "broken": dict(broken)}
                return result
            except Exception as e:
                scene, self.sim, self.recorder, self._undo, self._redo, self._report = state
                # the old scene object may have been changed in place: rebuild it from the snapshot
                self.scene = _unfreeze(before)
                if self.sim is not None:
                    self.sim.scene = self.scene
                if isinstance(e, CommandError):
                    raise
                if isinstance(e, ValueError):  # a limit caught by the final scene check
                    raise CommandError(str(e)) from None
                raise InternalError(f"internal error in {method.__name__}: {type(e).__name__}: {e}") from e
            finally:
                self._before = None

        run.mutates = mutates  # code mode (core/script_commands.py) aborts a script when a changing command fails
        return run

    return wrap


def _node_disk():
    """The disk node cache the app cooks with (None when ORRUNFX_NODE_CACHE=0); see core/nodecache.py."""
    from . import nodecache

    try:
        return nodecache.shared()
    except OSError:  # an unusable cache folder never stops a cook
        return None


def _check(fn, *args):
    """Run a validate.* check, turning its ValueError into CommandError."""
    try:
        return fn(*args)
    except ValueError as e:
        raise CommandError(str(e)) from None


class _Snap:
    """A frozen scene for the undo stack: everything but the node graph compressed (a 10k-object scene is ~200 KB,
    not ~20 MB), and the graph by reference. A published graph is never changed in place (every edit forks it,
    see Graph.fork, and a restored or loaded scene gets its own copy), so steps share the nodes they did not
    change and taking one does not grow with the graph."""

    __slots__ = ("brick_bytes", "brick_open", "check", "gens", "graph", "graph_bytes", "rest")

    def __init__(self, rest: bytes, graph: dict | None, check: str | None, gens: tuple = ()):
        self.rest, self.graph, self.check = rest, graph, check
        self.graph_bytes = 0  # JSON size of the graph data only this step holds (Engine._snap, Engine._edit)
        # the brick generations the scene's brick objects use (immutable, shared page by page with the other
        # steps; docs/BRICK_EDITS.md), and the bytes of pages no neighbouring step holds (Engine._trim_undo)
        self.gens = gens
        self.brick_bytes = 0
        self.brick_open = True

    def __len__(self) -> int:
        """Bytes this step holds of its own, for the undo memory limit: the packed scene, the graph data no
        other step shares and the brick pages no neighbouring step shares."""
        return len(self.rest) + self.graph_bytes + self.brick_bytes


def _store_refs(bricks, graph) -> list[tuple[str, str, bool]]:
    """Every brick generation a scene uses, as (content hash, owner for messages, required): its brick objects'
    stores (required: the object has nothing else) and its Sculpt Layer nodes' stored generations (not required:
    the layer can replay its strokes)."""
    from ..sculpt.layer import stored_hashes

    out = [(b["store"], f"brick object {b['name']!r}", True) for b in bricks or ()]
    out += [(h, f"brick object {b['name']!r} at frame {f:g}", True) for b in bricks or () for f, h in b.get("frames", ())]
    for nid, n in ((graph or {}).get("nodes") or {}).items():
        if n.get("type") == "sculpt_layer":
            out += [(h, f"sculpt layer {nid!r}", False) for h in stored_hashes((n.get("params") or {}).get("gens"))]
    return out


def _scene_gens(scene: Scene, gens: dict) -> tuple:
    """The held generations ``scene`` uses (each once)."""
    out, seen = [], set()
    for h, _who, _req in _store_refs(scene.bricks, scene.graph):
        g = gens.get(h)
        if g is not None and h not in seen:
            seen.add(h)
            out.append(g)
    return tuple(out)


def _freeze(scene: Scene, gens: dict | None = None) -> _Snap:
    """Snapshot of a scene for the undo stack (see _Snap). ``gens`` (hash -> generation) supplies the brick
    generations its brick objects use, so the step keeps them."""
    rest = {k: v for k, v in vars(scene).items() if k != "graph"}
    # the C JSON encoder walks the dataclasses directly (vars), much faster than to_dict first
    packed = zlib.compress(json.dumps(rest, default=vars, separators=(",", ":"), allow_nan=False).encode(), 1)
    # tests (ORRUNFX_CHECK_FORKS=1) also keep the graph's text, and _thaw proves nothing changed it since
    check = json.dumps(scene.graph, sort_keys=True) if os.environ.get("ORRUNFX_CHECK_FORKS") == "1" else None
    held = _scene_gens(scene, gens) if gens else ()
    return _Snap(packed, scene.graph, check, held)


def _unfreeze(snap: _Snap, data: dict | None = None) -> Scene:
    """The scene of a snapshot (``data`` is ``_thaw(snap)`` when already at hand). Objects are new; the graph is
    the snapshot's own, shared and not copied: no one changes a published graph in place."""
    data = _thaw(snap) if data is None else data
    scene = Scene.from_dict({**data, "graph": None})
    scene.graph = snap.graph
    return scene


def _thaw(snap: _Snap) -> dict:
    """The scene dict of a snapshot. Its graph is the shared one: Scene.from_dict copies it."""
    if snap.check is not None and json.dumps(snap.graph, sort_keys=True) != snap.check:
        raise AssertionError("a graph held by the undo history was changed in place")
    return {**json.loads(zlib.decompress(snap.rest)), "graph": snap.graph}


def _coerce(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def _validate_box(kind: str, values: dict) -> None:
    for k, v in values.items() if kind in P.SPECS else ():
        try:
            P.validate(kind, k, v)
        except ValueError as e:
            raise CommandError(str(e)) from None
    lo, hi = values.get("lo"), values.get("hi")
    if lo is not None and hi is not None and any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise CommandError(f"hi {list(hi)} must be above lo {list(lo)} on every axis")


def hardware_piece(hw, name: str, position=None):
    """A scene Hardware piece from a field's ``fields.hardware`` result: the solver collides with the light copy,
    renders take the fine mesh and its looks. ``position`` (world) puts its attach point there (default: where
    the field model has it)."""
    at = hw.attach if position is None else position
    return Hardware(name=name, position=tuple(float(x) for x in at), shape="mesh",
                    material=hw.material, points=tuple(map(tuple, hw.collision_points.tolist())),
                    triangles=tuple(map(tuple, hw.collision_triangles.tolist())),
                    looks=tuple(hw.looks), face_look=tuple(int(i) for i in hw.material_index),
                    render_points=tuple(map(tuple, hw.points.tolist())),
                    render_triangles=tuple(map(tuple, hw.triangles.tolist())))  # fmt: skip


class Engine(BrickCommands, PaintCommands, ComposeCommands, NetCommands, ZoneCommands, SoundCommands, AudioCommands, PatternCommands, HairCommands, FieldCommands, FieldGestureCommands,
             FieldEditCommands, SculptCommands, RigCommands,
             CharacterCommands, VisionCommands, RenderCommands,
             HealthCommands, NetworkEditCommands, ScriptCommands):
    """Holds one scene and, once built, its running simulation.

    Every command that changes the scene is undoable: the engine keeps the
    scene as it was before each change (scenes are small plain data).
    """

    # the app's live view while working (MainWindow turns it on): "auto" may pick the fast NeDO cloth backend for
    # soft garments. Off for agents, gates, tests and bakes, and while carrying on from a bake's frames, so film
    # frames and caches never get NeDO (solvers/cloth_nedo.py)
    preview = False

    def __init__(self, scene: Scene | None = None):
        # an edit that leaves a node unable to cook is kept (the node turns red, the result says why) instead of
        # refused; the app turns it on, agents on their own engine keep the refusal (node networks N2)
        self.keep_broken_edits = False
        self.last_broken: dict | None = None
        self.scene = scene or Scene()
        self._cook_cache: dict = {}
        self._times_lock = threading.Lock()  # guards _cook_times (the worker's _note and the UI's node_status)
        self._cook_times: dict[str, float] = {}  # content key -> seconds of its last cook (the node footer)
        self._report: dict = {"cooked": [], "reused": [], "warnings": [], "makers": {}}
        self._adopt(self.scene)
        self.sim: Simulation | None = None
        # The frame of a sim this engine does not run itself (the app plays sims in their own process,
        # app/worker.py): drag and pinch act at that frame, and the play process runs the change again
        # instead of this engine. None when the sim, if any, is self.sim.
        self.sim_elsewhere: Callable[[], int] | None = None
        self.changes = 0  # finished edits so far (a scene replaced by load or undo also changes self.scene)
        self.recorder: CacheRecorder | None = None
        self._resume_recording = False
        self._checkpointed_at = time.monotonic()
        self.resumed_from: int | None = None  # the checkpoint frame a recovered sim carried on from
        self._undo: list[tuple[str, _Snap]] = []  # (label, frozen scene before the change)
        self._redo: list[tuple[str, _Snap]] = []
        self._before: _Snap | None = None
        self._forked: dict | None = None  # the graph the last edit published (it shares nodes with undo steps)  # frozen scene at the start of the running command
        self._valid: set = set()  # objects already validated (see validate.validate_scene)
        self._autosave_had_bricks = False
        self._gens: dict = {}  # content hash -> brick generation the live scene or an undo step uses
        self.scene_path: Path | None = None  # the file last loaded or saved: relative layer paths start there
        self.autosave_path: Path | None = None
        self._autosaved_at = 0.0
        self.autosave_seconds = AUTOSAVE_SIM_SECONDS  # while simulating, at most this often (Preferences)
        self.undo_limit = UNDO_LIMIT  # steps Undo keeps (Preferences > System)
        self.undo_memory = 0  # bytes the undo history may use, 0 = no limit
        self.save_versions = 0  # older copies save_scene keeps (scene.orrun1, .orrun2...), Preferences
        # who is changing the scene: "" for the artist, "Agent" while the app runs an agent's command, so
        # the shared undo history says which steps an agent made ("Agent: set density")
        self.actor = ""
        self._geo_cache: dict = {}  # cooks for inspecting nodes (spreadsheet, display flag), apart from the scene's
        self._geo_lock = threading.Lock()

    # -- undo -----------------------------------------------------------------------
    def _snap(self) -> _Snap:
        """The live scene frozen for the undo stack. A graph no edit forked (a loaded or restored one) shares
        nothing with the other steps, so this step is charged all of it once; _edit charges forks what changed."""
        snap = _freeze(self.scene, self._gens)
        if self.scene.graph is not None and self.scene.graph is not self._forked:
            snap.graph_bytes = len(json.dumps(self.scene.graph, separators=(",", ":")))
        return snap

    def undo_top(self):
        """The newest undo step (an opaque token), or None: equal tokens mean the scene has not changed."""
        return self._undo[-1] if self._undo else None

    def _checkpoint(self, label: str) -> None:
        self._undo.append((f"{self.actor}: {label}" if self.actor else label,
                           self._before if self._before is not None else self._snap()))
        self._trim_undo()
        self._redo.clear()

    def _trim_undo(self) -> None:
        """Keep the newest undo_limit steps, and no more than undo_memory bytes of them (the newest step always
        stays, however big)."""
        del self._undo[:-max(1, self.undo_limit)]
        self._brick_bytes()
        if self.undo_memory > 0:
            total = sum(len(d) for _, d in self._undo)
            while len(self._undo) > 1 and total > self.undo_memory:
                total -= len(self._undo.pop(0)[1])
                if self._undo and self._undo[0][1].gens:  # the new oldest step lost a neighbour
                    old = len(self._undo[0][1])
                    self._brick_bytes(only_first=True)
                    total += len(self._undo[0][1]) - old
        self._prune_gens()

    def _brick_bytes(self, only_first: bool = False) -> None:
        """Charge each brick generation to the oldest undo step that holds it: the pages it holds that neither
        the generation before it nor the next different one (a later step's, or the live scene's) holds; nothing
        while the live scene holds it too. A step's
        number is final once a later step or the live scene holds something else; until then it is worked out
        again (``brick_open``), and the oldest step again when the one before it is dropped."""
        steps = [d for _, d in self._undo]
        live = _scene_gens(self.scene, self._gens)
        holders = [d.gens for d in steps] + [live]
        for i, d in enumerate(steps):
            if not d.gens or (only_first and i) or (i and not d.brick_open and not only_first):
                continue
            total, still_open = 0, False
            for g in d.gens:
                if i and any(o is g for o in holders[i - 1]):
                    continue  # an older step pays for it
                j = i + 1
                while j < len(holders) and any(o is g for o in holders[j]):
                    j += 1
                still_open |= j >= len(holders) - 1
                if j == len(holders):
                    continue  # the live scene holds it: it costs the history nothing (yet)
                others = [*(holders[i - 1] if i else ()), *(holders[j] if j < len(holders) else ()),
                          *(o for o in d.gens if o is not g)]
                total += g.bytes_alone([o for o in others if o is not g])
            d.brick_bytes, d.brick_open = total, still_open
            if only_first:
                break

    def _prune_gens(self) -> None:
        """Drop brick generations no undo or redo step and not the live scene uses (their pages go with them)."""
        if not self._gens:
            return
        keep = {h for h, _w, _r in _store_refs(self.scene.bricks, self.scene.graph)}
        for _, d in (*self._undo, *self._redo):
            keep.update(g.hash() for g in d.gens)
        for h in [h for h in self._gens if h not in keep]:
            del self._gens[h]

    def set_undo_limits(self, steps: int | None = None, memory_mb: float | None = None) -> dict:
        """How far Undo reaches: ``steps`` (1..10000) and ``memory_mb`` (0 = no limit). Trims at once."""
        if steps is not None:
            self.undo_limit = _check(V.check_int, steps, "steps", 1, 10_000)
        if memory_mb is not None:
            if isinstance(memory_mb, bool) or not isinstance(memory_mb, (int, float)) or not 0 <= memory_mb <= 2**20:
                raise CommandError("memory_mb must be a number from 0 to 1048576")
            self.undo_memory = int(memory_mb * 2**20)
        self._trim_undo()
        return {"undo_steps": self.undo_limit, "undo_memory_mb": self.undo_memory / 2**20, "held": len(self._undo)}

    # -- the node graph ---------------------------------------------------------------
    def _adopt(self, scene: Scene, check: bool = True) -> None:
        """Make a scene's graph its source of truth, building one for scenes that have none. ``check=False`` skips
        validating a graph that was live before (an undo step's): validate walks every parameter."""
        if scene.graph is None:
            scene.graph = G.graph_from_scene(scene)
        try:
            g = G.Graph(scene.graph)
            if check:
                g.validate()
        except (G.GraphError, KeyError, TypeError, AttributeError, ValueError) as e:
            raise CommandError(f"the scene's node graph does not cook: {e}") from None
        try:
            cooked = g.cook(self._cook_cache, fps=scene.settings.fps, disk=_node_disk())
        except G.GraphError as e:
            # a graph saved (or undone to) with a broken node: it opens, the node is red and says why, and the
            # scene keeps the objects it was saved with. A graph that is not even valid is refused above.
            self._report = {"cooked": [], "reused": [], "warnings": [], "makers": {},
                            "broken": {"node": getattr(e, "node", None), "error": str(e)}}
            self.last_broken = self._report["broken"]  # undo/redo onto it says so too
            return
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            raise CommandError(f"the scene's node graph does not cook: {e}") from None
        cooked.apply(scene)
        self._note(cooked)

    def _note(self, cooked: G.Cooked) -> None:
        self._report = {"cooked": cooked.cooked, "reused": cooked.reused, "warnings": cooked.warnings,
                        "makers": cooked.makers}
        with self._times_lock:
            self._cook_times.update(cooked.times)
        self._trim_times()

    def _trim_times(self) -> None:
        """Cook times by content key (the node editor's footer): a cap, not a cache. Status runs add to it every
        frame of playback (a time-dependent node's key changes each frame), so it is trimmed there too."""
        with self._times_lock:  # the command worker (_note) and the UI (node_status) both trim
            times = self._cook_times
            if len(times) > 4096:
                for k in list(times)[: len(times) - 2048]:
                    times.pop(k, None)

    def _place_new_nodes(self, before: dict | None, g: G.Graph) -> None:
        """New nodes the artist makes land in the subnet they are looking at (``view_net``, set by the app;
        agents name the level with move_to_subnet). A node the change placed itself keeps its level; ``net:
        None`` means the top level on purpose."""
        from . import nets as N

        old = (before or {}).get("nodes", {})
        view = self.view_net if not self.actor and self.view_net in N.nets(g.data) else None
        for k in [k for k in g.nodes if k not in old]:
            n = g.nodes[k]
            if N.KEY not in n and view is not None:
                g.edit_node(k)[N.KEY] = view
            elif N.KEY in n and n[N.KEY] is None:
                g.edit_node(k).pop(N.KEY)

    def _edit(self, label: str, change, verify=None) -> Any:
        """Run ``change(graph)``, recook, and keep the edit as one undo step.

        An edit that cannot be made, or (unless keep_broken_edits) leaves the graph unable to cook, changes
        nothing and the reason is raised. With keep_broken_edits a cook failure is kept: the scene keeps the last
        good cook and ``last_broken`` names the node. The simulation is kept when the cooked scene is the same as
        before (for example after moving a node).
        """
        old = self.scene
        # a copy-on-write fork: the live scene stays untouched, and only the nodes the change touches are copied
        g = G.Graph.fork(old.graph)
        # tests set ORRUNFX_CHECK_FORKS=1: every edit then proves it wrote nothing into the nodes it shares
        check = os.environ.get("ORRUNFX_CHECK_FORKS") == "1" and json.dumps(old.graph, sort_keys=True)
        try:
            result = change(g)
            self._place_new_nodes(old.graph, g)
            if old.compose:  # a reference's placement goes with the last thing it moved
                from ..scene.compose import drop_unfed_placements

                drop_unfed_placements(g)
        except G.GraphError as e:  # the edit itself cannot be made (types, sockets, loops, limits): refused
            raise CommandError(str(e)) from None
        try:
            cooked = g.cook(self._cook_cache, fps=self.scene.settings.fps, disk=_node_disk())
            if verify is not None:
                verify(cooked)
            broken = None
        except G.GraphError as e:
            # the edit is fine but a node no longer cooks: kept when keep_broken_edits (the node turns red with
            # the reason, Houdini's way); otherwise refused as before
            if not self.keep_broken_edits or verify is not None:
                raise CommandError(str(e)) from None
            cooked, broken = None, {"node": getattr(e, "node", None), "error": str(e)}
        finally:  # a refused edit that wrote into a shared node is reported too (the refusal is its __context__)
            if check and json.dumps(old.graph, sort_keys=True) != check:
                raise AssertionError(f"{label!r} changed a node shared with the live graph in place; write through "
                                     "Graph.edit_node or the Graph's own methods")
        step = self._before if self._before is not None else self._snap()
        if old.graph is not None and old.graph is self._forked:  # the step holds the old copies of nodes it replaced
            nodes = old.graph["nodes"]
            step.graph_bytes += sum(len(json.dumps(nodes[k], separators=(",", ":"))) for k in g.touched() if k in nodes)
        self._undo.append((f"{self.actor}: {label}" if self.actor else label, step))
        self._redo.clear()
        # Publish a new scene object instead of changing the old one in place: the UI thread may be
        # drawing the old one right now, and must never see it half changed.
        scene = _with_graph(old, g.data)
        if cooked is not None:
            cooked.apply(scene)
        self.scene = scene
        self._forked = g.data
        self._trim_undo()  # after publishing: brick generations the new graph names (sculpt layers) are live
        if cooked is not None:
            self._note(cooked)
        else:  # broken: the scene keeps what the last good cook made
            self._report = {**self._report, "cooked": [], "reused": []}
        self._report = {**self._report, "broken": broken}
        self.last_broken = broken
        if _sim_changed(old, scene):
            self._invalidate()
        elif self.sim is not None:
            self.sim.scene = scene
        return result

    def _ensure_solver(self, g: G.Graph, kind: str) -> str:
        """The solver node of a kind, created and wired to the Output (and the tanks) when missing."""
        found = g.solver_node(kind)
        if found:
            outs = g.of_type("output")
            if not any(e["from"] == found and e["out"] == "state" for e in g.links):
                g.connect(found, "state", outs[0] if outs else g.add_node("output", g.unique_id("output")), "solvers")
            return found
        solver = g.add_node(f"{kind}_solver", g.unique_id(f"{kind}_solver"))
        outs = g.of_type("output")
        g.connect(solver, "state", outs[0] if outs else g.add_node("output", g.unique_id("output")), "solvers")
        if kind in TANK_SOLVERS:
            for tank in g.of_type("tank"):
                g.connect(tank, "objects", solver, "objects")
        return solver

    def _source_node(self, name: str) -> str:
        """The node to edit for an object: the source node named after it."""
        self._find(name)
        g = G.Graph(self.scene.graph)
        if name in g.nodes and g.type_of(name).makes:
            return name
        maker = self._report["makers"].get(name, "?")
        raise CommandError(f"{name!r} is made by node {maker!r}; change that node (set_node_param, delete_node)")

    @_guarded(mutates=True)
    def undo(self) -> dict:
        """Undo the last scene change. Returns what was undone and the scene."""
        if not self._undo:
            raise CommandError("nothing to undo")
        label, data = self._undo.pop()
        now = self._snap()
        self._redo.append((label, now))
        changed = self._restore(data, now)
        return {"undone": label, "resimulate": changed, "scene": self.describe_scene()}

    @_guarded(mutates=True)
    def redo(self) -> dict:
        """Redo the last undone scene change."""
        if not self._redo:
            raise CommandError("nothing to redo")
        label, data = self._redo.pop()
        now = self._snap()
        self._undo.append((label, now))
        changed = self._restore(data, now)
        return {"redone": label, "resimulate": changed, "scene": self.describe_scene()}

    def _restore(self, snap: _Snap, now: _Snap) -> bool:
        """Make the frozen scene ``snap`` the live one; ``now`` is the live scene frozen."""
        data = _thaw(snap)
        changed = _sim_part(data) != _sim_part(_thaw(now))  # view-only edits keep the sim
        from ..unified.gen import remember

        for g in snap.gens:  # the step's brick generations are live again
            self._gens.setdefault(g.hash(), g)
            remember(g)
        self.scene = _unfreeze(snap, data)
        if snap.graph is None:
            self._adopt(self.scene)
        else:  # the step's graph was live once, so it was checked then: cook it (cache hits), no copy, no re-check
            self._adopt(self.scene, check=False)
            self._forked = self.scene.graph  # shared with the undo steps, like an edit's fork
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
        self._adopt(scene)
        self._checkpoint(f"new scene ({preset})" if preset else "new scene")
        self.scene = scene
        self.scene_path = None  # unsaved: relative layer paths are refused until it is saved
        self._forget_comps()
        self._invalidate()
        return self.describe_scene()

    @_guarded(mutates=False)
    def list_presets(self) -> list[str]:
        return list(PRESETS)

    @_guarded(mutates=False)
    def api_info(self) -> dict:
        """Versions an agent or script can check: the app, the command API (major.minor; a command keeps its name
        and arguments within a major version), the scene file format, and deprecated commands with what replaces
        them."""
        from .. import __version__
        from ..scene.fileformat import FORMAT_VERSION
        from .api import API_VERSION, DEPRECATED

        return {"app": __version__, "api": API_VERSION, "scene_format": FORMAT_VERSION,
                "commands": len(COMMANDS), "deprecated": {k: dict(v) for k, v in DEPRECATED.items()}}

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
        if "repeatable" in values and not isinstance(values["repeatable"], bool):
            raise CommandError("repeatable is true (bit-identical re-runs) or false (fast)")
        if "cloth_backend" in values and values["cloth_backend"] not in ("auto", "vbd", "zozo", "nedo"):
            raise CommandError(f"cloth_backend must be auto, vbd, zozo or nedo, got {values['cloth_backend']!r}")
        self._checkpoint("change settings")
        scene = Scene.from_dict(self.scene.to_dict())  # publish a new object; never change the drawn one
        for k, v in values.items():
            setattr(scene.settings, k, _coerce(v))
        self.scene = scene
        self._invalidate()
        return self.describe_scene()["settings"]

    @_guarded(mutates=True)
    def set_tank(self, lo: list[float], hi: list[float]) -> dict:
        _check(V.check_box, lo, hi, "tank")
        lo, hi = [float(v) for v in lo], [float(v) for v in hi]

        def change(g: G.Graph):
            tanks = g.of_type("tank")
            if tanks:
                g.set_param(tanks[0], "lo", lo)
                g.set_param(tanks[0], "hi", hi)
                return
            if not any(g.solver_node(k) for k in TANK_SOLVERS):
                for k in TANK_SOLVERS:  # a tank shows up once it reaches a solver
                    self._ensure_solver(g, k)
            tank = g.add_node("tank", g.unique_id("tank"), {"lo": lo, "hi": hi})
            for k in TANK_SOLVERS:
                if g.solver_node(k):
                    g.connect(tank, "objects", g.solver_node(k), "objects")

        self._edit("change tank", change)
        return {"lo": list(lo), "hi": list(hi)}

    @_guarded(mutates=True)
    def create_object(self, kind: str, name: str, **params) -> dict:
        """Add an object. kind:
        rigid_box (position, half_extents, density, velocity);
        breakable (a solid that breaks: position, half_extents, rotation, material (concrete, brick, stone, glass,
        cast_iron, timber, plasterboard, sheet_steel, aluminium, titanium), pieces, style (auto|voronoi|concrete|
        glass|wood|stone), seed, impact (world point) + impact_focus, grain, detail, strength (x the material's),
        glue on|off, anchored on|off, velocity, density (0 = material's); shape "mesh" with source (OBJ/USD/glTF)
        or points + triangles breaks a modeled closed solid);
        fluid_block (lo, hi, spacing, density, viscosity);
        garment (panels: [{name, outline: [[u, v], ...], position, rotation, wrap_radius, material, curves:
        [[edge, c1u, c1v, c2u, c2v], ...] for Bézier edges, holes: [[u, v, size], ...], folds:
        [[u0, v0, u1, v1, degrees], ...] fold lines, darts: [[edge, at, width, depth], ...] wedges sewn shut,
        inner_darts: [[u, v, width, length], ...] diamonds sewn shut, layer}],
        seams: [{a, a_edge, b, b_edge, reverse, stiffness}] (edges of different lengths gather),
        tacks: [{a: "panel:edge:k", b: "panel:edge:k"}], resolution, sew_time, pressure in Pa to inflate a
        closed garment (zozo), layer (0 next to the body, higher outside), contact_offset in m (cloth thickness));
        strap (start, end, width, material, across, resolution);
        hardware (position, half_extents, rotation, material, density, velocity; shape box|frame|mesh, bar, slots,
        prong, fixed, keys: [{time, position, rotation}] to move a fixed piece; a mesh piece: source (OBJ, USD or glTF
        file), prim, scale, or points and triangles, a closed surface);
        animated_box (half_extents, keys: [{time, position, rotation}]);
        mesh_collider (source: a USD file, prim, start, position, friction; or points and triangles) - see
        import_character for InsideOut characters;
        character (package: the root USD layer of a character package from the char_* commands; keys:
        [{time, pose: {joint: [x, y, z] degrees}}] to animate the skeleton, none = rest pose; tier hero |
        background | crowd | far; flesh: solver settings to override, see char_flesh_settings; position;
        output mesh | surfels, the final look) -
        bones, muscles, fat and sliding skin, read back with char_skin and cached by export_cache;
        snap (a, a_where, b, b_where: two points that join, e.g. a garment's "panel:edge:k" or a strap's
        "end", b may be a hardware piece; engage_time in s, or omit it and the snap shuts when its halves
        come within distance; release_time opens it again; zozo);
        metal_sheet (thin plating that dents, folds and tears out of its welds: position, size [w, h], rotation,
        thickness in m, material sheet_steel|aluminium|titanium, resolution in m, welded all|none|left,right,
        top,bottom, weld_strength in N per metre of seam (0 = never lets go), velocity; rigid boxes hit it).
        gas_domain (lo, hi, voxel_size, sides: ground|open|walls, ambient, buoyancy, vorticity, cooling, wind,
        combustion: ignition, burn_rate, heat, soot, flame_lifetime, expansion, turbulence; see describe_params);
        gas_source (center, size, shape sphere|box, density, temperature in K above the air, fuel, velocity,
        mode max|add, noise, start, end, attach_to: a rigid or animated box it rides on).
        mpm_domain (lo, hi, cell in m, ground on|off, friction): the box sand, snow and mud stay in;
        mpm_body (material sand|powder_snow|packed_snow|mud|jelly, shape box|sphere, lo, hi, velocity; 0 = its own:
        density, stiffness, poisson, friction_angle, yield_stress, viscosity, flow_index, hardening; seed).
        For a ready-made fire or smoke setup use create_pyro. Materials: see list_materials. Pin parts with attach."""
        _check(V.check_choice, kind, KINDS, "kind")
        _check(V.check_name, name)
        if kind == "breakable" and params.get("shape", "box") != "box":
            return self._create_mesh_breakable(name, params)
        params = {k: v for k, v in params.items() if k != "shape"} if kind == "breakable" else params
        if kind in CLOTH_KINDS:  # cloth objects are not graph nodes yet: they live in the scene directly
            if name in self.scene.object_names() or name in self.scene.graph["nodes"]:
                raise CommandError(f"object {name!r} already exists")
            try:
                if kind in _BUILDERS:
                    obj = _BUILDERS[kind]({"name": name, **params})
                else:
                    obj = KINDS[kind](name=name, **{k: _coerce(v) for k, v in params.items()})
                _check_materials(obj)
                if isinstance(obj, Snap):
                    self._check_snap(obj)
            except (TypeError, KeyError, ValueError) as e:
                raise CommandError(str(e)) from None
            self._checkpoint(f"create {name}")
            self.scene.add(obj)
            self._invalidate()
            return self.get_object(name)
        params = dict(params)
        if kind == "gas_domain":
            sides = params.pop("sides", None)
            if "closed" in params:
                closed = params.pop("closed")
                sides = sides or next((k for k, v in G._SIDES.items() if set(v) == set(closed or ())), None)
                if sides is None:
                    raise CommandError(f"closed sides {closed!r}: use sides = ground, open or walls")
            _check(V.check_choice, sides or "ground", tuple(G._SIDES), "sides")
        _check(V.check_object_params, kind, params)
        _validate_box(kind, {k: v for k, v in params.items() if P.spec(kind, k)})
        if kind == "gas_domain":
            params["sides"] = sides or "ground"
        if name in self.scene.object_names() or name in self.scene.graph["nodes"]:
            raise CommandError(f"object {name!r} already exists")

        def change(g: G.Graph):
            g.add_node(kind, name, params)
            g.connect(name, "objects", self._ensure_solver(g, GRAPH_SOLVER.get(kind, "rigid")), "objects")

        def verify(cooked: G.Cooked):
            if name not in [o.name for o in (*cooked.rigid_boxes, *cooked.breakables, *cooked.fluids,
                                             *cooked.gas_domains, *cooked.gas_sources, *cooked.mpm_domains,
                                             *cooked.mpm_bodies)]:
                raise G.GraphError(f"{name!r} would not reach the Output; check the solver's wiring")

        self._edit(f"create {name}", change, verify)
        return self.get_object(name)

    def _create_mesh_breakable(self, name: str, params: dict) -> dict:
        """A breakable modeled solid (an OBJ, USD or glTF file, or inline points and triangles). It lives in
        the scene itself, outside the node graph, until meshes travel on the graph's wires."""
        if name in self.scene.object_names() or name in self.scene.graph["nodes"]:
            raise CommandError(f"object {name!r} already exists")
        try:
            obj = breakable_from_dict({"name": name, **params})
            from ..destruction.build import check

            check(obj)
        except (TypeError, KeyError, ValueError) as e:
            raise CommandError(str(e)) from None
        self._checkpoint(f"create {name}")
        self.scene.add(obj)
        self._invalidate()
        return self.get_object(name)

    def _check_snap(self, sn: Snap) -> None:
        for half, kinds, what in ((sn.a, (Garment, Strap), "a garment or strap"),
                                  (sn.b, (Garment, Strap, Hardware), "a garment, strap or hardware piece")):  # fmt: skip
            try:
                obj = self.scene.find(half)
            except KeyError:
                raise ValueError(f"snap {sn.name!r}: no object named {half!r}") from None
            if not isinstance(obj, kinds):
                raise ValueError(f"snap {sn.name!r}: {half!r} is not {what}")
        if sn.distance <= 0 or sn.stiffness <= 0:
            raise ValueError(f"snap {sn.name!r}: distance and stiffness must be positive")
        if sn.release_time is not None and sn.engage_time is not None and sn.release_time <= sn.engage_time:
            raise ValueError(f"snap {sn.name!r}: it can only release after it engages")

    def _in_scene(self, obj) -> bool:
        """Objects that live in the scene itself, not made by graph nodes (cloth, modeled breakables)."""
        return isinstance(obj, tuple(KINDS[k] for k in CLOTH_KINDS)) or (
            isinstance(obj, Breakable) and obj.shape != "box")

    @_guarded(mutates=True)
    def delete_object(self, name: str) -> dict:
        if self._in_scene(self._find(name)):
            self._checkpoint(f"delete {name}")
            self.scene.remove(name)
            self._invalidate()
            return {"deleted": name}
        node = self._source_node(name)
        self._edit(f"delete {name}", lambda g: g.remove_node(node))
        self.scene.joints = [j for j in self.scene.joints if name not in (j.a.split("/")[0], j.b.split("/")[0])]
        return {"deleted": name}

    @_guarded(mutates=False)
    def get_object(self, name: str) -> dict:
        obj = self._find(name)
        kind = _kind_of(obj)
        return {"kind": kind, **{k: _listify(v) for k, v in asdict(obj).items()}}

    @_guarded(mutates=True)
    def set_param(self, name: str, param: str, value: Any) -> dict:
        obj = self._find(name)
        kind = _kind_of(obj)
        settable = (P.SPECS.get(kind) if not self._in_scene(obj) else None) or {
            f.name for f in fields(obj) if f.name not in ("name", "solver")}
        if not isinstance(param, str) or param not in settable:
            raise CommandError(f"{name!r} has no settable parameter {param!r}; valid: {sorted(settable)}")
        candidate = {param: value}
        if param in ("lo", "hi"):
            candidate = {"lo": obj.lo, "hi": obj.hi, param: value}
        if kind == "breakable" and obj.shape != "box":
            try:
                fresh = breakable_from_dict({**asdict(obj), param: value})
                from ..destruction.build import check

                check(fresh)
            except (TypeError, KeyError, ValueError) as e:
                raise CommandError(str(e)) from None
            self._checkpoint(f"set {name}.{param}")
            setattr(obj, param, getattr(fresh, param))
            self._invalidate()
            return self.get_object(name)
        _validate_box(kind, candidate)
        if kind in CLOTH_KINDS:
            if isinstance(obj, Garment | AnimatedBox) and param in ("panels", "seams", "keys"):
                fresh = (garment_from_dict if isinstance(obj, Garment) else animated_box_from_dict)({"name": name, param: value})
                value = getattr(fresh, param)
            elif isinstance(obj, Character) and param == "keys":  # pose keys arrive as JSON dicts
                try:
                    value = character_from_dict({"name": name, "package": obj.package, "keys": value}).keys
                except (TypeError, KeyError, ValueError) as e:
                    raise CommandError(f"keys: {e}") from None
            elif isinstance(obj, Character) and param == "blend":
                if value not in POSE_BLENDS:
                    raise CommandError(f"blend must be one of {POSE_BLENDS}, got {value!r}")
            elif isinstance(obj, Character) and param in ("muscles", "activation"):
                try:
                    value = getattr(character_from_dict({"name": name, "package": obj.package, param: value}), param)
                except (TypeError, KeyError, ValueError, AttributeError) as e:
                    raise CommandError(f"{param}: {e}") from None
            else:
                value = _coerce(value)
            if isinstance(obj, MetalSheet):
                try:
                    _check_materials(type(obj)(**{**{f.name: getattr(obj, f.name) for f in fields(obj)}, param: value}))
                except (KeyError, TypeError, ValueError) as e:
                    raise CommandError(str(e)) from None
            elif param == "material":
                try:
                    _check_materials(type(obj)(**{**{f.name: getattr(obj, f.name) for f in fields(obj)}, "material": value}))
                except KeyError as e:
                    raise CommandError(str(e)) from None
            self._checkpoint(f"set {name}.{param}")
            setattr(obj, param, value)
            self._invalidate()
            return self.get_object(name)
        node = self._source_node(name)
        self._edit(f"set {name}.{param}", lambda g: g.set_param(node, param, value))
        return self.get_object(name)

    @_guarded(mutates=True)
    def translate_object(self, name: str, offset: list[float]) -> dict:
        """Move an object's start (rigid box position, gas source centre, or both corners of a fluid block or gas
        domain) by offset (x, y, z), in one undo step."""
        obj = self._find(name)
        if not isinstance(offset, (list, tuple)) or len(offset) != 3 or not all(V.is_number(v) for v in offset):
            raise CommandError("offset needs 3 finite numbers (x, y, z)")
        kind = _kind_of(obj)
        if self._in_scene(obj):
            keys = {"hardware": ("position",), "strap": ("start", "end"), "breakable": ("position",),
                    "metal_sheet": ("position",)}
            if kind not in keys:
                raise CommandError(f"{kind} objects cannot be moved this way yet")
            moved = {k: tuple(a + b for a, b in zip(getattr(obj, k), offset, strict=True)) for k in keys[kind]}
            self._checkpoint(f"move {name}")
            for k, v in moved.items():
                setattr(obj, k, v)
            self._invalidate()
            return self.get_object(name)
        keys = {"rigid_box": ("position",), "breakable": ("position",), "gas_source": ("center",)}.get(kind, ("lo", "hi"))
        if not all(hasattr(obj, k) for k in keys):  # field colliders and hair objects follow their own inputs
            raise CommandError(f"{kind} objects cannot be moved this way yet")
        moved = {k: tuple(a + b for a, b in zip(getattr(obj, k), offset, strict=True)) for k in keys}
        node = self._source_node(name)
        params = self.scene.graph["nodes"][node]["params"]  # move the node's own start, before any modifiers
        moved = {k: [a + b for a, b in zip(params[k], offset, strict=True)] for k in moved}
        _validate_box(kind, moved)

        def change(g: G.Graph):
            for k, v in moved.items():
                g.set_param(node, k, v)

        self._edit(f"move {name}", change)
        return self.get_object(name)

    @_guarded(mutates=False)
    def get_param(self, name: str, param: str) -> Any:
        obj = self.get_object(name)
        if not isinstance(param, str) or param not in obj:
            raise CommandError(f"{name!r} has no parameter {param!r}; it has {sorted(obj)}")
        return obj[param]

    @_guarded(mutates=True)
    def attach(
        self, object: str, where: str, target: str = "world", stiffness: float | None = None, length: float = 0.0,
        release: float | None = None,
    ) -> list[dict]:
        """Pin part of a strap ("start" / "end") or garment ("panel:edge", "panel:edge:k" or a point inside a
        panel "panel@u,v" in metres) to "world", a hardware piece, or a collider (rigid_box / animated_box).
        stiffness in N/m; omit for a hard pin. release: the time [s] it lets go (omit: never).
        length (straps): also pin the strap within this distance of the end (a riveted patch, not a hinge)."""
        obj = self._find(object)
        if not isinstance(obj, Garment | Strap):
            raise CommandError(f"{object!r} is not a garment or strap")
        if target != "world":
            self._find(target)
        self._checkpoint(f"attach {object} {where} to {target}")
        if release is not None and release <= 0:
            raise CommandError("release must be after 0 s")
        self.scene.attachments.append(Attachment(object, where, target, stiffness, length, release=release))
        self._invalidate()
        return [asdict(a) for a in self.scene.attachments]

    @_guarded(mutates=True)
    def drag(self, object: str, where: str, points: list, stiffness: float | None = None,
             release: float | None = None) -> dict:  # fmt: skip
        """Drag a point of cloth: pull ``where`` ("panel@u,v", "panel:edge:k", a strap's "start"/"end") of
        a garment or strap through ``points``, world positions [x, y, z] one frame apart from the current
        frame (or [t, x, y, z] at times in seconds). stiffness in N/m (omit: it follows the path firmly);
        release: when it lets go (omit: it holds at the last point). The run is simulated again up to the
        current frame with the drag in it (on ZOZO a pin cannot be added to a running simulation)."""
        obj = self._find(object)
        if not isinstance(obj, Garment | Strap):
            raise CommandError(f"{object!r} is not a garment or strap")
        frame = self.frame_now()
        fps = self.scene.settings.fps
        try:
            rows = [[float(c) for c in p] for p in points]
        except (TypeError, ValueError):
            raise CommandError("points is a list of [x, y, z] (or [t, x, y, z]) positions") from None
        if not rows or any(len(r) not in (3, 4) for r in rows) or len({len(r) for r in rows}) > 1:
            raise CommandError("points is a list of [x, y, z] (or [t, x, y, z]) positions, all the same kind")
        if len(rows[0]) == 3:
            rows = [[(frame + k) / fps, *r] for k, r in enumerate(rows)]
        a = Attachment(object, where, "world", stiffness, release=release, path=[tuple(r) for r in rows])
        try:
            check_path(a.path, release, f"drag {object} {where}")
        except ValueError as e:
            raise CommandError(str(e)) from None
        self._checkpoint(f"drag {object} {where}")
        self.scene.attachments.append(a)
        self._invalidate()
        self._run_again(frame, "with the drag")  # back to where the run was, now with the drag in it
        return {"attachment": asdict(a), "frame": frame}

    def frame_now(self) -> int:
        """The frame the simulation is at, here or in the app's play process (sim_elsewhere)."""
        if self.sim is not None:
            return self.sim.frame
        return int(self.sim_elsewhere()) if self.sim_elsewhere is not None else 0

    def _run_again(self, frame: int, why: str) -> None:
        """Simulate the run again from the start up to ``frame``, re-recording it: for something a running
        solver cannot take mid-run (a drag, a pinch's snaps). Nothing when ``frame`` is 0."""
        if not frame or self.sim_elsewhere is not None:
            return  # nothing ran yet, or the play process runs it again from the start on its next step
        if self.recorder:
            self.recorder.clear()
        sim = self._ensure_sim()
        for i in range(frame):
            sim.step()
            if self.recorder:
                self.recorder.record(sim)
            progress.report(i + 1, frame, f"frame {sim.frame} (again, {why})")

    @_guarded(mutates=True)
    def detach(self, object: str, where: str | None = None) -> list[dict]:
        """Remove the attachments of an object (all, or only those at ``where``)."""
        self._checkpoint(f"detach {object}")
        self.scene.attachments = [
            a for a in self.scene.attachments if not (a.object == object and (where is None or a.where == where))
        ]
        self._invalidate()
        return [asdict(a) for a in self.scene.attachments]

    @_guarded(mutates=True)
    def import_character(self, path: str, name: str | None = None, prim: str = "", start: float | None = None,
                         position: list[float] | None = None, friction: float = 0.5) -> dict:  # fmt: skip
        """Add an InsideOut character as a body the cloth collides with. path: the character's folder (the
        newest version in its versions.json is used), a package's root .usda, or a shot .usda that animates
        it (the body is then skinned with UsdSkel at every time code; start is the time code at t = 0).
        prim names the mesh if it is not the one marked insideout:collider. Returns the body's name,
        version, the package's measurements (height_cm, mass_kg...), body: girths taken from the mesh
        ({height, chest, waist, hips, arm_angle, position}; pass it as an outfit spec's body so patterns
        are drafted to this character), levels (heights of hips, waist, chest, armpits), points, frames
        and bounds.
        Needs usd-core. Moving bodies need the zozo cloth backend."""
        from ..scene.usd_character import USDError, newest_package, read_body

        src = Path(path)
        try:
            if src.is_dir():
                src = newest_package(src)
            body = read_body(src, prim, start)
        except USDError as e:
            raise CommandError(str(e)) from None
        name = name or body.name
        params = {"source": str(src), "prim": body.prim, "friction": friction}
        if start is not None:
            params["start"] = start
        if position is not None:
            params["position"] = position
        self.create_object("mesh_collider", name, **params)
        x = body.frames + (position or [0.0, 0.0, 0.0])
        levels = None
        try:  # a tape measure on the first frame: the outfit spec's body, so patterns fit this character
            from ..cloth.fit import measure

            fitted = measure(x[0], body.triangles)
            levels = fitted.pop("levels")
        except ValueError as e:
            fitted = {"error": str(e)}
        return {
            "body": fitted, "levels": levels,
            "name": name, "character": body.name, "version": body.version, "prim": body.prim,
            "measurements": body.measurements, "points": int(x.shape[1]), "triangles": int(len(body.triangles)),
            "frames": int(x.shape[0]), "seconds": float(body.times[-1]), "skinned": body.skinned,
            "bounds": [x.min(axis=(0, 1)).tolist(), x.max(axis=(0, 1)).tolist()],
        }  # fmt: skip

    @_guarded(mutates=False)
    def plan_outfit(self, description: str, name: str = "character") -> dict:
        """Turn a plain-English outfit description into an outfit spec without changing the scene.
        Returns {outfit, used, ignored, notes, schema}: edit the outfit (schema is its JSON Schema, for filling
        in what the words left out, e.g. from a picture) and pass it to dress, or dress the description."""
        from ..cloth.describe import parse_outfit
        from ..cloth.outfit import outfit_schema

        try:
            o, report = parse_outfit(description, name)
        except ValueError as e:
            raise CommandError(str(e)) from None
        return {"outfit": o.to_dict(), **report, "schema": outfit_schema()}

    @_guarded(mutates=True)
    def dress(self, description: str = "", outfit: dict | None = None, name: str | None = None,
              motion: str | None = None, resolution: float | None = None, replace: bool = True) -> dict:  # fmt: skip
        """Dress a box mannequin in an outfit drafted as real sewing patterns: tops (shirt, tunic, dress, robe,
        hoodie; length waist|hip|thigh|knee|calf|ankle, sleeves none|short|elbow|long, neckline round|v|boat,
        fit and sleeve_fit fitted|regular|loose, collar none|stand, hood), skirts and trousers (rise low|mid|high;
        trousers thigh to ankle), capes, belts (buckle material) and belt items (pouch, sheath, canteen).
        Give a plain-English description, or an outfit spec ({name, body: {height, chest, waist, hips, arm_angle,
        position}, pieces: [{kind, material, length, sleeves, neckline, fit, sleeve_fit, collar, hood, rise, flare,
        buckle, items: [{kind, material, side}]}], resolution, motion: still|sway}; plan_outfit returns its JSON
        Schema). Adds the mannequin (animated boxes named <name>_torso ...), the garments, hardware and
        attachments; replaces an outfit of the same name."""
        from ..cloth.describe import parse_outfit
        from ..cloth.outfit import Outfit, OutfitError
        from ..cloth.outfit import dress as dress_scene

        report: dict = {"used": [], "ignored": [], "notes": []}
        try:
            if outfit is not None:
                o = Outfit.from_dict(outfit)
            elif description.strip():
                o, report = parse_outfit(description, name or "character")
            else:
                raise CommandError("give a description or an outfit spec")
            if name:
                o.name = name
            if motion:
                o.motion = motion
            if resolution:
                o.resolution = float(resolution)
            trial = Scene.from_dict(self.scene.to_dict())  # dress a copy first: a bad spec leaves the scene alone
            dress_scene(trial, o, replace=replace)
            self._checkpoint(f"dress {o.name}")
            summary = dress_scene(self.scene, o, replace=replace)
        except (OutfitError, ValueError, TypeError) as e:
            raise CommandError(str(e)) from None
        self._invalidate()
        summary["notes"] = report["notes"] + summary["notes"]
        return {**summary, "used": report["used"], "ignored": report["ignored"]}

    @_guarded(mutates=True)
    def add_joint(self, name: str, a: str, b: str = "world", kind: str = "weld", point: list[float] | None = None,
                  axis: list[float] | None = None, break_force: float = 0.0, break_torque: float = 0.0,
                  force_per_metre: float = 0.0, fasteners: int = 0, spacing: float = 0.0,
                  stiffness: float = 0.0) -> dict:
        """Join two rigid parts (rigid boxes or breakables; "world" holds a part in place; "wall/12" names one
        piece of a breakable). kind: weld (a seam along where they touch that tears at force_per_metre N/m), bolt
        or nail (fasteners spread along the contact, each holding break_force N; they pop one by one), glue,
        fixed, hinge (turns about axis), ball, slider (moves along axis), spring (stiffness N/m). point (world)
        places it; omitted, it goes where the parts meet. Strength 0 never breaks."""
        if any(j.name == name for j in self.scene.joints):
            raise CommandError(f"joint {name!r} already exists")
        args = {"name": name, "a": a, "b": b, "kind": kind, "point": point, "break_force": break_force,
                "break_torque": break_torque, "force_per_metre": force_per_metre, "fasteners": fasteners,
                "spacing": spacing, "stiffness": stiffness}
        if axis is not None:
            args["axis"] = axis
        try:
            j = joint_from_dict(args)
            from ..destruction.joints import check

            check(j)
        except (TypeError, ValueError) as e:
            raise CommandError(str(e)) from None
        self._checkpoint(f"add joint {name}")
        self.scene.joints.append(j)
        self._invalidate()
        return asdict(j)

    @_guarded(mutates=True)
    def remove_joint(self, name: str) -> list[dict]:
        """Remove a joint; returns the joints left."""
        if not any(j.name == name for j in self.scene.joints):
            raise CommandError(f"no joint named {name!r}")
        self._checkpoint(f"remove joint {name}")
        self.scene.joints = [j for j in self.scene.joints if j.name != name]
        self._invalidate()
        return [asdict(j) for j in self.scene.joints]

    @_guarded(mutates=False)
    def list_joints(self) -> list[dict]:
        """Every joint, with how many of its bonds have broken once the scene runs."""
        stats = {}
        if self.sim is not None and "rigid" in self.sim.solvers:
            stats = self.sim.solvers["rigid"].stats().get("joints", {})
        return [{**asdict(j), **({"bonds": stats[j.name]["bonds"], "broken": stats[j.name]["broken"]}
                                 if j.name in stats else {})} for j in self.scene.joints]

    @_guarded(mutates=True)
    def import_sim_ready(self, path: str, prefix: str = "", material: str = "concrete", pieces: int = 1) -> dict:
        """Bring in a sim-ready model from USD (docs/SIM_READY_MODELING.md): its solid parts become breakables
        (material and density from their physics material's orrun:preset; orrun:pieces pre-fractures a part)
        and its UsdPhysics joints become joints with their physics:breakForce / breakTorque. Thin metal parts
        are listed as skipped (the crumple solver comes later). prefix goes before every name."""
        from ..destruction.usd_import import load_sim_ready

        try:
            model = load_sim_ready(path, prefix=prefix, default_material=material, pieces=pieces)
        except (OSError, ValueError) as e:
            raise CommandError(str(e)) from None
        taken = set(self.scene.object_names()) | set(self.scene.graph["nodes"] if self.scene.graph else ())
        clash = [b.name for b in model.breakables if b.name in taken]
        clash += [j.name for j in model.joints if any(x.name == j.name for x in self.scene.joints)]
        if clash:
            raise CommandError(f"names already in the scene: {clash}; give a prefix")
        self._checkpoint(f"import {Path(path).name}")
        for b in model.breakables:
            self.scene.add(b)
        self.scene.joints += model.joints
        self._invalidate()
        return {"parts": [b.name for b in model.breakables], "joints": [j.name for j in model.joints],
                "skipped": model.skipped, "notes": model.notes}

    @_guarded(mutates=True)
    def field_to_physical(self, node: str, prefix: str | None = None, resolution: int = 128, pieces: int = 24,
                          joint: str = "fixed", joint_strength: float = 0.0) -> dict:
        """Turn a field model into simulation objects (docs/FIELD_MODELING.md, F3): each part tagged by a Field
        Material node becomes a breakable of its real material (wood splinters along its grain, glass shatters,
        steel stays whole for now), meshed at ``resolution`` cells along the part's longest side. Where parts
        overlap the stiffer material keeps the overlap. Parts that touch are joined by a ``joint`` joint ("none"
        for none) that breaks at ``joint_strength`` N (0 never). prefix goes before every name (unset: the node's
        name and an underscore, so parts never clash with the material nodes they are named after)."""
        from ..fields.model import FieldError, FieldModel
        from ..fields.physical import to_physical

        graph = self.scene.graph
        if not graph or node not in graph["nodes"]:
            raise CommandError(f"no node {node!r}")
        prefix = f"{node}_" if prefix is None else str(prefix)
        if not isinstance(resolution, int) or not 16 <= resolution <= 600:
            raise CommandError("resolution must be a whole number from 16 to 600")
        if not isinstance(pieces, int) or not 1 <= pieces <= 5000:
            raise CommandError("pieces must be from 1 to 5000")
        if joint not in ("none", "fixed", "weld", "glue", "bolt", "nail", "ball", "hinge"):
            raise CommandError("joint must be none, fixed, weld, glue, bolt, nail, ball or hinge")
        try:
            out = G.Graph(graph).evaluate(node)
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        f = out.get("field")
        if not isinstance(f, FieldModel):
            raise CommandError(f"node {node!r} does not output a field")
        try:
            model = to_physical(f, prefix=prefix, resolution=resolution, pieces=pieces, joint=joint,
                                joint_strength=float(joint_strength))
        except FieldError as e:
            raise CommandError(str(e)) from None
        taken = set(self.scene.object_names()) | set(graph["nodes"])
        clash = [b.name for b in (*model.breakables, *model.metal_sheets) if b.name in taken]
        clash += [j.name for j in model.joints if any(x.name == j.name for x in self.scene.joints)]
        if clash:
            raise CommandError(f"names already in the scene: {clash}; give a prefix")
        self._checkpoint(f"physical parts from {node}")
        for b in (*model.breakables, *model.metal_sheets):
            self.scene.add(b)
        self.scene.joints += model.joints
        self._invalidate()
        return {"parts": [{"name": b.name, "material": b.material, "pieces": b.pieces, "triangles": len(b.triangles),
                           "grain": b.grain} for b in model.breakables],
                "sheets": [{"name": m.name, "material": m.material, "thickness": m.thickness,
                            "vertices": len(m.points), "held": len(m.weld_points)} for m in model.metal_sheets],
                "joints": [j.name for j in model.joints], "skipped": model.skipped, "notes": model.notes}

    @_guarded(mutates=True)
    def field_to_hardware(self, node: str = "", name: str = "", attach="back", resolution: int = 128,
                          collision_tris: int = 480, add: bool = True, detail: bool = False) -> dict:
        """Turn a field model into a cloth hardware piece (docs/FIELD_MODELING.md, F3d): a closed mesh in metres
        with its origin at ``attach`` (the middle of its back, front, top, bottom, left or right side, its
        centre, or a point [x, y, z]; back = +y), placed there in the scene as Hardware (shape "mesh", name
        ``name``, default the node's) unless ``add`` is false. Its physical material is the cloth rigid
        material of its parts (Field Material nodes); the answer also gives each triangle's look (render
        material) and a closed collision copy under ``collision_tris`` triangles (the arrays themselves with
        ``detail``). With no ``node`` it lists the nodes that output a field."""
        import numpy as np

        from ..fields.hardware import to_hardware
        from ..fields.model import FieldError, FieldModel

        graph = self.scene.graph or {"nodes": {}}
        if not node:
            fields = sorted(n for n, d in graph["nodes"].items() if str(d.get("type", "")).startswith("field_")
                            and d.get("type") not in ("field_to_mesh",))
            return {"nodes": fields}
        if node not in graph["nodes"]:
            raise CommandError(f"no node {node!r}")
        if not isinstance(resolution, int) or not 16 <= resolution <= 600:
            raise CommandError("resolution must be a whole number from 16 to 600")
        if not isinstance(collision_tris, int) or not 12 <= collision_tris <= 100_000:
            raise CommandError("collision_tris must be from 12 to 100000")
        try:
            f = G.Graph(graph).evaluate(node).get("field")
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        if not isinstance(f, FieldModel):
            raise CommandError(f"node {node!r} does not output a field")
        try:
            hw = to_hardware(f, resolution=resolution, attach=attach, collision_tris=collision_tris)
        except FieldError as e:
            raise CommandError(str(e)) from None
        name = str(name or node)
        if add:
            if name in set(self.scene.object_names()) | set(graph["nodes"]):
                raise CommandError(f"{name!r} is already taken; give a name")
            self._checkpoint(f"hardware from {node}")
            piece = hardware_piece(hw, name)
            try:
                _check_materials(piece)
            except ValueError as e:
                raise CommandError(str(e)) from None
            self.scene.add(piece)
            self._invalidate()
        counts = np.bincount(hw.material_index, minlength=len(hw.looks))
        out = {"name": name if add else "", "material": hw.material, "attach": hw.attach.tolist(),
               "vertices": len(hw.points), "triangles": len(hw.triangles), "looks": hw.looks,
               "triangles_per_look": counts.tolist(), "collision_triangles": len(hw.collision_triangles),
               "notes": hw.notes}
        if detail:
            out.update(points=hw.points.tolist(), triangles_list=hw.triangles.tolist(),
                       material_index=hw.material_index.tolist(), collision_points=hw.collision_points.tolist(),
                       collision_triangles_list=hw.collision_triangles.tolist())
        return out

    @_guarded(mutates=False)
    def destruction_sound(self, seconds: float, out_dir: str = "", room: str = "", max_modes: int = 24,
                          floor: bool = True, floor_material: str = "concrete") -> dict:
        """Simulate the scene's breakables and rigid boxes from frame 0 for ``seconds`` and render the sound of
        everything that breaks, falls and hits: each broken piece rings with its own shape in its material
        (concrete, stone, glass, iron, wood...), plus a ground slab (``floor_material``). Writes a stem per
        sounding piece, mix.wav, events and report.json into ``out_dir`` (a new temp folder if empty); ``room``
        (booth, room, workshop, hangar or a baked impulse-response WAV) adds mix_room.wav. The scene is not
        changed. Metal sheets that dented add a crumple stem each (sheet_<name>/crumple.wav, under "sheets")."""
        import tempfile

        from ..audio.modal.render import SoundSettings
        from ..audio.modal.room import check as check_room
        from ..destruction.sound import destruction_sound

        if not V.is_number(seconds) or not (0 < seconds <= 120):
            raise CommandError("seconds must be in (0, 120]")
        if not isinstance(max_modes, int) or not 1 <= max_modes <= 128:
            raise CommandError("max_modes must be from 1 to 128")
        if not self.scene.breakables and not self.scene.rigid_boxes and not self.scene.metal_sheets:
            raise CommandError("the scene has no breakables, rigid boxes or metal sheets to make sound")
        try:
            check_room(room)
        except ValueError as e:
            raise CommandError(str(e)) from None
        out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="orrunfx-destruction-"))
        scene = type(self.scene).from_dict(self.scene.to_dict())
        try:
            return {"out_dir": str(out), **destruction_sound(
                scene, seconds, out, SoundSettings(max_modes=max_modes, room=room or None), max_modes, floor,
                floor_material)}
        except (KeyError, ValueError) as e:
            raise CommandError(str(e.args[0]) if e.args else str(e)) from None

    @_guarded(mutates=False)
    def list_materials(self) -> dict:
        """The physical material library: sheet materials (cloth, leather, webbing), rigid ones (metals) and
        structural ones for breakables (concrete, glass, timber...: strength, stiffness, how they break)."""
        from ..destruction.materials import library as structural_library

        return {**materials.library(), "structural": structural_library()}

    @_guarded(mutates=True)
    def set_coupling(self, source: str, target: str, mode: str = "lagged") -> list[dict]:
        """Couple two solvers. mode: one_way, lagged (two-way, one step late), field (source's moving air blows on
        the target, e.g. gas -> cloth) or strong (not yet). rigid or anim -> gas: bodies push the smoke (one_way),
        and the smoke pushes back on rigid bodies (lagged). Characters: character -> fluid and character -> cloth
        (one_way) keep water and clothes outside the skin; rigid -> character (lagged) lets boxes land and rest on it."""
        _check(V.check_choice, mode, V.COUPLING_MODES, "coupling mode")
        known = (*G.SOLVER_KINDS, *SCENE_SOLVERS)
        for k in (source, target):
            if not isinstance(k, str) or k not in known:
                raise CommandError(f"unknown solver {k!r}; choose from {list(known)}")
        if source == target:
            raise CommandError("a solver cannot be coupled to itself")
        if source == "character" and mode != "one_way":
            raise CommandError("characters are not pushed back yet: couple character -> fluid or cloth with mode one_way")
        if target == "character" and (source != "rigid" or mode != "lagged"):
            raise CommandError("only rigid bodies land on characters: couple rigid -> character with mode lagged "
                               "(the skin pushes the boxes; for fluid or cloth use character -> fluid / cloth)")
        if source in SCENE_SOLVERS or target in SCENE_SOLVERS:
            # cloth and animated colliders are not graph nodes yet: their rules live in the scene
            self._checkpoint(f"couple {source} → {target}")
            rules = [r for r in self.scene.coupling if (r["source"], r["target"]) != (source, target)]
            self.scene.coupling = rules + [{"source": source, "target": target, "mode": mode}]
            self._invalidate()
            return list(self.scene.coupling)
        self._edit(f"couple {source} → {target}", lambda g: g.connect(
            self._ensure_solver(g, source), "coupled out", self._ensure_solver(g, target), "coupled in", mode))
        return list(self.scene.coupling)

    # -- smoke and fire ------------------------------------------------------------------
    @_guarded(mutates=False)
    def list_pyro_presets(self) -> list[dict]:
        """Ready-made smoke and fire setups for create_pyro, with their natural size and voxel size."""
        from ..gas.presets import describe

        return describe()

    @_guarded(mutates=True)
    def create_pyro(self, preset: str, name: str, position: list[float] | None = None, scale: float = 1.0,
                    detail: float = 1.0, attach_to: str = "") -> dict:
        """Add a ready-made smoke or fire effect (see list_pyro_presets): a Pyro Preset node making a gas domain
        named ``name`` and its sources (name.fire ...), wired into the gas solver. scale resizes it (speeds follow
        so it looks the same, just bigger), detail 2 halves the voxel size, attach_to names a rigid or animated
        box its sources ride on (couple that solver to gas so the body is seen)."""
        from ..gas.presets import PYRO_PRESETS

        _check(V.check_choice, preset, tuple(PYRO_PRESETS), "pyro preset")
        _check(V.check_name, name)
        position = [0.0, 0.0, 0.0] if position is None else position
        params = {"preset": preset, "position": position, "scale": scale, "detail": detail, "attach_to": attach_to}
        for k, v in params.items():
            if k != "preset":
                _check(G.NODE_TYPES["pyro_preset"].params[k].check, k, v)
        if name in self.scene.object_names() or name in self.scene.graph["nodes"]:
            raise CommandError(f"object {name!r} already exists")
        if self.scene.gas_domains:
            raise CommandError(f"the scene already has a gas domain ({self.scene.gas_domains[0].name!r}); "
                               "one gas domain per scene for now: add gas sources to it instead")

        def change(g: G.Graph):
            g.add_node("pyro_preset", name, params)
            g.connect(name, "objects", self._ensure_solver(g, "gas"), "objects")

        self._edit(f"add {preset} {name}", change)
        return {"domain": self.get_object(name),
                "sources": [self.get_object(s.name) for s in self.scene.gas_sources if s.name.startswith(name + ".")]}

    @_guarded(mutates=False)
    def export_gas_vdb(self, path: str) -> dict:
        """Write the gas at the current frame as one OpenVDB file (density, temperature in K above the air, fuel and
        flame when it burns, velocity), for Blender, Houdini or any renderer. Step first."""
        sim = self._ensure_sim()
        gas = sim.solvers.get("gas")
        if gas is None:
            raise CommandError("the scene has no gas domain")
        p = _path(path)
        if p.suffix.lower() != ".vdb":
            raise CommandError("the file name must end in .vdb")
        try:
            out = gas.write_vdb(p)
        except OSError as e:
            raise CommandError(f"could not write {p}: {e.strerror or e}") from None
        return {"path": str(out), "frame": sim.frame, "grids": sorted(gas.gas.channels) + ["velocity"],
                "bytes": out.stat().st_size}

    @_guarded(mutates=False)
    def export_gas_sequence(self, folder: str, end: int, every: int = 1, frames: list[int] | None = None) -> dict:
        """Step on to frame ``end`` and write every ``every``-th frame (or only the listed ``frames``) as
        ``gas_####.vdb`` in ``folder``, plus
        ``pyro.json`` (domain box, air temperature, fps, the files): the input for ``orrunfx-blender`` (pass the
        folder), which shades it with flame and soot in Cycles. Starts from the current frame."""
        import json

        _check(V.check_int, end, "end", 1, 10**6)
        _check(V.check_int, every, "every", 1, 10**4)
        wanted = None
        if frames is not None:
            if not isinstance(frames, (list, tuple)) or not frames:
                raise CommandError("frames must be a non-empty list of frame numbers")
            for f in frames:
                _check(V.check_int, f, "frames", 1, end)
            wanted = set(frames)
        sim = self._ensure_sim()
        gas = sim.solvers.get("gas")
        if gas is None:
            raise CommandError("the scene has no gas domain")
        if end <= sim.frame:
            raise CommandError(f"end ({end}) must be after the current frame ({sim.frame})")
        if (end - sim.frame) > V.MAX_STEP_FRAMES:
            raise CommandError(f"at most {V.MAX_STEP_FRAMES} frames per call")
        out = _path(folder)
        files = []
        try:
            out.mkdir(parents=True, exist_ok=True)
            while sim.frame < end:
                self.step(frames=1)
                sim = self.sim
                if (sim.frame in wanted) if wanted is not None else (sim.frame % every == 0 or sim.frame == end):
                    p = sim.solvers["gas"].write_vdb(out / f"gas_{sim.frame:04d}.vdb")
                    files.append({"frame": sim.frame, "file": p.name})
            d = self.scene.gas_domains[0]
            manifest = {"format": "orrunfx-pyro-1", "domain": d.name, "lo": list(d.lo), "hi": list(d.hi),
                        "voxel_size": d.voxel_size, "ambient": d.ambient, "look": d.look,
                        "fps": self.scene.settings.fps,
                        "burns": "flame" in sim.solvers["gas"].gas.channels, "frames": files}
            (out / "pyro.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        except OSError as e:
            raise CommandError(f"could not write {out}: {e.strerror or e}") from None
        return {"folder": str(out), "frames": [f["frame"] for f in files], "manifest": "pyro.json"}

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
        if source in SCENE_SOLVERS or target in SCENE_SOLVERS:
            rules = [r for r in self.scene.coupling if (r["source"], r["target"]) != (source, target)]
            if len(rules) == len(self.scene.coupling):
                raise CommandError(f"no coupling from {source} to {target}")
            self._checkpoint(f"uncouple {source} → {target}")
            self.scene.coupling = rules
            self._invalidate()
            return list(self.scene.coupling)
        g = G.Graph(self.scene.graph)
        a, b = g.solver_node(source), g.solver_node(target)
        wired = a and b and any((e["from"], e["to"]) == (a, b) and "mode" in e for e in g.links)
        if not wired:
            raise CommandError(f"no coupling from {source} to {target}")
        self._edit(f"uncouple {source} → {target}", lambda g: g.disconnect(a, "coupled out", b, "coupled in"))
        return list(self.scene.coupling)

    # -- node graph commands ------------------------------------------------------------
    @_guarded(mutates=False)
    def describe_node_types(self) -> dict:
        """Every node type: what it does, its inputs and outputs, and its parameters with limits and defaults."""
        return {k: t.to_dict() for k, t in G.NODE_TYPES.items()}

    @_guarded(mutates=False)
    def describe_graph(self) -> dict:
        """The node graph the scene is cooked from: nodes (type, sockets, parameters, position) and wires.
        Also lists which object each node made and any warnings from the last cook."""
        d = G.Graph(self.scene.graph).describe()
        if d["nodes"]:
            d["makers"] = dict(self._report["makers"])
            d["warnings"] = list(self._report["warnings"])
        return d

    @_guarded(mutates=False)
    def graph_status(self) -> dict:
        """What the last cook did: nodes that ran, nodes reused from the cache, and warnings."""
        out: dict = {k: list(self._report[k]) for k in ("cooked", "reused", "warnings")}
        if self._report.get("broken"):  # a node that does not cook: the scene keeps the last good cook
            out["broken"] = dict(self._report["broken"])
        return out

    @_guarded(mutates=False)
    def profile_graph(self, node: str | None = None, frame: float = 0.0, workers: int | None = None,
                      top: int = 30) -> dict:
        """Cook a node (default: the Output) and what feeds it from scratch, on parallel threads, and report where
        the time goes: wall, busy (all threads) and critical-path seconds, then the slowest nodes. The critical path
        is the longest input chain: the floor no thread count beats. Changes nothing."""
        from . import graphcli

        _check(V.check_number, frame, "frame", -1e6, 1e6)
        if workers is not None and (not isinstance(workers, int) or not 1 <= workers <= 256):
            raise CommandError("workers must be a whole number from 1 to 256")
        if not isinstance(top, int) or not 1 <= top <= 1000:
            raise CommandError("top must be a whole number from 1 to 1000")
        graph = self.scene.graph or G.graph_from_scene(self.scene)  # an old scene cooks from the graph it implies
        if node is not None and node not in graph["nodes"]:
            raise CommandError(f"no node {node!r}; nodes are {sorted(graph['nodes'])}")
        try:
            return graphcli.profile(G.Graph(graph), [node] if node else [], frame, self.scene.settings.fps,
                                    workers, top)
        except G.GraphError as e:
            raise CommandError(str(e)) from None

    @_guarded(mutates=False)
    def node_cache_info(self) -> dict:
        """The disk node cache (slow geometry nodes kept across restarts): folder, files, bytes used and the
        budget, hits, misses, writes and the last error. ``enabled`` is false when ORRUNFX_NODE_CACHE=0. ``lod``
        is the LOD cache (huge clouds' and meshes' streamed LOD for the viewport, kept across restarts too);
        ``zones`` the memory kept for zone passes and simulation-zone frames."""
        from . import stream

        from . import zones

        c = _node_disk()
        out = {"enabled": False} if c is None else {"enabled": True, **c.info()}
        return {**out, "lod": stream.cache_info(), "zones": zones.CACHE.info()}

    @_guarded(mutates=False)
    def clear_node_cache(self) -> dict:
        """Delete every file in the disk node cache and the LOD cache (files another process has open, and LOD
        drawn right now, stay). Changes no scene: the next cook of a slow node writes it again."""
        from . import stream

        from . import zones

        zones.CACHE.clear()  # zone passes and simulation-zone frames in memory (core/zones.py)
        lod = {"deleted": stream.clear_cache(), **stream.cache_info()}  # LOD open in the viewport stays
        c = _node_disk()
        if c is None:
            return {"enabled": False, "deleted": 0, "lod": lod}
        return {"enabled": True, "deleted": c.clear(), **c.info(), "lod": lod}

    @_guarded(mutates=True)
    def create_node(self, type: str, name: str | None = None, params: dict | None = None,
                    pos: list[float] | None = None) -> dict:
        """Add a node (see describe_node_types). name is its id, and the name of the object a source node makes.
        It does nothing until it is wired towards the Output with connect."""
        node = self._edit(f"add {name or type}", lambda g: g.add_node(type, name, params, pos))
        return self.get_node(node)

    @_guarded(mutates=True)
    def delete_node(self, name: str) -> dict:
        """Delete a node and its wires. A subnet goes with everything inside it."""
        from . import nets as N

        if self.scene.graph is not None and name in N.nets(self.scene.graph):
            held = sorted(N.inside(self.scene.graph, name))
            subs = N.nets_inside(self.scene.graph, name) | {name}

            def change(g):
                for k in held:
                    g.remove_node(k)
                rec = N.editable(g)
                for k in subs:
                    rec.pop(k, None)
                N.tidy(g)

            self._edit(f"delete {name}", change)
            return {"deleted": name, "nodes": held}
        self._edit(f"delete {name}", lambda g: g.remove_node(name))
        return {"deleted": name}

    @_guarded(mutates=False)
    def get_node(self, name: str) -> dict:
        if name in (self.scene.graph or {}).get("nodes", {}):
            return G.Graph(self.scene.graph).describe_node(name)  # one node, not a copy of the whole graph
        raise CommandError(f"no node {name!r}; nodes are {sorted(self.scene.graph['nodes'])}")

    @_guarded(mutates=True)
    def upgrade_node(self, node: str) -> dict:
        """Move a node to the newest version of its type. Nodes keep the version they were made with, so
        an old scene behaves as it did; get_node shows version and latest_version. One undo step."""
        got: list = []
        self._edit(f"upgrade {node}", lambda g: got.extend(g.upgrade_node(node)))
        return {"node": node, "from_version": got[0], "version": got[1], "params": self.get_node(node)["params"]}

    @_guarded(mutates=True)
    def set_node_param(self, name: str, param: str, value: Any) -> dict:
        """Set one parameter of a node. Only the nodes downstream of it recook."""
        self._edit(f"set {name}.{param}", lambda g: g.set_param(name, param, value))
        return self.get_node(name)

    @_guarded(mutates=True)
    def connect(self, source: str, output: str, target: str, input: str, mode: str | None = None) -> dict:
        """Wire source's output socket into target's input socket. A single input swaps its old wire for the
        new one. Coupling wires (coupled out → coupled in) take a mode: one_way, lagged or strong."""
        return dict(self._edit(f"wire {source} → {target}", lambda g: g.connect(source, output, target, input, mode)))

    @_guarded(mutates=True)
    def disconnect(self, source: str, output: str, target: str, input: str) -> dict:
        """Remove one wire."""
        self._edit(f"unwire {source} → {target}", lambda g: g.disconnect(source, output, target, input))
        return {"disconnected": [source, output, target, input]}

    # -- node flags and status -------------------------------------------------------------------------
    @_guarded(mutates=True)
    def set_node_flag(self, node: str, flag: str, on: bool = True) -> dict:
        """Set a node flag. display: the viewport shows this node's geometry or objects (one node at a time;
        the simulation always comes from the Output). bypass: the node passes its first matching input through
        unchanged, as if it were not there (a quick A/B test). template: the viewport also shows this node as a
        faint wireframe for reference. Returns the node's flags."""
        self._edit(f"{'set' if on else 'clear'} {flag} on {node}", lambda g: g.set_flag(node, flag, on))
        return self.get_node(node)["flags"]

    @_guarded(mutates=False)
    def get_node_status(self, frame: float = 0.0) -> dict:
        """Every node's state, like the badges in the node editor: error (why it does not cook), upstream_error
        (the broken node it waits on), time_dependent (changes over time), cooked (ran in the last edit's cook)
        or cached (its result was reused), and its display, bypass and template flags. Also what the node says:
        summary (its sentence at this frame), counts per output (points, faces, pieces, objects) and cook_ms
        (its last cook, when known), kept (memory or disk) and key (changes whenever its result may)."""
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        return self.node_status(frame)

    def node_status(self, frame: float = 0.0) -> dict:
        """get_node_status without the command wrapper: safe to call from the UI thread."""
        graph = self.scene.graph
        g = G.Graph(graph)
        with self._geo_lock:
            if len(self._geo_cache) > max(256, 4 * len(graph["nodes"])):
                self._geo_cache.clear()
            st = g.status(self._geo_cache, frame, self.scene.settings.fps, story=True,
                          times=self._cook_times)
            self._trim_times()
        cooked = set(self._report["cooked"])
        disk = _node_disk()
        out = {}
        for k, n in graph["nodes"].items():
            s = dict(st.get(k, {}))
            ok = not s.get("error") and not s.get("upstream_error")
            key = s.get("key")  # its content key: changes whenever its result may (previews key on it)
            kept = None  # where its result is kept: the footer's lamp (filled = memory, ring = disk)
            if ok and key is not None:
                if key in self._cook_cache or key in self._geo_cache:
                    kept = "memory"
                elif disk is not None and disk.has(key):
                    kept = "disk"
            out[k] = {**s, "cooked": k in cooked, "cached": ok and k not in cooked, "kept": kept,
                      "display": graph.get("display") == k,
                      "bypass": bool(n.get("flags", {}).get("bypass")),
                      "template": bool(n.get("flags", {}).get("template"))}
        return {"nodes": out, "display": graph.get("display") if graph.get("display") in graph["nodes"] else None}

    def node_info(self, node: str, frame: float = 0.0) -> dict:
        """The node editor's info card (hold I): what came out at a frame (counts, size, attributes with their
        ranges, groups), the cook time and its share of the graph, why it cooked and where its result is kept.
        Safe to call from the UI thread, like node_status."""
        import numpy as np

        status = self.node_status(frame)["nodes"]
        if node not in status:
            raise CommandError(f"no node {node!r}")
        st = status[node]
        total = sum(s.get("cook_ms", 0.0) for s in status.values())
        why = ("broken: " + st["error"] if st.get("error") else
               f"waiting on {st['upstream_error']!r}" if st.get("upstream_error") else
               "changes over time" if st.get("time_dependent") else
               "the last edit reached it" if st.get("cooked") else
               "reused: nothing upstream changed")  # fmt: skip
        info = {"node": node, "frame": frame, "summary": st.get("summary", ""), "counts": st.get("counts", {}),
                "cook_ms": st.get("cook_ms"), "share": (st.get("cook_ms", 0.0) / total) if total > 0 else None,
                "why": why, "kept": st.get("kept"), "error": st.get("error"), "attributes": [], "groups": {},
                "size": None}
        if st.get("error") or st.get("upstream_error"):
            return info
        try:
            geo = self.geometry(node, frame=frame)
        except CommandError:  # no geometry or objects output (solvers, fields): counts only
            return info
        summ = geo.summary()
        b = summ.get("bounds")
        if b:
            info["size"] = [float(hi - lo) for lo, hi in zip(b["min"], b["max"])]
        if geo.count("prim") == 0 and geo.has_attrib("point", "scale") and len(geo.P) \
                and np.asarray(geo.read("point", "scale")).shape == (len(geo.P), 3):
            # objects as points: the size is their boxes', not their centres'
            P, half = np.asarray(geo.P, float), np.abs(np.asarray(geo.read("point", "scale"), float).reshape(-1, 3))
            info["size"] = ((P + half).max(0) - (P - half).min(0)).tolist()
        for a in summ["attributes"][:12]:
            row = {**a, "range": None}
            try:
                v = geo.read(a["class"], a["name"])
                if v.dtype != object and v.size:
                    row["range"] = [float(np.min(v)), float(np.max(v))]
            except Exception:  # noqa: BLE001 - the card is display only
                pass
            info["attributes"].append(row)
        info["groups"] = summ.get("groups", {})
        return info

    # -- keyframes and expressions ---------------------------------------------------------------------
    @staticmethod
    def _chan(param: str, component: str | None) -> str:
        from .animation import AnimationError, channel_name

        try:
            return channel_name(param, component)
        except AnimationError as e:
            raise CommandError(str(e)) from None

    @_guarded(mutates=True)
    def set_keyframe(self, node: str, param: str, frame: float, value: float | None = None,
                     interpolation: str = "smooth", component: str | None = None) -> dict:
        """Key a node parameter at a frame. A vector parameter is keyed one component at a time (component
        x, y or z). value defaults to the parameter's current value at that frame. interpolation is how the
        curve leaves this key: constant, linear, smooth (no overshoot) or ease. Returns the node's animation."""
        chan = self._chan(param, component)
        _check(V.check_number, frame, "frame", -1e6, 1e6)

        def change(g: G.Graph):
            v = value if value is not None else g.channel_value(node, chan, frame, self.scene.settings.fps) \
                if node in g.nodes else None
            g.set_keyframe(node, chan, frame, v, interpolation)

        self._edit(f"key {node}.{chan} @ {frame:g}", change)
        return self.get_animation(node)

    @_guarded(mutates=True)
    def delete_keyframe(self, node: str, param: str, frame: float, component: str | None = None) -> dict:
        """Remove one keyframe. With no keys left the parameter goes back to its plain value."""
        chan = self._chan(param, component)
        self._edit(f"unkey {node}.{chan} @ {frame:g}", lambda g: g.delete_keyframe(node, chan, frame))
        return self.get_animation(node)

    @_guarded(mutates=True)
    def set_keyframes(self, node: str, param: str, keys: list, component: str | None = None) -> dict:
        """Replace all keyframes of one channel: keys is [[frame, value, interpolation], ...] (an empty list
        removes the animation). For moving many keys at once, like a curve editor drag."""
        chan = self._chan(param, component)
        self._edit(f"edit keys {node}.{chan}", lambda g: g.set_keys(node, chan, keys))
        return self.get_animation(node)

    @_guarded(mutates=True)
    def set_expression(self, node: str, param: str, expression: str, component: str | None = None) -> dict:
        """Drive a node parameter with an expression evaluated every frame; an empty expression removes it.
        Names: F (frame), T (seconds), FPS, value (the keyed or plain value), pi, e; functions sin, cos, tan,
        sqrt, abs, min, max, floor, ceil, round, clamp, lerp, fit(x, a, b, c, d), smoothstep, noise(x), rand(x)
        and more; ch("node.param") or ch("node.param.z") reads another parameter (a channel reference).
        Examples: "sin(F * 0.2) * 0.1 + 0.5", "ch(\"box1.density\") * 2", "value + noise(T * 4) * 0.05"."""
        chan = self._chan(param, component)
        if not isinstance(expression, str):
            raise CommandError("expression must be text")
        self._edit(f"expression {node}.{chan}", lambda g: g.set_expression(node, chan, expression))
        return self.get_animation(node)

    @_guarded(mutates=True)
    def clear_animation(self, node: str, param: str | None = None, component: str | None = None) -> dict:
        """Remove keyframes and expressions: of one channel, of one parameter (all its components), or of the
        whole node when param is left out."""
        def change(g: G.Graph):
            if param is None:
                g.clear_animation(node)
                return
            n = g._node(node)
            if component is None and g.type_of(node).params.get(param) is not None and g.type_of(node).params[param].vector:
                for c in "xyz":
                    g.clear_animation(node, f"{param}.{c}")
            else:
                g.clear_animation(node, self._chan(param, component))
            return n

        self._edit(f"clear animation {node}" + (f".{param}" if param else ""), change)
        return self.get_animation(node)

    @_guarded(mutates=False)
    def get_animation(self, node: str) -> dict:
        """A node's animated channels: keyframes ([frame, value, interpolation]) and expressions per channel,
        and whether the node changes over time."""
        g = G.Graph(self.scene.graph)
        try:
            n = g._node(node)
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        chans = sorted(set(n.get("anim", {})) | set(n.get("expr", {})))
        return {"node": node, "time_dependent": g.time_dependent(node),
                "channels": {c: {"keys": [list(k) for k in n.get("anim", {}).get(c, [])],
                                 "expression": n.get("expr", {}).get(c)} for c in chans}}

    @_guarded(mutates=False)
    def evaluate_param(self, node: str, param: str, frame: float = 0.0) -> Any:
        """A node parameter's value at a frame, with keyframes and expressions applied."""
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        g = G.Graph(self.scene.graph)
        try:
            params = g.params_at(node, frame, self.scene.settings.fps)
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        if param not in params:
            raise CommandError(f"node {node!r} has no parameter {param!r}; it has {sorted(params)}")
        return params[param]

    @_guarded(mutates=False)
    def sample_channel(self, node: str, param: str, start: float, end: float, step: float = 1.0,
                       component: str | None = None) -> list[list[float]]:
        """[frame, value] pairs of one channel from start to end (a curve to plot or check)."""
        chan = self._chan(param, component)
        for v, what in ((start, "start"), (end, "end")):
            _check(V.check_number, v, what, -1e6, 1e6)
        _check(V.check_number, step, "step", 1e-3, 1e6)
        if end < start or (end - start) / step > 100_000:
            raise CommandError("sample at most 100,000 frames, with end after start")
        g = G.Graph(self.scene.graph)
        out, f = [], float(start)
        try:
            while f <= end + 1e-9:
                out.append([f, g.channel_value(node, chan, f, self.scene.settings.fps)])
                f += step
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        return out

    # -- assets (packaged networks, like Houdini Digital Assets) ------------------------------------
    @_guarded(mutates=True)
    def create_asset(self, nodes: list[str], name: str, label: str | None = None, help: str = "",
                     promote: list | None = None, save: bool = True) -> dict:
        """Package nodes as one reusable asset node and put it in their place, wired the same way. Wires
        coming in become the asset's inputs, wires going out its outputs. ``promote`` lists inner parameters
        to show on the asset node ("node.param", or {"param", "name", "label"}); left out, every parameter
        changed from its default is promoted. Using an existing asset name makes its next version (nodes of the
        older version keep it). ``save`` also writes it to the asset library to use in other scenes."""
        from . import assets as AS

        from . import nets as N

        g0 = G.Graph(self.scene.graph)
        if isinstance(nodes, list) and self.scene.graph is not None:  # a subnet in the selection brings its nodes
            subs = N.nets(self.scene.graph)
            level = N.level_of(self.scene.graph, nodes[0]) if nodes and isinstance(nodes[0], str) else None
            subs_in = {k for k in nodes if k in subs} | {x for k in nodes if k in subs for x in N.nets_inside(
                self.scene.graph, k)}
            nodes = [x for k in nodes for x in (sorted(N.inside(self.scene.graph, k)) if k in subs else [k])]
        else:
            level, subs_in = None, set()
        try:
            tname = AS.type_name(name)
            version = max(G.NODE_VERSIONS.get(tname, {0: None})) + 1
            defn, wiring = AS.collapse(g0, nodes, name, label, help, promote, version)
        except (AS.AssetError, G.GraphError) as e:
            raise CommandError(str(e)) from None
        made: list[str] = []

        def change(g):
            AS.register(defn)
            g.store_asset(defn)
            anim, expr = {}, {}
            for p in defn["params"]:  # keys and expressions on promoted parameters move to the asset node
                node_id, _, param = p["target"].partition(".")
                for key, into in (("anim", anim), ("expr", expr)):
                    for chan, val in g.nodes[node_id].get(key, {}).items():
                        if chan.split(".")[0] == param:
                            into[p["name"] + chan[len(param):]] = copy.deepcopy(val)
            display = g.data.get("display") in nodes
            for k in nodes:
                g.remove_node(k)
            for k in [k for k in N.nets(g.data) if not N.inside(g.data, k) and k in subs_in]:
                N.editable(g).pop(k)  # subnets packed into the asset (one of them may give it its name)
            N.tidy(g)
            nid = g.add_node(tname, g.unique_id(tname.removeprefix(AS.PREFIX)), pos=wiring["pos"])
            g.edit_node(nid)[N.KEY] = level  # where the selection was (None: the top level)
            for key, val in (("anim", anim), ("expr", expr)):
                if val:
                    g.edit_node(nid)[key] = val
            for src, out, inp in wiring["inputs"]:
                g.connect(src, out, nid, inp)
            for out, dst, inp in wiring["outputs"]:
                g.connect(nid, out, dst, inp)
            if display:
                g.set_flag(nid, "display")
            made.append(nid)

        self._edit(f"create asset {defn['label']}", change)
        path = error = None
        if save:
            try:
                path = str(AS.save_file(defn))
            except OSError as e:
                error = f"not saved to the asset library: {e.strerror or e}"
        return {"save_error": error, "node": made[0], "type": tname, "version": version, "inputs": [i["name"] for i in defn["inputs"]],
                "outputs": [o["name"] for o in defn["outputs"]], "params": [p["name"] for p in defn["params"]],
                "saved": path}

    @_guarded(mutates=True)
    def explode_asset(self, node: str) -> dict:
        """Unpack an asset node back into its inner nodes, wired in its place, with the asset node's values
        set on them: to edit the network, then package it again with create_asset under the same name."""
        from . import assets as AS

        g0 = G.Graph(self.scene.graph)
        try:
            t = g0.type_of(node)
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        if not AS.is_asset(t.name):
            raise CommandError(f"{node!r} is a {t.label}, not an asset")
        defn = copy.deepcopy(g0.data.get("assets", {}).get(t.name, {}).get(str(t.version)))
        if defn is None:
            raise CommandError(f"the definition of {t.label} v{t.version} is not stored in this scene")
        made: dict[str, str] = {}

        def change(g):
            n = g.nodes[node]
            base = n["pos"]
            inner = defn["graph"]
            cx = sum(m["pos"][0] for m in inner["nodes"].values()) / len(inner["nodes"])
            cy = sum(m["pos"][1] for m in inner["nodes"].values()) / len(inner["nodes"])
            for k, m in inner["nodes"].items():
                nid = g.unique_id(k)
                g.nodes[nid] = {**copy.deepcopy(m), "pos": [base[0] + m["pos"][0] - cx, base[1] + m["pos"][1] - cy],
                                "net": n.get("net")}  # the asset's level (None: the top, _place_new_nodes)
                made[k] = nid
            for p in defn["params"]:
                k, _, param = p["target"].partition(".")
                m = g.nodes[made[k]]
                m["params"][param] = copy.deepcopy(n["params"][p["name"]])
                for key in ("anim", "expr"):
                    for chan in [c for c in m.get(key, {}) if c.split(".")[0] == param]:
                        del m[key][chan]
                    for chan, val in n.get(key, {}).items():
                        if chan.split(".")[0] == p["name"]:
                            m.setdefault(key, {})[param + chan[len(p["name"]):]] = copy.deepcopy(val)
            ins = [e for e in g.links if e["to"] == node]
            outs = [e for e in g.links if e["from"] == node]
            display = g.data.get("display") == node
            for e in inner["links"]:
                g.links.append({**copy.deepcopy(e), "from": made[e["from"]], "to": made[e["to"]]})
            g.remove_node(node)
            by_in = {i["name"]: i for i in defn["inputs"]}
            for e in ins:
                for k, sock in by_in[e["in"]]["to"]:
                    g.connect(e["from"], e["out"], made[k], sock)
            by_out = {o["name"]: o for o in defn["outputs"]}
            for e in outs:
                o = by_out[e["out"]]
                g.connect(made[o["node"]], o["socket"], e["to"], e["in"])
            if display:
                g.set_flag(made[defn["outputs"][0]["node"]], "display")

        self._edit(f"unpack {node}", change)
        return {"nodes": made}

    @_guarded(mutates=False)
    def list_assets(self) -> dict:
        """Assets you can add: those in this scene and session (scene) and the files in the asset library
        (library, with the folder it reads)."""
        from . import assets as AS

        scene = [{"type": t, "label": G.NODE_TYPES[t].label, "versions": sorted(v)}
                 for t, v in G.NODE_VERSIONS.items() if AS.is_asset(t)]
        return {"scene": scene, "library": AS.library(), "folder": str(AS.library_dir())}

    @_guarded(mutates=False)
    def describe_asset(self, type: str, version: int | None = None) -> dict:
        """An asset's definition: label, help, version, inputs, outputs, promoted parameters and the inner
        network (nodes and wires)."""
        from . import assets as AS

        try:
            t = G.node_type(type, version)
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        if not AS.is_asset(t.name):
            raise CommandError(f"{type!r} is not an asset")
        stored = self.scene.graph.get("assets", {}).get(t.name, {}).get(str(t.version))
        return {**(copy.deepcopy(stored) if stored else {}), "node_type": t.to_dict()}

    @_guarded(mutates=True)
    def install_asset(self, path: str) -> dict:
        """Load an asset file (.orrunasset) into this scene so it can be added like any node."""
        from . import assets as AS

        try:
            defn = AS.load_file(_path(path))
            AS.register(defn)
        except AS.AssetError as e:
            raise CommandError(str(e)) from None
        self._edit(f"install {defn['label']}", lambda g: g.store_asset(defn))
        return {"type": defn["type"], "version": defn["version"], "label": defn["label"]}

    @_guarded(mutates=False)
    def save_asset(self, type: str, path: str | None = None, version: int | None = None) -> dict:
        """Write an asset of this scene to a file (default: the asset library) to share or reuse."""
        from . import assets as AS

        try:
            t = G.node_type(type, version)
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        defn = self.scene.graph.get("assets", {}).get(t.name, {}).get(str(t.version))
        if defn is None:
            raise CommandError(f"{type!r} v{t.version} is not stored in this scene")
        try:
            out = AS.save_file(defn, _path(path) if path else None)
        except OSError as e:
            raise CommandError(f"could not save the asset: {e}") from None
        return {"saved": str(out)}

    # -- viewport handles ----------------------------------------------------------------------------
    @_guarded(mutates=False)
    def get_handles(self, node: str, frame: float = 0.0) -> dict:
        """The viewport handles of a node (the gizmos an artist drags): for each, its kind (move, box, radius,
        scale, rotate, vector, length), the parameters it drives, where it sits in the world at the frame, and its
        parts (x, y, z, xy, center, -x ... +z faces, uniform, tip). Drive one with move_handle."""
        from . import handles as H

        _check(V.check_number, frame, "frame", -1e6, 1e6)
        g = G.Graph(self.scene.graph)
        try:
            t = g.type_of(node)
            p = g.params_at(node, frame, self.scene.settings.fps)
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        return {"node": node, "type": t.name, "handles": [H.describe(s, p) for s in H.specs(t.name)]}

    @_guarded(mutates=True)
    def move_handle(self, node: str, handle: str, part: str, to: list[float] | None = None,
                    by: list[float] | float | None = None, frame: float = 0.0) -> dict:
        """Drag a viewport handle, as an artist would: move one part of it to the world point ``to``, or
        ``by`` an offset (for a rotate ring, ``by`` is degrees). An animated parameter gets a keyframe at
        ``frame``; one driven by an expression is refused. One undo step. Returns the new parameter values
        and any channels that were keyed."""
        from . import handles as H

        _check(V.check_number, frame, "frame", -1e6, 1e6)
        g0 = G.Graph(self.scene.graph)
        try:
            t = g0.type_of(node)
            spec = H.spec(t.name, handle)
            values = H.drag(spec, g0.params_at(node, frame, self.scene.settings.fps), part, to=to, by=by)
        except (G.GraphError, H.HandleError) as e:
            raise CommandError(str(e)) from None
        keyed: list[str] = []

        def change(g):
            keyed[:] = g.set_values_at(node, values, frame, self.scene.settings.fps)

        self._edit(f"drag {node} {handle}", change)
        return {"node": node, "values": values, "keyed": keyed}

    # -- geometry (attributes, groups, spreadsheet) ------------------------------------------------
    def _geo_evaluate(self, g: G.Graph, node: str, frame: float, graph: dict) -> dict:
        """Cook ``node`` for inspection on a private copy of the inspection cache, holding the lock only to copy
        and to merge back: a heavy node cooking for a preview must not stall the UI's node_status."""
        with self._geo_lock:
            if len(self._geo_cache) > max(256, 4 * len(graph["nodes"])):
                self._geo_cache.clear()
            cache = dict(self._geo_cache)
        value = g.evaluate(node, cache, frame, self.scene.settings.fps, disk=_node_disk())
        with self._geo_lock:
            self._geo_cache.update(cache)
        return value

    def geometry(self, node: str, output: str | None = None, frame: float = 0.0, graph: dict | None = None):
        """The Geometry a node outputs (objects wires are shown as points with attributes). For the UI and
        scripts; agents use get_geometry. Safe to call from another thread than the command worker. ``graph``
        cooks a changed copy of the scene's graph instead (a live preview while a handle is dragged)."""
        from ..fields.model import FieldModel
        from .geo_nodes import bundle_to_geometry
        from .geometry import Geometry

        if graph is None:
            graph = self.scene.graph  # one consistent snapshot: edits publish a new scene object
        if node not in graph["nodes"]:
            raise CommandError(f"no node {node!r}; nodes are {sorted(graph['nodes'])}")
        g = G.Graph(graph)
        t = g.type_of(node)
        outs = [s for s in t.outputs if s.type in G.SHOWN_TYPES]
        if output is not None:
            outs = [s for s in outs if s.name == output]
        if not outs:
            raise CommandError(f"node {node!r} ({t.label}) outputs no geometry or objects"
                               + (f" on {output!r}" if output else ""))
        try:
            value = self._geo_evaluate(g, node, frame, graph)[outs[0].name]
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        if isinstance(value, Geometry):
            return value
        if isinstance(value, FieldModel):
            from .field_nodes import preview_geometry

            try:
                return preview_geometry(value)
            except G.GraphError as e:
                raise CommandError(str(e)) from None
        if value is None:  # a bypassed node with nothing wired in (e.g. a field node): no geometry
            return Geometry()
        return bundle_to_geometry(value)

    def field(self, node: str, frame: float = 0.0, graph: dict | None = None):
        """The FieldModel a field node outputs (its ``field`` wire), or None for any other node or an error. For
        the UI's live field view; safe from another thread, like ``geometry``."""
        from ..fields.model import FieldModel

        graph = self.scene.graph if graph is None else graph
        if node not in graph["nodes"]:
            return None
        g = G.Graph(graph)
        outs = [s for s in g.type_of(node).outputs if s.type == "field"]
        if not outs:
            return None
        try:
            value = self._geo_evaluate(g, node, frame, graph)[outs[0].name]
        except G.GraphError:
            return None
        return value if isinstance(value, FieldModel) else None

    @_guarded(mutates=False)
    def describe_geometry(self, node: str, frame: float = 0.0) -> dict:
        """What a node's geometry holds at a frame: point, vertex, prim and detail counts, every attribute (class,
        name, type, size), every group with its size, and the bounding box. Works on any node, wired to the Output
        or not; an objects output is shown as one point per object."""
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        return self.geometry(node, frame=frame).summary()

    @_guarded(mutates=False)
    def get_geometry(self, node: str, element: str = "point", start: int = 0, count: int = 100,
                     group: str | None = None, attributes: list[str] | None = None, frame: float = 0.0) -> dict:
        """Read a node's attribute values like the Spreadsheet: one page of rows for element point, vertex, prim
        or detail, optionally only a group (name, numbers like 0-9, !name) and some attributes. Returns the
        total, the element numbers, each attribute's values and group membership."""
        from .geometry import CLASSES, GeometryError

        _check(V.check_choice, element, CLASSES, "element")
        _check(V.check_int, start, "start", 0, 2**40)
        _check(V.check_int, count, "count", 0, 10_000)
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        geo = self.geometry(node, frame=frame)
        try:
            return {"node": node, **geo.rows(element, start, count, group, attributes)}
        except GeometryError as e:
            raise CommandError(str(e)) from None

    @_guarded(mutates=True)
    def set_node_layout(self, positions: dict) -> dict:
        """Place nodes (and subnets) in the node editor: {id: [x, y]}. Layout only; the simulation is kept."""
        from . import nets as N

        if not isinstance(positions, dict):
            raise CommandError("positions is {node id: [x, y]}")
        nodes = self.scene.graph["nodes"]
        subs = N.nets(self.scene.graph)
        for k, v in positions.items():
            if k not in nodes and k not in subs:
                raise CommandError(f"no node {k!r}; nodes are {sorted(nodes)}")
            _check(V.check_vec, v, "a node position [x, y]", 2)

        def change(g: G.Graph):
            rec = N.editable(g) if any(k in subs for k in positions) else {}
            for k, v in positions.items():
                if k in rec:
                    rec[k]["pos"] = [float(v[0]), float(v[1])]
                else:
                    g.edit_node(k)["pos"] = [float(v[0]), float(v[1])]

        self._edit("move nodes", change)
        return {k: list(n["pos"]) for k, n in self.scene.graph["nodes"].items()}

    @_guarded(mutates=False)
    def describe_scene(self) -> dict:
        from ..scene import fileformat

        d = self.scene.to_dict()
        d["built"] = self.sim is not None
        d["format_version"] = fileformat.FORMAT_VERSION
        return d

    @_guarded(mutates=False)
    def save_scene(self, path: str) -> dict:
        """Save the scene as JSON. The write is atomic: a crash mid-save keeps the old file."""
        p = _path(path)
        try:
            if self.save_versions > 0 and p.exists():
                _rotate_versions(p, self.save_versions)
            keep = self._save_bricks(p)
            if self.scene.compose:
                self._save_layer(p)
            else:
                self.scene.save(p)
            self.scene_path = p
            if keep is not None:  # only once the file that names the stores is on disk
                from ..unified import genstore

                genstore.prune(genstore.folder_for(p), keep)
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
            data = json.loads(retry_sharing(p.read_text, "utf-8"))
        except OSError as e:
            raise CommandError(f"could not read {p}: {e.strerror or e}") from None
        except (ValueError, RecursionError) as e:  # bad UTF-8, bad JSON, absurd nesting
            raise CommandError(f"{p.name} is not a valid scene file: {str(e)[:200]}") from None
        notes: list[str] = []
        comp = None
        if isinstance(data, dict) and data.get("compose"):  # a layer: compose its arcs into one flat scene
            data, comp = self._compose_file(data, p, notes)
        scene = _check(scene_from_data, data, notes)
        gens = self._load_bricks(scene, p, comp.store_folders if comp else None)
        self._adopt(scene)
        self._checkpoint(f"load {p.name}")
        self.scene = scene
        self.scene_path = p
        self._forget_comps()
        if comp is not None:
            self._remember_comp(scene.compose, comp)
        self._gens.update(gens)
        self._invalidate()
        out = self.describe_scene()
        if comp is not None:
            out["layers"] = list(comp.layers)
        out["upgraded"] = notes  # format migrations run on this file ([] when it was already current)
        g = G.Graph(scene.graph) if scene.graph else None
        out["outdated_nodes"] = [k for k, n in g.nodes.items()
                                 if n.get("version", 1) < G.NODE_TYPES[n["type"]].version] if g else []
        if self._report.get("broken"):  # saved with a node that does not cook: it opens red, with the reason
            out["broken"] = dict(self._report["broken"])
        return out

    def _compose_file(self, data: dict, p: Path, notes: list) -> tuple[dict, Any]:
        """A layer file's data composed with its sublayers and references: the flat scene dict the app works on
        (its ``compose`` block with absolute paths, marked flat) and the composition."""
        from ..scene import compose as C
        from ..scene import fileformat

        try:
            data, done = fileformat.migrate(data)
            notes.extend(done)
            comp = C.compose(data, p)
            block = C.absolute_block(data["compose"], p.parent)
        except C.ComposeError as e:
            raise CommandError(f"{p.name}: {e}") from None
        except ValueError as e:
            raise CommandError(f"{p.name}: {e}") from None
        block.pop("orphans", None)
        if comp.orphans:
            block["orphans"] = comp.orphans
        flat = {k: v for k, v in data.items() if k not in C.COMPOSED and k != "compose"}
        return {**flat, **comp.flat, "compose": block}, comp

    def _scene_held(self, d: dict) -> dict:
        """The parts of scene dict ``d`` its graph does not make (garments, straps, modeled breakables, their
        coupling rules...): written whole into a layer file, since they do not compose (docs/COMPOSITION.md)."""
        from ..scene import compose as C

        blank = Scene(settings=self.scene.settings, graph=self.scene.graph)
        try:
            G.Graph(self.scene.graph).cook(self._cook_cache, fps=self.scene.settings.fps, disk=_node_disk()).apply(blank)
        except Exception:  # noqa: BLE001 - a graph that does not cook now: keep every part, nothing is lost
            return {k: v for k, v in d.items() if k not in C.COMPOSED and k not in ("compose", "graph")}
        made = blank.to_dict()
        out = {}
        for k, v in d.items():
            if k in C.COMPOSED or k == "compose" or v == made.get(k):
                continue
            if isinstance(v, list) and isinstance(made.get(k), list):
                v = [x for x in v if x not in made[k]]
                if not v:
                    continue
            out[k] = v
        return out

    def _save_layer(self, p: Path) -> None:
        """Write a composed scene as a layer: only its own opinions over its arcs, paths relative to ``p``."""
        from .. import __version__
        from ..scene import compose as C
        from ..scene import fileformat
        from ..scene.scene import atomic_write_text

        d = self.scene.to_dict()
        try:
            comp = self._composition()
        except CommandError:  # a layer can't be read now: save everything, so no work is lost
            comp = None
        if comp is None:
            own = {**{k: d[k] for k in C.COMPOSED}, "compose": {**C.relative_block(d["compose"], p.parent),
                                                                "flat": True}}
        else:
            own = C.sparse(d, comp, p)
        own.update(self._scene_held(d))  # cloth, modeled breakables and their coupling live in the scene itself
        text = json.dumps({"format": fileformat.header(__version__), **own}, indent=2, ensure_ascii=False,
                          allow_nan=False)
        atomic_write_text(p, text)

    def _save_bricks(self, path: Path) -> set | None:
        """Write the brick stores the scene uses next to ``path`` (only chunks not there yet). Returns the stores
        to keep there once the file is written (this file's and its kept older versions'), None to prune
        nothing."""
        from ..unified import genstore

        folder = genstore.folder_for(path)
        refs = _store_refs(self.scene.bricks, self.scene.graph)
        if not refs and not folder.exists():
            return None
        keep = set()
        try:
            comp = self._composition() if self.scene.compose else None
        except CommandError:  # a layer can't be read now: keep every store beside this file
            comp = None
        held = {h for h, f in comp.store_folders.items() if f != folder} if comp else set()
        for h, who, required in refs:
            if h in held:
                continue  # a weaker layer or a reference holds this store beside its own file
            g = self._gens.get(h)
            if g is None:
                if required:
                    raise CommandError(f"{who}: its store is not loaded")
                continue  # a sculpt layer whose bricks are gone replays its strokes when opened
            if h not in keep:
                genstore.save(g, folder)
                keep.add(h)
        for name in os.listdir(path.parent):  # older versions of this file (scene.orrun1...) share the folder
            if name.startswith(path.name) and name[len(path.name):].isdigit():
                try:
                    old = json.loads((path.parent / name).read_text("utf-8"))
                    keep.update(h for h, _w, _r in _store_refs(old["bricks"], old.get("graph")))
                except (OSError, ValueError, AttributeError, TypeError, KeyError):
                    return None  # an unreadable older version: prune nothing
        return keep

    def _load_bricks(self, scene: Scene, path: Path, layers: dict | None = None) -> dict:
        """The brick stores ``scene`` uses, opened from beside ``path`` (refused with the reason when one is
        missing or damaged); the caller makes them live with the scene."""
        from ..unified import genstore
        from ..unified.gen import remember

        out = {}
        for h, who, required in _store_refs(scene.bricks, scene.graph):
            if h in out:
                continue
            if h in self._gens:
                out[h] = self._gens[h]
                continue
            folder = genstore.folder_for(path)
            if layers and h in layers and not (folder / f"{h.split(':', 1)[1]}.json").exists():
                folder = layers[h]  # a store a weaker layer or a reference holds, beside that file
            base = path.name.rstrip("0123456789")
            if not folder.exists() and base != path.name:  # an older version (scene.orrun1) uses scene.orrun's
                folder = genstore.folder_for(path.with_name(base))
            try:
                out[h] = genstore.load(folder, h)
            except ValueError as e:
                if required:
                    raise CommandError(f"{who}: {e}") from None
                continue  # a sculpt layer replays its strokes instead
            remember(out[h])
        return out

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
                ckpt = (self.recorder.path is not None and time.monotonic() - self._checkpointed_at > CHECKPOINT_SECONDS
                        and not sim_checkpoint.supports(sim))
                self.recorder.record(sim, checkpoint=ckpt)
                if ckpt:
                    self._checkpointed_at = time.monotonic()
            progress.report(_ + 1, frames, f"frame {sim.frame}")
            if self.autosave_path is not None and time.monotonic() - self._autosaved_at > self.autosave_seconds:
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
        out = {"built": True, **self.sim.stats()}
        if self.recorder is not None and self.recorder.error:
            out["recording_error"] = self.recorder.error
        return out

    # -- caches --------------------------------------------------------------------
    @_guarded(mutates=False)
    def start_recording(self, path: str = "") -> dict:
        """Record every following frame so it can be exported with export_cache.

        With ``path`` (or, when autosave is on, next to the autosave as ``<autosave>.orc``) frames stream to a
        crash-safe frame cache file as they cook, so a long recording does not have to fit in RAM and a crash
        keeps every frame already cooked; without either, frames are kept in memory."""
        p = _path(path) if path else (self.autosave_path.with_suffix(".orc") if self.autosave_path else None)
        if self.recorder is not None:
            self.recorder.close()
        try:
            self.recorder = CacheRecorder(p)
        except OSError as e:
            raise CommandError(f"could not record to {p}: {e.strerror or e}") from None
        if self.sim:
            self.recorder.record(self.sim)
        return {"recording": True, **({"path": str(p)} if p else {})}

    @_guarded(mutates=False)
    def bake(self, end: int, path: str = "", fresh: bool = False, memory_limit_gb: float = 0.0) -> dict:
        """Simulate to frame ``end`` in a separate process, writing every frame to a crash-safe frame cache.

        A solver crash or running out of memory stops only the bake, never the app: the cache keeps every
        frame and checkpoint written so far, and baking again carries on from the last checkpoint (``fresh``
        starts over). The bake process stops itself, after a checkpoint, before RAM or GPU memory runs out, or
        when it uses more than ``memory_limit_gb``. Afterwards export_cache writes the baked frames.
        Returns status "done", "stopped" (memory, with the reason), "failed" (the sim refused, with the error),
        "cancelled" (cancel_bake) or "crashed" (the process died), plus the frames in the cache."""
        _check(V.check_int, end, "end", 1, V.MAX_STEP_FRAMES)
        if not self.scene.object_names():
            raise CommandError("scene is empty")
        p = _path(path) if path else (self.autosave_path.with_suffix(".orc") if self.autosave_path else
                                      Path(tempfile.gettempdir()) / "orrunfx-bakes" / f"bake-{os.getpid()}-{id(self):x}.orc")
        # With autosave on (the app) the bake sits beside this session's recovery file, so it resumes after a crash.
        # Only with autosave off (tests, ORRUNFX_AUTOSAVE=0) is it a temp file, and that one is this engine's own:
        # two windows or test workers sharing one bake.orc collided (WinError 32, ui-stress, issue 259).
        p.parent.mkdir(parents=True, exist_ok=True)
        if self.recorder is not None and self.recorder.path == p:
            self.recorder.close()  # the bake process writes this file now
        scene_file = p.with_suffix(".scene.json")
        gas_dir = _gas_dir(p)
        if fresh or not p.exists() or not _same_scene(scene_file, self.scene):
            p.unlink(missing_ok=True)  # another scene's frames must not be continued
            shutil.rmtree(gas_dir, ignore_errors=True)  # nor its smoke
        self.scene.save(scene_file)
        cmd = [sys.executable, *(["--simworker"] if getattr(sys, "frozen", False) else ["-m", "orrunfx.core.simworker"]),
               "--scene", str(scene_file), "--cache", str(p), "--end", str(end)]
        if self.scene.gas_domains:  # the cache holds no gas: the bake writes each frame's VDB beside it
            gas_dir.mkdir(parents=True, exist_ok=True)
            cmd += ["--gas-dir", str(gas_dir)]
        if memory_limit_gb:
            cmd += ["--rss-limit", str(int(memory_limit_gb * (1 << 30)))]
        last: dict = {}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_worker_env())
        self._bake_proc, self._bake_cancelled = proc, False
        err_tail: list[str] = []
        threading.Thread(target=lambda: err_tail.extend(proc.stderr), daemon=True).start()
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            last = msg
            if "frame" in msg and "end" in msg:
                progress.report(msg["frame"], msg["end"], f"baking frame {msg['frame']}")
        code = proc.wait()
        self._bake_proc = None
        self.recorder = CacheRecorder(p, resume=True) if p.exists() else None
        self._resume_recording = self.recorder is not None
        self._invalidate()  # the next step in this process carries on from the baked cache's checkpoint
        frames = len(self.recorder.frames) if self.recorder else 0
        ckpt = self.recorder.last_checkpoint() if self.recorder else None
        out = {"path": str(p), "frames": frames, "checkpoint": ckpt[0] if ckpt else None,
               "gas_frames": len(self._baked_gas_frames())}
        if code == 0 and "done" in last:
            return {"status": "done", **out}
        if self._bake_cancelled:
            return {"status": "cancelled", **out}
        if "stopped" in last:
            return {"status": "stopped", "reason": last["stopped"], **out}
        if "error" in last:
            return {"status": "failed", "error": last["error"], **out}
        tail = "".join(err_tail[-20:]).strip()
        return {"status": "crashed", "exit_code": code, "log": tail[-2000:], **out}

    _bake_proc: subprocess.Popen | None = None
    _bake_cancelled = False

    def _baked_gas_frames(self) -> dict[int, Path]:
        """Frame -> VDB file the last bake wrote beside the scene's cache (empty without a bake or smoke)."""
        rec = self.recorder
        d = _gas_dir(Path(rec.path)) if rec is not None and getattr(rec, "path", None) else None
        if d is None or not d.is_dir() or not _same_scene(Path(rec.path).with_suffix(".scene.json"), self.scene):
            return {}  # an edited scene's old smoke would not match the domain written into pyro.json
        out = {}
        for f in d.glob("gas_*.vdb"):
            try:
                out[int(f.stem[4:])] = f
            except ValueError:
                continue
        return dict(sorted(out.items()))

    @_guarded(mutates=False)
    def export_baked_gas(self, folder: str, start: int = 1, end: int = 0, every: int = 1) -> dict:
        """Copy the baked smoke and fire frames ``start``..``end`` (0 = the last baked; every ``every``-th) into
        ``folder`` as ``gas_####.vdb`` plus ``pyro.json``, the input for ``orrunfx-blender``. Reads what ``bake``
        wrote, so this process's own sim never steps (unlike export_gas_sequence). Bake a scene with gas first."""
        import json

        _check(V.check_int, start, "start", 0, 10**6)
        _check(V.check_int, end, "end", 0, 10**6)
        _check(V.check_int, every, "every", 1, 10**4)
        if not self.scene.gas_domains:
            raise CommandError("the scene has no gas domain")
        baked = self._baked_gas_frames()
        if not baked:
            raise CommandError("no baked smoke or fire: bake first")
        last = max(baked)
        end = min(end or last, last)
        start = max(start, min(baked))
        if end < start:
            raise CommandError(f"no baked frames between {start} and {end} (baked: {min(baked)} to {last})")
        picked = [f for f in baked if start <= f <= end and ((f - start) % every == 0 or f == end)]
        if not picked:
            raise CommandError(f"no baked frames between {start} and {end}: bake again")
        out = _path(folder)
        files = []
        try:
            out.mkdir(parents=True, exist_ok=True)
            for f in picked:
                dst = out / f"gas_{f:04d}.vdb"
                tmp = dst.with_name(dst.name + ".part")
                shutil.copyfile(baked[f], tmp)
                tmp.replace(dst)
                files.append({"frame": f, "file": dst.name})
            d = self.scene.gas_domains[0]
            manifest = {"format": "orrunfx-pyro-1", "domain": d.name, "lo": list(d.lo), "hi": list(d.hi),
                        "voxel_size": d.voxel_size, "ambient": d.ambient, "look": d.look,
                        "fps": self.scene.settings.fps,
                        "burns": _burns(baked[picked[-1]]), "frames": files}
            (out / "pyro.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        except OSError as e:
            raise CommandError(f"could not write to {out}: {e.strerror or e}") from None
        return {"folder": str(out), "manifest": "pyro.json", "frames": [x["frame"] for x in files],
                "bytes": sum((out / x["file"]).stat().st_size for x in files)}

    def cancel_bake(self) -> bool:
        """Stop a running bake now (safe from any thread). The cache keeps every frame and checkpoint written so
        far, so baking again carries on from there. False when no bake is running."""
        proc = self._bake_proc
        if proc is None or proc.poll() is not None:
            return False
        self._bake_cancelled = True
        proc.kill()
        return True

    @_guarded(mutates=False)
    def export_cache(self, path: str, hero: bool = False) -> dict:
        """Write recorded frames as USD (.usda text; .usdc or .usd binary, smaller and faster): rigid bodies as xforms, fluid as points, each character's
        simulated skin as an animated mesh (or points for a meshless skin sheet), cloth as meshes with its
        stitches and fasteners. ``hero`` adds each garment's thick shell (rolled hems, seam ridges, pattern
        UVs) and its fabric surfels, for close-up renders (bigger files)."""
        if not self.recorder or not self.recorder.frames:
            raise CommandError("nothing recorded; call start_recording before step")
        p = _path(path)
        try:
            return self.recorder.write_usda(p, self.scene, hero=bool(hero))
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
        path, self.autosave_path = self.autosave_path, None
        self.flush_autosave()  # a write still queued must not bring the file back after the delete
        if path and delete:
            path.unlink(missing_ok=True)
            from ..unified import genstore

            shutil.rmtree(genstore.folder_for(path), ignore_errors=True)

    @classmethod
    def recover(cls, path: str | Path) -> Engine:
        """An engine holding the scene from an autosave file; ``recovered_frame`` is the frame it had cooked to."""
        p = Path(path)
        try:
            data = json.loads(retry_sharing(p.read_text, "utf-8"))
        except (OSError, ValueError, RecursionError) as e:
            raise CommandError(f"cannot read the autosave {p}: {e}") from None
        if not isinstance(data, dict) or data.get("orrunfx_autosave") != 1:
            raise CommandError(f"{p.name} is not an orrun-fx autosave")
        scene = _check(scene_from_data, data.get("scene"))
        engine = cls(scene)
        engine._gens.update(engine._load_bricks(scene, p))
        frame = data.get("frame")
        engine.recovered_frame = frame if isinstance(frame, int) and not isinstance(frame, bool) and frame >= 0 else 0
        orc = p.with_suffix(".orc")
        if orc.exists():  # the frames recorded before the crash: export_cache works, and recording goes on
            try:
                engine.recorder = CacheRecorder(orc, resume=True)
                engine._resume_recording = True
            except (OSError, ValueError):
                engine.recorder = None
        engine.enable_autosave(p)
        return engine

    def _resume_from_checkpoint(self) -> bool:
        try:
            last = self.recorder.last_checkpoint()
            if last is None:
                return False
            frame, arrays, scalars = last
            sim_checkpoint.resume(self.sim, arrays, scalars)
        except (sim_checkpoint.CheckpointError, OSError, ValueError, KeyError):
            # a checkpoint from another scene or version: start the sim over (the recorded frames stay)
            self._invalidate()
            self.sim = Simulation(self.scene, preview=self.preview and not self._resume_recording)
            return False
        self.resumed_from = frame
        return True

    def _after_change(self) -> None:
        self.changes += 1  # what the app's play process checks before reusing a built sim (app/worker.py)
        if self.autosave_path is not None:
            self._write_autosave()

    def _write_autosave(self) -> None:
        from .. import __version__
        from ..scene import fileformat

        # the scene carries its format header like a saved file, so recovering it never re-runs migrations
        # meant for older files (a headerless scene reads as format 0)
        doc = {"orrunfx_autosave": 1, "saved_at": time.time(), "frame": self.frame_now(),
               "scene": {"format": fileformat.header(__version__), **self.scene.to_dict()}}
        gens = _scene_gens(self.scene, self._gens)
        if gens or self._autosave_had_bricks:  # brick stores go beside the recovery file, on the writer thread
            doc[_GENS_KEY] = gens
            self._autosave_had_bricks = bool(gens)
        self._autosaved_at = time.monotonic()
        path = self.autosave_path
        if path is None:
            return
        w = self._autosave_writer
        if self._autosave_bytes <= AUTOSAVE_SYNC_BYTES and (w is None or w.idle()) and _GENS_KEY not in doc:
            self._write_autosave_doc(path, doc)  # never under a copy still queued on the thread
            return
        if w is None:
            w = self._autosave_writer = _LatestWriter(self._write_autosave_doc)
        w.put(path, doc)

    def _write_autosave_doc(self, path: Path, doc: dict) -> None:
        from ..scene.scene import atomic_write_text
        from ..unified import genstore

        gens = doc.pop(_GENS_KEY, None)
        folder = genstore.folder_for(path)
        try:
            for g in gens or ():
                genstore.save(g, folder)
        except OSError:
            return  # a full disk must not stop the user working; the previous autosave stays intact
        text = json.dumps(doc, separators=(",", ":"), allow_nan=False)
        self._autosave_bytes = len(text)
        try:
            atomic_write_text(path, text)
            if gens is not None:  # the stores the previous recovery file used, once the new one is on disk
                genstore.prune(folder, {g.hash() for g in gens})
        except OSError:
            pass  # a full disk must not stop the user working; the previous autosave stays intact

    def flush_autosave(self, timeout: float = 30.0) -> bool:
        """Wait until the newest recovery copy is on disk (it may be on the autosave thread). False on timeout."""
        w = self._autosave_writer
        return w is None or w.flush(timeout)

    _autosave_bytes = 0  # the size of the last recovery copy
    _autosave_writer: _LatestWriter | None = None

    # -- helpers -----------------------------------------------------------------
    def _find(self, name: str):
        try:
            return self.scene.find(name)
        except KeyError as e:
            raise CommandError(str(e)) from None

    def _invalidate(self) -> None:
        close = getattr(self.sim, "close", None)
        if close is not None:
            close()
        self.sim = None

    def _ensure_sim(self) -> Simulation:
        if self.sim is None:
            if not self.scene.object_names():
                raise CommandError("scene is empty")
            try:
                self.sim = Simulation(self.scene, preview=self.preview and not self._resume_recording)
            except (ValueError, TypeError, NotImplementedError) as e:  # solver refused this scene
                raise CommandError(f"cannot build the simulation: {e}") from None
            if self.recorder:
                resumed = False
                if self._resume_recording:  # a recovered cache keeps its frames; carry on from its last checkpoint
                    resumed = self._resume_from_checkpoint()
                else:
                    self.recorder.clear()
                self._resume_recording = False
                if not resumed:
                    self.recorder.record(self.sim)
        return self.sim


def _with_graph(scene: Scene, graph: dict) -> Scene:
    """A new scene with ``graph``, sharing the old scene's objects instead of copying them, so a graph edit does
    not cost what the scene holds. Lists and dicts are new, so adding to one leaves the old scene as it was; an
    object a later command changes in place (set_param on a garment) changes in both, as it always did for the
    live scene the UI draws. Undo never sees that: its steps are frozen (_freeze)."""
    new = copy.copy(scene)
    for f in fields(new):
        v = getattr(new, f.name)
        if type(v) is list:
            setattr(new, f.name, list(v))
        elif type(v) is dict:
            setattr(new, f.name, dict(v))
    new.graph = graph
    return new


def _same(a: Any, b: Any) -> bool:
    """``a`` and ``b`` hold the same data (as to_dict would write it). Shared objects are skipped by identity, so
    comparing two versions of a big scene costs what changed between them."""
    if a is b:
        return True
    if type(a) is list and type(b) is list:
        return len(a) == len(b) and all(x is y or _plain(x) == _plain(y) for x, y in zip(a, b, strict=True))
    return _plain(a) == _plain(b)


_GENS_KEY = "\x00gens"  # the brick generations an autosave document carries to its writer (never written as JSON)


def _sim_changed(a: Scene, b: Scene) -> bool:
    """Whether the simulation depends on anything that differs between scenes ``a`` and ``b`` (see _sim_part)."""
    keys = _SIM_KEYS + (("graph",) if a.field_colliders or b.field_colliders else ())
    return not all(_same(getattr(a, k), getattr(b, k)) for k in keys)


_SIM_KEYS = ("settings", "tank", "rigid_boxes", "breakables", "metal_sheets", "fluids", "coupling", "garments", "straps",
             "hardware", "animated_boxes", "mesh_colliders", "snaps", "attachments", "joints", "gas_domains",
             "gas_sources", "hair", "field_colliders", "mpm_domains", "mpm_bodies")  # fmt: skip


def _sim_part(d: dict) -> dict:
    """The part of a scene that the simulation depends on (not markers, layout or the graph's shape)."""
    keys = _SIM_KEYS
    if d.get("field_colliders"):
        keys += ("graph",)  # field colliders read their fields from the graph at every frame
    return {k: d.get(k) for k in keys}


def _gas_dir(cache: Path) -> Path:
    """Where a bake writes its smoke and fire VDBs: beside its frame cache (``shot.orc`` -> ``shot.gas/``)."""
    return cache.with_suffix(".gas")


def _burns(vdb: Path) -> bool:
    """Whether a gas VDB holds a flame grid (fire, not only smoke)."""
    from ..gas.vdb import read_vdb

    try:
        return "flame" in read_vdb(vdb)
    except Exception:  # noqa: BLE001 - only says how Blender shades it
        return False


class _LatestWriter:
    """Writes on its own thread; a newer item replaces one still waiting (the autosave thread, B17)."""

    def __init__(self, write):
        self.write = write
        self.cv = threading.Condition()
        self.item: tuple | None = None
        self.busy = False
        threading.Thread(target=self._run, name="orrunfx-autosave", daemon=True).start()

    def put(self, *item) -> None:
        with self.cv:
            self.item = item
            self.cv.notify_all()

    def idle(self) -> bool:
        with self.cv:
            return self.item is None and not self.busy

    def flush(self, timeout: float) -> bool:
        with self.cv:
            return self.cv.wait_for(lambda: self.item is None and not self.busy, timeout)

    def _run(self) -> None:
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.item is not None)
                item, self.item, self.busy = self.item or (), None, True
            try:
                self.write(*item)
            finally:
                with self.cv:
                    self.busy = False
                    self.cv.notify_all()


def _same_scene(path: Path, scene: Scene) -> bool:
    """True when the scene saved at path is this scene (so a bake into its cache may carry on)."""
    try:
        a, b = Scene.load(path).to_dict(), scene.to_dict()
        a.pop("render", None)  # final render settings never change the simulation
        b.pop("render", None)
        return a == b
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _worker_env() -> dict:
    """The bake process imports this same orrunfx, even when it runs from a source checkout."""
    src = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _path(path: Any) -> Path:
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise CommandError(f"path must be a file path, got {path!r}")
    return Path(path)


def scene_from_data(data: Any, notes: list | None = None) -> Scene:
    """Build a Scene from untrusted JSON data (a file, an agent), migrating an older scene format first
    (scene/fileformat.py). Raises ValueError with the reason; ``notes`` collects the migration steps."""
    from ..scene import fileformat

    if not isinstance(data, dict):
        raise ValueError("a scene file holds a JSON object")
    data, done = fileformat.migrate(data)
    if notes is not None:
        notes.extend(done)
    try:
        scene = Scene.from_dict(data)
    except (TypeError, KeyError, AttributeError, ValueError) as e:
        raise ValueError(f"not a valid scene: {e}") from None
    if scene.graph is not None and not isinstance(scene.graph, dict):
        raise ValueError("the node graph must be a JSON object")
    V.validate_scene(scene)
    return scene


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
        from ..cloth.hardware import check

        check(obj)
    elif isinstance(obj, MetalSheet):
        from ..solvers.metal_shell import check_sheet

        check_sheet(obj)
    elif isinstance(obj, MeshCollider):
        from ..solvers.cloth_zozo import body_frames

        body_frames(obj)  # reads the USD now, so a bad file or prim is reported here, not at build
    elif isinstance(obj, Character):
        from ..character import available

        if not available():
            raise ValueError("characters need the character core: pip install ./packages/splatchar")
        V.check_character(obj)
        from ..solvers.character import check_character

        check_character(obj)  # reads the package now, so a bad file or joint name is reported here


# Commands exposed to front ends and agents, in display order.
# the sound commands keep the same contract as every other command: refusals are CommandErrors and
# anything unexpected becomes an InternalError that names the command
for _name in (*SOUND_COMMANDS, *ACOUSTICS_COMMANDS, *FOLEY_COMMANDS, *VOICE_COMMANDS, *ASSEMBLY_COMMANDS, *CHAR_COMMANDS,
              *VISION_COMMANDS, *HEALTH_COMMANDS):
    setattr(Engine, _name, _guarded(mutates=False)(getattr(Engine, _name)))
# pattern edits change the scene: all-or-nothing, validated, one undo step each (the two reads only read)
for _name in PATTERN_COMMANDS:
    setattr(Engine, _name, _guarded(mutates=_name not in ("describe_pattern", "arrangement_points",
                                                   "list_stitch_styles", "list_fastener_styles"))(getattr(Engine, _name)))
for _name in NET_COMMANDS:  # subnets, assets in place, help cards (node networks N3)
    setattr(Engine, _name, _guarded(mutates=_name not in NET_READS)(getattr(Engine, _name)))
for _name in ZONE_COMMANDS:  # zones and Bake (node networks N4): each edit or bake is one undo step
    setattr(Engine, _name, _guarded(mutates=_name not in ZONE_READS)(getattr(Engine, _name)))
for _name in NETWORK_EDIT_COMMANDS:  # each network edit is one undo step; copying only reads
    setattr(Engine, _name, _guarded(mutates=_name not in NETWORK_READS)(getattr(Engine, _name)))
for _name in HAIR_COMMANDS:  # a stroke is one undo step, like any node edit
    setattr(Engine, _name, _guarded(mutates=True)(getattr(Engine, _name)))
for _name in FIELD_COMMANDS:  # each edit is one undo step; the list only reads
    setattr(Engine, _name, _guarded(mutates=_name not in FIELD_READS)(getattr(Engine, _name)))
for _name in EDIT_COMMANDS:  # Edit mode: each op or repair is one undo step; picks, selections and readouts only read
    setattr(Engine, _name, _guarded(mutates=_name not in EDIT_READS)(getattr(Engine, _name)))
for _name in SCULPT_COMMANDS:  # Sculpt mode: each stroke or layer change is one undo step
    setattr(Engine, _name, _guarded(mutates=_name not in SCULPT_READS)(getattr(Engine, _name)))
for _name in BRICK_COMMANDS:  # brick objects: each bake, edit or stroke is one undo step
    setattr(Engine, _name, _guarded(mutates=_name not in BRICK_READS)(getattr(Engine, _name)))
for _name in PAINT_COMMANDS:  # paint on bricks: each layer, mask or stroke is one undo step; the list only reads
    setattr(Engine, _name, _guarded(mutates=_name not in PAINT_READS)(getattr(Engine, _name)))
for _name in COMPOSE_COMMANDS:  # layers, references and brick frames: each change is one undo step
    setattr(Engine, _name, _guarded(mutates=_name not in COMPOSE_READS)(getattr(Engine, _name)))
for _name in RENDER_COMMANDS:  # render settings are one undo step; renders only read (they may step the sim)
    setattr(Engine, _name, _guarded(mutates=_name == "set_render_settings")(getattr(Engine, _name)))
for _name in SCRIPT_COMMANDS:  # code mode: a whole script is one undo step; searching the API only reads
    setattr(Engine, _name, _guarded(mutates=_name not in SCRIPT_READS)(getattr(Engine, _name)))
for _name in RIG_COMMANDS:  # Rig mode: each change is one undo step; snapping, reports and exports only read
    setattr(Engine, _name, _guarded(mutates=_name not in RIG_READS)(getattr(Engine, _name)))

COMMANDS = [
    "api_info", "new_scene", "list_presets", "describe_presets", "set_settings", "set_tank", "create_object", "delete_object",
    "get_object", "set_param", "translate_object", "get_param", "attach", "drag", "detach", "list_materials", "import_character", "plan_outfit",
    "dress", "set_coupling", "describe_scene", "save_scene",
    "load_scene", "build", "step", "reset", "get_scene_stats", "start_recording", "bake", "export_cache",
    "remove_coupling", "describe_node_types", "describe_graph", "graph_status", "profile_graph", "node_cache_info",
    "clear_node_cache", "create_node", "delete_node",
    "get_node", "set_node_param", "connect", "disconnect", "set_node_layout", "describe_geometry", "get_geometry",
    "set_keyframe", "delete_keyframe", "set_keyframes", "set_expression", "clear_animation", "get_animation",
    "evaluate_param", "sample_channel", "set_node_flag", "get_node_status", "get_handles", "move_handle", "upgrade_node",
    "create_asset", "explode_asset", "list_assets", "describe_asset", "install_asset", "save_asset",
    *NET_COMMANDS, *ZONE_COMMANDS,
    "undo", "redo", "get_history", "describe_params", "add_marker", "remove_marker", "list_markers",
    *PATTERN_COMMANDS, *HAIR_COMMANDS, *NETWORK_EDIT_COMMANDS,
    "list_pyro_presets", "create_pyro", "export_gas_vdb", "export_gas_sequence", "export_baked_gas",
    "add_joint", "remove_joint", "list_joints", "import_sim_ready", "field_to_physical", "field_to_hardware", "destruction_sound",
    *FIELD_COMMANDS, *EDIT_COMMANDS, *SCULPT_COMMANDS, *RIG_COMMANDS, *BRICK_COMMANDS, *PAINT_COMMANDS, *COMPOSE_COMMANDS,
    *SOUND_COMMANDS, *ACOUSTICS_COMMANDS, *FOLEY_COMMANDS, *VOICE_COMMANDS, *ASSEMBLY_COMMANDS, *CHAR_COMMANDS,
    *VISION_COMMANDS, *RENDER_COMMANDS, *HEALTH_COMMANDS, *SCRIPT_COMMANDS,
]  # fmt: skip
