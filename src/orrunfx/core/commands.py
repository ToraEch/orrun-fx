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
import threading
import time
import zlib
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from ..audio.commands import (
    ACOUSTICS_COMMANDS,
    ASSEMBLY_COMMANDS,
    FOLEY_COMMANDS,
    VOICE_COMMANDS,
    AudioCommands,
)
from ..audio.modal.commands import SOUND_COMMANDS, SoundCommands
from ..character.commands import CHAR_COMMANDS, CharacterCommands
from ..scene import presets
from ..cloth import materials
from ..scene.scene import (
    AnimatedBox,
    Attachment,
    Breakable,
    Character,
    FluidBlock,
    Garment,
    Hardware,
    RigidBox,
    Scene,
    GasDomain,
    GasSource,
    Settings,
    Strap,
    Tank,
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
from . import nodegraph as G
from . import params as P
from . import progress
from . import validate as V
from .cache import CacheRecorder
from .simulation import Simulation
from .health import HEALTH_COMMANDS, HealthCommands
from .vision import VISION_COMMANDS, VisionCommands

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
}
GRAPH_SOLVER = {"rigid_box": "rigid", "fluid_block": "fluid", "gas_domain": "gas", "gas_source": "gas"}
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
            before = self._before = _freeze(self.scene)
            state = (self.scene, self.sim, self.recorder, list(self._undo), list(self._redo), self._report)
            try:
                result = method(self, *args, **kwargs)
                V.validate_scene(self.scene, self._valid)
                self._after_change()
                return result
            except Exception as e:
                scene, self.sim, self.recorder, self._undo, self._redo, self._report = state
                # the old scene object may have been changed in place: rebuild it from the snapshot
                self.scene = Scene.from_dict(_thaw(before))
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


def _check(fn, *args):
    """Run a validate.* check, turning its ValueError into CommandError."""
    try:
        return fn(*args)
    except ValueError as e:
        raise CommandError(str(e)) from None


def _freeze(scene: Scene) -> bytes:
    """Compact snapshot of a scene for the undo stack (a 10k-object scene is ~200 KB, not ~20 MB)."""
    # the C JSON encoder walks the dataclasses directly (vars), much faster than to_dict first
    return zlib.compress(json.dumps(scene, default=vars, separators=(",", ":"), allow_nan=False).encode(), 1)


def _thaw(snap: bytes) -> dict:
    return json.loads(zlib.decompress(snap))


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


class Engine(SoundCommands, AudioCommands, CharacterCommands, VisionCommands, HealthCommands):
    """Holds one scene and, once built, its running simulation.

    Every command that changes the scene is undoable: the engine keeps the
    scene as it was before each change (scenes are small plain data).
    """

    def __init__(self, scene: Scene | None = None):
        self.scene = scene or Scene()
        self._cook_cache: dict = {}
        self._report: dict = {"cooked": [], "reused": [], "warnings": [], "makers": {}}
        self._adopt(self.scene)
        self.sim: Simulation | None = None
        self.recorder: CacheRecorder | None = None
        self._undo: list[tuple[str, bytes]] = []  # (label, frozen scene before the change)
        self._redo: list[tuple[str, bytes]] = []
        self._before: bytes | None = None  # frozen scene at the start of the running command
        self._valid: set = set()  # objects already validated (see validate.validate_scene)
        self.autosave_path: Path | None = None
        self._autosaved_at = 0.0
        # who is changing the scene: "" for the artist, "Agent" while the app runs an agent's command, so
        # the shared undo history says which steps an agent made ("Agent: set density")
        self.actor = ""
        self._geo_cache: dict = {}  # cooks for inspecting nodes (spreadsheet, display flag), apart from the scene's
        self._geo_lock = threading.Lock()

    # -- undo -----------------------------------------------------------------------
    def _checkpoint(self, label: str) -> None:
        self._undo.append((f"{self.actor}: {label}" if self.actor else label,
                           self._before if self._before is not None else _freeze(self.scene)))
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()

    # -- the node graph ---------------------------------------------------------------
    def _adopt(self, scene: Scene) -> None:
        """Make a scene's graph its source of truth, building one for scenes that have none."""
        if scene.graph is None:
            scene.graph = G.graph_from_scene(scene)
        try:
            g = G.Graph(scene.graph)
            g.validate()
            cooked = g.cook(self._cook_cache, fps=scene.settings.fps)
        except (G.GraphError, KeyError, TypeError, AttributeError, ValueError) as e:
            raise CommandError(f"the scene's node graph does not cook: {e}") from None
        cooked.apply(scene)
        self._note(cooked)

    def _note(self, cooked: G.Cooked) -> None:
        self._report = {"cooked": cooked.cooked, "reused": cooked.reused, "warnings": cooked.warnings,
                        "makers": cooked.makers}

    def _edit(self, label: str, change, verify=None) -> Any:
        """Run ``change(graph)``, recook, and keep the edit as one undo step.

        If the edited graph cannot cook, nothing changes and the reason is raised. The simulation is
        kept when the cooked scene is the same as before (for example after moving a node).
        """
        before = self.scene.to_dict()
        g = G.Graph(before["graph"])  # to_dict made a fresh copy: the live scene stays untouched
        try:
            result = change(g)
            cooked = g.cook(self._cook_cache, fps=self.scene.settings.fps)
            if verify is not None:
                verify(cooked)
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        self._undo.append((f"{self.actor}: {label}" if self.actor else label,
                           self._before if self._before is not None else _freeze(self.scene)))
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        # Publish a new scene object instead of changing the old one in place: the UI thread may be
        # drawing the old one right now, and must never see it half changed.
        scene = Scene.from_dict({**before, "graph": g.data})
        cooked.apply(scene)
        self.scene = scene
        self._note(cooked)
        if _sim_part(scene.to_dict()) != _sim_part(before):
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
        data = _thaw(snap)
        changed = _sim_part(data) != _sim_part(_thaw(_freeze(self.scene)))  # view-only edits keep the sim
        self.scene = Scene.from_dict(data)
        self._adopt(self.scene)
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
                                             *cooked.gas_domains, *cooked.gas_sources)]:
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
        kind = next(k for k, cls in KINDS.items() if isinstance(obj, cls))
        return {"kind": kind, **{k: _listify(v) for k, v in asdict(obj).items()}}

    @_guarded(mutates=True)
    def set_param(self, name: str, param: str, value: Any) -> dict:
        obj = self._find(name)
        kind = next(k for k, cls in KINDS.items() if isinstance(obj, cls))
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
        kind = next(k for k, cls in KINDS.items() if isinstance(obj, cls))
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
    def export_gas_sequence(self, folder: str, end: int, every: int = 1) -> dict:
        """Step on to frame ``end`` and write every ``every``-th frame as ``gas_####.vdb`` in ``folder``, plus
        ``pyro.json`` (domain box, air temperature, fps, the files): the input for ``orrunfx-blender`` (pass the
        folder), which shades it with flame and soot in Cycles. Starts from the current frame."""
        import json

        _check(V.check_int, end, "end", 1, 10**6)
        _check(V.check_int, every, "every", 1, 10**4)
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
                if sim.frame % every == 0 or sim.frame == end:
                    p = sim.solvers["gas"].write_vdb(out / f"gas_{sim.frame:04d}.vdb")
                    files.append({"frame": sim.frame, "file": p.name})
            d = self.scene.gas_domains[0]
            manifest = {"format": "orrunfx-pyro-1", "domain": d.name, "lo": list(d.lo), "hi": list(d.hi),
                        "voxel_size": d.voxel_size, "ambient": d.ambient, "fps": self.scene.settings.fps,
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
        return {k: list(self._report[k]) for k in ("cooked", "reused", "warnings")}

    @_guarded(mutates=True)
    def create_node(self, type: str, name: str | None = None, params: dict | None = None,
                    pos: list[float] | None = None) -> dict:
        """Add a node (see describe_node_types). name is its id, and the name of the object a source node makes.
        It does nothing until it is wired towards the Output with connect."""
        node = self._edit(f"add {name or type}", lambda g: g.add_node(type, name, params, pos))
        return self.get_node(node)

    @_guarded(mutates=True)
    def delete_node(self, name: str) -> dict:
        """Delete a node and its wires."""
        self._edit(f"delete {name}", lambda g: g.remove_node(name))
        return {"deleted": name}

    @_guarded(mutates=False)
    def get_node(self, name: str) -> dict:
        for n in G.Graph(self.scene.graph).describe()["nodes"]:
            if n["id"] == name:
                return n
        raise CommandError(f"no node {name!r}; nodes are {sorted(self.scene.graph['nodes'])}")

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
        or cached (its result was reused), and its display, bypass and template flags."""
        _check(V.check_number, frame, "frame", -1e6, 1e6)
        return self.node_status(frame)

    def node_status(self, frame: float = 0.0) -> dict:
        """get_node_status without the command wrapper: safe to call from the UI thread."""
        graph = self.scene.graph
        g = G.Graph(graph)
        with self._geo_lock:
            if len(self._geo_cache) > max(256, 4 * len(graph["nodes"])):
                self._geo_cache.clear()
            st = g.status(self._geo_cache, frame, self.scene.settings.fps)
        cooked = set(self._report["cooked"])
        out = {}
        for k, n in graph["nodes"].items():
            s = st.get(k, {})
            ok = not s.get("error") and not s.get("upstream_error")
            out[k] = {**s, "cooked": k in cooked, "cached": ok and k not in cooked,
                      "display": graph.get("display") == k,
                      "bypass": bool(n.get("flags", {}).get("bypass")),
                      "template": bool(n.get("flags", {}).get("template"))}
        return {"nodes": out, "display": graph.get("display") if graph.get("display") in graph["nodes"] else None}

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

    # -- geometry (attributes, groups, spreadsheet) ------------------------------------------------
    def geometry(self, node: str, output: str | None = None, frame: float = 0.0):
        """The Geometry a node outputs (objects wires are shown as points with attributes). For the UI and
        scripts; agents use get_geometry. Safe to call from another thread than the command worker."""
        from .geo_nodes import bundle_to_geometry
        from .geometry import Geometry

        graph = self.scene.graph  # one consistent snapshot: edits publish a new scene object
        if node not in graph["nodes"]:
            raise CommandError(f"no node {node!r}; nodes are {sorted(graph['nodes'])}")
        g = G.Graph(graph)
        t = g.type_of(node)
        outs = [s for s in t.outputs if s.type in ("geometry", "objects")]
        if output is not None:
            outs = [s for s in outs if s.name == output]
        if not outs:
            raise CommandError(f"node {node!r} ({t.label}) outputs no geometry or objects"
                               + (f" on {output!r}" if output else ""))
        with self._geo_lock:
            if len(self._geo_cache) > max(256, 4 * len(graph["nodes"])):
                self._geo_cache.clear()
            try:
                value = g.evaluate(node, self._geo_cache, frame, self.scene.settings.fps)[outs[0].name]
            except G.GraphError as e:
                raise CommandError(str(e)) from None
        if isinstance(value, Geometry):
            return value
        return bundle_to_geometry(value)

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
        """Place nodes in the node editor: {node id: [x, y]}. Layout only; the simulation is kept."""
        if not isinstance(positions, dict):
            raise CommandError("positions is {node id: [x, y]}")
        nodes = self.scene.graph["nodes"]
        for k, v in positions.items():
            if k not in nodes:
                raise CommandError(f"no node {k!r}; nodes are {sorted(nodes)}")
            _check(V.check_vec, v, "a node position [x, y]", 2)

        def change(g: G.Graph):
            for k, v in positions.items():
                g.nodes[k]["pos"] = [float(v[0]), float(v[1])]

        self._edit("move nodes", change)
        return {k: list(n["pos"]) for k, n in self.scene.graph["nodes"].items()}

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
            data = json.loads(retry_sharing(p.read_text, "utf-8"))
        except OSError as e:
            raise CommandError(f"could not read {p}: {e.strerror or e}") from None
        except (ValueError, RecursionError) as e:  # bad UTF-8, bad JSON, absurd nesting
            raise CommandError(f"{p.name} is not a valid scene file: {str(e)[:200]}") from None
        scene = _check(scene_from_data, data)
        self._adopt(scene)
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
            progress.report(_ + 1, frames, f"frame {sim.frame}")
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
        """Write recorded frames as USD (.usda): rigid bodies as xforms, fluid as points, each character's
        simulated skin as an animated mesh (or points for a meshless skin sheet)."""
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
            data = json.loads(retry_sharing(p.read_text, "utf-8"))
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
        close = getattr(self.sim, "close", None)
        if close is not None:
            close()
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


def _sim_part(d: dict) -> dict:
    """The part of a scene that the simulation depends on (not markers, layout or the graph's shape)."""
    keys = ("settings", "tank", "rigid_boxes", "breakables", "metal_sheets", "fluids", "coupling", "garments", "straps", "hardware", "animated_boxes",
            "mesh_colliders", "snaps", "attachments", "joints", "gas_domains", "gas_sources")  # fmt: skip
    return {k: d.get(k) for k in keys}


def _path(path: Any) -> Path:
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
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

COMMANDS = [
    "new_scene", "list_presets", "describe_presets", "set_settings", "set_tank", "create_object", "delete_object",
    "get_object", "set_param", "translate_object", "get_param", "attach", "detach", "list_materials", "import_character", "plan_outfit",
    "dress", "set_coupling", "describe_scene", "save_scene",
    "load_scene", "build", "step", "reset", "get_scene_stats", "start_recording", "export_cache",
    "remove_coupling", "describe_node_types", "describe_graph", "graph_status", "create_node", "delete_node",
    "get_node", "set_node_param", "connect", "disconnect", "set_node_layout", "describe_geometry", "get_geometry",
    "set_keyframe", "delete_keyframe", "set_keyframes", "set_expression", "clear_animation", "get_animation",
    "evaluate_param", "sample_channel", "set_node_flag", "get_node_status",
    "undo", "redo", "get_history", "describe_params", "add_marker", "remove_marker", "list_markers",
    "list_pyro_presets", "create_pyro", "export_gas_vdb", "export_gas_sequence",
    "add_joint", "remove_joint", "list_joints", "import_sim_ready", "destruction_sound",
    *SOUND_COMMANDS, *ACOUSTICS_COMMANDS, *FOLEY_COMMANDS, *VOICE_COMMANDS, *ASSEMBLY_COMMANDS, *CHAR_COMMANDS,
    *VISION_COMMANDS, *HEALTH_COMMANDS,
]  # fmt: skip
