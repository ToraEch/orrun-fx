# SPDX-License-Identifier: GPL-3.0-or-later
"""Hypothesis strategies and invariant checks shared by the fuzz and property tests."""

from __future__ import annotations

import inspect
import json
import math

from hypothesis import strategies as st

from orrunfx.core import params as P
from orrunfx.core import validate as V
from orrunfx.core.commands import COMMANDS, KINDS, PRESETS, Engine
from orrunfx.scene.scene import Scene

# -- values ---------------------------------------------------------------------------
nasty_floats = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.sampled_from([0.0, -0.0, 1e-308, 5e-324, 1e308, -1e308, math.inf, -math.inf, math.nan]),
)
nasty_ints = st.one_of(st.integers(), st.sampled_from([0, -1, 2**31, 2**63, -(2**63), 10**30]))
nasty_text = st.one_of(
    st.text(max_size=40),
    st.sampled_from(["", " ", "\x00", "../../etc/passwd", "a" * 5000, "名前", "💧", "con", "nul", "a\nb", '"', "{}"]),
)
scalars = st.one_of(st.none(), st.booleans(), nasty_ints, nasty_floats, nasty_text)
garbage = st.recursive(
    scalars,
    lambda kids: st.one_of(st.lists(kids, max_size=5), st.dictionaries(nasty_text, kids, max_size=4)),
    max_leaves=12,
)


def in_range(spec: P.ParamSpec) -> st.SearchStrategy:
    lo = spec.min if math.isfinite(spec.min) else -1e6
    hi = spec.max if math.isfinite(spec.max) else 1e6
    one = st.one_of(st.floats(lo, hi), st.floats(spec.soft_min, spec.soft_max), st.just(lo), st.just(hi))
    return st.lists(one, min_size=3, max_size=3) if spec.vector else one


def param_value(kind: str, name: str) -> st.SearchStrategy:
    """A value for one parameter: mostly plausible, sometimes extreme, sometimes garbage."""
    spec = P.spec(kind, name)
    near = garbage
    if spec is not None:
        near = in_range(spec)
        if spec.vector:
            near = st.one_of(near, st.lists(nasty_floats, min_size=0, max_size=4))
        else:
            near = st.one_of(near, nasty_floats, nasty_ints)
    return st.one_of(near, near, near, garbage)


def object_name(engine: Engine | None = None) -> st.SearchStrategy:
    names = engine.scene.object_names() if engine else []
    base = st.one_of(nasty_text, st.sampled_from(["crate", "water", "heavy", "light", "neutral", "block"]))
    return st.one_of(st.sampled_from(names), base) if names else base


def kind_params(kind: str) -> st.SearchStrategy:
    names = list(P.SPECS[kind])
    return st.fixed_dictionaries({}, optional={n: param_value(kind, n) for n in names})


# -- command calls ------------------------------------------------------------------------
# commands that write files, run Blender or download (fuzzed with real files elsewhere, or not at all:
# acoustics_fetch_steam_audio downloads 180 MB and acoustics_export_blend starts Blender)
# character commands read and write package files or run long benchmarks; the safe ones stay fuzzed
_CHAR_SAFE = ("char_skin", "char_joint_ranges", "char_flesh_settings", "char_list_commands")
FILE_COMMANDS = ("save_scene", "load_scene", "export_cache", "acoustics_fetch_steam_audio", "acoustics_export_blend",
                 "acoustics_bake", "acoustics_convolve",
                 *(c for c in COMMANDS if c.startswith("char_") and c not in _CHAR_SAFE))

# commands that build or run the simulation: fuzzed with garbage scenes they are slow, and the native solvers are
# fuzzed separately (test_fuzz_simulation), so the command fuzzers skip them until a sim exists
SIM_RUNNING = ("step", "build", "scene_image", "contact_sheet", "capture_view")


@st.composite
def command_call(draw, engine: Engine, allow_files: bool = False):
    """(command name, kwargs) with argument values chosen to break things."""
    choices = [c for c in COMMANDS if allow_files or c not in FILE_COMMANDS]
    name = draw(st.sampled_from(choices))
    sig = inspect.signature(getattr(engine, name))
    kw = {}
    for p in sig.parameters.values():
        if p.kind is p.VAR_KEYWORD:
            continue
        if p.default is not p.empty and draw(st.booleans()):
            continue  # use the default
        kw[p.name] = draw(_arg(engine, name, p.name, kw))
    if name == "create_object":
        kind = kw.get("kind")
        kw.update(draw(kind_params(kind)) if isinstance(kind, str) and kind in P.SPECS else draw(st.dictionaries(nasty_text, garbage, max_size=3)))
    elif name == "set_settings":
        kw.update(draw(st.fixed_dictionaries({}, optional={
            "fps": param_value("settings", "fps"), "gravity": param_value("settings", "gravity"),
            "seed": st.one_of(nasty_ints, garbage), "device": st.one_of(st.sampled_from([None, "cpu"]), garbage),
        })))  # fmt: skip
    elif name == "new_scene" and isinstance(kw.get("preset"), str) and kw["preset"] in PRESETS:
        kw.update(draw(st.fixed_dictionaries({}, optional={
            "spacing": st.one_of(st.floats(0.06, 0.2), nasty_floats, garbage), "seed": st.one_of(nasty_ints, garbage),
        })))  # fmt: skip
    return name, kw


def _arg(engine: Engine, cmd: str, arg: str, so_far: dict) -> st.SearchStrategy:
    if arg == "path" and cmd.endswith(("_image", "contact_sheet", "capture_view")):
        # pictures go to a temp file; a text path would write junk files where the tests run
        return st.one_of(st.none(), st.integers(), st.lists(st.none(), max_size=2))
    if arg == "name" and cmd != "add_marker":
        return object_name(engine)
    if arg == "kind":
        return st.one_of(st.sampled_from([*KINDS, "settings"]), garbage) if cmd == "describe_params" else st.one_of(
            st.sampled_from(list(KINDS)), garbage)
    if arg == "preset":
        return st.one_of(st.sampled_from(list(PRESETS)), st.none(), garbage)
    if arg == "param":
        return st.one_of(st.sampled_from(["position", "half_extents", "density", "velocity", "lo", "hi", "spacing",
                                          "viscosity", "name", "solver"]), garbage)
    if arg == "value":
        name = so_far.get("name")
        obj = engine.scene.find(name) if isinstance(name, str) and name in engine.scene.object_names() else None
        kind = next((k for k, c in KINDS.items() if isinstance(obj, c)), None)
        param = so_far.get("param")
        if kind and isinstance(param, str):
            return param_value(kind, param)
        return garbage
    if arg in ("lo", "hi"):
        return param_value("fluid_block", arg)
    if arg == "offset":
        return st.one_of(st.lists(st.floats(-0.5, 0.5), min_size=3, max_size=3), st.lists(nasty_floats, max_size=4), garbage)
    if arg in ("source", "target"):
        return st.one_of(st.sampled_from(["rigid", "fluid"]), garbage)
    if arg == "mode":
        return st.one_of(st.sampled_from(["one_way", "lagged", "strong"]), garbage)
    if arg == "frame":
        return st.one_of(st.integers(0, 500), nasty_ints, garbage)
    if arg == "frames":
        return st.one_of(st.integers(1, 2), nasty_ints, garbage)
    if arg == "positions":
        return st.one_of(st.dictionaries(st.sampled_from(["output", "solver:rigid", "obj:crate", "collider:tank"]),
                                         st.one_of(st.lists(st.floats(-1e4, 1e4), min_size=2, max_size=2), garbage),
                                         max_size=3), garbage)
    return garbage


# -- invariants ------------------------------------------------------------------------------
def assert_scene_valid(engine: Engine) -> None:
    """What must hold after any sequence of commands, successful or refused."""
    d = engine.scene.to_dict()
    text = json.dumps(d, allow_nan=False)  # no NaN/inf can ever reach a saved file
    back = Scene.from_dict(json.loads(text))
    assert json.dumps(back.to_dict()) == json.dumps(json.loads(text)), "save -> load is not identical"
    names = engine.scene.object_names()
    assert len(names) == len(set(names)), "duplicate object names"
    for kind, objs in (("rigid_box", engine.scene.rigid_boxes), ("fluid_block", engine.scene.fluids)):
        for o in objs:
            assert isinstance(o.name, str)
            for f, spec in P.SPECS[kind].items():
                spec.check(f, getattr(o, f))
            if kind == "fluid_block":
                assert all(a < b for a, b in zip(o.lo, o.hi, strict=True))
    s = engine.scene.settings
    P.SPECS["settings"]["fps"].check("fps", s.fps)
    P.SPECS["settings"]["gravity"].check("gravity", s.gravity)
    if engine.scene.tank is not None:
        assert all(a < b for a, b in zip(engine.scene.tank.lo, engine.scene.tank.hi, strict=True))
    for r in engine.scene.coupling:
        assert r["source"] in V.SOLVERS and r["target"] in V.SOLVERS and r["source"] != r["target"]
        assert r["mode"] in ("one_way", "lagged", "strong")
    g = engine.describe_graph()
    ids = [n["id"] for n in g["nodes"]]
    assert len(ids) == len(set(ids)), "duplicate node ids"
    for e in g["edges"]:
        assert e["from"] in ids and e["to"] in ids, f"dangling wire {e}"
