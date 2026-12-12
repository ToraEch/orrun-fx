# SPDX-License-Identifier: GPL-3.0-or-later
"""The procedural node graph.

A graph is plain data: nodes (a type, parameters, a position) and links
between named sockets. Cooking the graph gives the scene the solvers run:

    graph  --cook-->  scene (tank, objects, coupling)  --build-->  simulation

Design (see docs/NODE_GRAPH.md):

* **Node types are small Python functions** registered with ``@node``: a
  parameter schema, typed sockets and a pure ``cook(ctx, inputs, params)``.
  An agent adds a node by writing one function.
* **Data wires and relation wires.** Data wires carry values downstream and
  must not form cycles. Relation wires (coupling) tie two solvers together,
  may point both ways, and are read when the scene is assembled.
* **Cooking is pure and cached by content.** A node's key is a hash of its
  type, id, parameters and the keys of everything upstream, so an edit recooks
  only the nodes downstream of it, and the same graph always cooks to the
  same scene.
* **Objects are named by the node that makes them**, so caches, selections
  and agents can refer to them across recooks.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from ..scene.scene import Breakable, FluidBlock, GasDomain, GasSource, RigidBox, Scene, Tank
from . import animation as A
from . import params as P
from .geometry import GeometryError
from .params import ParamSpec

COUPLING_MODES = ("one_way", "lagged", "strong", "field")
# parameters added after graphs were first saved: a file without them gets the default
ADDED_PARAMS = {"rigid_box": ("sound_material",)}
SOLVER_KINDS = ("rigid", "fluid", "gas")


class GraphError(ValueError):
    """A graph edit or cook that cannot work; the message says which node and why."""


# ---------------------------------------------------------------------------------------------
# values on the wires
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Bundle:
    """What an ``objects`` wire carries: any mix of rigid bodies, fluids and colliders.

    Items are never changed in place; nodes build new ones with ``dataclasses.replace``.
    ``makers`` records which node made each object, so an error or a UI can point at it.
    """

    rigid_boxes: tuple[RigidBox, ...] = ()
    fluids: tuple[FluidBlock, ...] = ()
    tanks: tuple[Tank, ...] = ()
    makers: tuple[tuple[str, str], ...] = ()
    breakables: tuple[Breakable, ...] = ()  # solids that break (destruction); rigid solver
    gas_domains: tuple[GasDomain, ...] = ()
    gas_sources: tuple[GasSource, ...] = ()

    def objects(self) -> tuple:
        return (*self.rigid_boxes, *self.breakables, *self.fluids, *self.gas_domains, *self.gas_sources)

    def map(self, box: Callable | None = None, fluid: Callable | None = None, tank: Callable | None = None,
            breakable: Callable | None = None, domain: Callable | None = None,
            source: Callable | None = None) -> Bundle:
        return Bundle(
            tuple(box(b) for b in self.rigid_boxes) if box else self.rigid_boxes,
            tuple(fluid(f) for f in self.fluids) if fluid else self.fluids,
            tuple(tank(t) for t in self.tanks) if tank else self.tanks,
            self.makers,
            tuple(breakable(b) for b in self.breakables) if breakable else self.breakables,
            tuple(domain(d) for d in self.gas_domains) if domain else self.gas_domains,
            tuple(source(g) for g in self.gas_sources) if source else self.gas_sources,
        )

    @staticmethod
    def merge(bundles) -> Bundle:
        out = Bundle()
        for b in bundles:
            out = Bundle(out.rigid_boxes + b.rigid_boxes, out.fluids + b.fluids, out.tanks + b.tanks,
                         out.makers + b.makers, out.breakables + b.breakables, out.gas_domains + b.gas_domains,
                         out.gas_sources + b.gas_sources)
        return out


# ---------------------------------------------------------------------------------------------
# node types
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Socket:
    name: str
    type: str  # "objects" | "solver" | "coupling"
    multi: bool = False  # an input that takes any number of wires


RELATION_TYPES = {"coupling"}  # wires of these types tie nodes together instead of carrying data


@dataclass(frozen=True)
class NodeType:
    name: str
    label: str
    category: str  # "source" | "modify" | "geometry" | "attribute" | "solver" | "output"
    cls: str  # header colour class in the node editor
    inputs: tuple[Socket, ...]
    outputs: tuple[Socket, ...]
    params: dict[str, ParamSpec]
    defaults: dict[str, Any]
    cook: Callable
    help: str = ""
    makes: str | None = None  # "rigid_box" | "fluid_block": the node makes one object named after its id
    solver: str | None = None  # "rigid" | "fluid" for solver nodes

    def input(self, name: str) -> Socket:
        return _socket(self.inputs, name, self, "input")

    def output(self, name: str) -> Socket:
        return _socket(self.outputs, name, self, "output")

    def to_dict(self) -> dict:
        return {
            "name": self.name, "label": self.label, "category": self.category, "help": self.help,
            "inputs": [{"name": s.name, "type": s.type, "multi": s.multi} for s in self.inputs],
            "outputs": [{"name": s.name, "type": s.type} for s in self.outputs],
            "params": {k: {**s.to_dict(), "default": _plain(self.defaults[k])} for k, s in self.params.items()},
        }  # fmt: skip


def _socket(sockets, name, t, what) -> Socket:
    for s in sockets:
        if s.name == name:
            return s
    raise GraphError(f"{t.label} has no {what} {name!r}; it has {[s.name for s in sockets]}")


NODE_TYPES: dict[str, NodeType] = {}


@dataclass
class Ctx:
    """What a cook function may know besides its inputs and parameters."""

    node_id: str
    frame: float = 0.0
    fps: float = 24.0

    @property
    def time(self) -> float:
        return self.frame / self.fps


def node(name: str, label: str, category: str, cls: str, *, inputs=(), outputs=(), params=None, defaults=None,
         help: str = "", makes: str | None = None, solver: str | None = None):
    """Register a node type. The function is ``cook(ctx, inputs, params) -> {output name: value}``.

    ``inputs[name]`` is the upstream value, ``None`` when nothing is wired in, or a list for a multi input.
    """

    def register(fn):
        missing = set(params or {}) ^ set(defaults or {})
        if missing:
            raise ValueError(f"node {name}: params and defaults differ on {sorted(missing)}")
        NODE_TYPES[name] = NodeType(name, label, category, cls, tuple(inputs), tuple(outputs), dict(params or {}),
                                    dict(defaults or {}), fn, help or (fn.__doc__ or "").strip(), makes, solver)
        return fn

    return register


OBJ_IN = Socket("objects", "objects")
OBJ_OUT = Socket("objects", "objects")
_VEC = dict(unit="m", soft_min=-2.0, soft_max=2.0, step=0.01, vector=True)


def _need(inputs, name, ctx) -> Bundle:
    if inputs[name] is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    return inputs[name]


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _check_box(ctx, lo, hi) -> None:
    if any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise GraphError(f"node {ctx.node_id!r}: hi {list(hi)} must be above lo {list(lo)} on every axis")


# -- sources ---------------------------------------------------------------------------------
@node("rigid_box", "Rigid Box", "source", "geometry", outputs=[OBJ_OUT], makes="rigid_box",
      params=P.SPECS["rigid_box"],
      defaults={"position": (0.0, 0.0, 0.5), "half_extents": (0.06, 0.06, 0.06), "density": 800.0,
                "velocity": (0.0, 0.0, 0.0), "sound_material": "auto"})  # fmt: skip
def _rigid_box(ctx, inputs, p):
    """One rigid box, named after the node."""
    box = RigidBox(ctx.node_id, p["position"], p["half_extents"], p["density"], p["velocity"],
                   sound_material=p["sound_material"])
    return {"objects": Bundle(rigid_boxes=(box,), makers=((ctx.node_id, ctx.node_id),))}


@node("fluid_block", "Fluid Block", "source", "geometry", outputs=[OBJ_OUT], makes="fluid_block",
      params=P.SPECS["fluid_block"],
      defaults={"lo": (0.0, 0.0, 0.0), "hi": (0.5, 0.5, 0.3), "spacing": 0.04, "density": 1000.0,
                "viscosity": 0.01, "velocity": (0.0, 0.0, 0.0)})  # fmt: skip
def _fluid_block(ctx, inputs, p):
    """A box of fluid particles, named after the node."""
    _check_box(ctx, p["lo"], p["hi"])
    f = FluidBlock(ctx.node_id, p["lo"], p["hi"], p["spacing"], p["density"], p["viscosity"],
                   p.get("velocity", (0.0, 0.0, 0.0)))
    return {"objects": Bundle(fluids=(f,), makers=((ctx.node_id, ctx.node_id),))}


_BREAKABLE_DEFAULTS = {
    "position": (0.0, 0.0, 0.5), "half_extents": (0.5, 0.1, 0.5), "rotation": (0.0, 0.0, 0.0),
    "material": "concrete", "density": 0.0, "velocity": (0.0, 0.0, 0.0), "pieces": 40, "style": "auto", "seed": 0,
    "impact": (0.0, 0.0, 0.5), "impact_focus": 0.0, "grain": (0.0, 0.0, 0.0), "detail": 0.05, "strength": 1.0,
    "debris": 1.0, "dust": 1.0, "glue": "on", "anchored": "on", "sound_material": "auto",
}  # fmt: skip


def breakable_from_params(name: str, p: dict) -> Breakable:
    """A box-shaped Breakable from a node's parameters (see params.SPECS["breakable"])."""
    return Breakable(
        name, tuple(p["position"]), tuple(p["half_extents"]), tuple(p["rotation"]), p["material"],
        density=p["density"] or None, velocity=tuple(p["velocity"]), pieces=p["pieces"], style=p["style"],
        seed=p["seed"], impact=tuple(p["impact"]) if p["impact_focus"] > 0 else None,
        impact_focus=p["impact_focus"] if p["impact_focus"] > 0 else 1.0,
        grain=tuple(p["grain"]) if any(p["grain"]) else None, detail=p["detail"], strength=p["strength"],
        debris=p.get("debris", 1.0), dust=p.get("dust", 1.0), glue=p["glue"] == "on", anchored=p["anchored"] == "on",
        sound_material=p["sound_material"],
    )


def breakable_params(b: Breakable) -> dict:
    """The node parameters that make this (box-shaped) Breakable: the inverse of breakable_from_params."""
    return {
        "position": b.position, "half_extents": b.half_extents, "rotation": b.rotation, "material": b.material,
        "density": b.density or 0.0, "velocity": b.velocity, "pieces": b.pieces, "style": b.style, "seed": b.seed,
        "impact": b.impact if b.impact is not None else b.position,
        "impact_focus": b.impact_focus if b.impact is not None else 0.0,
        "grain": b.grain if b.grain is not None else (0.0, 0.0, 0.0), "detail": b.detail, "strength": b.strength,
        "debris": b.debris, "dust": b.dust, "glue": "on" if b.glue else "off",
        "anchored": "on" if b.anchored else "off",
        "sound_material": b.sound_material,
    }  # fmt: skip


@node("breakable", "Breakable", "source", "geometry", outputs=[OBJ_OUT], makes="breakable",
      params=P.SPECS["breakable"], defaults=_BREAKABLE_DEFAULTS)
def _breakable(ctx, inputs, p):
    """A solid that breaks: cut into pieces in its material's pattern, glued until forces break the glue."""
    from ..destruction.build import check

    b = breakable_from_params(ctx.node_id, p)
    try:
        check(b)
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return {"objects": Bundle(breakables=(b,), makers=((ctx.node_id, ctx.node_id),))}


@node("tank", "Tank", "source", "attribute", outputs=[OBJ_OUT],
      params={"lo": ParamSpec("Min corner", **_VEC, help="Lower corner of the tank"),
              "hi": ParamSpec("Max corner", **_VEC, help="Upper corner of the tank")},
      defaults={"lo": (0.0, 0.0, 0.0), "hi": (1.0, 1.0, 1.0)})  # fmt: skip
def _tank(ctx, inputs, p):
    """An open-top container: a static collider for every solver it reaches."""
    _check_box(ctx, p["lo"], p["hi"])
    return {"objects": Bundle(tanks=(Tank(p["lo"], p["hi"]),))}


# -- modifiers --------------------------------------------------------------------------------
@node("merge", "Merge", "modify", "attribute", inputs=[Socket("objects", "objects", multi=True)], outputs=[OBJ_OUT])
def _merge(ctx, inputs, p):
    """Join any number of object streams into one."""
    return {"objects": Bundle.merge(inputs["objects"])}


@node("transform", "Transform", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"translate": ParamSpec("Move", **_VEC, help="Offset added to every object"),
              "scale": ParamSpec("Scale", "", 0.01, 100.0, 0.1, 4.0, 0.01,
                                 help="Uniform scale about the world origin; sizes scale too")},
      defaults={"translate": (0.0, 0.0, 0.0), "scale": 1.0})  # fmt: skip
def _transform(ctx, inputs, p):
    """Move and scale everything on the wire."""
    t, s = p["translate"], p["scale"]

    def pt(v):
        return tuple(c * s + o for c, o in zip(v, t, strict=True))

    def size(v):
        return tuple(c * s for c in v)

    return {"objects": _need(inputs, "objects", ctx).map(
        box=lambda b: replace(b, position=pt(b.position), half_extents=size(b.half_extents)),
        fluid=lambda f: replace(f, lo=pt(f.lo), hi=pt(f.hi), spacing=f.spacing * s),
        tank=lambda k: replace(k, lo=pt(k.lo), hi=pt(k.hi)),
        breakable=lambda b: replace(b, position=pt(b.position), half_extents=size(b.half_extents),
                                    scale=b.scale * s, impact=None if b.impact is None else pt(b.impact)),
        domain=lambda d: replace(d, lo=pt(d.lo), hi=pt(d.hi), voxel_size=d.voxel_size * s,
                                 turbulence_size=d.turbulence_size * s),
        source=lambda g: replace(g, center=g.center if g.attach_to else pt(g.center), size=size(g.size),
                                 noise_size=g.noise_size * s),
    )}  # fmt: skip


@node("array", "Array", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"count": ParamSpec("Count", "", 1, 10000, 1, 20, 1, 0, integer=True, help="Copies, including the first"),
              "offset": ParamSpec("Offset", **_VEC, help="Step from each copy to the next")},
      defaults={"count": 3, "offset": (0.2, 0.0, 0.0)})  # fmt: skip
def _array(ctx, inputs, p):
    """Copies of every object in a row. The first keeps its name; copies are name.001, name.002, …"""
    src = _need(inputs, "objects", ctx)
    if src.tanks or src.gas_domains:
        raise GraphError(f"node {ctx.node_id!r}: a tank or gas domain cannot be copied; wire it around the Array")
    boxes, fluids, breakables, gas, makers = [], [], [], [], list(src.makers)
    used = {o.name for o in src.objects()}

    def name(n: str, i: int) -> str:
        if i == 0:
            return n
        root, _, tail = n.rpartition(".")
        root = root if root and tail.isdigit() else n  # copies of box.001 continue box's numbering
        k = 1
        while f"{root}.{k:03d}" in used:
            k += 1
        used.add(f"{root}.{k:03d}")
        makers.append((f"{root}.{k:03d}", ctx.node_id))
        return f"{root}.{k:03d}"

    for i in range(p["count"]):
        off = tuple(c * i for c in p["offset"])
        boxes += [replace(b, name=name(b.name, i), position=_add(b.position, off)) for b in src.rigid_boxes]
        fluids += [replace(f, name=name(f.name, i), lo=_add(f.lo, off), hi=_add(f.hi, off)) for f in src.fluids]
        breakables += [replace(b, name=name(b.name, i), position=_add(b.position, off),
                               impact=None if b.impact is None else _add(b.impact, off)) for b in src.breakables]
        gas += [replace(g, name=name(g.name, i), center=_add(g.center, off)) for g in src.gas_sources]
    return {"objects": Bundle(tuple(boxes), tuple(fluids), (), tuple(makers), tuple(breakables),
                              gas_sources=tuple(gas))}


@node("randomize", "Randomize", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True,
                                help="Same seed, same result, on every machine"),
              "position": ParamSpec("Position", "m", 0.0, 100.0, 0.0, 0.5, 0.005, vector=True,
                                    help="Largest random offset on each axis"),
              "density": ParamSpec("Density", "", 0.0, 0.95, 0.0, 0.95, 0.01, 2,
                                   help="Random density change, as a fraction: 0.2 is ±20 %")},
      defaults={"seed": 0, "position": (0.02, 0.02, 0.0), "density": 0.0})  # fmt: skip
def _randomize(ctx, inputs, p):
    """Jitter rigid bodies' start positions and densities. Each object draws from its own name, so adding
    or removing other objects never changes it."""

    def jitter(b: RigidBox) -> RigidBox:
        r = random.Random(f"{p['seed']}:{b.name}")
        off = tuple(r.uniform(-a, a) for a in p["position"])
        return replace(b, position=_add(b.position, off), density=b.density * (1.0 + r.uniform(-1, 1) * p["density"]))

    return {"objects": _need(inputs, "objects", ctx).map(box=jitter)}


@node("set_density", "Set Density", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"density": P.SPECS["rigid_box"]["density"]}, defaults={"density": 1000.0})
def _set_density(ctx, inputs, p):
    """Give every object on the wire the same density."""
    return {"objects": _need(inputs, "objects", ctx).map(box=lambda b: replace(b, density=p["density"]),
                                                         fluid=lambda f: replace(f, density=p["density"]),
                                                         breakable=lambda b: replace(b, density=p["density"]))}


_FRACTURE_PARAMS = ("pieces", "style", "seed", "impact", "impact_focus", "detail")


@node("fracture", "Fracture", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={k: P.SPECS["breakable"][k] for k in _FRACTURE_PARAMS},
      defaults={k: _BREAKABLE_DEFAULTS[k] for k in _FRACTURE_PARAMS} | {"impact_focus": 1.0})
def _fracture(ctx, inputs, p):
    """Set how every breakable on the wire breaks: piece count, crack pattern, impact point, rough faces."""

    def f(b: Breakable) -> Breakable:
        return replace(b, pieces=p["pieces"], style=p["style"], seed=p["seed"], detail=p["detail"],
                       impact=tuple(p["impact"]) if p["impact_focus"] > 0 else None,
                       impact_focus=p["impact_focus"] if p["impact_focus"] > 0 else 1.0)

    return {"objects": _need(inputs, "objects", ctx).map(breakable=f)}


@node("glue", "Glue", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={k: P.SPECS["breakable"][k] for k in ("glue", "strength", "anchored")},
      defaults={"glue": "on", "strength": 1.0, "anchored": "on"})
def _glue(ctx, inputs, p):
    """How strongly every breakable on the wire holds together (times its material's strength)."""
    return {"objects": _need(inputs, "objects", ctx).map(breakable=lambda b: replace(
        b, glue=p["glue"] == "on", strength=p["strength"], anchored=p["anchored"] == "on"))}


@node("sound_material", "Sound Material", "modify", "attribute", inputs=[OBJ_IN], outputs=[OBJ_OUT],
      params={"material": P.SPECS["rigid_box"]["sound_material"]}, defaults={"material": "steel"})
def _sound_material(ctx, inputs, p):
    """Say what everything on the wire sounds like when it hits, slides or rolls (steel, wood, glass...).
    The sound engine reads it; the simulation does not."""
    return {"objects": _need(inputs, "objects", ctx).map(box=lambda b: replace(b, sound_material=p["material"]),
                                                         breakable=lambda b: replace(b, sound_material=p["material"]))}


# -- smoke and fire ------------------------------------------------------------------------------
_SIDES = {"ground": ("-z",), "open": (), "walls": ("-x", "+x", "-y", "+y", "-z")}
_DOMAIN_PARAMS = {**P.SPECS["gas_domain"],
                  "sides": ParamSpec("Closed sides", choices=tuple(_SIDES),
                                     help="ground: solid floor, open elsewhere; open: gas leaves on every side; "
                                          "walls: floor and four walls, open top")}
_DOMAIN_DEFAULTS = {f: getattr(GasDomain("x"), f) for f in P.SPECS["gas_domain"]}


def _gas_domain_from(name: str, p: dict) -> GasDomain:
    vals = {k: v for k, v in p.items() if k != "sides"}
    return GasDomain(name, closed=_SIDES[p["sides"]], **vals)


@node("gas_domain", "Gas Domain", "source", "geometry", outputs=[OBJ_OUT], makes="gas_domain",
      params=_DOMAIN_PARAMS, defaults={**_DOMAIN_DEFAULTS, "sides": "ground"})
def _gas_domain(ctx, inputs, p):
    """A box of air the gas solver fills with smoke, heat and fire (only busy parts cost memory)."""
    _check_box(ctx, p["lo"], p["hi"])
    d = _gas_domain_from(ctx.node_id, p)
    return {"objects": Bundle(gas_domains=(d,), makers=((ctx.node_id, ctx.node_id),))}


_SOURCE_DEFAULTS = {f: getattr(GasSource("x"), f) for f in P.SPECS["gas_source"]}


@node("gas_source", "Gas Source", "source", "geometry", outputs=[OBJ_OUT], makes="gas_source",
      params=P.SPECS["gas_source"], defaults=_SOURCE_DEFAULTS)
def _gas_source(ctx, inputs, p):
    """Emits smoke, heat, fuel and push into the gas domain from a sphere or box; can ride on a body."""
    g = GasSource(ctx.node_id, **p)
    return {"objects": Bundle(gas_sources=(g,), makers=((ctx.node_id, ctx.node_id),))}


def _pyro_choices():
    from ..gas.presets import PYRO_PRESETS

    return tuple(PYRO_PRESETS)


@node("pyro_preset", "Pyro Preset", "source", "geometry", outputs=[OBJ_OUT],
      params={"preset": ParamSpec("Preset", choices=_pyro_choices(),
                                  help="Campfire, torch, candle, explosion, smoke column, wreckage fire, smoke trail, "
                                       "thruster, spell burst, spell wisp, dust puff, steam vent"),
              "position": ParamSpec("Position", **{**_VEC, "min": -10_000.0, "max": 10_000.0},
                                    help="Where the effect sits (its ground point)"),
              "scale": ParamSpec("Scale", "", 0.01, 100.0, 0.1, 10.0, 0.05, 3,
                                 help="Size of the effect; speeds follow so it looks the same, just bigger"),
              "detail": ParamSpec("Detail", "", 0.1, 8.0, 0.25, 4.0, 0.05, 2,
                                  help="2 = voxels half the size (about 8x the work)"),
              "attach_to": P.SPECS["gas_source"]["attach_to"]},
      defaults={"preset": "campfire", "position": (0.0, 0.0, 0.0), "scale": 1.0, "detail": 1.0, "attach_to": ""})
def _pyro_preset(ctx, inputs, p):
    """A ready-made smoke or fire setup: a gas domain named after the node and its sources (node.fire...).
    Wire it into a Gas Solver; tweak it by changing the preset's values or replacing it with Gas Domain and
    Gas Source nodes."""
    from ..gas.presets import build

    dom, sources = build(p["preset"], ctx.node_id, p["position"], p["scale"], p["detail"])
    if p["attach_to"]:
        sources = [replace(s, attach_to=p["attach_to"], center=tuple(c - o for c, o in zip(s.center, p["position"],
                                                                                            strict=True)))
                   for s in sources]
    makers = ((dom.name, ctx.node_id), *((s.name, ctx.node_id) for s in sources))
    return {"objects": Bundle(gas_domains=(dom,), gas_sources=tuple(sources), makers=makers)}


# -- solvers and output -------------------------------------------------------------------------
_SOLVER_IN = [Socket("objects", "objects", multi=True), Socket("coupled in", "coupling", multi=True)]
_SOLVER_OUT = [Socket("state", "solver"), Socket("coupled out", "coupling")]


def _solver(kind):
    def cook(ctx, inputs, p):
        return {"state": {"solver": kind, "node": ctx.node_id, "bundle": Bundle.merge(inputs["objects"])}}

    return cook


node("rigid_solver", "Rigid Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="rigid",
     help="Simulates the rigid bodies and breakable solids wired into it; tanks wired in are its colliders.")(_solver("rigid"))
node("fluid_solver", "Fluid Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="fluid",
     help="Simulates the fluids wired into it; tanks wired in are its colliders.")(_solver("fluid"))
node("gas_solver", "Gas Solver", "solver", "filter", inputs=_SOLVER_IN, outputs=_SOLVER_OUT, solver="gas",
     help="Simulates smoke and fire: one gas domain and the gas sources wired into it. Couple a rigid solver "
          "into it so bodies push the smoke (one_way) and the smoke pushes back (lagged).")(_solver("gas"))


@node("output", "Output", "output", "output", inputs=[Socket("solvers", "solver", multi=True)])
def _output(ctx, inputs, p):
    """Everything the solvers produce: viewport, caches and renders. A graph has one."""
    return {"solvers": list(inputs["solvers"])}


# ---------------------------------------------------------------------------------------------
# the graph
# ---------------------------------------------------------------------------------------------
@dataclass
class Cooked:
    """The result of cooking a graph."""

    tank: Tank | None = None
    rigid_boxes: list[RigidBox] = field(default_factory=list)
    fluids: list[FluidBlock] = field(default_factory=list)
    breakables: list[Breakable] = field(default_factory=list)
    gas_domains: list[GasDomain] = field(default_factory=list)
    gas_sources: list[GasSource] = field(default_factory=list)
    coupling: list[dict[str, str]] = field(default_factory=list)
    makers: dict[str, str] = field(default_factory=dict)  # object name -> node that made it
    cooked: list[str] = field(default_factory=list)  # nodes that ran this time
    reused: list[str] = field(default_factory=list)  # nodes answered from the cache
    warnings: list[str] = field(default_factory=list)

    def apply(self, scene: Scene) -> None:
        scene.tank = self.tank
        scene.rigid_boxes = list(self.rigid_boxes)
        scene.fluids = list(self.fluids)
        scene.gas_domains = list(self.gas_domains)
        scene.gas_sources = list(self.gas_sources)
        # modeled solids from files live in the scene itself until meshes travel on the graph's wires
        mine = {b.name for b in self.breakables}
        scene.breakables = list(self.breakables) + [b for b in scene.breakables
                                                    if b.shape == "mesh" and b.name not in mine]
        # rules between solvers the graph does not make yet (cloth, animated colliders) stay as they are
        kept = [r for r in scene.coupling if r["source"] not in SOLVER_KINDS or r["target"] not in SOLVER_KINDS]
        scene.coupling = [dict(r) for r in self.coupling] + [r for r in kept if r not in self.coupling]


def empty() -> dict:
    return {"nodes": {}, "links": []}


class Graph:
    """Edits and cooks a graph held as plain data: ``{"nodes": {id: {type, params, pos}}, "links": [...]}``.

    Every edit is checked (types, sockets, cycles, parameter limits) and raises ``GraphError`` without
    changing anything when it cannot work.
    """

    def __init__(self, data: dict | None = None):
        self.data = data if data is not None else empty()

    @property
    def nodes(self) -> dict[str, dict]:
        return self.data["nodes"]

    @property
    def links(self) -> list[dict]:
        return self.data["links"]

    def type_of(self, node_id: str) -> NodeType:
        return NODE_TYPES[self._node(node_id)["type"]]

    def _node(self, node_id: str) -> dict:
        if node_id not in self.nodes:
            raise GraphError(f"no node {node_id!r}; nodes are {sorted(self.nodes)}")
        return self.nodes[node_id]

    def of_type(self, type_name: str) -> list[str]:
        return [k for k, n in self.nodes.items() if n["type"] == type_name]

    def solver_node(self, kind: str) -> str | None:
        return next((k for k in self.nodes if self.type_of(k).solver == kind), None)

    # -- editing ---------------------------------------------------------------------------------
    def unique_id(self, base: str, numbered: bool = False) -> str:
        if base not in self.nodes and not numbered:
            return base
        n = 1
        while f"{base}{n}" in self.nodes:
            n += 1
        return f"{base}{n}"

    def add_node(self, type_name: str, node_id: str | None = None, params: dict | None = None,
                 pos: list[float] | None = None) -> str:
        if type_name not in NODE_TYPES:
            raise GraphError(f"unknown node type {type_name!r}; choose from {sorted(NODE_TYPES)}")
        t = NODE_TYPES[type_name]
        if node_id is None:
            node_id = self.unique_id(type_name, numbered=t.category not in ("solver", "output"))
        if not isinstance(node_id, str) or not node_id.strip():
            raise GraphError("a node id is a non-empty name")
        if node_id in self.nodes:
            raise GraphError(f"node {node_id!r} already exists")
        if t.category == "output" and self.of_type(type_name):
            raise GraphError("the graph already has an Output node")
        values = dict(t.defaults)
        for k, v in (params or {}).items():
            values[k] = self._checked(t, k, v)
        self.nodes[node_id] = {"type": type_name, "params": {k: _plain(v) for k, v in values.items()},
                               "pos": [float(c) for c in (pos or self._free_spot(t))]}
        return node_id

    def remove_node(self, node_id: str) -> None:
        self._node(node_id)
        del self.nodes[node_id]
        self.data["links"] = [e for e in self.links if node_id not in (e["from"], e["to"])]
        if self.data.get("display") == node_id:
            self.data.pop("display")

    def set_param(self, node_id: str, param: str, value: Any) -> None:
        n = self._node(node_id)
        n["params"][param] = _plain(self._checked(self.type_of(node_id), param, value))

    def _checked(self, t: NodeType, param: str, value: Any) -> Any:
        if param not in t.params:
            raise GraphError(f"{t.label} has no parameter {param!r}; it has {sorted(t.params)}")
        try:
            t.params[param].check(param, value)
        except (ValueError, TypeError) as e:
            raise GraphError(str(e)) from None
        return value

    # -- flags (display, bypass, template) ---------------------------------------------------------------
    FLAGS = ("display", "bypass", "template")

    def set_flag(self, node_id: str, flag: str, on: bool = True) -> None:
        """display: the one node the viewport shows (its geometry or objects); bypass: the node passes its
        first matching input straight through, as if it were not there; template: shown in the viewport as a
        faint wireframe for reference (any number of nodes)."""
        if flag not in self.FLAGS:
            raise GraphError(f"unknown flag {flag!r}; flags are {', '.join(self.FLAGS)}")
        if not isinstance(on, bool):
            raise GraphError("a flag is true or false")
        n = self._node(node_id)
        t = self.type_of(node_id)
        if flag == "display":
            if on and not any(s.type in ("geometry", "objects") for s in t.outputs):
                raise GraphError(f"{t.label} has no geometry or objects to display")
            if on:
                self.data["display"] = node_id
            elif self.data.get("display") == node_id:
                self.data.pop("display")
            return
        if flag == "bypass" and on and t.category in ("solver", "output"):
            raise GraphError(f"a {t.label} cannot be bypassed; disconnect it instead")
        if flag == "template" and on and not any(s.type in ("geometry", "objects") for s in t.outputs):
            raise GraphError(f"{t.label} has no geometry or objects to show as a template")
        f = n.setdefault("flags", {})
        if on:
            f[flag] = True
        else:
            f.pop(flag, None)
            if not f:
                n.pop("flags")

    def flag(self, node_id: str, flag: str) -> bool:
        if flag == "display":
            return self.data.get("display") == node_id
        return bool(self._node(node_id).get("flags", {}).get(flag))

    def display_node(self) -> str | None:
        d = self.data.get("display")
        return d if d in self.nodes else None

    def templates(self) -> list[str]:
        return [k for k, n in self.nodes.items() if n.get("flags", {}).get("template")]

    # -- animation (keyframes and expressions) -----------------------------------------------------------
    def _channel(self, node_id: str, channel: str) -> tuple[ParamSpec, int | None]:
        """Check that a channel names an animatable number on the node: (its spec, component)."""
        t = self.type_of(node_id)
        try:
            param, comp = A.split_channel(channel)
        except A.AnimationError as e:
            raise GraphError(str(e)) from None
        if param not in t.params:
            raise GraphError(f"{t.label} has no parameter {param!r}; it has {sorted(t.params)}")
        spec = t.params[param]
        if spec.choices or spec.text or spec.toggle:
            raise GraphError(f"{node_id}.{param} is not a number, so it cannot be animated")
        if spec.vector and comp is None:
            raise GraphError(f"{node_id}.{param} is a vector: animate one component, {param}.x, {param}.y or {param}.z")
        if not spec.vector and comp is not None:
            raise GraphError(f"{node_id}.{param} is a single number: use the channel {param!r}")
        return spec, comp

    def _check_value(self, node_id: str, channel: str, spec: ParamSpec, value: float, frame=None) -> float:
        at = f" at frame {frame:g}" if frame is not None else ""
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise GraphError(f"{node_id}.{channel}{at}: {value!r} is not a finite number")
        if not spec.min <= value <= spec.max:
            raise GraphError(f"{node_id}.{channel} = {value:g}{at} is outside its limits "
                             f"[{P._fmt(spec.min)}, {P._fmt(spec.max)}] {spec.unit}".rstrip())
        return int(round(value)) if spec.integer else value

    def set_keyframe(self, node_id: str, channel: str, frame: float, value: float, interp: str = "smooth") -> list:
        spec, _ = self._channel(node_id, channel)
        self._check_value(node_id, channel, spec, value, frame)
        n = self._node(node_id)
        try:
            keys = A.set_key(n.get("anim", {}).get(channel, []), frame, value, interp)
        except A.AnimationError as e:
            raise GraphError(f"{node_id}.{channel}: {e}") from None
        n.setdefault("anim", {})[channel] = keys
        return keys

    def delete_keyframe(self, node_id: str, channel: str, frame: float) -> list:
        self._channel(node_id, channel)
        n = self._node(node_id)
        keys = n.get("anim", {}).get(channel, [])
        if not any(k[0] == frame for k in keys):
            raise GraphError(f"{node_id}.{channel} has no keyframe at frame {frame:g}; keys are at "
                             f"{[k[0] for k in keys] or 'no frames'}")
        keys = [k for k in keys if k[0] != frame]
        self._store_keys(n, channel, keys)
        return keys

    def set_keys(self, node_id: str, channel: str, keys: list) -> list:
        """Replace a channel's keyframes (the curve editor's drag)."""
        spec, _ = self._channel(node_id, channel)
        try:
            keys = A.check_keys([list(k) for k in keys])
        except A.AnimationError as e:
            raise GraphError(f"{node_id}.{channel}: {e}") from None
        for f, v, _i in keys:
            self._check_value(node_id, channel, spec, v, f)
        self._store_keys(self._node(node_id), channel, keys)
        return keys

    @staticmethod
    def _store_keys(n: dict, channel: str, keys: list) -> None:
        if keys:
            n.setdefault("anim", {})[channel] = keys
        else:
            n.get("anim", {}).pop(channel, None)
            if not n.get("anim"):
                n.pop("anim", None)

    def set_expression(self, node_id: str, channel: str, text: str) -> None:
        """Give a channel an expression; empty text removes it. The expression is checked by evaluating it
        at frame 0, so a typo, an unknown name or a loop of ch() references is refused here."""
        self._channel(node_id, channel)
        n = self._node(node_id)
        if not text or not text.strip():
            n.get("expr", {}).pop(channel, None)
            if not n.get("expr"):
                n.pop("expr", None)
            return
        try:
            A.parse(text)
        except A.AnimationError as e:
            raise GraphError(f"{node_id}.{channel}: {e}") from None
        old = n.get("expr", {}).get(channel)
        n.setdefault("expr", {})[channel] = text.strip()
        try:
            self.params_at(node_id, 0.0)
        except GraphError:
            if old is None:
                n["expr"].pop(channel)
                if not n["expr"]:
                    n.pop("expr")
            else:
                n["expr"][channel] = old
            raise

    def clear_animation(self, node_id: str, channel: str | None = None) -> None:
        n = self._node(node_id)
        if channel is None:
            n.pop("anim", None)
            n.pop("expr", None)
            return
        self._channel(node_id, channel)
        self._store_keys(n, channel, [])
        n.get("expr", {}).pop(channel, None)
        if not n.get("expr"):
            n.pop("expr", None)

    def animated(self, node_id: str) -> bool:
        n = self._node(node_id)
        return bool(n.get("anim") or n.get("expr"))

    def channel_value(self, node_id: str, channel: str, frame: float, fps: float = 24.0, _stack=()) -> float:
        """One channel's value at a frame: keyframes (or the plain value), then the expression on top."""
        spec, comp = self._channel(node_id, channel)
        n = self._node(node_id)
        here = f"{node_id}.{channel}"
        if here in _stack:
            raise GraphError(f"expressions refer to each other in a loop: {' -> '.join((*_stack, here))}")
        param = A.split_channel(channel)[0]
        keys = n.get("anim", {}).get(channel)
        if keys:
            value = A.evaluate_keys(keys, frame)
        else:
            plain = n["params"][param]
            value = plain[comp] if comp is not None else plain
        text = n.get("expr", {}).get(channel)
        if text:
            def ch(ref: str) -> float:
                try:
                    node, chan = _split_ref(ref, self)
                    return self.channel_value(node, chan, frame, fps, (*_stack, here))
                except GraphError as e:
                    raise A.RefError(str(e)) from None

            try:
                value = A.parse(text).evaluate({"F": frame, "T": frame / fps, "FPS": fps, "value": value}, ch)
            except A.AnimationError as e:
                raise GraphError(f"{here}: {e}") from None
            except A.RefError as e:
                if _stack:
                    raise
                raise GraphError(str(e)) from None
        return self._check_value(node_id, channel, spec, value, frame)

    def params_at(self, node_id: str, frame: float, fps: float = 24.0) -> dict:
        """A node's parameters at a frame, with keyframes and expressions applied (plain JSON values)."""
        n = self._node(node_id)
        params = n["params"]
        chans = set(n.get("anim", {})) | set(n.get("expr", {}))
        if not chans:
            return params
        out = dict(params)
        for chan in sorted(chans):
            param, comp = A.split_channel(chan)
            v = self.channel_value(node_id, chan, frame, fps)
            if comp is None:
                out[param] = v
            else:
                vec = list(out[param])
                vec[comp] = v
                out[param] = vec
        return out

    def time_dependent(self, node_id: str) -> bool:
        """Whether the node's parameters can change with the frame (keys that differ, or an expression)."""
        n = self._node(node_id)
        if n.get("expr"):
            return True
        return any(len({k[1] for k in keys}) > 1 for keys in n.get("anim", {}).values())

    def connect(self, source: str, output: str, target: str, input: str, mode: str | None = None) -> dict:
        out, inp = self.type_of(source).output(output), self.type_of(target).input(input)
        if out.type != inp.type:
            raise GraphError(f"cannot wire {source}.{output} ({out.type}) into {target}.{input} ({inp.type})")
        if source == target:
            raise GraphError("a node cannot be wired to itself")
        link = {"from": source, "out": output, "to": target, "in": input}
        if out.type == "coupling":
            mode = mode or "lagged"
            if mode not in COUPLING_MODES:
                raise GraphError(f"unknown coupling mode {mode!r}; choose from {list(COUPLING_MODES)}")
            link["mode"] = mode
        elif mode is not None:
            raise GraphError("only coupling wires have a mode")
        same = [e for e in self.links if _same(e, link)]
        if same:  # rewiring the same sockets only changes the mode
            same[0].update(link)
            return same[0]
        if out.type not in RELATION_TYPES and self._reaches(target, source):
            raise GraphError(f"wiring {source} into {target} would make a loop")
        if not inp.multi:  # a single input takes one wire: the new one replaces the old
            self.data["links"] = [e for e in self.links if (e["to"], e["in"]) != (target, input)]
        self.links.append(link)
        return link

    def disconnect(self, source: str, output: str, target: str, input: str) -> None:
        link = {"from": source, "out": output, "to": target, "in": input}
        if not any(_same(e, link) for e in self.links):
            raise GraphError(f"no wire from {source}.{output} to {target}.{input}")
        self.data["links"] = [e for e in self.links if not _same(e, link)]

    def _data_links(self) -> list[dict]:
        return [e for e in self.links if self.type_of(e["from"]).output(e["out"]).type not in RELATION_TYPES]

    def _reaches(self, start: str, goal: str) -> bool:
        links, seen, todo = self._data_links(), set(), [start]
        while todo:
            n = todo.pop()
            if n == goal:
                return True
            if n not in seen:
                seen.add(n)
                todo += [e["to"] for e in links if e["from"] == n]
        return False

    def _free_spot(self, t: NodeType) -> list[float]:
        x = {"source": 0.0, "geometry": 0.0, "attribute": 130.0, "modify": 130.0, "solver": 260.0,
             "output": 520.0}.get(t.category, 130.0)
        ys = [n["pos"][1] for n in self.nodes.values() if abs(n["pos"][0] - x) < 100.0]
        return [x, max(ys) + (110.0 if t.category == "solver" else 62.0) if ys else 0.0]

    # -- checking --------------------------------------------------------------------------------
    def validate(self) -> None:
        """Check a graph that came from a file: unknown types, bad sockets, loops, parameter limits."""
        for k, n in self.nodes.items():
            if n.get("type") not in NODE_TYPES:
                raise GraphError(f"node {k!r} has unknown type {n.get('type')!r}")
            t = NODE_TYPES[n["type"]]
            for p in ADDED_PARAMS.get(n["type"], ()):
                n.setdefault("params", {}).setdefault(p, _plain(t.defaults[p]))
            if set(n.get("params", {})) != set(t.params):
                raise GraphError(f"node {k!r}: parameters {sorted(n.get('params', {}))} do not match {sorted(t.params)}")
            for p, v in n["params"].items():
                self._checked(t, p, v)
            fl = n.get("flags", {})
            if not isinstance(fl, dict) or any(f not in ("bypass", "template") or v is not True for f, v in fl.items()):
                raise GraphError(f"node {k!r}: flags must be {{\"bypass\": true, \"template\": true}}")
            anim, expr = n.get("anim", {}), n.get("expr", {})
            if not isinstance(anim, dict) or not isinstance(expr, dict):
                raise GraphError(f"node {k!r}: anim and expr must be {{channel: ...}}")
            for chan, keys in anim.items():
                spec, _ = self._channel(k, chan)
                try:
                    anim[chan] = A.check_keys(keys)
                except A.AnimationError as e:
                    raise GraphError(f"node {k!r}, channel {chan!r}: {e}") from None
                for f, v, _i in anim[chan]:
                    self._check_value(k, chan, spec, v, f)
            for chan, text in expr.items():
                self._channel(k, chan)
                try:
                    A.parse(text)
                except A.AnimationError as e:
                    raise GraphError(f"node {k!r}, channel {chan!r}: {e}") from None
        if len(self.of_type("output")) > 1:
            raise GraphError("the graph has more than one Output node")
        if "display" in self.data and self.data["display"] not in self.nodes:
            self.data.pop("display")  # a display flag on a node that is gone: drop it, nothing else depends on it
        for e in self.links:
            out, inp = self.type_of(e["from"]).output(e["out"]), self.type_of(e["to"]).input(e["in"])
            if out.type != inp.type:
                raise GraphError(f"wire {e['from']}.{e['out']} → {e['to']}.{e['in']} joins {out.type} to {inp.type}")
        loop = self._find_loop()
        if loop is not None:
            raise GraphError(f"the graph has a loop through {loop!r}")

    def _find_loop(self) -> str | None:
        """A node on a cycle of data wires, or None. One depth-first pass: linear in the graph size."""
        succ: dict[str, list[str]] = {}
        for e in self._data_links():
            succ.setdefault(e["from"], []).append(e["to"])
        state: dict[str, int] = {}  # 1 = on the current path, 2 = done
        for root in self.nodes:
            if root in state:
                continue
            stack = [(root, iter(succ.get(root, ())))]
            state[root] = 1
            while stack:
                node, it = stack[-1]
                nxt = next(it, None)
                if nxt is None:
                    state[node] = 2
                    stack.pop()
                elif state.get(nxt) == 1:
                    return nxt
                elif nxt not in state:
                    state[nxt] = 1
                    stack.append((nxt, iter(succ.get(nxt, ()))))
        return None

    # -- cooking ---------------------------------------------------------------------------------
    def cook(self, cache: dict | None = None, frame: float = 0.0, fps: float = 24.0) -> Cooked:
        """Cook the Output node at ``frame`` and assemble the scene. ``cache`` (key -> outputs) is reused and
        pruned. Simulations start from the scene cooked at their start frame."""
        cache = cache if cache is not None else {}
        res = Cooked()
        run = _Run(self, cache, res, frame, fps)
        outputs = self.of_type("output")
        if outputs:
            self._assemble(run.value(outputs[0])["solvers"], res)
        for k in list(cache):  # keep only what this cook used; everything else is stale
            if k not in run.keys.values():
                del cache[k]
        for node_id, v in run.values.items():
            cache[run.keys[node_id]] = v
        return res

    def evaluate(self, node_id: str, cache: dict | None = None, frame: float = 0.0, fps: float = 24.0) -> dict:
        """Cook one node (and what feeds it) whether or not it reaches the Output: ``{output name: value}``.
        For inspecting any node (the spreadsheet, the viewport's display flag). ``cache`` is added to, not pruned."""
        self._node(node_id)
        cache = cache if cache is not None else {}
        run = _Run(self, cache, Cooked(), frame, fps)
        out = run.value(node_id)
        for k, v in run.values.items():
            cache[run.keys[k]] = v
        return out

    def status(self, cache: dict | None = None, frame: float = 0.0, fps: float = 24.0,
               limit: int = 2000) -> dict[str, dict]:
        """Per node: whether it cooks (error message, or an error upstream of it) and whether it changes over
        time. Every node is tried, wired to the Output or not, in input-first order, so a broken node is named
        and the nodes after it are marked as waiting on it. ``limit`` caps the work on huge graphs."""
        cache = cache if cache is not None else {}
        run = _Run(self, cache, Cooked(), frame, fps)
        out: dict[str, dict] = {}
        ups: dict[str, list[str]] = {}
        for e in self._data_links():
            ups.setdefault(e["to"], []).append(e["from"])
        order = _topo(list(self.nodes), ups)
        for i, k in enumerate(order):
            st = {"error": None, "upstream_error": None, "time_dependent": False}
            if i >= limit:
                out[k] = st
                continue
            bad = next((u for u in ups.get(k, []) if out.get(u, {}).get("error") or out.get(u, {}).get("upstream_error")), None)
            try:
                st["time_dependent"] = self.time_dependent(k) or any(out.get(u, {}).get("time_dependent") for u in ups.get(k, []))
            except GraphError:
                pass
            if bad is not None:
                st["upstream_error"] = bad
            else:
                try:
                    run.value(k)
                except (GraphError, ValueError, TypeError, KeyError) as e:
                    st["error"] = str(e)
            out[k] = st
        for k, v in run.values.items():
            cache[run.keys[k]] = v
        return out

    def _assemble(self, solvers: list[dict], res: Cooked) -> None:
        by_kind: dict[str, dict] = {}
        for s in solvers:
            if s["solver"] in by_kind:
                raise GraphError(f"two {s['solver']} solvers reach the Output ({by_kind[s['solver']]['node']!r} and "
                                 f"{s['node']!r}); merge their objects into one for now")
            by_kind[s["solver"]] = s
        tanks: list[Tank] = []
        names: dict[str, Any] = {}
        for kind, s in by_kind.items():
            b: Bundle = s["bundle"]
            groups = {"rigid": (*b.rigid_boxes, *b.breakables), "fluid": b.fluids,
                      "gas": (*b.gas_domains, *b.gas_sources)}
            mine = groups[kind]
            other = [o for k, objs in groups.items() if k != kind for o in objs]
            if other:
                res.warnings.append(f"{s['node']}: ignores {len(other)} object(s) that are not {kind} "
                                    f"({', '.join(o.name for o in other)})")
            makers = dict(b.makers)
            for o in mine:
                if o.name in names:
                    if names[o.name] != o:
                        raise GraphError(f"two different objects are named {o.name!r} at {s['node']!r}; "
                                         "wire the object in along one path, or rename one of its source nodes")
                    res.warnings.append(f"{s['node']}: {o.name!r} arrives twice; it is used once")
                    continue
                names[o.name] = o
                res.makers[o.name] = makers.get(o.name, o.name)
                if isinstance(o, GasDomain):
                    res.gas_domains.append(o)
                elif isinstance(o, GasSource):
                    res.gas_sources.append(o)
                elif isinstance(o, Breakable):
                    res.breakables.append(o)
                else:
                    (res.rigid_boxes if kind == "rigid" else res.fluids).append(o)
            for t in (b.tanks if kind != "gas" else ()):  # the gas has no tank (its domain is its box)
                if t not in tanks:
                    tanks.append(t)
        if len(tanks) > 1:
            raise GraphError(f"{len(tanks)} different tanks reach the solvers; one tank is supported for now")
        res.tank = tanks[0] if tanks else None
        if len(res.gas_domains) > 1:
            raise GraphError(f"{len(res.gas_domains)} gas domains reach the gas solver; one is supported for now")
        if res.gas_sources and not res.gas_domains:
            res.warnings.append("gas sources reach the gas solver without a gas domain; nothing will be simulated")
        node_kind = {s["node"]: kind for kind, s in by_kind.items()}
        for e in self.links:
            if e["from"] in node_kind and e["to"] in node_kind and "mode" in e:
                rule = {"source": node_kind[e["from"]], "target": node_kind[e["to"]], "mode": e["mode"]}
                if (rule["source"], rule["target"]) not in [(r["source"], r["target"]) for r in res.coupling]:
                    res.coupling.append(rule)

    # -- description -------------------------------------------------------------------------------
    def describe(self) -> dict:
        """The graph for a node editor or an agent: nodes with their sockets and parameters, and edges."""
        nodes = []
        for k, n in self.nodes.items():
            t = NODE_TYPES[n["type"]]
            d = {"id": k, "type": t.name, "kind": "collider" if t.name == "tank" else
                 {"source": "object"}.get(t.category, t.category),
                 "title": k if t.category in ("source", "modify", "geometry", "attribute") else t.label, "class": t.cls,
                 "inputs": [s.name for s in t.inputs], "outputs": [s.name for s in t.outputs],
                 "socket_types": {s.name: s.type for s in (*t.inputs, *t.outputs)},
                 "multi": [s.name for s in t.inputs if s.multi],
                 "params": copy.deepcopy(n["params"]), "pos": list(n["pos"]), "help": t.help}  # fmt: skip
            for extra in ("anim", "expr"):
                if n.get(extra):
                    d[extra] = copy.deepcopy(n[extra])
            d["flags"] = {"display": self.data.get("display") == k, **{f: bool(n.get("flags", {}).get(f))
                                                                     for f in ("bypass", "template")}}
            if t.makes:
                d["object"] = k
            if t.solver:
                d["solver"] = t.solver
            nodes.append(d)
        edges = [{**e, "fixed": False} for e in self.links]
        out = {"nodes": nodes, "edges": edges}
        if self.display_node():
            out["display"] = self.display_node()
        return out


class _Run:
    """One cook pass: content keys and values per node, answered from ``cache`` where possible."""

    def __init__(self, graph: Graph, cache: dict, res: Cooked, frame: float = 0.0, fps: float = 24.0):
        self.g, self.cache, self.res = graph, cache, res
        self.frame, self.fps = frame, fps
        self.params: dict[str, dict] = {}
        self.keys: dict[str, str] = {}
        self.values: dict[str, dict] = {}
        self.by_input: dict[tuple[str, str], list[dict]] = {}
        for e in graph._data_links():  # index once: looking wires up per node was quadratic in big graphs
            self.by_input.setdefault((e["to"], e["in"]), []).append(e)

    def incoming(self, node_id: str, socket: str) -> list[dict]:
        return self.by_input.get((node_id, socket), [])

    def key(self, node_id: str) -> str:
        keys = self.keys
        if node_id not in keys:
            n = self.g.nodes[node_id]
            ups = [[s.name, [[self.key(e["from"]), e["out"]] for e in self.incoming(node_id, s.name)]]
                   for s in self.g.type_of(node_id).inputs]
            bypass = bool(n.get("flags", {}).get("bypass"))
            blob = json.dumps([n["type"], node_id, self.params_of(node_id), ups, bypass], sort_keys=True)
            keys[node_id] = hashlib.sha1(blob.encode()).hexdigest()
        return keys[node_id]

    def params_of(self, node_id: str) -> dict:
        """Parameters at this run's frame (keyframes and expressions applied); the key hashes these, so an
        animated node recooks only when its values actually change."""
        if node_id not in self.params:
            self.params[node_id] = self.g.params_at(node_id, self.frame, self.fps)
        return self.params[node_id]

    def value(self, node_id: str) -> dict:
        if node_id in self.values:
            return self.values[node_id]
        t, k = self.g.type_of(node_id), self.key(node_id)
        if k in self.cache:
            self.res.reused.append(node_id)
            out = self.cache[k]
            for s in t.inputs:  # keep upstream keys alive in the pruned cache
                for e in self.incoming(node_id, s.name):
                    self.key(e["from"])
        else:
            inputs: dict[str, Any] = {}
            for s in t.inputs:
                if s.type in RELATION_TYPES:
                    continue
                got = [self.value(e["from"])[e["out"]] for e in self.incoming(node_id, s.name)]
                inputs[s.name] = got if s.multi else (got[0] if got else None)
            p = {n: (tuple(v) if isinstance(v, list) else v) for n, v in self.params_of(node_id).items()}
            try:
                if self.g.nodes[node_id].get("flags", {}).get("bypass"):
                    out = _bypassed(t, inputs)
                else:
                    out = t.cook(Ctx(node_id, self.frame, self.fps), inputs, p)
            except GeometryError as e:  # an attribute or group a node needs is missing, etc.
                raise GraphError(f"node {node_id!r}: {e}") from None
            self.res.cooked.append(node_id)
        self.values[node_id] = out
        return out


def _bypassed(t: NodeType, inputs: dict) -> dict:
    """A bypassed node's outputs: each output takes the first input of the same type, or an empty value."""
    from .geometry import Geometry

    out = {}
    for o in t.outputs:
        val = None
        for s in t.inputs:
            if s.type == o.type and s.name in inputs:
                got = inputs[s.name]
                if s.multi:
                    got = (Bundle.merge(got) if o.type == "objects" else Geometry.merge(got)) if got else None
                if got is not None:
                    val = got
                    break
        if val is None:
            val = Bundle() if o.type == "objects" else Geometry() if o.type == "geometry" else None
        out[o.name] = val
    return out


def _topo(nodes: list[str], ups: dict[str, list[str]]) -> list[str]:
    """Nodes with every input before the node (data wires have no loops)."""
    order, state = [], {}
    for root in nodes:
        stack = [(root, False)]
        while stack:
            k, done = stack.pop()
            if done:
                state[k] = 2
                order.append(k)
                continue
            if state.get(k):
                continue
            state[k] = 1
            stack.append((k, True))
            stack += [(u, False) for u in ups.get(k, []) if not state.get(u)]
    return order


def _split_ref(ref: str, g: Graph) -> tuple[str, str]:
    """``"box1.position.z"`` -> ("box1", "position.z"); node ids may hold dots, so try the longest node first."""
    if not isinstance(ref, str) or "." not in ref:
        raise GraphError(f'ch("{ref}"): name a node and a parameter, like ch("box1.density")')
    parts = ref.split(".")
    for i in range(len(parts) - 1, 0, -1):
        node = ".".join(parts[:i])
        if node in g.nodes:
            return node, ".".join(parts[i:])
    raise GraphError(f'ch("{ref}"): no node {parts[0]!r}; nodes are {sorted(g.nodes)}')


def _same(a: dict, b: dict) -> bool:
    return all(a[k] == b[k] for k in ("from", "out", "to", "in"))


def _plain(v):
    return list(v) if isinstance(v, tuple) else v


# ---------------------------------------------------------------------------------------------
# scenes without a graph (presets, old files)
# ---------------------------------------------------------------------------------------------
def graph_from_scene(scene: Scene) -> dict:
    """The simplest graph that cooks to this scene: one source node per object, a solver per kind."""
    g = Graph(empty())
    taken = set(scene.object_names())

    def free(base: str) -> str:
        name, n = base, 1
        while name in taken or name in g.nodes:
            name, n = f"{base}{n}", n + 1
        return name

    for b in scene.rigid_boxes:
        g.add_node("rigid_box", b.name, {"position": b.position, "half_extents": b.half_extents,
                                         "density": b.density, "velocity": b.velocity,
                                         "sound_material": b.sound_material}, [0.0, 0.0])
    graph_breakables = [b for b in scene.breakables if b.shape == "box"]
    for b in graph_breakables:
        g.add_node("breakable", b.name, breakable_params(b), [0.0, 0.0])
    for f in scene.fluids:
        g.add_node("fluid_block", f.name, {"lo": f.lo, "hi": f.hi, "spacing": f.spacing, "density": f.density,
                                           "viscosity": f.viscosity, "velocity": f.velocity}, [0.0, 0.0])
    for d in scene.gas_domains:
        sides = next((k for k, v in _SIDES.items() if set(v) == set(d.closed)), "ground")
        g.add_node("gas_domain", d.name, {**{f: getattr(d, f) for f in P.SPECS["gas_domain"]}, "sides": sides},
                   [0.0, 0.0])
    for src in scene.gas_sources:
        g.add_node("gas_source", src.name, {f: getattr(src, f) for f in P.SPECS["gas_source"]}, [0.0, 0.0])
    tank = g.add_node("tank", free("tank"), {"lo": scene.tank.lo, "hi": scene.tank.hi}, [0.0, 0.0]) if scene.tank else None
    gas = (*scene.gas_domains, *scene.gas_sources)
    kinds = [k for k, objs in (("rigid", [*scene.rigid_boxes, *graph_breakables]), ("fluid", scene.fluids), ("gas", gas))
             if objs or any(k in (r["source"], r["target"]) for r in scene.coupling)]
    solver = {k: g.add_node(f"{k}_solver", free(f"{k}_solver"), pos=[0.0, 0.0]) for k in kinds}
    # fresh source nodes into their solver: valid by construction, so skip connect()'s checks,
    # which scan every wire and made building a 10k-object graph quadratic
    for objs, k in (([*scene.rigid_boxes, *graph_breakables], "rigid"), (scene.fluids, "fluid"), (gas, "gas")):
        g.links.extend({"from": o.name, "out": "objects", "to": solver[k], "in": "objects"} for o in objs)
    if kinds:
        out = g.add_node("output", free("output"), pos=[0.0, 0.0])
        for k in kinds:
            if tank and k != "gas":
                g.connect(tank, "objects", solver[k], "objects")
            g.connect(solver[k], "state", out, "solvers")
    for r in scene.coupling:
        if r["source"] in solver and r["target"] in solver:
            g.connect(solver[r["source"]], "coupled out", solver[r["target"]], "coupled in", r["mode"])
    auto_layout(g)
    old = {"collider:tank": tank, "output": "output", **{f"solver:{k}": v for k, v in solver.items()}}
    for k, v in scene.node_layout.items():  # layouts saved before the graph existed
        k = old.get(k) or (k[4:] if k.startswith("obj:") else k)
        if k in g.nodes:
            g.nodes[k]["pos"] = [float(v[0]), float(v[1])]
    return g.data


def auto_layout(g: Graph) -> None:
    """Columns by depth: sources on the left, each node level with what feeds it, the Output on the right."""
    links = g._data_links()
    depth: dict[str, int] = {}
    into: dict[str, list[dict]] = {}
    for e in links:  # index once (scanning every wire per node was quadratic)
        into.setdefault(e["to"], []).append(e)

    def d(k: str) -> int:
        if k not in depth:
            depth[k] = 1 + max((d(e["from"]) for e in into.get(k, ())), default=-1)
        return depth[k]

    cols: dict[int, list[str]] = {}
    for k in g.nodes:
        cols.setdefault(d(k), []).append(k)
    y_of: dict[str, float] = {}
    for c in sorted(cols):
        last, last_solver = None, False
        for k in cols[c]:
            # the gap below a node fits the taller of the two (solvers have more sockets)
            gap = 110.0 if g.type_of(k).category == "solver" or last_solver else 62.0
            last_solver = g.type_of(k).category == "solver"
            ups = [y_of[e["from"]] for e in into.get(k, ()) if g.type_of(e["from"]).name != "tank"]
            y = sum(ups) / len(ups) if ups else (0.0 if last is None else last + gap)
            if last is not None and y - last < gap:
                y = last + gap
            y_of[k] = last = y
            g.nodes[k]["pos"] = [c * 260.0, y]


from . import geo_nodes  # noqa: E402,F401  (registers the geometry node types)
