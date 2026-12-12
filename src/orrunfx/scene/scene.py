# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared scene description.

The scene is the single source of truth that every solver adapter builds from.
It holds plain Python data (no GPU arrays): settings, static colliders and
simulated objects, each tagged with the solver that owns it. Solver adapters
turn their objects into Warp arrays when the simulation is built.

Phase 1 stores scenes as JSON; USD comes later.

Cloth objects (phase 2): garments are sewn from flat ``Panel`` outlines;
``Strap`` is a strip of stiff sheet (leather, webbing); ``Hardware`` is a
rigid piece (buckle, ring, plate) that rides on cloth; ``Attachment`` pins a
part of a garment or strap to hardware, a collider or the world.
``AnimatedBox`` is a keyframed collider (a stand-in for a character or prop
until animated meshes and mocap come in).
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]


@dataclass
class Settings:
    fps: float = 24.0
    gravity: Vec3 = (0.0, 0.0, -9.81)  # Z up, metres
    seed: int = 0
    device: str | None = None  # None = best available ("cuda:0" on RTX, else "cpu")
    # cloth solver: "zozo" (ZOZO contact solver, the hero backend), "vbd" (Newton VBD, fast, two-way with
    # rigid bodies) or "auto" (ZOZO when it is installed and the scene suits it, else VBD)
    cloth_backend: str = "auto"
    # repeatable: bit-identical re-runs (for caches, renders and tests); fast: up to several times quicker
    # on the GPU while working. See core/determinism.py.
    repeatable: bool = False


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
    sound_material: str = "auto"  # acoustic material for the sound engine; auto = nearest by density
    weld: str = ""  # name of another rigid box this one is welded to (they move as one solid)


@dataclass
class Breakable:
    """A solid that breaks into pieces (destruction; see docs/DESTRUCTION.md).

    ``shape`` "box" is a box of ``half_extents``; "mesh" is a modeled solid: ``source`` (OBJ, USD or
    glTF/GLB; ``prim`` picks a mesh in a USD file) or inline ``points`` and ``triangles``, a closed
    surface in its own coordinates (``scale`` turns file units into metres). ``position`` and
    ``rotation`` (XYZ Euler, degrees) place it.

    It is broken before the shot starts into about ``pieces`` pieces in the pattern of ``style`` ("auto"
    takes the material's: concrete chunks, glass shards, wood splinters, stone slabs), crowded round
    ``impact`` (a world point) if given. ``detail`` roughens the broken faces (share of a piece's size).
    Neighbouring pieces are glued (``glue``) with the material's strength times ``strength``; the glue
    breaks where the forces in the shot exceed it. ``anchored`` glues the pieces resting on the ground
    or the tank floor to it.
    """

    name: str
    position: Vec3 = (0.0, 0.0, 0.0)
    half_extents: Vec3 = (0.5, 0.5, 0.5)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    material: str = "concrete"
    shape: str = "box"
    source: str = ""
    prim: str = ""
    points: tuple[Vec3, ...] = ()
    triangles: tuple[tuple[int, int, int], ...] = ()
    scale: float = 1.0
    density: float | None = None  # overrides the material's [kg/m^3]
    velocity: Vec3 = (0.0, 0.0, 0.0)
    pieces: int = 40
    style: str = "auto"
    seed: int = 0
    impact: Vec3 | None = None
    impact_focus: float = 1.0
    grain: Vec3 | None = None  # wood: along the grain; stone: across the bedding
    detail: float = 0.05
    strength: float = 1.0
    debris: float = 1.0  # small chunks thrown out at each break (x the usual amount)
    dust: float = 1.0  # dust puffed out at each break (x the material's usual amount)
    glue: bool = True
    anchored: bool = True
    solver: str = "rigid"
    sound_material: str = "auto"


@dataclass
class FluidBlock:
    """Axis-aligned block of fluid filled with particles at the given spacing."""

    name: str
    lo: Vec3
    hi: Vec3
    spacing: float = 0.04
    density: float = 1000.0
    viscosity: float = 0.01
    velocity: Vec3 = (0.0, 0.0, 0.0)  # initial velocity of every particle (fluid in a moving vessel)
    solver: str = "fluid"


@dataclass
class Panel:
    """A flat pattern piece. Outline points are (u, v) in metres, in order around the piece.

    Edge i runs from outline[i] to outline[i + 1] (the last edge closes the loop).
    Placement: (u, v) maps to local (x, y), then ``rotation`` (XYZ Euler,
    degrees) and ``position`` place it; ``wrap_radius`` > 0 rolls it around a
    body-sized cylinder first; with ``cone_apex`` (the v of the apex on the
    centre line u = 0) it rolls the panel onto a cone instead, as for a
    flared skirt or a cape (``wrap_radius`` is then the radius at v = 0).
    ``rings`` (each: v, centre x, centre y, half width, half depth, angle from, angle to) lays each
    row around the body's parts instead, as for trousers (see ``pattern.arrange``).
    ``spine`` (each: v, x, y, z) rolls the panel around a bent tube of ``wrap_radius`` whose centre line
    goes through those points, as for a sleeve on an arm bent at the elbow (``pattern.spine_points``).
    ``path`` (world x, y points) lays every row along that line by arc length from the outline's
    leftmost u instead, keeping the height ``place`` gives: a belt that winds round and overlaps itself.
    ``holes`` (each: u, v, size) punches square holes through the panel, as a belt's for a buckle's prong.
    ``curves`` (each: edge, c1 u, c1 v, c2 u, c2 v) bends outline edges into cubic Béziers between their
    corners, with those two control points: a scooped neckline, an armhole, a curved hem.
    ``darts`` (each: edge, at, width, depth) cut a wedge into a straight edge, ``width`` across where it
    meets the edge (its middle at share ``at`` along it) and ``depth`` in to its tip; sewing closes it, so the
    flat panel takes a curve (a waist or bust dart). The edge keeps its number, as one edge across the dart.
    ``inner_darts`` (each: u, v, width, length) cut a diamond out of the panel's inside, centred at (u, v),
    ``width`` across and ``length`` along v, and sew its sides shut: a fitted waist with no seam there.
    ``folds`` (each: u0, v0, u1, v1, angle) are straight internal lines the mesh follows, with the panel
    resting folded along them by ``angle`` degrees (the part left of the line, looking from (u0, v0) to
    (u1, v1), turns towards the panel's local +z): a turned-back cuff, a lapel, a pressed crease (ZOZO).
    ``layer`` overrides its garment's layer for this panel alone, as for a patch pocket over a front.
    """

    name: str
    outline: list[Vec2]
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    wrap_radius: float = 0.0
    material: str = "cotton"
    cone_apex: float | None = None
    rings: list[tuple[float, ...]] | None = None
    spine: list[tuple[float, float, float, float]] | None = None
    path: list[tuple[float, float]] | None = None
    holes: list[tuple[float, float, float]] | None = None  # (u, v, size): square holes, e.g. for a prong
    curves: list[tuple[float, float, float, float, float]] | None = None  # (edge, c1u, c1v, c2u, c2v): Bézier edges
    folds: list[tuple[float, float, float, float, float]] | None = None  # (u0, v0, u1, v1, degrees): fold lines
    darts: list[tuple[float, float, float, float]] | None = None  # (edge, at, width, depth): sewn-shut wedges
    layer: int | None = None  # None: the garment's layer
    inner_darts: list[tuple[float, float, float, float]] | None = None  # (u, v, width, length): sewn-shut diamonds


@dataclass
class Seam:
    """Sews edge ``a_edge`` of panel ``a`` to edge ``b_edge`` of panel ``b``.

    ``reverse`` (the usual case for two panels facing each other) joins the
    start of edge a to the end of edge b. The edges may differ in length: points pair at the same
    share of each edge, so the longer one gathers into the shorter (a ruffle, a gathered skirt).
    """

    a: str
    a_edge: int
    b: str
    b_edge: int
    reverse: bool = True
    stiffness: float = 2.0e3  # N/m per seam point while sewing


@dataclass
class Tack:
    """Stitches one point of a garment to another, as Marvelous Designer's tack: a cuff turned back, a
    cape's corner caught up, a drape held in a fold. ``a`` and ``b`` are "panel:edge:k" (point k along
    an outline edge from its start corner; negative k counts back from its end corner). Sewing pulls
    the two together and they stay joined."""

    a: str
    b: str
    stiffness: float = 2.0e3  # N/m while sewing (VBD); ZOZO closes it like a seam


@dataclass
class Garment:
    name: str
    panels: list[Panel] = field(default_factory=list)
    seams: list[Seam] = field(default_factory=list)
    resolution: float = 0.02  # target triangle edge length [m]
    sew_time: float = 0.5  # seconds at the start with frictionless contact so seams can close
    solver: str = "cloth"
    # rest size factors reached by the end of sewing (Marvelous Designer's shrinkage): weft across
    # the pattern (u), warp along it (v). A belt cut loose enough to start clear of the layers
    # under it shrinks across to cinch them.
    shrink_weft: float = 1.0
    shrink_warp: float = 1.0
    tacks: list[Tack] = field(default_factory=list)
    # inflation pressure [Pa] pushing every face outward (away from the garment's middle): a closed
    # garment puffs up like a pillow or a puffer jacket's baffles (ZOZO only)
    pressure: float = 0.0
    # layer order (Marvelous Designer's layers): 0 next to the body, higher numbers outside. A garment
    # starts clear of every lower layer under it (pushed out where its placement cut into one), and the
    # solver keeps the layers in order from there
    layer: int = 0
    # cloth thickness the contact keeps around this garment [m] (ZOZO's contact offset): stacked layers
    # sit this far apart, as thick wool over a shirt does. 0: the solver's thin default
    contact_offset: float = 0.0


@dataclass
class Strap:
    """A strip of sheet material from ``start`` to ``end``; ``across`` sets which way its width faces.

    ``path`` adds points the strap is laid through on its way from ``start`` to ``end`` (a polyline), so
    one can start threaded through a buckle and folded back. It rests flat and straight whatever its path.
    ``holes`` punches square holes on its centre line, for a buckle's prong.
    """

    name: str
    start: Vec3
    end: Vec3
    width: float = 0.025
    material: str = "leather"
    across: Vec3 | None = None  # default: horizontal, perpendicular to the strap
    resolution: float = 0.01
    solver: str = "cloth"
    path: tuple[Vec3, ...] = ()
    holes: tuple[tuple[float, float], ...] = ()  # (distance from start, size): square holes on the centre line


@dataclass
class Hardware:
    """A rigid piece riding on cloth (buckle, ring, clasp, plate).

    ``shape`` "box" is a solid box. "frame" is a buckle frame a strap can pass through: a rectangular
    ring in the local xy plane, ``bar`` wide, with its opening along local z (``slots`` 2 adds a centre
    bar along x, as on a slide; ``prong`` adds a buckle's tongue across a one-slot frame, through a hole
    in the strap). ``fixed`` holds the piece where it is (riveted to something solid); with ``keys`` a
    fixed piece is moved through them instead (a prong lifted out of the hole releases a latch).

    ``shape`` "mesh" is a modeled piece (a ring, a D-ring, a clasp, a plate): ``source`` is an OBJ, USD or glTF/GLB
    file (``prim`` picks a mesh in a USD file; empty takes the first), or ``points`` and ``triangles`` give
    it inline. Its coordinates are the piece's own, placed by ``position`` and ``rotation``; ``scale``
    turns file units into metres (USD files are read in metres already). The surface must be closed, so
    the piece has a volume and a mass; ``half_extents`` is not used.
    """

    name: str
    position: Vec3
    half_extents: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)  # XYZ Euler, degrees
    material: str = "steel"
    density: float | None = None  # overrides the material's density [kg/m^3]
    velocity: Vec3 = (0.0, 0.0, 0.0)
    solver: str = "cloth"
    shape: str = "box"
    bar: float = 0.004  # frame: width of its bars [m]
    slots: int = 1  # frame: 1 (a loop) or 2 (a slide with a centre bar)
    fixed: bool = False
    prong: float = 0.0  # frame only: width of a tongue across the slot, through a hole in the strap
    keys: list[Keyframe] = field(default_factory=list)  # fixed only: where it is moved to, and when
    source: str = ""  # mesh: an OBJ, USD or glTF/GLB file
    prim: str = ""  # mesh: the mesh prim in a USD file (default: the first)
    points: tuple[Vec3, ...] = ()  # mesh: inline vertices, in the piece's own coordinates
    triangles: tuple[tuple[int, int, int], ...] = ()  # mesh: inline triangles
    scale: float = 1.0  # mesh: file units to metres


@dataclass
class Attachment:
    """Pins part of a garment or strap to something.

    ``where``: for a strap "start" or "end"; for a garment "panel:edge"
    (an outline edge, e.g. "front:2") or "panel:edge:k" for one point, or "panel:@s" for the line
    across the panel at share s (0 to 1) of the way along its u (a belt held where it passes a buckle).
    ``target``: "world" (fixed in space), a Hardware name, or a collider
    object such as an AnimatedBox or RigidBox (the body drives the cloth).
    ``stiffness`` in N/m; ``None`` is a hard pin.
    ``length`` (straps only): also pin everything within this distance of the
    end, like a riveted or stitched patch. 0 pins only the end row, which acts
    as a hinge (a strap looped over a buckle bar).
    """

    object: str
    where: str
    target: str = "world"
    stiffness: float | None = None
    length: float = 0.0
    # collider targets: while sewing, pull the pinned points in towards the target's vertical axis
    # to this fraction of their starting distance (a gathered waistband or a drawstring)
    gather: float = 1.0
    # collider targets, one point only: slide the pinned point to this position in the target's own frame
    # while sewing (a waistband drawn onto the body, each point to its own place)
    slide_to: Vec3 | None = None


@dataclass
class Keyframe:
    time: float  # seconds
    position: Vec3
    rotation: Vec3 = (0.0, 0.0, 0.0)  # XYZ Euler, degrees


@dataclass
class AnimatedBox:
    """A box that follows keyframes (linear in position, slerp in rotation) and pushes other objects."""

    name: str
    half_extents: Vec3
    keys: list[Keyframe] = field(default_factory=list)
    solver: str = "anim"


@dataclass
class MeshCollider:
    """A triangle-mesh body the cloth collides with: a character's collision proxy, a prop, a set piece.

    From a USD file (``source``): an InsideOut character package or a shot that animates one. ``prim``
    picks the mesh; empty takes the one marked ``insideout:collider``. A skinned mesh is posed with
    UsdSkel at each time code, so the body deforms through the shot; ``start`` is the time code at
    t = 0 (default: the stage's start). Without a source, ``points`` and ``triangles`` give a still mesh.
    ``position`` moves the whole body. ``hold`` keeps the body at its first pose for that many seconds
    before the shot plays (dressing sews the outfit on in that time). Solved by the cloth solver itself
    (no coupling rule needed).
    """

    name: str
    source: str = ""
    prim: str = ""
    start: float | None = None
    position: Vec3 = (0.0, 0.0, 0.0)
    points: tuple[Vec3, ...] = ()
    triangles: tuple[tuple[int, int, int], ...] = ()
    friction: float = 0.5
    solver: str = "cloth"
    hold: float = 0.0


@dataclass
class Snap:
    """A snap, clasp or press stud: two points that join and hold, and can let go again.

    One half sits at ``a_where`` on cloth object ``a`` (a garment point "panel:edge:k", or a strap's
    "start" / "end"), the other at ``b_where`` on ``b``: another point of cloth, or a hardware piece
    (``b_where`` empty: the point of it nearest the first half). With ``engage_time`` the snap shuts at
    that time [s]; without, it shuts by itself the first time its halves come within ``distance`` of
    each other. The halves are then drawn together at a steady pace and held with ``stiffness`` [N/m].
    ``release_time`` opens it again. Solved on the ZOZO backend.
    """

    name: str
    a: str
    a_where: str
    b: str
    b_where: str = ""
    engage_time: float | None = None
    distance: float = 0.01
    release_time: float | None = None
    stiffness: float = 2000.0
    solver: str = "cloth"


@dataclass
class PoseKey:
    """A character pose at ``time`` [s]: ``{joint: [x, y, z] degrees}``, joint-local XYZ Euler on top of
    the rest (A) pose. Joints left out stay at rest. Between keys the angles blend smoothly."""

    time: float
    pose: dict[str, tuple[float, float, float]] = field(default_factory=dict)


@dataclass
class Character:
    """An anatomical character (packages/splatchar): bones, muscles, fat and sliding skin, simulated by the
    character solver as it moves through ``keys``.

    ``package`` is the character package's root USD layer (made by the char_* commands, e.g.
    char_create_mhr_character). ``keys`` animate the skeleton (none: it stands in its rest pose); the
    skin and fat follow with slide, sag and jiggle. ``tier`` "hero" runs the full field and skin sim,
    "background" fewer substeps, "crowd" the skinned field without dynamics, "far" plain skinning. ``flesh`` overrides single solver settings (see
    char_flesh_settings). ``position`` moves the whole character. ``output`` picks the final look,
    the posed mesh or the posed surfels; both stay available. One way: other objects do not push it.
    """

    name: str
    package: str
    keys: list[PoseKey] = field(default_factory=list)
    tier: str = "hero"
    flesh: dict[str, Any] = field(default_factory=dict)
    position: Vec3 = (0.0, 0.0, 0.0)
    output: str = "mesh"  # the final look: "mesh" (Cycles, Substance, cloth) or "surfels" (splat renderer)
    solver: str = "character"


CLOTH_KINDS = ("garments", "straps", "hardware", "animated_boxes", "mesh_colliders", "snaps")


@dataclass
class GasDomain:
    """A box of air the gas solver simulates smoke, heat and fire in (sparse: only busy parts cost memory).

    ``voxel_size`` sets the detail. ``closed`` lists the sides that are solid walls ("-z" is the ground);
    open sides let smoke leave. Temperatures are kelvin above ``ambient`` air: hot gas rises by the ideal
    gas law (its exact density deficit), times ``buoyancy``. ``vorticity`` adds back small swirls, ``dissipation`` [1/s]
    thins smoke, ``cooling`` [1/s] brings heat back to ambient. ``wind`` blows through the domain [m/s].
    """

    name: str
    lo: Vec3 = (-1.0, -1.0, 0.0)
    hi: Vec3 = (1.0, 1.0, 3.0)
    voxel_size: float = 0.05
    closed: tuple[str, ...] = ("-z",)
    ambient: float = 293.15  # K
    buoyancy: float = 1.0
    smoke_weight: float = 0.0  # how strongly soot sinks [m/s^2 per unit density]
    vorticity: float = 0.3
    dissipation: float = 0.0
    cooling: float = 0.6
    wind: Vec3 = (0.0, 0.0, 0.0)
    cfl: float = 1.0  # most voxels gas may travel per step; the solver adds steps to keep it
    max_steps: int = 8  # most gas steps per frame
    # combustion (used when a source emits fuel): fuel burns above ``ignition`` K over ambient at up to
    # ``burn_rate`` per second, heating by ``heat`` K per unit fuel, leaving ``soot`` and visible flame
    # that lasts ``flame_lifetime`` s, and swelling by ``expansion`` (fireballs billow, blasts push)
    ignition: float = 350.0
    burn_rate: float = 8.0
    heat: float = 1600.0
    max_temperature: float = 2200.0
    soot: float = 0.4
    flame_lifetime: float = 0.12
    expansion: float = 1.2
    # moving curl noise where it is hot: flicker and break-up finer than the voxels [m/s^2], swirl size [m]
    turbulence: float = 0.0
    turbulence_size: float = 0.25
    drag: float = 1.0  # how hard the gas pushes bodies coupled two-way to it (1 = real air drag)
    solver: str = "gas"


@dataclass
class GasSource:
    """Emits smoke, heat, fuel and push into a gas domain from a sphere or box.

    ``size`` is the radius (sphere: first value) or half extents (box). ``mode`` "max" keeps the
    source topped up to its values (a steady fire), "add" adds that much per second. ``noise`` (0..1)
    breaks the emission up with moving Perlin noise so it does not look like a stamped shape.
    ``start``/``end`` are frames (``end`` < 0: forever). ``velocity`` pushes the gas [m/s].
    ``attach_to`` names a rigid or animated box the source rides on (burning wreckage): ``center`` is then
    an offset in the box's own frame, and the source moves, turns and pushes gas with it.
    """

    name: str
    center: Vec3 = (0.0, 0.0, 0.3)
    size: Vec3 = (0.2, 0.2, 0.2)
    shape: str = "sphere"
    density: float = 1.0
    temperature: float = 300.0  # K above ambient
    fuel: float = 0.0
    velocity: Vec3 = (0.0, 0.0, 0.0)
    mode: str = "max"
    noise: float = 0.0
    noise_size: float = 0.25  # metres per noise feature
    start: int = 0
    end: int = -1
    attach_to: str = ""
    solver: str = "gas"


@dataclass
class MetalSheet:
    """A thin metal plate that dents, folds and tears out of its welds (hull plating; docs/DESTRUCTION.md, D4).

    A flat ``size`` (width, height) plate in its own x-y plane, placed by ``position`` and ``rotation``
    (degrees, XYZ). ``welded`` says which of its edges are welded into a frame: "all", "none", or any of
    "left", "right", "top", "bottom" (its -x, +x, +y and -y edges), comma separated; a welded edge is clamped
    (it holds rotation too) and lets go at ``weld_strength`` N per metre of seam (0 never)."""

    name: str
    position: Vec3 = (0.0, 0.0, 1.0)
    size: tuple[float, float] = (1.0, 1.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    thickness: float = 0.002  # m
    material: str = "sheet_steel"  # sheet_steel, aluminium, titanium
    resolution: float = 0.05  # m, triangle size
    welded: str = "all"
    weld_strength: float = 0.0  # N/m
    velocity: Vec3 = (0.0, 0.0, 0.0)
    solver: str = "metal"
    sound_material: str = "auto"


@dataclass
class Joint:
    """How two parts are held together, and how hard they are to pull apart (docs/DESTRUCTION.md, D2).

    ``a`` and ``b`` name rigid boxes or breakables ("world" holds a part in place). A breakable is joined
    through the pieces nearest the joint; "wall/12" names one piece. ``kind``: weld (a seam that tears at
    ``force_per_metre``), bolt, nail (``fasteners`` points that pop one by one at ``break_force`` each), glue
    (bonded faces, ``break_force`` in all), fixed, hinge (turns about ``axis``), ball, slider (moves along
    ``axis``), spring (``stiffness`` N/m). ``point`` is where it sits (world); unset, where the parts meet.
    Strength 0 never breaks."""

    name: str
    a: str
    b: str = "world"
    kind: str = "weld"
    point: Vec3 | None = None
    axis: Vec3 = (0.0, 0.0, 1.0)
    break_force: float = 0.0  # N (per fastener for bolts and nails)
    break_torque: float = 0.0  # N m
    force_per_metre: float = 0.0  # N/m of weld seam
    fasteners: int = 0  # bolts or nails; 0 = from spacing, else 4
    spacing: float = 0.0  # m between fasteners or weld bonds; 0 = automatic
    stiffness: float = 0.0  # N/m (springs; 0 = rigid for the others)


@dataclass
class Scene:
    settings: Settings = field(default_factory=Settings)
    tank: Tank | None = None
    rigid_boxes: list[RigidBox] = field(default_factory=list)
    breakables: list[Breakable] = field(default_factory=list)
    metal_sheets: list[MetalSheet] = field(default_factory=list)
    fluids: list[FluidBlock] = field(default_factory=list)
    garments: list[Garment] = field(default_factory=list)
    straps: list[Strap] = field(default_factory=list)
    hardware: list[Hardware] = field(default_factory=list)
    animated_boxes: list[AnimatedBox] = field(default_factory=list)
    mesh_colliders: list[MeshCollider] = field(default_factory=list)
    snaps: list[Snap] = field(default_factory=list)
    gas_domains: list[GasDomain] = field(default_factory=list)
    gas_sources: list[GasSource] = field(default_factory=list)
    characters: list[Character] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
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
    def _lists(self) -> dict[type, list]:
        return {
            RigidBox: self.rigid_boxes,
            Breakable: self.breakables,
            MetalSheet: self.metal_sheets,
            FluidBlock: self.fluids,
            Garment: self.garments,
            Strap: self.straps,
            Hardware: self.hardware,
            AnimatedBox: self.animated_boxes,
            MeshCollider: self.mesh_colliders,
            Snap: self.snaps,
            GasDomain: self.gas_domains,
            GasSource: self.gas_sources,
            Character: self.characters,
        }

    def objects(self) -> list:
        return [o for lst in self._lists().values() for o in lst]

    def object_names(self) -> list[str]:
        return [o.name for o in self.objects()]

    def find(self, name: str):
        for obj in self.objects():
            if obj.name == name:
                return obj
        raise KeyError(f"no object named {name!r}")

    def add(self, obj) -> None:
        if obj.name in self.object_names():
            raise ValueError(f"object {obj.name!r} already exists")
        try:
            self._lists()[type(obj)].append(obj)
        except KeyError:
            raise TypeError(type(obj)) from None

    def remove(self, name: str) -> None:
        obj = self.find(name)
        self._lists()[type(obj)].remove(obj)
        self.attachments = [a for a in self.attachments if name not in (a.object, a.target)]
        self.snaps = [sn for sn in self.snaps if name not in (sn.a, sn.b)]  # a snap goes with either half
        self.joints = [j for j in self.joints if name not in (j.a.split("/")[0], j.b.split("/")[0])]

    def colliders(self) -> list:
        """Objects other solvers see as colliders, in a fixed order: rigid boxes, then animated boxes."""
        return [*self.rigid_boxes, *self.animated_boxes]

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
            breakables=[breakable_from_dict(b) for b in data.get("breakables", [])],
            metal_sheets=[MetalSheet(**{k: _tup(v) for k, v in x.items()}) for x in data.get("metal_sheets", [])],
            fluids=[FluidBlock(**fix(f)) for f in data.get("fluids", [])],
            garments=[garment_from_dict(g) for g in data.get("garments", [])],
            straps=[
                Strap(**{**fix(x), **{k: tuple(tuple(q) for q in x.get(k, ())) for k in ("path", "holes")}})
                for x in data.get("straps", [])
            ],
            hardware=[hardware_from_dict(x) for x in data.get("hardware", [])],
            animated_boxes=[animated_box_from_dict(x) for x in data.get("animated_boxes", [])],
            mesh_colliders=[mesh_collider_from_dict(x) for x in data.get("mesh_colliders", [])],
            snaps=[Snap(**x) for x in data.get("snaps", [])],
            joints=[joint_from_dict(x) for x in data.get("joints", [])],
            gas_domains=[GasDomain(**fix(x)) for x in data.get("gas_domains", [])],
            gas_sources=[GasSource(**fix(x)) for x in data.get("gas_sources", [])],
            characters=[character_from_dict(x) for x in data.get("characters", [])],
            attachments=[Attachment(**{k: _tup(v) for k, v in x.items()}) for x in data.get("attachments", [])],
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


def retry_sharing(fn, *args, attempts: int = 40, wait: float = 0.025):
    """Call ``fn``, retrying for about a second on PermissionError.

    On Windows a file that another process (a virus scanner, the search indexer, a reader or a
    process that is just exiting) still has open cannot be opened, replaced or deleted for a moment.
    Elsewhere PermissionError is real, so it is raised at once."""
    for i in range(attempts):
        try:
            return fn(*args)
        except PermissionError:
            if os.name != "nt" or i == attempts - 1:
                raise
            time.sleep(wait)


def atomic_write_text(path: Path, text: str) -> None:
    """Write to a temporary file next to ``path``, flush it to disk, then rename it over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        retry_sharing(os.replace, tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _tup(v):
    return tuple(v) if isinstance(v, list) else v


def panel_from_dict(d: dict) -> Panel:
    d = dict(d)
    d["outline"] = [tuple(p) for p in d["outline"]]
    lists = ("outline", "rings", "spine", "path", "holes", "curves", "folds", "darts", "inner_darts")
    for k in lists[1:]:
        if d.get(k) is not None:
            d[k] = [tuple(r) for r in d[k]]
    return Panel(**{k: (v if k in lists else _tup(v)) for k, v in d.items()})


def garment_from_dict(d: dict) -> Garment:
    d = dict(d)
    d["panels"] = [p if isinstance(p, Panel) else panel_from_dict(p) for p in d.get("panels", [])]
    d["seams"] = [s if isinstance(s, Seam) else Seam(**s) for s in d.get("seams", [])]
    d["tacks"] = [t if isinstance(t, Tack) else Tack(**t) for t in d.get("tacks", [])]
    return Garment(**d)


def animated_box_from_dict(d: dict) -> AnimatedBox:
    d = {k: _tup(v) for k, v in d.items()}
    d["keys"] = [k if isinstance(k, Keyframe) else Keyframe(**{a: _tup(b) for a, b in k.items()}) for k in d.get("keys", [])]
    return AnimatedBox(**d)


def hardware_from_dict(d: dict) -> Hardware:
    d = {k: _tup(v) for k, v in d.items()}
    if "points" in d:
        d["points"] = tuple(tuple(float(c) for c in p) for p in d["points"])
    if "triangles" in d:
        d["triangles"] = tuple(tuple(int(i) for i in t) for t in d["triangles"])
    d["keys"] = [k if isinstance(k, Keyframe) else Keyframe(**{a: _tup(b) for a, b in k.items()}) for k in d.get("keys", [])]
    return Hardware(**d)


def breakable_from_dict(d: dict[str, Any]) -> Breakable:
    d = {k: _tup(v) for k, v in d.items()}
    d["points"] = tuple(tuple(float(c) for c in p) for p in d.get("points", ()))
    d["triangles"] = tuple(tuple(int(i) for i in t) for t in d.get("triangles", ()))
    return Breakable(**d)


def joint_from_dict(d: dict[str, Any]) -> Joint:
    return Joint(**{k: _tup(v) for k, v in d.items()})


def mesh_collider_from_dict(d: dict[str, Any]) -> MeshCollider:
    d = dict(d)
    d["points"] = tuple(tuple(float(c) for c in p) for p in d.get("points", ()))
    d["triangles"] = tuple(tuple(int(i) for i in t) for t in d.get("triangles", ()))
    if "position" in d:
        d["position"] = tuple(d["position"])
    return MeshCollider(**d)


def character_from_dict(d: dict[str, Any]) -> Character:
    d = dict(d)
    if "position" in d:
        d["position"] = tuple(d["position"])
    keys = []
    for k in d.get("keys", []):
        if not isinstance(k, PoseKey):
            k = dict(k)
            k["pose"] = {j: tuple(v) for j, v in dict(k.get("pose", {})).items()}
            k = PoseKey(**k)
        keys.append(k)
    d["keys"] = keys
    d["flesh"] = dict(d.get("flesh", {}))
    return Character(**d)
