# SPDX-License-Identifier: GPL-3.0-or-later
"""Parameter metadata: labels, units, hard limits and soft (slider) ranges.

Hard limits are enforced by the command API, so an agent gets a clear error
instead of a scene that explodes. Soft ranges are what the UI's sliders and
drag-scrubbing cover by default; typing a value can go past them up to the
hard limits.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

INF = float("inf")


@dataclass(frozen=True)
class ParamSpec:
    label: str
    unit: str = ""
    min: float = -INF
    max: float = INF
    soft_min: float = -1.0
    soft_max: float = 1.0
    step: float = 0.01
    decimals: int = 3
    vector: bool = False
    help: str = ""
    integer: bool = False
    choices: tuple[str, ...] = ()  # a pick from a list (shown as a drop-down) instead of a number
    text: bool = False  # a line of text (an attribute or group name, a pattern, an expression)
    max_len: int = 1024
    toggle: bool = False  # on/off (shown as a check box)

    def check(self, name: str, value) -> None:
        if self.text:
            if not isinstance(value, str):
                raise ValueError(f"{name} must be text, got {value!r}")
            if len(value) > self.max_len:
                raise ValueError(f"{name} is longer than {self.max_len} characters")
            return
        if self.toggle:
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false, got {value!r}")
            return
        if self.choices:
            if value not in self.choices:
                raise ValueError(f"{name} must be one of {', '.join(self.choices)}; got {value!r}")
            return
        if self.vector and not isinstance(value, (list, tuple)):
            raise ValueError(f"{name} needs 3 values (x, y, z), got {value!r}")
        values = list(value) if self.vector else [value]
        if self.vector and len(values) != 3:
            raise ValueError(f"{name} needs 3 values (x, y, z), got {len(values)}")
        for v in values:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ValueError(f"{name} must be a number, got {v!r}")
            if not math.isfinite(v):
                raise ValueError(f"{name} must be a finite number, got {v!r}")
            if self.integer and not isinstance(v, int):
                raise ValueError(f"{name} must be a whole number, got {v!r}")
            if not (self.min <= v <= self.max):
                raise ValueError(f"{name} = {v} is outside its limits [{_fmt(self.min)}, {_fmt(self.max)}] {self.unit}".rstrip())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["choices"] = list(self.choices)
        for k in ("min", "max"):
            if abs(d[k]) == INF:
                d[k] = None  # JSON has no infinity
        return d


def _fmt(v: float) -> str:
    return "∞" if v == INF else "-∞" if v == -INF else f"{v:g}"


# the sound engine's acoustic materials (audio/modal/materials.py; a test keeps the two lists equal)
SOUND_MATERIALS = ("auto", "ceramic", "glass", "wood", "plastic", "iron", "polycarbonate", "steel", "brass",
                   "aluminium", "titanium", "concrete", "stone", "leather", "rubber")  # fmt: skip

# destruction/materials.py and destruction/fracture.py (a test keeps these lists equal)
STRUCTURAL_MATERIALS = ("concrete", "brick", "stone", "sandstone", "glass", "cast_iron", "timber", "oak", "pine", "steel",
                        "spring_steel", "plasterboard", "sheet_steel", "aluminium", "titanium", "ice", "rust", "frost", "moss", "salt", "quartz")  # fmt: skip
FRACTURE_STYLES = ("auto", "voronoi", "concrete", "glass", "wood", "stone")

# Positions are limited to +-10 km: past that float32 loses centimetre precision.
_POS = dict(unit="m", min=-10_000.0, max=10_000.0, soft_min=-2.0, soft_max=2.0, step=0.01, vector=True)

_HEAT = {
    "material": ParamSpec("Hardens as", choices=("none", "aluminium", "steel", "cast_iron", "titanium", "ice"),
                          help="Molten metal (or water, as ice) that cools and sets solid; none = never freezes"),
    "temperature": ParamSpec("Temperature", "K", 0.0, 5000.0, 250.0, 2000.0, 1.0, 1,
                             help="How hot it starts (aluminium melts at 933 K, steel 1,783 K, ice 273 K)"),
    "ambient": ParamSpec("Air temperature", "K", 1.0, 2000.0, 200.0, 330.0, 1.0, 1,
                         help="The air and the tank it cools into"),
    "convection": ParamSpec("Air cooling", "W/m²K", 0.0, 10000.0, 0.0, 100.0, 1.0, 1,
                            help="Heat the air carries off its free surface per degree (still air ~10, a fan ~50)"),
    "emissivity": ParamSpec("Emissivity", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2,
                            help="How strongly it radiates heat (liquid aluminium ~0.1, oxidised steel ~0.8)"),
    "contact": ParamSpec("Contact cooling", "W/m²K", 0.0, 100000.0, 0.0, 10000.0, 10.0, 1,
                         help="Heat the floor and walls draw per degree where it rests on them (a steel mould "
                              "~2,000, sand ~300)"),
}
HEAT_DEFAULTS = {"material": "none", "temperature": 0.0, "ambient": 293.15, "convection": 10.0, "emissivity": 0.3,
                 "contact": 2000.0}

SPECS: dict[str, dict[str, ParamSpec]] = {
    "rigid_box": {
        "position": ParamSpec("Position", **_POS, help="Centre of the box at frame 0"),
        "half_extents": ParamSpec("Half size", "m", 0.005, 50.0, 0.01, 0.5, 0.005, vector=True,
                                  help="Half the box's width, depth and height"),
        "density": ParamSpec("Density", "kg/m³", 1.0, 50000.0, 50.0, 5000.0, 10.0, 1,
                             help="Water is 1000. Lighter boxes float, heavier ones sink"),
        "velocity": ParamSpec("Velocity", "m/s", -100.0, 100.0, -10.0, 10.0, 0.05, vector=True,
                              help="Initial linear velocity"),
        "sound_material": ParamSpec("Sound material", choices=SOUND_MATERIALS,
                                    help="What it sounds like when it hits, slides or rolls. "
                                         "auto picks the material nearest its density"),
    },
    "fluid_emitter": {
        "spacing": ParamSpec("Particle spacing", "m", 0.0005, 1.0, 0.002, 0.05, 0.001, 4,
                             help="Size of one liquid particle; about the drop size keeps one particle per drop"),
        "density": ParamSpec("Density", "kg/m³", 1.0, 50000.0, 500.0, 10000.0, 10.0, 1,
                             help="Rest density of the liquid (molten steel ~7000, aluminium ~2400)"),
        "viscosity": ParamSpec("Viscosity", "", 0.0, 10.0, 0.0, 0.2, 0.001, 4,
                               help="0 is thin like water; higher is syrupy"),
        "velocity": ParamSpec("Velocity", "m/s", -100.0, 100.0, -10.0, 10.0, 0.05, vector=True,
                              help="Velocity each particle is born with"),
        **_HEAT,
    },
    "fluid_block": {
        "lo": ParamSpec("Min corner", **_POS, help="Lower corner of the block of fluid"),
        "hi": ParamSpec("Max corner", **_POS, help="Upper corner of the block of fluid"),
        "spacing": ParamSpec("Particle spacing", "m", 0.005, 1.0, 0.02, 0.1, 0.005,
                             help="Smaller spacing = more particles, more detail, slower"),
        "density": ParamSpec("Density", "kg/m³", 1.0, 50000.0, 500.0, 2000.0, 10.0, 1,
                             help="Rest density of the fluid"),
        "viscosity": ParamSpec("Viscosity", "", 0.0, 10.0, 0.0, 0.2, 0.001, 4,
                               help="0 is thin like water; higher is syrupy"),
        "velocity": ParamSpec("Velocity", "m/s", -100.0, 100.0, -10.0, 10.0, 0.05, vector=True,
                              help="Initial velocity of the whole block (fluid carried in a moving vessel)"),
        **_HEAT,
    },
    "mpm_domain": {
        "lo": ParamSpec("Min corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Lower corner of the box the sand, snow or mud stays in"),
        "hi": ParamSpec("Max corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Upper corner of the box"),
        "cell": ParamSpec("Cell size", "m", 0.002, 2.0, 0.01, 0.1, 0.005, 4,
                          help="Detail: 8 particles a cell; half the cell = 8 times the particles"),
        "ground": ParamSpec("Ground", toggle=True, help="The ground (z = 0) holds the material when there is no tank"),
        "friction": ParamSpec("Friction", "", 0.0, 5.0, 0.0, 1.5, 0.05, 2,
                              help="Friction of the ground and the domain's sides"),
    },
    "mpm_body": {
        "material": ParamSpec("Material", choices=("sand", "powder_snow", "packed_snow", "mud", "jelly"),
                              help="sand: dry grains that pile and pour; powder snow: fresh and light, boots sink "
                                   "in and it puffs apart; packed snow: snowballs and trodden snow, holds prints and "
                                   "breaks in clumps; mud: flows once pushed past its yield stress; jelly: springs "
                                   "back"),
        "shape": ParamSpec("Shape", choices=("box", "sphere"), help="Fill the box, or the ball inside it"),
        "lo": ParamSpec("Min corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Lower corner of the body"),
        "hi": ParamSpec("Max corner", "m", -10_000.0, 10_000.0, -2.0, 2.0, 0.01, vector=True,
                        help="Upper corner of the body"),
        "velocity": ParamSpec("Velocity", "m/s", -100.0, 100.0, -10.0, 10.0, 0.05, vector=True,
                              help="Starting velocity of the whole body (a thrown snowball)"),
        "density": ParamSpec("Density", "kg/m³", 0.0, 50000.0, 0.0, 3000.0, 10.0, 1,
                             help="0: the material's own (sand 1600, snow 400, mud 1700)"),
        "stiffness": ParamSpec("Stiffness", "Pa", 0.0, 1.0e9, 0.0, 1.0e6, 1000.0, 0,
                               help="Young's modulus; 0: the material's own. Stiffer = more substeps"),
        "poisson": ParamSpec("Poisson ratio", "", 0.0, 0.49, 0.0, 0.45, 0.01, 2, help="0: the material's own"),
        "friction_angle": ParamSpec("Friction angle", "°", 0.0, 60.0, 0.0, 45.0, 0.5, 1,
                                    help="Sand: how steep it piles (about its angle of repose); 0: 32°"),
        "yield_stress": ParamSpec("Yield stress", "Pa", 0.0, 1.0e6, 0.0, 1000.0, 1.0, 1,
                                  help="Mud: the shear stress it holds before it flows; 0: 1 kPa"),
        "viscosity": ParamSpec("Viscosity", "Pa·s", 0.0, 1.0e5, 0.0, 200.0, 0.5, 2,
                               help="Mud: how thick it flows once yielding; 0: 20 Pa·s"),
        "flow_index": ParamSpec("Flow index", "", 0.0, 2.0, 0.0, 1.5, 0.05, 2,
                                help="Mud: 1 flows evenly (Bingham), below 1 thins the faster it flows; 0: 1"),
        "hardening": ParamSpec("Hardening", "", 0.0, 30.0, 0.0, 20.0, 0.5, 1,
                               help="Snow: how fast it gets harder as it packs (xi); 0: the snow's own (4.5)"),
        "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True,
                          help="Jitter of the particles' places (different grains, same body)"),
    },

    "gas_domain": {
        "lo": ParamSpec("Min corner", **_POS, help="Lower corner of the box of air"),
        "hi": ParamSpec("Max corner", **_POS, help="Upper corner of the box of air"),
        "voxel_size": ParamSpec("Voxel size", "m", 0.001, 10.0, 0.01, 0.2, 0.005, 4,
                                help="Detail: smaller voxels = finer smoke, more memory, slower"),
        "ambient": ParamSpec("Air temperature", "K", 1.0, 2000.0, 200.0, 330.0, 1.0, 1,
                             help="Temperature of the surrounding air (293 K = 20 °C)"),
        "buoyancy": ParamSpec("Buoyancy", "", 0.0, 50.0, 0.0, 3.0, 0.05, 2,
                              help="How hard heat lifts the gas; 1 is physical"),
        "smoke_weight": ParamSpec("Smoke weight", "", 0.0, 100.0, 0.0, 5.0, 0.05, 2,
                                  help="How much soot pulls the gas down (dust sinks, steam does not)"),
        "vorticity": ParamSpec("Vorticity", "", 0.0, 20.0, 0.0, 2.0, 0.05, 2,
                               help="Adds back small swirls the grid smooths away"),
        "dissipation": ParamSpec("Dissipation", "1/s", 0.0, 100.0, 0.0, 2.0, 0.05, 2,
                                 help="How fast smoke thins out (0 = never)"),
        "cooling": ParamSpec("Cooling", "1/s", 0.0, 100.0, 0.0, 5.0, 0.05, 2,
                             help="How fast heat fades back to the air temperature"),
        "wind": ParamSpec("Wind", "m/s", -200.0, 200.0, -10.0, 10.0, 0.1, vector=True,
                          help="Steady wind through the domain"),
        "cfl": ParamSpec("CFL", "voxels", 0.1, 20.0, 0.5, 4.0, 0.1, 2,
                         help="Most voxels the gas may move per step; lower is more accurate, slower"),
        "max_steps": ParamSpec("Max steps", "per frame", 1, 64, 1, 16, 1, 0, integer=True,
                               help="Upper limit on gas steps per frame"),
        "ignition": ParamSpec("Ignition", "K", 0.0, 5000.0, 100.0, 800.0, 10.0, 0,
                              help="Heat above the air at which fuel starts burning"),
        "burn_rate": ParamSpec("Burn rate", "1/s", 0.001, 1000.0, 1.0, 40.0, 0.5, 2,
                               help="How fast hot fuel burns"),
        "heat": ParamSpec("Heat release", "K", 0.001, 20000.0, 200.0, 4000.0, 50.0, 0,
                          help="Heat added per unit of fuel burned"),
        "max_temperature": ParamSpec("Max temperature", "K", 1.0, 20000.0, 500.0, 4000.0, 50.0, 0,
                                     help="Hottest the flame gets above the air"),
        "soot": ParamSpec("Soot", "", 0.0, 100.0, 0.0, 2.0, 0.05, 2,
                          help="Smoke left per unit of fuel burned (0 = a clean, magic flame)"),
        "flame_lifetime": ParamSpec("Flame lifetime", "s", 0.001, 10.0, 0.02, 1.0, 0.01, 3,
                                    help="How long burning gas stays visibly lit"),
        "expansion": ParamSpec("Expansion", "", 0.0, 1000.0, 0.0, 10.0, 0.1, 2,
                               help="How much burning gas swells: billowing fireballs, blasts"),
        "turbulence": ParamSpec("Turbulence", "m/s²", 0.0, 1000.0, 0.0, 30.0, 0.5, 2,
                                help="Flicker and break-up where it is hot"),
        "turbulence_size": ParamSpec("Turbulence size", "m", 0.001, 100.0, 0.02, 2.0, 0.01, 3,
                                     help="Size of the turbulent swirls"),
        "drag": ParamSpec("Drag on bodies", "", 0.0, 100.0, 0.0, 3.0, 0.05, 2,
                          help="How hard the gas pushes bodies coupled two-way to it (1 = real air)"),
        "look": ParamSpec("Look", choices=("smoke", "soot"),
                          help="smoke: pale wood smoke or steam that light passes through (albedo 0.9); "
                               "soot: dark smoke from oil or wreckage fires (albedo 0.5)"),
        "subgrid": ParamSpec("Subgrid turbulence", choices=("deardorff", "none"),
                             help="deardorff: heat and smoke mix into the air as in real turbulent plumes; "
                                  "none: only the grid mixes (hot columns rise without spreading)"),
        "advection": ParamSpec("Advection", choices=("conservative", "maccormack"),
                               help="conservative: smoke, heat and fuel keep their mass as they move; maccormack: "
                                    "the sharper backtrace of older shots, which loses smoke where it piles up"),
    },
    "gas_source": {
        "center": ParamSpec("Centre", **_POS, help="Middle of the emitter (an offset in the body's frame when it rides on one)"),
        "size": ParamSpec("Size", "m", 0.0001, 1000.0, 0.01, 2.0, 0.01, vector=True,
                          help="Radius (sphere: first value) or half size (box)"),
        "shape": ParamSpec("Shape", choices=("sphere", "box"), help="Emitter shape"),
        "density": ParamSpec("Smoke", "", 0.0, 1000.0, 0.0, 5.0, 0.05, 2, help="Smoke it emits"),
        "temperature": ParamSpec("Heat", "K", -1000.0, 20000.0, 0.0, 2000.0, 10.0, 0,
                                 help="Heat above the air it emits"),
        "fuel": ParamSpec("Fuel", "", 0.0, 1000.0, 0.0, 5.0, 0.05, 2, help="Fuel it emits; hot fuel burns"),
        "velocity": ParamSpec("Push", "m/s", -500.0, 500.0, -20.0, 20.0, 0.1, vector=True,
                              help="Velocity it gives the gas"),
        "mode": ParamSpec("Mode", choices=("max", "add"),
                          help="max keeps the source topped up to its values; add pours that much in per second"),
        "noise": ParamSpec("Noise", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                           help="Breaks the emission up with moving noise"),
        "noise_size": ParamSpec("Noise size", "m", 0.0001, 100.0, 0.01, 2.0, 0.01, 3, help="Size of the noise"),
        "start": ParamSpec("Start frame", "", 0, 10**7, 0, 240, 1, 0, integer=True, help="First frame it emits"),
        "end": ParamSpec("End frame", "", -1, 10**7, -1, 240, 1, 0, integer=True,
                         help="Frame it stops (-1 = never)"),
        "attach_to": ParamSpec("Ride on", text=True,
                               help="Name of a rigid or animated box it moves with (empty = stays put)"),
        "heat_release": ParamSpec("Heat release", "kW", 0.0, 1.0e7, 0.0, 500.0, 1.0, 1,
                                  help="Heat it pours in, as a fire's heat release rate (a campfire is about 50 kW). The "
                                       "plume is resolved when the voxel is below a fifth of D* = 0.06 Q^0.4 m "
                                       "(Q in kW): 2.5 cm for 6 kW, 6 cm for 50 kW"),
        "inflow_turbulence": ParamSpec("Inflow turbulence", "", 0.0, 2.0, 0.0, 0.5, 0.01, 2,
                                       help="Swirl at the source as a fraction of its speed; 0.3 matches measured "
                                            "plumes (Shabbir & George)"),
    },
    "breakable": {
        "position": ParamSpec("Position", **_POS, help="Centre of the solid at frame 0"),
        "half_extents": ParamSpec("Half size", "m", 0.005, 50.0, 0.05, 2.0, 0.01, vector=True,
                                  help="Half the solid's width, depth and height"),
        "rotation": ParamSpec("Rotation", "°", -360.0, 360.0, -180.0, 180.0, 1.0, 1, vector=True,
                              help="XYZ Euler angles in degrees"),
        "material": ParamSpec("Material", choices=STRUCTURAL_MATERIALS,
                              help="What it is made of: sets weight, strength and how it breaks"),
        "density": ParamSpec("Density", "kg/m³", 0.0, 50000.0, 0.0, 8000.0, 10.0, 1,
                             help="0 takes the material's own"),
        "velocity": ParamSpec("Velocity", "m/s", -1000.0, 1000.0, -20.0, 20.0, 0.1, vector=True,
                              help="Initial linear velocity of every piece"),
        "pieces": ParamSpec("Pieces", "", 1, 5000, 2, 300, 1, 0, integer=True,
                            help="About how many pieces it breaks into"),
        "style": ParamSpec("Break style", choices=FRACTURE_STYLES,
                           help="Pattern of the cracks. auto takes the material's: concrete chunks, glass shards, "
                                "wood splinters, stone slabs"),
        "seed": ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True,
                          help="Another seed gives another break with the same look"),
        "impact": ParamSpec("Impact point", **_POS, help="World point the break centres on: smaller pieces "
                                                          "near it"),
        "impact_focus": ParamSpec("Impact focus", "", 0.0, 4.0, 0.0, 2.0, 0.05, 2,
                                  help="How strongly pieces crowd round the impact point; 0 = evenly spread"),
        "grain": ParamSpec("Grain", "", -1.0, 1.0, -1.0, 1.0, 0.05, 2, vector=True,
                           help="Wood: direction of the grain; stone: across the layers. (0, 0, 0) = automatic"),
        "detail": ParamSpec("Inside detail", "", 0.0, 0.5, 0.0, 0.2, 0.005, 3,
                            help="How rough the broken faces are, as a share of a piece's size"),
        "strength": ParamSpec("Strength", "", 1e-6, 1000.0, 0.001, 10.0, 0.01, 4,
                              help="Times the material's real strength. Lower breaks more easily"),
        "debris": ParamSpec("Debris", "", 0.0, 20.0, 0.0, 5.0, 0.1, 2,
                            help="Small chunks thrown out where the glue breaks (times the usual amount; 0 for none)"),
        "dust": ParamSpec("Dust", "", 0.0, 20.0, 0.0, 5.0, 0.1, 2,
                          help="Dust puffed out where the glue breaks (times the material's usual amount; 0 for none)"),
        "glue": ParamSpec("Glue", choices=("on", "off"), help="on: pieces hold together until forces break them; "
                                                              "off: they fall apart at once"),
        "anchored": ParamSpec("Anchored", choices=("on", "off"),
                              help="on: pieces resting on the ground are glued to it"),
        "sound_material": ParamSpec("Sound material", choices=SOUND_MATERIALS,
                                    help="What the pieces sound like; auto takes the material's"),
        "inside": ParamSpec("Inside", text=True, max_len=4096,
                            help="Rings or layers inside it (JSON: kind rings or layers, origin, axis, spacing in "
                                 "metres, in its own frame): broken faces show them, and wood rings guide its "
                                 "cracks. Field Inside nodes fill it in"),
    },
    "settings": {
        "fps": ParamSpec("Frame rate", "fps", 1.0, 1000.0, 12.0, 120.0, 1.0, 2),
        "gravity": ParamSpec("Gravity", "m/s²", -100.0, 100.0, -20.0, 20.0, 0.1, 2, vector=True,
                             help="Z is up. Earth is (0, 0, -9.81)"),
    },
}

# MPM Body version 1: "snow" is Stomakhin et al. 2013's snow (kept for scenes made with it)
MPM_BODY_V1 = {
    **SPECS["mpm_body"],
    "material": ParamSpec("Material", choices=("sand", "snow", "mud", "jelly"),
                          help="sand: dry grains that pile and pour; snow: packs, holds prints, breaks in "
                               "clumps; mud: flows once pushed past its yield stress; jelly: springs back"),
    "hardening": ParamSpec("Hardening", "", 0.0, 30.0, 0.0, 20.0, 0.5, 1,
                           help="Snow: how much stiffer it gets as it packs; 0: 10"),
}


# Objects that live in the scene, not in the node graph: their specs label and limit the app's fields only
# (commands check them with the object's own check, e.g. solvers/metal_shell.check_sheet).
SCENE_SPECS: dict[str, dict[str, ParamSpec]] = {
    "metal_sheet": {
        "position": ParamSpec("Position", **_POS, help="Centre of the plate at frame 0"),
        "size": ParamSpec("Size", "m", 0.01, 50.0, 0.1, 4.0, 0.01, vector=True, help="Width and height of the plate"),
        "rotation": ParamSpec("Rotation", "°", -360.0, 360.0, -180.0, 180.0, 1.0, 1, vector=True,
                              help="XYZ Euler angles in degrees; unrotated, the plate lies flat"),
        "thickness": ParamSpec("Thickness", "m", 1e-4, 0.05, 5e-4, 0.01, 1e-4, 4,
                               help="Hull plating is 1 to 6 mm; thinner dents and folds sooner"),
        "material": ParamSpec("Material", choices=("sheet_steel", "aluminium", "titanium"),
                              help="Sets weight, stiffness and where it starts to bend for good"),
        "resolution": ParamSpec("Resolution", "m", 0.005, 1.0, 0.01, 0.2, 0.005, 3,
                                help="Triangle size: smaller folds sharper, slower"),
        "welded": ParamSpec("Welded edges", text=True, max_len=64,
                            help="all, none, or any of left, right, top, bottom (comma separated)"),
        "weld_strength": ParamSpec("Weld strength", "N/m", 0.0, 1e9, 0.0, 1e6, 1000.0, 0,
                                   help="Force per metre of seam that tears a weld; 0 never lets go"),
        "velocity": ParamSpec("Velocity", "m/s", -1000.0, 1000.0, -20.0, 20.0, 0.1, vector=True,
                              help="Initial velocity of the whole plate"),
        "sound_material": ParamSpec("Sound material", choices=SOUND_MATERIALS,
                                    help="What its folds sound like; auto follows the material"),
    },
}


def spec(kind: str, param: str) -> ParamSpec | None:
    return SPECS.get(kind, SCENE_SPECS.get(kind, {})).get(param)


def validate(kind: str, param: str, value) -> None:
    """Check one parameter value. Unknown params pass (callers hand over whole objects);
    an unknown kind is a bug in the caller, so it fails loudly instead of checking nothing."""
    if kind not in SPECS:
        raise KeyError(f"no parameter specs for {kind!r}")
    s = spec(kind, param)
    if s is not None:
        s.check(param, value)
