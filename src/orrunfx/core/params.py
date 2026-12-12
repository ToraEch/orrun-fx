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
STRUCTURAL_MATERIALS = ("concrete", "brick", "stone", "glass", "cast_iron", "timber", "plasterboard",
                        "sheet_steel", "aluminium", "titanium")  # fmt: skip
FRACTURE_STYLES = ("auto", "voronoi", "concrete", "glass", "wood", "stone")

# Positions are limited to +-10 km: past that float32 loses centimetre precision.
_POS = dict(unit="m", min=-10_000.0, max=10_000.0, soft_min=-2.0, soft_max=2.0, step=0.01, vector=True)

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
    },
    "settings": {
        "fps": ParamSpec("Frame rate", "fps", 1.0, 1000.0, 12.0, 120.0, 1.0, 2),
        "gravity": ParamSpec("Gravity", "m/s²", -100.0, 100.0, -20.0, 20.0, 0.1, 2, vector=True,
                             help="Z is up. Earth is (0, 0, -9.81)"),
    },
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
