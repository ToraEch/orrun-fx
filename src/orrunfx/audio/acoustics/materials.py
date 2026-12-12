# SPDX-License-Identifier: GPL-3.0-or-later
"""Acoustic materials, keyed by the same preset names as the physical material library.

A modelled part already names a physical preset (``sheet_steel``, ``concrete``, ``denim``; see
docs/SIM_READY_MODELING.md and ``orrunfx.cloth.materials``). The acoustics baker looks the same name up
here, so tagging a part once sets how it moves, how it looks and how it sounds.

Values are per Steam Audio band (centres 400 Hz, 2.5 kHz, 15 kHz):

* ``absorption``   fraction of energy a surface absorbs on reflection (0 to 1)
* ``scattering``   fraction of reflected energy scattered diffusely (0 specular, 1 fully diffuse)
* ``transmission`` fraction of energy that passes through, for occlusion of the direct sound

Rows marked ``steam`` are Steam Audio's own published defaults (phonon.h). The others are rounded starting
points from standard absorption tables (500 Hz -> low band, 2 kHz -> mid band, 4 to 8 kHz -> high band),
meant to be tuned per set by ear or against a measured RT60.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

Bands = tuple[float, float, float]


@dataclass(frozen=True)
class AcousticMaterial:
    name: str
    absorption: Bands
    scattering: float
    transmission: Bands
    source: str = "table"

    def __post_init__(self):
        for k in ("absorption", "transmission"):
            v = getattr(self, k)
            if len(v) != 3 or not all(0.0 <= x <= 1.0 for x in v):
                raise ValueError(f"{self.name}: {k} must be three values between 0 and 1, got {v}")
        if not 0.0 <= self.scattering <= 1.0:
            raise ValueError(f"{self.name}: scattering must be between 0 and 1")


def _m(name, a, s, t, source="table"):
    return AcousticMaterial(name, tuple(a), s, tuple(t), source)


# Steam Audio's defaults (phonon.h, v4.8.1)
_STEAM = [
    _m("generic", (0.10, 0.20, 0.30), 0.05, (0.100, 0.050, 0.030), "steam"),
    _m("brick", (0.03, 0.04, 0.07), 0.05, (0.015, 0.015, 0.015), "steam"),
    _m("concrete", (0.05, 0.07, 0.08), 0.05, (0.015, 0.002, 0.001), "steam"),
    _m("ceramic", (0.01, 0.02, 0.02), 0.05, (0.060, 0.044, 0.011), "steam"),
    _m("gravel", (0.60, 0.70, 0.80), 0.05, (0.031, 0.012, 0.008), "steam"),
    _m("carpet", (0.24, 0.69, 0.73), 0.05, (0.020, 0.005, 0.003), "steam"),
    _m("glass", (0.06, 0.03, 0.02), 0.05, (0.060, 0.044, 0.011), "steam"),
    _m("plaster", (0.12, 0.06, 0.04), 0.05, (0.056, 0.056, 0.004), "steam"),
    _m("wood", (0.11, 0.07, 0.06), 0.05, (0.070, 0.014, 0.005), "steam"),
    _m("metal", (0.20, 0.07, 0.06), 0.05, (0.200, 0.025, 0.010), "steam"),
    _m("rock", (0.13, 0.20, 0.24), 0.05, (0.015, 0.002, 0.001), "steam"),
]

# Further surfaces a film set needs (rounded table values)
_MORE = [
    _m("plasterboard", (0.10, 0.05, 0.05), 0.05, (0.080, 0.030, 0.010)),
    _m("tile", (0.01, 0.02, 0.02), 0.05, (0.010, 0.005, 0.002)),
    _m("marble", (0.01, 0.02, 0.02), 0.05, (0.005, 0.002, 0.001)),
    _m("asphalt", (0.03, 0.05, 0.07), 0.10, (0.005, 0.002, 0.001)),
    _m("soil", (0.40, 0.60, 0.70), 0.30, (0.005, 0.002, 0.001)),
    _m("grass", (0.25, 0.55, 0.60), 0.40, (0.010, 0.005, 0.002)),
    _m("sand", (0.40, 0.55, 0.60), 0.30, (0.005, 0.002, 0.001)),
    _m("snow", (0.55, 0.85, 0.90), 0.30, (0.050, 0.020, 0.010)),
    _m("ice", (0.02, 0.03, 0.04), 0.05, (0.020, 0.010, 0.005)),
    _m("water", (0.01, 0.02, 0.02), 0.05, (0.002, 0.001, 0.001)),
    _m("foliage", (0.20, 0.40, 0.50), 0.70, (0.500, 0.300, 0.200)),
    _m("curtain_heavy", (0.50, 0.70, 0.65), 0.20, (0.300, 0.100, 0.050)),
    _m("curtain_light", (0.15, 0.40, 0.50), 0.20, (0.600, 0.400, 0.300)),
    _m("upholstery", (0.60, 0.80, 0.80), 0.30, (0.100, 0.050, 0.020)),
    _m("acoustic_tile", (0.60, 0.80, 0.75), 0.20, (0.050, 0.020, 0.010)),
    _m("acoustic_foam", (0.50, 0.90, 0.90), 0.30, (0.100, 0.050, 0.020)),
    _m("wood_floor", (0.10, 0.06, 0.06), 0.05, (0.050, 0.010, 0.005)),
    _m("plywood", (0.17, 0.10, 0.11), 0.05, (0.080, 0.020, 0.010)),
    _m("metal_thin", (0.15, 0.05, 0.05), 0.05, (0.300, 0.080, 0.030)),
    _m("people", (0.60, 0.85, 0.85), 0.50, (0.300, 0.200, 0.100)),
    _m("open_air", (1.00, 1.00, 1.00), 0.00, (1.000, 1.000, 1.000)),
]

LIBRARY: dict[str, AcousticMaterial] = {m.name: m for m in _STEAM + _MORE}

# Physical preset names (cloth library, sim-ready structural presets) -> acoustic material.
ALIASES: dict[str, str] = {
    # structural presets (docs/SIM_READY_MODELING.md)
    "sheet_steel": "metal_thin", "structural_steel": "metal", "steel": "metal", "steel_plate": "metal",
    "aluminium_sheet": "metal_thin", "aluminium": "metal", "aluminum": "metal", "cast_iron": "metal",
    "brass": "metal", "titanium": "metal", "timber": "wood", "oak": "wood", "pine": "wood",
    "drywall": "plasterboard", "wall_drywall_stud": "plasterboard", "plastic": "generic", "stone": "rock",
    "granite": "rock", "cobblestone": "rock", "dirt": "soil", "mud": "soil", "earth": "soil",
    "porcelain": "ceramic", "linoleum": "generic", "vinyl": "generic", "rubber": "generic", "leather": "upholstery",
    # cloth (a hanging sheet of fabric behaves like a curtain)
    "silk": "curtain_light", "cotton": "curtain_light", "linen": "curtain_light", "spandex": "curtain_light",
    "wool": "curtain_heavy", "canvas": "curtain_heavy", "denim": "curtain_heavy", "cryosuit_shell": "curtain_light",
    "nylon_webbing": "curtain_light",
}  # fmt: skip


def _key(name: str) -> str:
    name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)  # OakTable -> Oak_Table
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def get(name: str) -> AcousticMaterial:
    """The acoustic material for a library or physical preset name. Raises KeyError for unknown names."""
    k = _key(name)
    if k in LIBRARY:
        return LIBRARY[k]
    if k in ALIASES:
        return LIBRARY[ALIASES[k]]
    raise KeyError(f"no acoustic material {name!r}; known: {', '.join(sorted(LIBRARY))}")


_WORDS = sorted({*LIBRARY, *ALIASES}, key=len, reverse=True)


def guess(label: str, default: str = "generic") -> tuple[AcousticMaterial, bool]:
    """Best acoustic material for a free-form name (a Blender material or object name such as
    ``Concrete_Wall.001`` or ``M_brick_red``). Returns (material, exact): exact is False when it fell back."""
    k = _key(label)
    try:
        return get(k), True
    except KeyError:
        pass
    padded = f"_{k}_"
    for w in _WORDS:  # longest first, so "sheet_steel" wins over "steel"
        if f"_{w}_" in padded:
            return get(w), True
    for w in _WORDS:
        if len(w) >= 4 and w in k:
            return get(w), True
    return get(default), False


def with_overrides(base: AcousticMaterial, **over) -> AcousticMaterial:
    d = asdict(base)
    for k, v in over.items():
        if k not in ("absorption", "scattering", "transmission"):
            raise ValueError(f"unknown acoustic override {k!r}")
        d[k] = tuple(v) if isinstance(v, list | tuple) else v
    d["source"] = "override"
    return AcousticMaterial(**d)


def library() -> dict:
    return {"bands_hz": [400, 2500, 15000], "materials": {n: asdict(m) for n, m in LIBRARY.items()},
            "aliases": dict(ALIASES)}
