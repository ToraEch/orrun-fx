# SPDX-License-Identifier: GPL-3.0-or-later
"""Structural materials: how solid parts break, bend and sound.

Starting points from engineering tables (rounded, SI), as listed in docs/SIM_READY_MODELING.md:

* ``density``     kg/m^3
* ``youngs``      Pa, Young's modulus
* ``poisson``     Poisson ratio
* ``tensile``     Pa, stress at which the material cracks when pulled apart
* ``compressive`` Pa, stress at which it crushes
* ``shear``       Pa, stress at which it cracks when sheared (about half to one tensile for brittle solids)
* ``yield_stress`` Pa, where ductile metal starts to bend for good (0 for brittle materials)
* ``behaviour``   rigid, brittle (shatters), ductile (bends, dents, tears), splinter (wood), crumble (concrete)
* ``style``       the fracture pattern the material breaks into by default (see fracture.py)
* ``sound``       acoustic material name in the sound engine (audio/modal/materials.py)

Strengths are those of the bulk material. A glued piece holds with ``strength x facet area``, so a
wall of fist-sized concrete chunks takes the force a real wall would. Shots that want an easier break
scale it down per object (``Breakable.strength``), as an artist would in any destruction tool.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

BEHAVIOURS = ("rigid", "brittle", "ductile", "splinter", "crumble")


@dataclass(frozen=True)
class StructuralMaterial:
    name: str
    density: float
    youngs: float
    poisson: float
    tensile: float
    compressive: float
    shear: float
    behaviour: str
    style: str
    sound: str
    yield_stress: float = 0.0
    friction: float = 0.6
    restitution: float = 0.1
    look: str = ""
    interior: str = ""  # look of freshly broken faces


STRUCTURAL: dict[str, StructuralMaterial] = {
    m.name: m
    for m in [
        StructuralMaterial("concrete", 2400.0, 3.0e10, 0.20, 3.0e6, 3.0e7, 3.0e6, "crumble", "concrete", "concrete",
                           friction=0.7, look="concrete", interior="concrete_broken"),
        StructuralMaterial("brick", 1900.0, 1.5e10, 0.20, 2.0e6, 2.0e7, 2.0e6, "brittle", "concrete", "stone",
                           friction=0.7, look="brick", interior="brick_broken"),
        StructuralMaterial("stone", 2700.0, 5.0e10, 0.25, 8.0e6, 1.0e8, 6.0e6, "brittle", "stone", "stone",
                           friction=0.6, look="granite", interior="granite_broken"),
        StructuralMaterial("glass", 2500.0, 7.0e10, 0.22, 4.0e7, 1.0e9, 3.0e7, "brittle", "glass", "glass",
                           friction=0.4, restitution=0.2, look="glass", interior="glass"),
        StructuralMaterial("cast_iron", 7200.0, 1.0e11, 0.26, 2.0e8, 8.0e8, 2.0e8, "brittle", "voronoi", "iron",
                           friction=0.4, look="cast_iron", interior="cast_iron_broken"),
        StructuralMaterial("timber", 600.0, 1.1e10, 0.30, 4.0e7, 3.0e7, 8.0e6, "splinter", "wood", "wood",
                           friction=0.5, look="oak", interior="oak_split"),
        StructuralMaterial("plasterboard", 700.0, 2.0e9, 0.20, 1.0e6, 3.0e6, 1.0e6, "brittle", "concrete", "plastic",
                           friction=0.6, look="plaster", interior="gypsum"),
        StructuralMaterial("sheet_steel", 7850.0, 2.0e11, 0.29, 4.0e8, 4.0e8, 2.4e8, "ductile", "voronoi", "steel",
                           yield_stress=2.5e8, friction=0.4, look="brushed_steel", interior="steel_torn"),
        StructuralMaterial("aluminium", 2700.0, 6.9e10, 0.33, 2.0e8, 2.0e8, 1.2e8, "ductile", "voronoi", "aluminium",
                           yield_stress=1.5e8, friction=0.4, look="anodized_aluminium", interior="aluminium_torn"),
        StructuralMaterial("titanium", 4500.0, 1.1e11, 0.34, 9.0e8, 9.0e8, 5.5e8, "ductile", "voronoi", "titanium",
                           yield_stress=8.0e8, friction=0.4, look="titanium", interior="titanium_torn"),
    ]
}


def structural(name: str, **overrides) -> StructuralMaterial:
    """A structural material by name, optionally with some values changed."""
    try:
        m = STRUCTURAL[name]
    except KeyError:
        raise KeyError(f"unknown structural material {name!r}; choose from {sorted(STRUCTURAL)}") from None
    return replace(m, **overrides) if overrides else m


def library() -> dict:
    return {k: asdict(v) for k, v in STRUCTURAL.items()}
