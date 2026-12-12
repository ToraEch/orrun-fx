# SPDX-License-Identifier: GPL-3.0-or-later
"""Physical material library.

Every part of a garment (panel, strap, buckle) names a material. A material
carries the physics; a ``look`` field names the OpenPBR / MaterialX preset the
renderer should use, so dragging one preset onto a part sets how it moves
and how it looks.

Units are SI and per unit area for sheets, so values do not depend on mesh
resolution:

* ``areal_density``  kg/m^2 (fabric weight; 200 g/m^2 = 0.2)
* ``stretch``        N/m, membrane stiffness (Young's modulus x thickness)
* ``poisson``        Poisson ratio of the membrane
* ``bend``           N*m, bending rigidity (E t^3 / 12)
* ``damping``        dimensionless stiffness-proportional damping
* ``friction``       Coulomb coefficient
* ``thickness``      m, collision thickness (half on each side)

Values are starting points from published textile and leather data
(Kawabata-style bending rigidity per unit width, E*t for stretch), rounded to
one significant figure, and are meant to be tweaked per shot. Stretch values
for leather and webbing use the low first-loading modulus. Rigid materials (hardware) carry density in kg/m^3.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class SheetMaterial:
    name: str
    areal_density: float
    stretch: float
    bend: float
    poisson: float = 0.3
    damping: float = 1.0e-2
    friction: float = 0.5
    thickness: float = 0.002
    look: str = ""
    # bending stiffness along the weft (folding lines that run along the pattern's v) and along the
    # warp, as multiples of ``bend``: a twill, a canvas or a quilted shell folds more easily one way
    bend_weft_scale: float = 1.0
    bend_warp_scale: float = 1.0
    # buckling (Marvelous Designer's buckling ratio): once the cloth bends past ``buckle_curvature`` [1/m]
    # it bends on at ``buckle_ratio`` of its stiffness, so a fold that has started gives way into fine
    # wrinkles. 1.0 is off. ZOZO only (Orrun FX's ZOZO build).
    buckle_ratio: float = 1.0
    buckle_curvature: float = 0.0


@dataclass(frozen=True)
class RigidMaterial:
    name: str
    density: float
    friction: float = 0.4
    look: str = ""


SHEETS: dict[str, SheetMaterial] = {
    m.name: m
    for m in [
        SheetMaterial("silk", 0.06, 2.0e3, 2.0e-6, friction=0.3, thickness=0.001, look="silk"),
        SheetMaterial("cotton", 0.15, 5.0e3, 1.0e-5, look="cotton"),
        SheetMaterial("linen", 0.18, 1.0e4, 2.0e-5, friction=0.5, look="linen"),
        SheetMaterial("wool", 0.30, 6.0e3, 4.0e-5, friction=0.6, thickness=0.003, look="wool"),
        SheetMaterial("canvas", 0.35, 3.0e4, 8.0e-5, friction=0.6, thickness=0.003, look="canvas"),
        SheetMaterial("denim", 0.40, 2.0e4, 5.0e-5, friction=0.6, thickness=0.003, look="denim"),
        SheetMaterial("spandex", 0.20, 5.0e2, 5.0e-6, friction=0.6, look="spandex"),
        SheetMaterial("cryosuit_shell", 0.35, 3.0e4, 5.0e-5, friction=0.4, thickness=0.003, look="coated_nylon"),
        SheetMaterial("nylon_webbing", 0.60, 2.0e5, 2.0e-4, friction=0.4, thickness=0.003, look="nylon_webbing"),
        SheetMaterial("leather", 1.20, 1.0e5, 5.0e-4, damping=2.0e-2, friction=0.6, thickness=0.003, look="leather"),
        SheetMaterial("rubber", 1.50, 2.0e4, 1.0e-5, damping=5.0e-2, friction=0.9, thickness=0.003, look="rubber"),
    ]
}

RIGIDS: dict[str, RigidMaterial] = {
    m.name: m
    for m in [
        RigidMaterial("steel", 7850.0, 0.4, look="brushed_steel"),
        RigidMaterial("brass", 8500.0, 0.35, look="brass"),
        RigidMaterial("aluminium", 2700.0, 0.4, look="anodized_aluminium"),
        RigidMaterial("titanium", 4500.0, 0.4, look="titanium"),
        RigidMaterial("plastic", 1200.0, 0.3, look="abs_plastic"),
        RigidMaterial("wood", 700.0, 0.5, look="oak"),
        RigidMaterial("leather", 900.0, 0.6, look="leather"),  # moulded leather goods (sheaths, pouches)
    ]
}


def membrane_lame(m: SheetMaterial) -> tuple[float, float]:
    """Membrane Lame parameters (mu, lambda) in N/m for the StVK triangle energy."""
    mu = m.stretch / (2.0 * (1.0 + m.poisson))
    lam = m.stretch * m.poisson / (1.0 - m.poisson**2)
    return mu, lam


def sheet(name: str, **overrides) -> SheetMaterial:
    """A sheet material by name, optionally with some properties changed."""
    try:
        m = SHEETS[name]
    except KeyError:
        raise KeyError(f"unknown sheet material {name!r}; choose from {sorted(SHEETS)}") from None
    return replace(m, **overrides) if overrides else m


def rigid(name: str, **overrides) -> RigidMaterial:
    try:
        m = RIGIDS[name]
    except KeyError:
        raise KeyError(f"unknown rigid material {name!r}; choose from {sorted(RIGIDS)}") from None
    return replace(m, **overrides) if overrides else m


def library() -> dict:
    """The whole library as plain data, for the command API and the UI."""
    return {"sheet": {k: asdict(v) for k, v in SHEETS.items()}, "rigid": {k: asdict(v) for k, v in RIGIDS.items()}}
