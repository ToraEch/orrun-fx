# SPDX-License-Identifier: GPL-3.0-or-later
"""Acoustic material library for modal sound.

Each material gives what a vibrating solid needs:

* ``youngs``   Pa, Young's modulus
* ``poisson``  Poisson ratio
* ``density``  kg/m^3
* ``alpha``    1/s, mass-proportional Rayleigh damping
* ``beta``     s, stiffness-proportional Rayleigh damping
* ``eta``      structural loss factor (internal friction), the same at every pitch

Mode ``i`` (angular frequency ``w``) gets the damping ratio
``xi = alpha / (2 w) + beta * w / 2 + eta / 2``: low modes are damped by
``alpha``, high ones by ``beta``, and ``eta`` is what makes wood knock and
plastic clack where metal and glass ring. Loss factors are order-of-magnitude
handbook values (metals 1e-4..1e-3, glass and ceramic ~1e-3, wood ~1e-2,
plastics and concrete ~1e-2, leather and rubber ~1e-1), to be tuned by ear. ``source`` says where the numbers come from: ``zj2011``
is Table 1 of Zheng and James, "Toward high-quality modal contact sound"
(SIGGRAPH 2011); ``handbook`` means elastic constants from engineering tables
with damping estimated by Claude from similar metals or solids, to be tuned
by ear.

Names match the rigid materials in :mod:`orrunfx.cloth.materials` (and the
sim-ready modeling presets), so a part tagged ``brass`` rings like brass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class AcousticMaterial:
    name: str
    youngs: float
    poisson: float
    density: float
    alpha: float
    beta: float
    source: str = "handbook"
    eta: float = 0.0

    def damping_ratio(self, omega):
        """Rayleigh damping ratio at angular frequency ``omega`` (rad/s); works on arrays."""
        return self.alpha / (2.0 * omega) + self.beta * omega / 2.0 + self.eta / 2.0

    def lame(self) -> tuple[float, float]:
        """Lame parameters (mu, lambda) in Pa."""
        E, nu = self.youngs, self.poisson
        return E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


MATERIALS: dict[str, AcousticMaterial] = {
    m.name: m
    for m in [
        AcousticMaterial("ceramic", 7.4e10, 0.19, 2700.0, 6.0, 1.0e-7, "zj2011", eta=0.002),
        AcousticMaterial("glass", 6.2e10, 0.20, 2600.0, 1.0, 1.0e-7, "zj2011", eta=0.001),
        AcousticMaterial("wood", 1.1e10, 0.25, 750.0, 60.0, 2.0e-6, "zj2011", eta=0.02),
        AcousticMaterial("plastic", 1.4e9, 0.35, 1070.0, 30.0, 1.0e-6, "zj2011", eta=0.03),
        AcousticMaterial("iron", 2.1e11, 0.28, 8000.0, 5.0, 1.0e-7, "zj2011", eta=0.002),
        AcousticMaterial("polycarbonate", 2.4e9, 0.37, 1190.0, 0.5, 4.0e-7, "zj2011", eta=0.01),
        AcousticMaterial("steel", 2.0e11, 0.29, 7850.0, 5.0, 3.0e-8, "zj2011", eta=0.0003),
        AcousticMaterial("brass", 1.0e11, 0.34, 8500.0, 5.0, 5.0e-8, eta=0.001),
        AcousticMaterial("aluminium", 6.9e10, 0.33, 2700.0, 5.0, 5.0e-8, eta=0.0004),
        AcousticMaterial("titanium", 1.1e11, 0.34, 4500.0, 5.0, 5.0e-8, eta=0.0004),
        AcousticMaterial("concrete", 3.0e10, 0.20, 2400.0, 40.0, 4.0e-6, eta=0.02),
        AcousticMaterial("stone", 5.0e10, 0.25, 2700.0, 20.0, 1.0e-6, eta=0.005),
        AcousticMaterial("leather", 2.0e8, 0.40, 900.0, 200.0, 2.0e-5, eta=0.2),  # moulded leather goods: a dull thud
        AcousticMaterial("rubber", 5.0e7, 0.45, 1100.0, 400.0, 5.0e-5, eta=0.3),
    ]
}


def acoustic(name: str, **overrides) -> AcousticMaterial:
    """An acoustic material by name, optionally with some properties changed."""
    try:
        m = MATERIALS[name]
    except KeyError:
        raise KeyError(f"unknown acoustic material {name!r}; choose from {sorted(MATERIALS)}") from None
    m = replace(m, **overrides) if overrides else m
    validate(m)
    return m


def validate(m: AcousticMaterial) -> None:
    if not (m.youngs > 0 and m.density > 0):
        raise ValueError(f"{m.name}: Young's modulus and density must be positive")
    if not (-1.0 < m.poisson < 0.5):
        raise ValueError(f"{m.name}: Poisson ratio must be in (-1, 0.5)")
    if m.alpha < 0 or m.beta < 0 or m.eta < 0:
        raise ValueError(f"{m.name}: Rayleigh damping must be non-negative")


def library() -> dict:
    return {k: asdict(v) for k, v in MATERIALS.items()}
