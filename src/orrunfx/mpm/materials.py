# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM Lite materials: presets for sand, snow, mud and jelly, and the 16-float record the GPU reads
(``simkit/shaders/mpm.slang``, ``MAT``).

Snow is cohesive Cam-Clay (kind ``cam_clay``, docs/MPM.md "Snow"): the non-associative Cam-Clay of Gaume et al.
2018 (Nat. Commun. 9, 3047, eq. 3) and Wolper et al. 2019, on Hencky elasticity, with the changes of the snow judge
round (2026-12-16): its own hardening modulus fitted to Abele & Gow's compaction measurements (CRREL RR 336,
1975: 0.1 g/cm^3 snow reaches 0.3 at 1 bar and 0.5 at 10 bar; 0.2 reaches 0.4 at 1 bar; loading rate has no
significant effect), Scapozza's (2004) Young's modulus against density, E = 0.1873 MPa exp(0.0149 rho), as a
stiffening with compaction (capped: cost), cohesion lost to dilation and grown back while snow is pressed (a
stylised sintering), and a starting state with cohesion. The old snow (Stomakhin et al. 2013, ``snow``) stays
for scenes made with it.

Every number an artist sets is a physical one (pascals, degrees, pascal-seconds), so a preset can be checked
against the lab: the sand's friction angle against its angle of repose and column collapse runout, the mud's
yield stress against a slump test (tests/mpm). A body's own values override its preset where they are not 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KINDS = {"jelly": 0, "snow": 1, "sand": 2, "mud": 3, "cam_clay": 4}
SNOW_KINDS = ("snow", "cam_clay")  # stiffen as they pack (the explicit step reads the stiffest back)
MAT = 16


@dataclass(frozen=True)
class Material:
    kind: str
    density: float  # kg/m^3, bulk (sand with its air)
    stiffness: float  # Young's modulus [Pa]
    poisson: float
    friction_angle: float = 0.0  # sand: internal friction [degrees]
    compression: float = 0.0  # snow: critical compression (theta_c) before it packs
    stretch: float = 0.0  # snow: critical stretch (theta_s) before it breaks
    hardening: float = 0.0  # snow: how much stiffer packed snow gets (xi)
    max_hardening: float = 1.0  # snow: most its stiffness may grow (x)
    min_hardening: float = 1.0  # snow: least (broken snow, x)
    yield_stress: float = 0.0  # mud: shear yield stress [Pa] (a rheometer's Bingham tau_y)
    viscosity: float = 0.0  # mud: consistency past yield [Pa s^n]
    flow_index: float = 1.0  # mud: n (1 Bingham, < 1 shear thinning)
    bulk: float = 0.0  # mud: bulk modulus [Pa]
    # cam_clay snow (Gaume 2018 eq. 3, 4 with its own hardening modulus): friction_angle sets the critical state
    # line M = 6 sin(phi) / (3 - sin(phi)); hardening is xi
    consolidation: float = 0.0  # starting consolidation pressure p0 [Pa]: how hard it already is
    tension_ratio: float = 0.0  # beta: tensile / compressive strength (cohesion; tension holds beta p0)
    hardening_modulus: float = 0.0  # K_h [Pa]: p0 = K_h sinh(xi max(-ln Jp, 0))
    stiffening: float = 0.0  # Young's modulus grows exp(this (rho - rho0)) as it packs [m^3/kg] (Scapozza 0.0149)
    soften_strain: float = 0.0  # dilation that takes all cohesion (broken snow), at a 3 cm cell (SOFTEN_CELL)
    heal_time: float = 0.0  # [s] cohesion grows back over this while it is pressed together (0: never)
    loosen_strain: float = 0.1  # most volume strain of dilation that softens its cap (broken snow keeps the rest)
    scatter: float = 0.0  # natural snow's strength varies: p0 (and so tension) x exp(scatter n - scatter^2 / 2),
    scatter_size: float = 0.04  # n a standard normal per region of this size [m] (clods, not sand, when it breaks)
    colour: tuple = (0.8, 0.8, 0.8)  # viewport colour (linear RGB)
    # look (docs/MPM.md "Look"): a second colour the surface mottles towards and grains vary to, Lit roughness,
    # render grains per particle (0: a smooth surface only)
    colour2: tuple = (0.7, 0.7, 0.7)
    roughness: float = 0.5
    grains: int = 0
    grains_broken: bool = False  # grains only where it broke (cohesion lost): packed snow's crumbs
    grain_size: float = 0.0  # particle spacings: a drawn grain's radius (0: the solver's GRAIN_RADIUS)
    skin_kernel: float = 0.0  # particle spacings the surface smooths over (0: mpm.surface.KERNEL_RADIUS)
    skin_radius: float = 0.0  # particle spacings the surface sits out of the smoothed centres (0: the solver's)
    mottle: tuple = (0.03, 0.5)  # Lit: mottle scale [m] and how far towards colour2 (snow: barely)
    # snow (Lit, judge round 2026-12-16, Sola): ice's F0 (0: the plain material's 0.04 lobe), micro relief (depth,
    # scale) [m] in the rest place, glints per m^2 of surface, light wrap per channel (subsurface stand-in)
    f0: float = 0.0
    micro: tuple = (0.0, 0.0)
    glints: float = 0.0
    wrap: tuple = (0.0, 0.0, 0.0)


PRESETS: dict[str, Material] = {
    # dry sand: Klar et al. 2016's stiffness, a 32 degree friction angle (dry quartz sand, 30-35); dry quartz sand's
    # albedo is about 0.3-0.45 (pale golden quartz, owner 2026-12-16: the first browns read too brown), with darker
    # mineral grains; matte; drawn as grains
    "sand": Material("sand", 1600.0, 3.5e5, 0.3, friction_angle=32.0, colour=(0.78, 0.67, 0.49),
                     colour2=(0.58, 0.48, 0.34), roughness=0.95, grains=16),
    # wet packing snow: Stomakhin et al. 2013's reference values (the first snow; scenes made with it keep it)
    "snow": Material("snow", 400.0, 1.4e5, 0.2, compression=2.5e-2, stretch=7.5e-3, hardening=10.0,
                     max_hardening=20.0, min_hardening=0.1, colour=(0.90, 0.92, 0.95), colour2=(0.78, 0.83, 0.92),
                     roughness=0.6),
    # fresh cold powder (docs/MPM.md "Snow"): 100 kg/m^3 (new snow 50-120); E from Scapozza 2004 at 100 kg/m^3;
    # 33 degrees and tension beta p0 = 0.45 kPa with 7 cm strength patches (snow look round 3, Gus: at 30 degrees
    # and 0.3 kPa a dropped block settled into a 17 degree sand-like heap; now 37 degrees, footprint 1.9x; still
    # under Sommerfeld 1971's maximum-strength envelope, 5 kPa at 100 kg/m^3); p0 1.5 kPa and K_h, xi fitted to
    # Abele & Gow 1975. Look: albedo 0.95, neutral (blue comes from the sky), ice F0 0.018 rough 0.85 (judge
    # round: not over-reflective), grains where it broke apart
    "powder_snow": Material("cam_clay", 100.0, 0.83e6, 0.2, friction_angle=33.0, hardening=4.5,
                            consolidation=1.5e3, tension_ratio=0.3, hardening_modulus=1.4e3, stiffening=0.0149,
                            max_hardening=6.0, min_hardening=0.1, soften_strain=0.02, heal_time=2.0,
                            colour=(0.95, 0.95, 0.95), colour2=(0.93, 0.935, 0.94), roughness=1.0, grains=24,
                            grains_broken=False, mottle=(0.03, 0.15), f0=0.018, micro=(0.0003, 0.003), glints=300.0, scatter=0.3, scatter_size=0.07,
                            wrap=(0.12, 0.16, 0.28), skin_kernel=4.0, skin_radius=0.6, grain_size=0.05),
    # (skin: at a 2-spacing kernel a settled heap's top was 8.5 % round pits; 3 spacings, 1.5 out: 1.3 %, 6 % of the
    # top particles' crumbs show through (4 and 2: 0.2 % but judged melted, round 5); tests/mpm/snow_pits_gpu.py on
    # the 4090. Micro relief 1.5 mm deep at 15 mm, four octaves to 1.9 mm, gives
    # back the grain the smoothing takes and breaks up the skin's 2 cm contour ripples; owner: "more grain")
    # packed snow (snowball, groomed, wind-packed: 350-550 kg/m^3); E 5 MPa is a cost cap (Scapozza: 34 MPa at
    # 350; below yield the difference does not show); 35 degrees; p0 150 kPa (Abele & Gow: 0.1 g/cm^3 snow packs
    # to 0.3 at about 100 kPa), tension 22 kPa (Sommerfeld's envelope: 215 kPa); grains over a skin
    "packed_snow": Material("cam_clay", 350.0, 5.0e6, 0.25, friction_angle=35.0, hardening=4.5,
                            consolidation=1.5e5, tension_ratio=0.15, hardening_modulus=1.4e3, stiffening=0.0149,
                            max_hardening=1.0, min_hardening=0.1, soften_strain=0.02, heal_time=2.0,
                            colour=(0.92, 0.92, 0.92), colour2=(0.90, 0.905, 0.91), roughness=0.95, grains=24,
                            grains_broken=False,
                            mottle=(0.03, 0.15), f0=0.018, micro=(0.00015, 0.0015), glints=1500.0, scatter=0.3,
                            wrap=(0.15, 0.22, 0.35), skin_radius=0.5, grain_size=0.06),
    # (owner 2026-12-17: "both powder and packed ... read as grains": snow is ice grains, packed or not, so
    # both draw their grains everywhere over a skin set just under them (0.5-0.6 spacings out: the grains, 0.6
    # spacings round each particle, stand out of it as bumps); earlier only where it broke)
    # mud: Bingham, 1 kPa yield (thick mud: it stands in heaps about tau_y / (rho g) = 6 cm deep and slumps
    # rather than spreading into a film), 50 Pa s past yield, bulk stiff enough to keep volume in 1%; wet: dark
    # and glossy
    "mud": Material("mud", 1700.0, 1.2e5, 0.3, yield_stress=1000.0, viscosity=50.0, flow_index=1.0, bulk=2.0e5,
                    colour=(0.13, 0.085, 0.05), colour2=(0.07, 0.045, 0.03), roughness=0.22),
    "jelly": Material("jelly", 1000.0, 5.0e4, 0.3, colour=(0.85, 0.30, 0.35), colour2=(0.75, 0.22, 0.28),
                      roughness=0.15),
}

OVERRIDES = ("density", "stiffness", "poisson", "friction_angle", "yield_stress", "viscosity", "flow_index",
             "hardening")
SNOW_PRESETS = ("powder_snow", "packed_snow")


def resolve(kind: str, **over) -> Material:
    """The preset with every override that is not 0 (``flow_index`` and the rest are physical, so 0 = preset)."""
    if kind not in PRESETS:
        raise ValueError(f"unknown MPM material {kind!r} (one of {', '.join(PRESETS)})")
    base = PRESETS[kind]
    vals = {k: float(v) for k, v in over.items() if k in OVERRIDES and v}
    from dataclasses import replace

    return replace(base, **vals)


def lame(m: Material) -> tuple[float, float]:
    E, nu = m.stiffness, m.poisson
    return E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))


def wave_speed(m: Material, hardening: float = 1.0) -> float:
    """Fastest elastic wave [m/s] (the explicit step's limit): P-wave, or the mud's bulk + shear one."""
    mu, lam = lame(m)
    if m.kind == "mud":
        return math.sqrt((m.bulk + 4.0 / 3.0 * mu) / m.density)
    return math.sqrt(hardening * (lam + 2.0 * mu) / m.density)


SOFTEN_CELL = 0.03  # m: the cell the snow presets' soften_strain was set at (tests/mpm/test_snow.py block drops)
# measured, not the textbook 1: on a 4090 the 1 m drop's largest piece at a 1.5 cm cell was 0.12 with no scaling
# and 0.85 with full scaling against 0.32 at 3 cm (MPM's crack is not one cell wide: the B-spline spreads it)
CRACK_BAND_POWER = 0.4


def record(m: Material, particle_volume: float) -> np.ndarray:
    """The GPU's 16 floats: kind, mu, lambda, particle mass, particle volume, -, -, -, then per kind 8..12."""
    mu, lam = lame(m)
    r = np.zeros(MAT, np.float32)
    r[0], r[1], r[2] = KINDS[m.kind], mu, lam
    r[3], r[4] = m.density * particle_volume, particle_volume
    if m.kind == "snow":
        r[8], r[9], r[10], r[11], r[12] = m.compression, m.stretch, m.hardening, m.max_hardening, m.min_hardening
    elif m.kind == "sand":
        s = math.sin(math.radians(m.friction_angle))
        r[8] = math.sqrt(2.0 / 3.0) * 2.0 * s / (3.0 - s)  # Drucker-Prager cone matched to Mohr-Coulomb (Klar 2016)
    elif m.kind == "mud":
        r[8], r[9], r[10], r[11] = m.bulk, m.yield_stress, m.viscosity, m.flow_index
    elif m.kind == "cam_clay":
        s = math.sin(math.radians(m.friction_angle))
        # crack band (Bazant & Oh 1983): a crack in MPM narrows with the cell, so the strain that breaks it is
        # scaled by the cell (2 particles a side, CRACK_BAND_POWER) to keep the energy a crack takes about the same
        # at any cell size; the presets' soften_strain is for SOFTEN_CELL
        cell = 2.0 * particle_volume ** (1.0 / 3.0)
        r[5] = max(m.soften_strain * (SOFTEN_CELL / cell) ** CRACK_BAND_POWER, 1e-6)
        r[6] = 1.0 / m.heal_time if m.heal_time > 0 else 0.0
        r[7] = m.min_hardening
        r[8], r[9], r[10], r[11] = 6.0 * s / (3.0 - s), m.tension_ratio, m.hardening, m.hardening_modulus
        r[12], r[13], r[14] = m.stiffening * m.density, cam_clay_start(m), m.max_hardening
        r[15] = min(cam_clay_start(m) + m.loosen_strain, 0.0)
    return r


def cam_clay_start(m: Material) -> float:
    """ln J_p at rest: the plastic volume change that hardens the snow to its ``consolidation`` p0 (Mara: set
    ln Jp_0 = -asinh(p0 / K_h) / xi; at 0 every particle would start cohesionless)."""
    return -math.asinh(m.consolidation / m.hardening_modulus) / m.hardening


def consolidation(m: Material, ln_jp) -> np.ndarray:
    """p0 [Pa] at plastic state ln J_p (Gaume 2018 eq. 4 with K_h for K)."""
    return m.hardening_modulus * np.sinh(np.minimum(m.hardening * np.maximum(-np.asarray(ln_jp, float), 0.0), 20.0))


def _region_normals(x: np.ndarray, size: float, seed: int) -> np.ndarray:
    """A standard normal per cube of side ``size`` the point lies in (hashed: the same at any particle count)."""
    c = np.floor(np.asarray(x, np.float64) / size).astype(np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = (c[:, 0] * np.uint64(0x9E3779B97F4A7C15)) ^ (c[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F)) \
            ^ (c[:, 2] * np.uint64(0x165667B19E3779F9)) ^ np.uint64(seed * 0x27D4EB2F165667C5 & 0xFFFFFFFFFFFFFFFF)

        def mix(v):
            v = (v ^ (v >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            v = (v ^ (v >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            return v ^ (v >> np.uint64(31))

        a, b = mix(h), mix(h ^ np.uint64(0xD6E8FEB86659FD93))
    u1 = ((a >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
    u2 = (b >> np.uint64(11)).astype(np.float64) / 2.0**53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def plastic_starts(m: Material, x: np.ndarray, seed: int = 0) -> np.ndarray:
    """(n, 2) float32 plastic states at rest for particles at ``x``: ``plastic_start``, with Cam-Clay snow's
    consolidation varied by region (``scatter``; Gus, snow look round 1: strength in natural snow varies ~30 % over
    centimetres, which is what makes a dropped block break into clods)."""
    st = np.tile(np.asarray(plastic_start(m), np.float32), (len(x), 1))
    if m.kind == "cam_clay" and m.scatter > 0 and len(x):
        f = np.exp(m.scatter * _region_normals(x, m.scatter_size, seed) - 0.5 * m.scatter**2)
        st[:, 0] = -np.arcsinh(m.consolidation * f / m.hardening_modulus) / m.hardening
    return st


def plastic_start(m: Material) -> tuple[float, float]:
    """A particle's plastic state at rest: snow J_p = 1, sand's volume correction 0, Cam-Clay snow (ln J_p,
    cohesion 1: whole)."""
    if m.kind == "cam_clay":
        return (cam_clay_start(m), 1.0)
    return (1.0, 0.0) if m.kind == "snow" else (0.0, 0.0)
