"""One look for every renderer: materials, lights, world and colour settings as plain data.

The Lit viewport, the Cycles export and Orrun Render all read the same definitions, so a scene looks the
same in each of them (the EEVEE-versus-Cycles mismatch is what this avoids). Plain data only: dataclasses,
tuples and JSON, with no GL, Warp, Blender or experimental imports, so any of them can depend on it.

Names follow Blender's Principled BSDF (v2, Blender 4 and later) so the Cycles export is one to one:
``base_color`` is the "Base Color" input, ``subsurface_radius`` is "Subsurface Radius", and so on. Units are
Blender's: metres, watts for point/spot/area lights, W/m^2 for the sun, exposure in stops. Colours are
linear in the scene's working space (``Look.working_space``) and the view transform is AgX.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

RGB = tuple[float, float, float]

WORKING_SPACES = (
    "Rec709",
    "ACEScg",
)  # Rec709 = linear Rec.709 / sRGB primaries (Blender's default)
VIEWS = ("AgX", "Standard")
LIGHT_KINDS = ("sun", "point", "spot", "area")
WORLD_KINDS = ("const", "gradient", "hdri")

# Principled BSDF v2 inputs, our name -> Blender's socket name
BLENDER_INPUTS = {
    "base_color": "Base Color",
    "metallic": "Metallic",
    "roughness": "Roughness",
    "ior": "IOR",
    "alpha": "Alpha",
    "subsurface_weight": "Subsurface Weight",
    "subsurface_radius": "Subsurface Radius",
    "subsurface_scale": "Subsurface Scale",
    "specular_ior_level": "Specular IOR Level",
    "transmission_weight": "Transmission Weight",
    "coat_weight": "Coat Weight",
    "coat_roughness": "Coat Roughness",
    "sheen_weight": "Sheen Weight",
    "sheen_roughness": "Sheen Roughness",
    "emission_color": "Emission Color",
    "emission_strength": "Emission Strength",
}


def _rgb(v) -> RGB:
    r, g, b = (float(x) for x in v)
    return (r, g, b)


@dataclass(frozen=True)
class Material:
    """A Principled BSDF v2 surface. Defaults are Blender's, except a mid-grey base colour."""

    name: str = "default"
    base_color: RGB = (0.5, 0.5, 0.5)  # linear, working space
    metallic: float = 0.0
    roughness: float = 0.5
    ior: float = 1.5
    alpha: float = 1.0
    subsurface_weight: float = 0.0
    subsurface_radius: RGB = (
        1.0,
        0.2,
        0.1,
    )  # mean free path per channel, x subsurface_scale [m]
    subsurface_scale: float = 0.05
    specular_ior_level: float = 0.5
    transmission_weight: float = 0.0
    coat_weight: float = 0.0
    coat_roughness: float = 0.03
    sheen_weight: float = 0.0
    sheen_roughness: float = 0.5
    emission_color: RGB = (1.0, 1.0, 1.0)
    emission_strength: float = 0.0

    def blender_inputs(self) -> dict[str, object]:
        """Principled BSDF socket name -> value, ready for ``node.inputs[k].default_value = v``
        (colours get alpha 1 as Blender's RGBA sockets want)."""
        out: dict[str, object] = {}
        for ours, theirs in BLENDER_INPUTS.items():
            v = getattr(self, ours)
            out[theirs] = (*v, 1.0) if ours in ("base_color", "emission_color") else v
        return out

    def display_rgb(self) -> RGB:
        """The base colour encoded for a display (sRGB curve), as the Lit viewport's shaders take it."""
        return tuple(linear_to_srgb(c) for c in self.base_color)  # type: ignore[return-value]


@dataclass(frozen=True)
class Light:
    """A lamp in Blender's terms. ``direction`` points the way the light travels for sun/spot/area."""

    name: str
    kind: str = "point"  # sun | point | spot | area
    color: RGB = (1.0, 1.0, 1.0)
    power: float = 1000.0  # watts (point/spot/area); for a sun: strength in W/m^2
    position: tuple[float, float, float] = (0.0, 0.0, 3.0)
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    size: float = 0.25  # radius (point/spot), edge length (area), angular diameter in degrees (sun)
    spot_angle: float = 45.0  # degrees, full cone
    spot_blend: float = 0.15

    def __post_init__(self):
        if self.kind not in LIGHT_KINDS:
            raise ValueError(f"light kind {self.kind!r} is not one of {LIGHT_KINDS}")

    def towards(self) -> tuple[float, float, float]:
        """Unit vector from the surface towards the light (for a sun)."""
        d = [-x for x in self.direction]
        n = math.sqrt(sum(x * x for x in d)) or 1.0
        return (d[0] / n, d[1] / n, d[2] / n)

    def radiance_scale(self) -> RGB:
        """Colour x strength, the factor a direct-light shader multiplies by (sun: irradiance)."""
        return tuple(c * self.power for c in self.color)  # type: ignore[return-value]


@dataclass(frozen=True)
class World:
    """The background light. ``gradient`` is a ground/horizon/zenith sky (Cycles: a gradient on the
    world's direction Z); ``hdri`` reads an environment image."""

    kind: str = "gradient"
    color: RGB = (0.05, 0.05, 0.05)  # const
    strength: float = 1.0
    zenith: RGB = (0.13, 0.14, 0.16)
    horizon: RGB = (0.34, 0.345, 0.355)
    ground: RGB = (0.07, 0.07, 0.072)
    hdri: str = ""  # path, when kind == "hdri"
    rotation: float = 0.0  # degrees about Z

    def __post_init__(self):
        if self.kind not in WORLD_KINDS:
            raise ValueError(f"world kind {self.kind!r} is not one of {WORLD_KINDS}")


@dataclass
class Look:
    """Everything a renderer needs besides geometry: colour settings, lights, world, materials."""

    working_space: str = "Rec709"
    view: str = "AgX"
    exposure: float = 0.0  # stops, as Blender's Film > Exposure
    lights: list[Light] = field(default_factory=list)
    world: World = field(default_factory=World)
    materials: dict[str, Material] = field(
        default_factory=dict
    )  # scene overrides on top of LIBRARY
    floor: Material | None = None  # the studio floor (None = no floor)

    def __post_init__(self):
        if self.working_space not in WORKING_SPACES:
            raise ValueError(
                f"working space {self.working_space!r} is not one of {WORKING_SPACES}"
            )
        if self.view not in VIEWS:
            raise ValueError(f"view {self.view!r} is not one of {VIEWS}")

    def material(self, name: str | None) -> Material:
        """The scene's material by name: its own override, else the library's, else neutral grey."""
        if name and name in self.materials:
            return self.materials[name]
        return material(name)

    def key(self) -> Light | None:
        """The strongest sun, which casts the viewport's shadow map (None if there is no sun)."""
        suns = [x for x in self.lights if x.kind == "sun"]
        return max(suns, key=lambda x: x.power) if suns else None

    def exposure_scale(self) -> float:
        return 2.0**self.exposure

    # -- files --------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        d["version"] = 1
        return d

    def to_json(self, path: str | Path | None = None) -> str:
        text = json.dumps(self.to_dict(), indent=1)
        if path is not None:
            Path(path).write_text(text)
        return text


def _build(cls, d: dict):
    names = {f.name for f in fields(cls)}
    kw = {}
    for k, v in d.items():
        if k not in names:
            continue  # newer files may carry fields this version does not know
        kw[k] = _rgb(v) if isinstance(v, list) and len(v) == 3 else v
    return cls(**kw)


def look_from_dict(d: dict) -> Look:
    return Look(
        working_space=d.get("working_space", "Rec709"),
        view=d.get("view", "AgX"),
        exposure=float(d.get("exposure", 0.0)),
        lights=[_build(Light, x) for x in d.get("lights", [])],
        world=_build(World, d.get("world", {})),
        materials={k: _build(Material, v) for k, v in d.get("materials", {}).items()},
        floor=_build(Material, d["floor"]) if d.get("floor") else None,
    )


def load_look(path_or_text: str | Path) -> Look:
    p = Path(path_or_text) if not str(path_or_text).lstrip().startswith("{") else None
    return look_from_dict(json.loads(p.read_text() if p else str(path_or_text)))


# -- colour ---------------------------------------------------------------------------------------
def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    c = max(0.0, c)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


# Rec.709 linear -> ACEScg (AP1), Bradford D65 -> D60, as Blender's OCIO config uses
REC709_TO_ACESCG = (
    (0.613097, 0.339523, 0.047379),
    (0.070194, 0.916354, 0.013452),
    (0.020616, 0.109570, 0.869815),
)


def to_working(rgb: RGB, space: str) -> RGB:
    """A linear Rec.709 colour expressed in ``space``."""
    if space == "Rec709":
        return rgb
    m = REC709_TO_ACESCG
    return tuple(sum(m[i][j] * rgb[j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _srgb(r: float, g: float, b: float) -> RGB:
    """Library colours are written as picked on screen (sRGB), stored linear."""
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))


# -- the library ------------------------------------------------------------------------------------
def _fabric(name, rgb, rough=0.85, sheen=0.6, **kw) -> Material:
    return Material(
        name,
        base_color=_srgb(*rgb),
        roughness=rough,
        sheen_weight=sheen,
        sheen_roughness=0.4,
        **kw,
    )


def _metal(name, rgb, rough) -> Material:
    return Material(name, base_color=_srgb(*rgb), metallic=1.0, roughness=rough)


def _matte(name, rgb, rough, **kw) -> Material:
    return Material(name, base_color=_srgb(*rgb), roughness=rough, **kw)


# Physical material names used by the solvers (cloth, rigid, destruction, sheet metal) -> their look.
# Base colours are typical measured albedos (sRGB as picked), not brand colours.
LIBRARY: dict[str, Material] = {
    m.name: m
    for m in (
        _fabric("cotton", (0.78, 0.76, 0.72)),
        _fabric("denim", (0.22, 0.30, 0.45), rough=0.9),
        _fabric("linen", (0.80, 0.76, 0.68)),
        _fabric("wool", (0.55, 0.50, 0.45), rough=0.95, sheen=0.9),
        _fabric("silk", (0.85, 0.80, 0.74), rough=0.35, sheen=0.3),
        _fabric("polyester", (0.40, 0.42, 0.48), rough=0.55, sheen=0.3),
        _fabric("nylon", (0.30, 0.32, 0.36), rough=0.45, sheen=0.2),
        _fabric("spandex", (0.15, 0.15, 0.17), rough=0.4, sheen=0.3),
        _fabric("canvas", (0.62, 0.58, 0.48), rough=0.9),
    _fabric("nylon_webbing", (0.20, 0.21, 0.23), rough=0.5, sheen=0.3),
    _fabric("cryosuit_shell", (0.70, 0.72, 0.74), rough=0.4, sheen=0.1, coat_weight=0.3, coat_roughness=0.2),
        _matte(
            "leather", (0.30, 0.18, 0.11), 0.45, coat_weight=0.2, coat_roughness=0.3
        ),
        _metal("steel", (0.56, 0.57, 0.58), 0.3),
        _metal("sheet_steel", (0.62, 0.64, 0.68), 0.3),
        _metal("spring_steel", (0.55, 0.56, 0.58), 0.18),  # ground and polished, as a blade
        _metal("aluminium", (0.91, 0.92, 0.92), 0.25),
        _metal("titanium", (0.54, 0.50, 0.45), 0.3),
        _metal("cast_iron", (0.38, 0.37, 0.36), 0.6),
        _metal("copper", (0.95, 0.64, 0.54), 0.25),
        _metal("gold", (1.0, 0.78, 0.34), 0.2),
    _metal("brass", (0.91, 0.78, 0.42), 0.3),
        Material(
            "glass",
            base_color=(1.0, 1.0, 1.0),
            roughness=0.0,
            ior=1.5,
            transmission_weight=1.0,
        ),
        Material(
            "water",
            base_color=(1.0, 1.0, 1.0),
            roughness=0.0,
            ior=1.333,
            transmission_weight=1.0,
        ),
        Material(
            "ice",
            base_color=(0.92, 0.96, 1.0),
            roughness=0.12,
            ior=1.31,
            transmission_weight=1.0,
        ),
        # growth layers (FS6): measured albedos as picked, not brand colours
        _matte("rust", (0.43, 0.20, 0.09), 0.9),
        _matte("frost", (0.90, 0.92, 0.95), 0.95),
        _matte("moss", (0.24, 0.33, 0.12), 0.95),
        Material("salt", base_color=(0.95, 0.95, 0.93), roughness=0.3, ior=1.544, transmission_weight=0.6),
        Material("quartz", base_color=(1.0, 1.0, 1.0), roughness=0.05, ior=1.544, transmission_weight=1.0),
        _matte("concrete", (0.55, 0.54, 0.52), 0.9),
        _matte("brick", (0.55, 0.30, 0.22), 0.9),
        _matte("stone", (0.50, 0.49, 0.47), 0.8),
    _matte("plasterboard", (0.85, 0.84, 0.82), 0.9),
        _matte("timber", (0.55, 0.40, 0.26), 0.6),
        _matte("wood", (0.55, 0.40, 0.26), 0.6),
        _matte("plastic", (0.60, 0.60, 0.62), 0.35),
        _matte("rubber", (0.08, 0.08, 0.09), 0.7),
        _matte("clay", (0.62, 0.60, 0.58), 0.6),  # characters before they are painted
        # skin: Cycles random-walk SSS, radius as Blender's skin preset (scale 5 mm)
        Material(
            "skin",
            base_color=_srgb(0.80, 0.60, 0.50),
            roughness=0.4,
            subsurface_weight=1.0,
            subsurface_radius=(1.0, 0.35, 0.2),
            subsurface_scale=0.005,
            ior=1.4,
        ),
    )
}

NEUTRAL = Material()


def material(name: str | None) -> Material:
    """The library's material for a physical material name; neutral grey when the name is unknown."""
    if not name:
        return NEUTRAL
    return LIBRARY.get(name) or replace(NEUTRAL, name=name)


def studio_look() -> Look:
    """The viewport's studio: a warm key sun from the upper left, a soft grey sky, a dark floor.
    This is what the Lit viewport has shown since U1, now as data the other renderers read."""
    key = Light(
        "key",
        "sun",
        color=(1.0, 3.05 / 3.2, 2.85 / 3.2),
        power=3.2,
        direction=(-0.45, 0.55, -0.70),
        size=2.0,
    )
    return Look(
        exposure=math.log2(1.25),
        lights=[key],
        world=World(),
        floor=_matte("floor", (0.49, 0.49, 0.495), 0.18),
    )


def snow_day_look() -> Look:
    """A clear winter noon for snow: a small hard sun (0.53 degrees, the real disc) 35 degrees up, a blue sky
    giving about a sixth of the sun's irradiance on flat snow (clear-sky diffuse/direct ratio at that height), a bright snow
    ground for bounce, and exposure set so sunlit snow (albedo ~0.95) sits near 0.85 on screen, not clipped."""
    key = Light(
        "sun",
        "sun",
        color=(1.0, 0.985, 0.955),
        power=3.0,
        direction=(-0.47, 0.67, -0.574),  # 35 degrees above the horizon
        size=0.53,
    )
    sky = World(zenith=(0.035, 0.055, 0.11), horizon=(0.09, 0.10, 0.125), ground=(0.10, 0.10, 0.104))
    return Look(
        exposure=2.6,
        lights=[key],
        world=sky,
        floor=_matte("snow_floor", (0.86, 0.87, 0.89), 0.9),
    )


LOOKS = {"studio": studio_look, "snow_day": snow_day_look}

__all__ = [
    "BLENDER_INPUTS",
    "LIBRARY",
    "LIGHT_KINDS",
    "LOOKS",
    "NEUTRAL",
    "VIEWS",
    "WORKING_SPACES",
    "WORLD_KINDS",
    "Light",
    "Look",
    "Material",
    "World",
    "linear_to_srgb",
    "load_look",
    "look_from_dict",
    "material",
    "srgb_to_linear",
    "snow_day_look",
    "studio_look",
    "to_working",
]
