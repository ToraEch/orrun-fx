# SPDX-License-Identifier: GPL-3.0-or-later
"""Lighting: distant environment light as order-2 spherical harmonics (SH) plus suns.

Nine SH coefficients per colour hold the soft part of an environment, which is
all diffuse skin needs (Ramamoorthi and Hanrahan 2001). Small bright sources (the
sun in an HDRI, a key light, a light-stage LED) are kept as directional "suns"
so they cast sharp highlights. Everything is linear ACEScg radiance, world space
(Z up, the character faces -Y).

``Lighting.from_spec`` reads the JSON forms used in captures.json and by the
``render`` command: a preset name, ``{"hdr": "file.hdr", "rotate_deg": 30}``, or
explicit ``{"sh": [[r, g, b] x 9], "suns": [{"direction": [x, y, z],
"irradiance": [r, g, b]}]}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# real SH basis, order 2, in the order (0,0) (1,-1) (1,0) (1,1) (2,-2) (2,-1) (2,0) (2,1) (2,2)
SH_BAND = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])
# cosine-lobe convolution per band: irradiance E(n) = sum A_l L_lm Y_lm(n)
COSINE_LOBE = np.array([np.pi, 2 * np.pi / 3, np.pi / 4])


def sh_basis(d) -> np.ndarray:
    """(..., 3) unit directions -> (..., 9)."""
    d = np.asarray(d)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    one = np.ones_like(x)
    return np.stack(
        [
            0.282095 * one,
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3 * z * z - 1),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ],
        -1,
    )


def equirect_directions(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Directions (H, W, 3) and solid angles (H, W) of an equirectangular map.

    Row 0 looks straight up (+Z). Column 0 is azimuth -180 degrees, the centre
    column looks along +X, azimuth increasing towards +Y."""
    lat = np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi
    lon = (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi
    lo, la = np.meshgrid(lon, lat)
    d = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    dw = (2 * np.pi / w) * (np.pi / h) * np.cos(la)
    return d, dw


def sh_project(radiance: np.ndarray) -> np.ndarray:
    """Equirectangular radiance (H, W, 3) -> SH (9, 3)."""
    h, w = radiance.shape[:2]
    d, dw = equirect_directions(h, w)
    return np.einsum("hwk,hw,hwc->kc", sh_basis(d), dw, radiance)


def _project_fn(fn, h: int = 64, w: int = 128) -> np.ndarray:
    d, _ = equirect_directions(h, w)
    return sh_project(fn(d))


@dataclass
class Sun:
    direction: np.ndarray  # unit, pointing from the character towards the light
    irradiance: np.ndarray  # (3,) linear ACEScg irradiance on a surface facing it

    def __post_init__(self):
        self.direction = np.asarray(self.direction, np.float64)
        self.direction = self.direction / np.linalg.norm(self.direction)
        self.irradiance = np.broadcast_to(np.asarray(self.irradiance, np.float64), (3,)).copy()


@dataclass
class Lighting:
    sh: np.ndarray = field(default_factory=lambda: np.zeros((9, 3)))  # radiance SH, (9, 3)
    suns: list[Sun] = field(default_factory=list)
    name: str = "custom"

    def __post_init__(self):
        self.sh = np.asarray(self.sh, np.float64).reshape(9, 3)

    # ------------------------------------------------------------ evaluation
    def irradiance(self, n: np.ndarray, include_suns: bool = True) -> np.ndarray:
        """Irradiance (..., 3) on surfaces with unit normals n (..., 3)."""
        E = sh_basis(n) @ (COSINE_LOBE[SH_BAND][:, None] * self.sh)
        if include_suns:
            for s in self.suns:
                E = E + np.maximum(np.asarray(n) @ s.direction, 0.0)[..., None] * s.irradiance
        return np.maximum(E, 0.0)

    def radiance(self, d: np.ndarray, blur: np.ndarray | float = 0.0) -> np.ndarray:
        """SH radiance seen along unit directions d, low-passed by ``blur`` (0 sharp .. 1
        flat), used for rough specular reflections. Suns are not included."""
        blur = np.asarray(blur, np.float64)[..., None]
        k = np.exp(-(SH_BAND**2) * 2.0 * blur**2)  # wider lobe -> higher bands fade
        return np.maximum(np.einsum("...k,...k,kc->...c", sh_basis(d), k, self.sh), 0.0)

    def dominant_direction(self) -> np.ndarray:
        """Unit direction the light mostly comes from (suns and the SH linear band)."""
        v = 0.488603 * np.array([self.sh[3], self.sh[1], self.sh[2]]).mean(1) * COSINE_LOBE[1]
        for s in self.suns:
            v = v + s.direction * s.irradiance.mean()
        n = np.linalg.norm(v)
        return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])

    def scaled(self, k) -> Lighting:
        k = np.broadcast_to(np.asarray(k, np.float64), (3,))
        return Lighting(self.sh * k, [Sun(s.direction, s.irradiance * k) for s in self.suns], self.name)

    def rotated_z(self, degrees: float) -> Lighting:
        """The same environment turned about the vertical axis (for turntables)."""
        a = np.radians(degrees)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

        def fn(d):
            return np.einsum("...k,kc->...c", sh_basis(d @ R), self.sh)  # d @ R == R^T d

        return Lighting(_project_fn(fn), [Sun(R @ s.direction, s.irradiance) for s in self.suns], self.name)

    # ------------------------------------------------------------ JSON
    def to_json(self) -> dict:
        return {
            "name": self.name,
            "sh": self.sh.tolist(),
            "suns": [{"direction": s.direction.tolist(), "irradiance": s.irradiance.tolist()} for s in self.suns],
        }

    @classmethod
    def from_spec(cls, spec, base_dir: str | Path = ".") -> Lighting:
        if isinstance(spec, Lighting):
            return spec
        if isinstance(spec, str):
            if spec.lower().endswith(".hdr"):
                return from_hdr(Path(base_dir) / spec)
            if spec not in PRESETS:
                raise ValueError(f"unknown lighting {spec!r}; presets: {', '.join(PRESETS)}, or an .hdr file")
            return PRESETS[spec]()
        if "hdr" in spec:
            lt = from_hdr(Path(base_dir) / spec["hdr"], intensity=spec.get("intensity", 1.0))
            return lt.rotated_z(spec["rotate_deg"]) if spec.get("rotate_deg") else lt
        if "preset" in spec:
            lt = cls.from_spec(spec["preset"]).scaled(spec.get("intensity", 1.0))
            return lt.rotated_z(spec["rotate_deg"]) if spec.get("rotate_deg") else lt
        return cls(
            np.asarray(spec.get("sh", np.zeros((9, 3)))),
            [Sun(s["direction"], s["irradiance"]) for s in spec.get("suns", [])],
            spec.get("name", "custom"),
        )


# ---------------------------------------------------------------- presets
def flat(intensity: float = 1.0) -> Lighting:
    """Uniform white light from every direction: every surface gets irradiance pi * intensity,
    so diffuse radiance equals albedo * intensity. The ideal for capture."""
    return Lighting(_project_fn(lambda d: np.full(d.shape[:-1] + (3,), float(intensity))), [], "flat")


def studio() -> Lighting:
    """Three-point studio: warm key front-left-high, cool fill, rim from behind, dim grey room."""
    room = _project_fn(lambda d: np.full(d.shape[:-1] + (3,), 0.08) * (0.6 + 0.4 * d[..., 2:3].clip(0)))
    return Lighting(
        room,
        [
            Sun([-0.6, -0.7, 0.45], [2.6, 2.35, 2.1]),
            Sun([0.8, -0.5, 0.1], [0.55, 0.62, 0.75]),
            Sun([0.2, 0.9, 0.5], [1.4, 1.4, 1.5]),
        ],
        "studio",
    )


def sunset() -> Lighting:
    """Low orange sun from the side, blue sky above, dark warm ground."""

    def sky(d):
        z = d[..., 2:3]
        up = np.clip(z, 0, 1)
        return np.where(
            z > 0,
            (1 - up) * np.array([0.55, 0.35, 0.25]) + up * np.array([0.12, 0.2, 0.42]),
            np.array([0.05, 0.035, 0.025]),
        )

    return Lighting(_project_fn(sky), [Sun([0.95, -0.2, 0.12], [2.4, 1.4, 0.6])], "sunset")


def overcast() -> Lighting:
    """Soft overcast sky: bright from above, no sun."""
    return Lighting(
        _project_fn(lambda d: np.array([0.9, 0.95, 1.0]) * (0.25 + 0.75 * np.clip(d[..., 2:3], 0, 1)) ** 1.5),
        [],
        "overcast",
    )


def light_stage(direction, intensity: float = 3.0, ambient: float = 0.05) -> Lighting:
    """One white directional light plus a little ambient: one frame of a light-stage capture."""
    lt = flat(ambient)
    lt.suns = [Sun(direction, [intensity] * 3)]
    lt.name = "light_stage"
    return lt


PRESETS = {"flat": flat, "studio": studio, "sunset": sunset, "overcast": overcast}


# ---------------------------------------------------------------- HDRI
def read_hdr(path: str | Path) -> np.ndarray:
    """Read a Radiance RGBE ``.hdr`` file (flat or new-style RLE) -> (H, W, 3) float."""
    data = Path(path).read_bytes()
    pos = 0
    header_end = data.index(b"\n\n") + 2
    header = data[:header_end].decode("ascii", "replace")
    if "32-bit_rle_rgbe" not in header and not header.startswith("#?"):
        raise ValueError(f"{path} is not a Radiance HDR file")
    eol = data.index(b"\n", header_end)
    res = data[header_end:eol].decode().split()
    pos = eol + 1
    if res[0] != "-Y" or res[2] != "+X":
        raise ValueError(f"unsupported HDR orientation {' '.join(res)}")
    h, w = int(res[1]), int(res[3])
    buf = np.frombuffer(data, np.uint8)
    out = np.empty((h, w, 4), np.uint8)
    for y in range(h):
        if w < 8 or w > 0x7FFF or buf[pos] != 2 or buf[pos + 1] != 2 or buf[pos + 2] & 0x80:
            out[y] = buf[pos : pos + 4 * w].reshape(w, 4)  # flat scanline
            pos += 4 * w
            continue
        pos += 4
        for c in range(4):
            x = 0
            while x < w:
                n = int(buf[pos])
                pos += 1
                if n > 128:
                    n -= 128
                    out[y, x : x + n, c] = buf[pos]
                    pos += 1
                else:
                    out[y, x : x + n, c] = buf[pos : pos + n]
                    pos += n
                x += n
    e = out[..., 3].astype(np.int32)
    f = np.where(e > 0, np.ldexp(1.0, e - 136), 0.0)
    return out[..., :3].astype(np.float64) * f[..., None]


def write_hdr(path: str | Path, rgb: np.ndarray):
    """Write a flat (uncompressed) Radiance ``.hdr``; used by tests and tools."""
    rgb = np.asarray(rgb, np.float64)
    h, w = rgb.shape[:2]
    m = rgb.max(-1)
    mant, ex = np.frexp(m)
    scale = np.where(m > 1e-32, mant * 256.0 / np.maximum(m, 1e-32), 0.0)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(rgb * scale[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m > 1e-32, ex + 128, 0).astype(np.uint8)
    head = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode()
    Path(path).write_bytes(head + rgbe.tobytes())


def from_equirect(radiance_acescg: np.ndarray, extract_sun: bool = True, name: str = "hdri") -> Lighting:
    """An equirectangular environment -> SH plus at most one sun.

    The sun is the connected bright core (above 20% of the peak and 30x the median)
    when it covers under 1% of the sphere; its energy moves from the map to a sun
    so highlights stay sharp, and the rest is projected to SH."""
    env = np.asarray(radiance_acescg, np.float64).copy()
    suns: list[Sun] = []
    if extract_sun:
        lum = env.mean(-1)
        d, dw = equirect_directions(*env.shape[:2])
        peak, med = lum.max(), np.median(lum)
        core = (lum > 0.2 * peak) & (lum > 30 * max(med, 1e-9))
        if core.any() and dw[core].sum() < 0.01 * 4 * np.pi:
            # irradiance-weighted direction and energy of the core, above the background
            excess = np.clip(env[core] - med, 0, None)
            e = (excess * dw[core][:, None]).sum(0)
            direction = (d[core] * (excess.mean(-1) * dw[core])[:, None]).sum(0)
            suns.append(Sun(direction, e))
            env[core] = np.minimum(env[core], med)
    return Lighting(sh_project(env), suns, name)


def from_hdr(path: str | Path, intensity: float = 1.0, colorspace: str = "linear_rec709") -> Lighting:
    from .color import to_acescg

    env = to_acescg(read_hdr(path), colorspace) * float(intensity)
    return from_equirect(env, name=Path(path).stem)
