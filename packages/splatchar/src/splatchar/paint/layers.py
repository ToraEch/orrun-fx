# SPDX-License-Identifier: GPL-3.0-or-later
"""Layers, masks and the stack evaluation.

A stack is evaluated bottom to top over the scene's base channels. Each layer
contributes some channels, each with a blend mode, weighted by the layer opacity
times its mask stack (and, for paint layers, by where it was painted).

Fill layer channel sources (one per channel, a dict):

- ``{"value": v}``: constant (RGB for albedo, a number otherwise; for ``normal`` a
  tangent-space vector, (0, 0, 1) = unchanged).
- ``{"noise": {"scale", "octaves", "roughness", "seed"}, "lo": a, "hi": b}``: 3D fractal
  noise between two values.
- ``{"triplanar": {"scale", "sharpness"}, "image": array}``: a tiling image projected
  along x, y and z; albedo images must already be linear ACEScg.
- ``{"bump": {"scale", "octaves", "strength", "seed"}}``: normal channel only, a
  noise bump (hammered metal, pores, grain).
- ``{"udim": {"maps": {tile: path or array}}}`` (or ``{"maps": {channel: {tile: ...}}}``): UDIM
  texture maps read at each sample's uv (texels have uvs; surfels get the mesh's through a
  ``sync.PaintLink``). EXR maps are linear (albedo in ACEScg); PNG albedo is read as sRGB.
  This is how AI painted maps and imported textures enter the stack as ordinary layers.

Mask kinds: ``paint``, ``curvature``, ``ao``, ``noise``, ``height``, ``facing``,
``region``, ``bake`` (any baked array: curvature, ao, cavity, thickness, ...), ``udim`` (a UDIM
map, such as the AI painter's confidence), ``constant`` and ``part`` (the shapes of a field
model that own each splat, like Substance's ID masks); each goes through levels
(lo, hi, contrast, invert) and combines with the masks below it by ``op``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields

import numpy as np

from .noise import fbm, fbm_gradient, triplanar

BLEND_MODES = ("normal", "multiply", "add", "subtract", "screen", "overlay", "detail")
MASK_KINDS = (
    "paint", "curvature", "ao", "cavity", "thickness", "noise", "height", "facing", "region", "bake", "constant",
    "part", "udim",
)  # fmt: skip
MASK_OPS = ("multiply", "add", "subtract", "max", "min", "replace")
CLIP01 = {"roughness", "specular"}


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def ensure_bake(scene, name: str) -> np.ndarray:
    """A bake the stack needs, baked now with defaults if missing. A scene with its own
    bakers (``TexelScene.make_bake``: bakes on the mesh) uses them."""
    if name not in scene.bakes:
        from .bake import bake_ao, bake_curvature

        if hasattr(scene, "make_bake"):
            scene.bakes[name] = scene.make_bake(name)
        elif name == "curvature":
            scene.bakes[name] = bake_curvature(scene.positions, scene.normals, scene.opacity, radius=scene.radius)
        elif name == "ao":
            scene.bakes[name] = bake_ao(scene.positions, scene.normals, radius=scene.radius)
        elif name == "cavity":
            # fine concave creases only (pores, panel gaps, wrinkles)
            c = bake_curvature(scene.positions, scene.normals, scene.opacity, edge_width=0.003, radius=scene.radius)
            scene.bakes[name] = np.maximum(-c, 0)
        elif name == "thickness":
            ext = float((scene.positions.max(0) - scene.positions.min(0)).max())
            scene.bakes[name] = bake_ao(scene.positions, -scene.normals, radius=scene.radius, distance=0.05 * ext)
        else:
            raise ValueError(f"no bake named {name!r} in this scene")
    return scene.bakes[name]


# ---------------------------------------------------------------- masks
@dataclass
class Mask:
    kind: str = "paint"
    params: dict = field(default_factory=dict)
    op: str = "multiply"
    lo: float = 0.0
    hi: float = 1.0
    contrast: float = 0.0  # 0 = linear, 1 = full smoothstep S-curve
    invert: bool = False
    opacity: float = 1.0
    enabled: bool = True
    values: np.ndarray | None = None  # paint masks

    def __post_init__(self):
        if self.kind not in MASK_KINDS:
            raise ValueError(f"unknown mask kind {self.kind!r}; use one of {MASK_KINDS}")
        if self.op not in MASK_OPS:
            raise ValueError(f"unknown mask op {self.op!r}; use one of {MASK_OPS}")

    def raw(self, scene) -> np.ndarray:
        n, p = len(scene), self.params
        k = self.kind
        if k == "paint":
            return np.zeros(n) if self.values is None else np.asarray(self.values, np.float64)
        if k == "constant":
            return np.full(n, float(p.get("value", 1.0)))
        if k == "curvature":
            c = ensure_bake(scene, "curvature")
            side = p.get("side", "convex")
            return {
                "convex": np.maximum(c, 0),
                "concave": np.maximum(-c, 0),
                "both": np.abs(c),
                "signed": 0.5 + 0.5 * c,
            }[side]
        if k == "ao":
            ao = ensure_bake(scene, "ao")
            return 1.0 - ao if p.get("occluded", True) else ao
        if k in ("cavity", "thickness"):
            return ensure_bake(scene, k)
        if k == "bake":
            return ensure_bake(scene, p["name"])
        if k == "udim":
            v = sample_udim(scene, p["maps"])
            return v[:, int(p.get("channel", 0))] if v.ndim == 2 else v
        if k == "part":
            # an ID mask: splats owned by the named shapes of a field model
            if "part" not in scene.bakes:
                raise ValueError("this scene has no parts (open a field model recipe to get them)")
            names = list(scene.meta.get("parts", []))
            want = p.get("parts", [])
            want = [want] if isinstance(want, (str, int)) else want
            ids = [
                names.index(w) if isinstance(w, str) else int(w) for w in want if not isinstance(w, str) or w in names
            ]
            return np.isin(np.round(scene.bakes["part"]).astype(np.int64), ids).astype(np.float64)
        if k == "noise":
            return _noise(scene, p)
        if k == "height":
            axis = _unit(np.asarray(p.get("axis", (0, 0, 1)), np.float64))
            h = scene.positions @ axis
            a = float(p.get("start", h.min()))
            b = float(p.get("end", h.max()))
            return np.clip((h - a) / (b - a if abs(b - a) > 1e-12 else 1e-12), 0, 1)
        if k == "facing":
            d = _unit(np.asarray(p.get("direction", (0, 0, 1)), np.float64))
            return np.clip(scene.base["normal"] @ d, 0, 1) ** float(p.get("power", 1.0))
        if k == "region":
            soft = max(float(p.get("falloff", 0.0)), 1e-9)
            if "radius" in p:
                d = np.linalg.norm(scene.positions - np.asarray(p["center"], np.float64), axis=1) - float(p["radius"])
            else:
                lo, hi = np.asarray(p["min"], np.float64), np.asarray(p["max"], np.float64)
                d = np.max(np.maximum(lo - scene.positions, scene.positions - hi), axis=1)
            return np.clip(0.5 - d / soft, 0, 1) if soft > 1e-6 else (d <= 0).astype(np.float64)
        raise ValueError(k)

    def evaluate(self, scene) -> np.ndarray:
        v = self.raw(scene)
        span = self.hi - self.lo
        v = np.clip((v - self.lo) / (span if abs(span) > 1e-9 else 1e-9), 0, 1)
        if self.contrast:
            v = v + float(self.contrast) * (v * v * (3 - 2 * v) - v)
        if self.invert:
            v = 1.0 - v
        return v * float(self.opacity)


def _key(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=lambda o: f"<array {id(o)} {getattr(o, 'shape', '')}>")


def _mask_value(scene, mk: Mask, cache: dict | None) -> np.ndarray:
    if cache is None or mk.kind == "paint":
        return mk.evaluate(scene)
    key = "mask:" + _key([mk.kind, mk.params, mk.lo, mk.hi, mk.contrast, mk.invert, mk.opacity])
    if key not in cache:
        cache[key] = mk.evaluate(scene)
    return cache[key]


def mask_stack(scene, masks: list[Mask], cache: dict | None = None) -> np.ndarray:
    m = None
    for mk in masks:
        if not mk.enabled:
            continue
        v = _mask_value(scene, mk, cache)
        if m is None or mk.op == "replace":
            m = v
        elif mk.op == "multiply":
            m = m * v
        elif mk.op == "add":
            m = np.minimum(m + v, 1.0)
        elif mk.op == "subtract":
            m = np.maximum(m - v, 0.0)
        elif mk.op == "max":
            m = np.maximum(m, v)
        elif mk.op == "min":
            m = np.minimum(m, v)
    return np.ones(len(scene)) if m is None else m


# ---------------------------------------------------------------- UDIM maps
_IMAGE_CACHE: dict = {}


def load_map(src, srgb: bool = False) -> np.ndarray:
    """A texture map as (H, W, C) float: a path (EXR linear, PNG/JPG/TIF) or an array."""
    if not isinstance(src, (str, bytes)) and not hasattr(src, "__fspath__"):
        a = np.asarray(src, np.float64)
        return a[..., None] if a.ndim == 2 else a
    import os

    path = os.fspath(src)
    key = (path, os.path.getmtime(path), srgb)
    if key not in _IMAGE_CACHE:
        if path.lower().endswith(".exr"):
            from .exr import read_rgb

            img = read_rgb(path).astype(np.float64)
        else:
            from PIL import Image

            im = Image.open(path)
            a = np.asarray(im)
            scale = 65535.0 if a.dtype == np.uint16 or im.mode.startswith("I;16") else 255.0
            img = a.astype(np.float64) / scale
            if img.ndim == 2:
                img = img[..., None]
            if srgb and img.shape[2] >= 3:
                from .colors import srgb_to_acescg

                img = np.concatenate([srgb_to_acescg(img[..., :3].reshape(-1, 3)).reshape(img[..., :3].shape),
                                      img[..., 3:]], -1)  # fmt: skip
        if len(_IMAGE_CACHE) > 64:
            _IMAGE_CACHE.clear()
        _IMAGE_CACHE[key] = img
    return _IMAGE_CACHE[key]


def sample_udim(scene, maps: dict, srgb: bool = False) -> np.ndarray:
    """Sample UDIM maps {tile: path or array} at each sample's uv: (N,) or (N, C).
    Samples on tiles with no map get 0."""
    from .noise import sample_image

    uv = getattr(scene, "uv", None)
    if uv is None:
        raise ValueError("these samples have no uvs: link the splats to a mesh (sync.PaintLink) to use UDIM maps")
    uv = np.asarray(uv, np.float64)
    tiles = 1001 + np.floor(uv[:, 0]).astype(np.int64) + 10 * np.floor(uv[:, 1]).astype(np.int64)
    out = None
    for tile, src in maps.items():
        img = load_map(src, srgb=srgb)
        if out is None:
            out = np.zeros((len(uv), img.shape[2]))
        m = tiles == int(tile)
        if not m.any():
            continue
        t = int(tile) - 1001
        ou, ov = t % 10, t // 10
        # image row 0 is the top (v = 1 of the tile)
        loc = np.stack([uv[m, 0] - ou, 1 - (uv[m, 1] - ov)], 1)
        out[m] = sample_image(img, loc, wrap=False)[:, : out.shape[1]]
    if out is None:
        return np.zeros(len(uv))
    return out[:, 0] if out.shape[1] == 1 else out


# ---------------------------------------------------------------- layers
@dataclass
class Layer:
    name: str = "Layer"
    kind: str = "fill"  # fill or paint
    enabled: bool = True
    opacity: float = 1.0
    channels: dict = field(default_factory=dict)  # fill: channel -> source dict
    blend: dict = field(default_factory=dict)  # channel -> blend mode (default "normal", "detail" for bumps)
    painted: dict = field(default_factory=dict)  # paint: channel -> (N,) or (N, 3) values
    alpha: dict = field(default_factory=dict)  # paint: channel -> (N,) coverage 0..1
    masks: list = field(default_factory=list)
    # free notes: uid (pairs layers across mesh and splats), made_by ("ai"), recipe, folder
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in ("fill", "paint"):
            raise ValueError(f"layer kind must be fill or paint, not {self.kind!r}")
        self.masks = [m if isinstance(m, Mask) else Mask(**m) for m in self.masks]
        for mode in self.blend.values():
            if mode not in BLEND_MODES:
                raise ValueError(f"unknown blend mode {mode!r}; use one of {BLEND_MODES}")

    def channel_names(self) -> list[str]:
        return list(self.channels if self.kind == "fill" else self.painted)

    def blend_mode(self, ch: str) -> str:
        if ch in self.blend:
            return self.blend[ch]
        if ch == "normal" and "bump" in self.channels.get("normal", {}):
            return "detail"
        return "normal"

    def ensure_paint_channel(self, ch: str, n: int, width: int):
        if ch not in self.painted:
            self.painted[ch] = np.zeros((n, width)) if width > 1 else np.zeros(n)
            self.alpha[ch] = np.zeros(n)

    def paint_mask(self) -> Mask:
        """The layer's paint mask, added on first use."""
        for m in self.masks:
            if m.kind == "paint":
                return m
        m = Mask("paint", op="multiply")
        self.masks.append(m)
        return m


def _octaves(scene, scale: float, octaves: int) -> int:
    """Drop noise octaves finer than the splats can show (finest feature >= 3 splat radii):
    finer detail only aliases into speckle and sparkle."""
    r = float(np.median(scene.radius)) if len(scene) else 0.0
    if r <= 0:
        return int(octaves)
    keep = int(np.floor(np.log2(max(scale / (3.0 * r), 1.0)))) + 1
    return max(1, min(int(octaves), keep))


def _noise(scene, p: dict) -> np.ndarray:
    """Fractal noise 0..1 limited to what the splats can show. Octaves finer than 3 splat radii
    are dropped; a base scale finer than that fades to flat grey (0.5) rather than sparkle."""
    scale = float(p.get("scale", 0.05))
    t = fbm(
        scene.positions,
        scale,
        _octaves(scene, scale, int(p.get("octaves", 4))),
        float(p.get("roughness", 0.5)),
        int(p.get("seed", 0)),
    )
    r = float(np.median(scene.radius)) if len(scene) else 0.0
    if r > 0 and scale < 3.0 * r:
        t = 0.5 + (t - 0.5) * (scale / (3.0 * r)) ** 2
    return t


def _fill_values(scene, ch: str, spec: dict) -> np.ndarray:
    n = len(scene)
    if "value" in spec:
        v = np.asarray(spec["value"], np.float64)
        if ch == "normal":
            R = scene.frames
            t = _unit(v)
            # tangent space of each splat: its x, y axes and the geometric normal
            nz = scene.normals
            return _unit(R[:, :, 0] * t[0] + R[:, :, 1] * t[1] + nz * t[2])
        return np.tile(v, (n, 1)) if v.ndim else np.full(n, float(v))
    if "noise" in spec:
        t = _noise(scene, spec["noise"])
        lo, hi = np.asarray(spec.get("lo", 0.0), np.float64), np.asarray(spec.get("hi", 1.0), np.float64)
        return lo + (hi - lo) * (t[:, None] if lo.ndim or hi.ndim else t)
    if "triplanar" in spec:
        p = spec["triplanar"]
        img = np.asarray(spec["image"], np.float64)
        v = triplanar(img, scene.positions, scene.normals, float(p.get("scale", 0.1)), float(p.get("sharpness", 4.0)))
        if ch == "albedo":
            return v[:, :3] if v.shape[1] >= 3 else np.repeat(v[:, :1], 3, 1)
        return v[:, :3].mean(1)
    if "udim" in spec:
        maps = spec["udim"]["maps"]
        if ch in maps and isinstance(maps[ch], dict):
            maps = maps[ch]
        v = sample_udim(scene, maps, srgb=ch == "albedo")
        if ch == "albedo":
            if v.ndim == 1:
                return np.repeat(v[:, None], 3, 1)
            return v[:, :3] if v.shape[1] >= 3 else np.repeat(v[:, :1], 3, 1)
        if ch == "normal":  # a tangent-space normal map
            t = (v[:, :3] if v.ndim == 2 else np.repeat(v[:, None], 3, 1)) * 2 - 1
            R = scene.frames
            return _unit(np.einsum("nij,nj->ni", R, t))
        return v[:, 0] if v.ndim == 2 else v
    if "bump" in spec:
        if ch != "normal":
            raise ValueError("bump is a normal-channel source")
        p = spec["bump"]
        scale = max(float(p.get("scale", 0.01)), 3.0 * float(np.median(scene.radius)))
        g = fbm_gradient(
            scene.positions, scale, _octaves(scene, scale, int(p.get("octaves", 3))), int(p.get("seed", 0))
        )
        nz = scene.normals
        g = g - (g * nz).sum(1, keepdims=True) * nz
        return _unit(nz - float(p.get("strength", 0.3)) * scale * g)
    raise ValueError(f"channel {ch!r}: unknown source {sorted(spec)}")


def _blend(prev: np.ndarray, v: np.ndarray, w: np.ndarray, mode: str, ch: str, geo_normal: np.ndarray) -> np.ndarray:
    wv = w[:, None] if prev.ndim == 2 else w
    if ch == "normal":
        if mode == "detail":
            return _unit(prev + wv * (v - geo_normal))
        return _unit(prev + wv * (v - prev))
    if mode == "normal":
        target = v
    elif mode == "multiply":
        target = prev * v
    elif mode == "add":
        target = prev + v
    elif mode == "subtract":
        target = prev - v
    elif mode == "screen":
        target = 1 - (1 - prev) * (1 - v)
    elif mode == "overlay":
        target = np.where(prev < 0.5, 2 * prev * v, 1 - 2 * (1 - prev) * (1 - v))
    else:  # detail on a non-normal channel: add around mid grey
        target = prev + (v - 0.5)
    out = prev + wv * (target - prev)
    if ch in CLIP01:
        return np.clip(out, 0, 1)
    if ch == "albedo":
        return np.clip(out, 0, None)
    return out


def layer_weight(scene, layer: Layer, cache: dict | None = None) -> np.ndarray:
    return float(layer.opacity) * mask_stack(scene, layer.masks, cache)


def layer_mask(scene, layer: Layer, cache: dict | None = None) -> np.ndarray:
    """What the layer's mask stack lets through, 0..1 per splat (for display)."""
    return mask_stack(scene, layer.masks, cache)


def evaluate(scene, upto: int | None = None, cache: dict | None = None) -> dict[str, np.ndarray]:
    """Final channels after layers [0, upto) (all by default), bottom to top.

    ``cache`` (a dict the caller keeps) remembers fill values and generator masks, which
    do not change while painting, so re-evaluating during a brush stroke only blends.
    Clear it after baking."""
    out = {k: v.copy() for k, v in scene.base.items()}
    geo = scene.normals
    n = len(scene)
    for layer in scene.layers[:upto]:
        if not layer.enabled or layer.opacity <= 0:
            continue
        w = layer_weight(scene, layer, cache)
        for ch in layer.channel_names():
            if layer.kind == "fill":
                if cache is None:
                    v = _fill_values(scene, ch, layer.channels[ch])
                else:
                    key = f"fill:{ch}:" + _key(layer.channels[ch])
                    if key not in cache:
                        cache[key] = _fill_values(scene, ch, layer.channels[ch])
                    v = cache[key]
                wc = w
            else:
                v = np.asarray(layer.painted[ch], np.float64)
                wc = w * np.asarray(layer.alpha.get(ch, np.ones(n)), np.float64)
            if ch not in out:
                out[ch] = np.zeros_like(v)
            out[ch] = _blend(out[ch], v, wc, layer.blend_mode(ch), ch, geo)
    return out


# ---------------------------------------------------------------- serialisation
def _encode(obj, arrays: dict, prefix: str):
    if isinstance(obj, np.ndarray):
        key = f"{prefix}"
        arrays[key] = obj
        return {"$array": key}
    if isinstance(obj, (Layer, Mask)):
        return {f.name: _encode(getattr(obj, f.name), arrays, f"{prefix}.{f.name}") for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: _encode(v, arrays, f"{prefix}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(v, arrays, f"{prefix}.{i}") for i, v in enumerate(obj)]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _decode(obj, arrays: dict):
    if isinstance(obj, dict):
        if set(obj) == {"$array"}:
            return np.asarray(arrays[obj["$array"]], np.float64)
        return {k: _decode(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v, arrays) for v in obj]
    return obj


def layers_to_json(layers: list[Layer]) -> tuple[list, dict]:
    arrays: dict = {}
    return [_encode(layer, arrays, f"L{i}") for i, layer in enumerate(layers)], arrays


def layer_from_dict(d: dict, arrays: dict | None = None) -> Layer:
    d = _decode(d, arrays or {})
    d["masks"] = [Mask(**m) for m in d.get("masks", [])]
    return Layer(**d)


def layers_from_json(stack: list, arrays: dict) -> list[Layer]:
    return [layer_from_dict(d, arrays) for d in stack]
