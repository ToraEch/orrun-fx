# SPDX-License-Identifier: GPL-3.0-or-later
"""Smart materials: saved layer stacks whose masks come from the bakes, so they
adapt to whatever they are applied to (edge wear lands on that object's edges).

Built-ins are below; users save their own with ``save_smart_material`` (fill
layers and generator masks only, since painted values belong to one object).
"""

from __future__ import annotations

import json
from pathlib import Path

from .colors import srgb_to_acescg
from .layers import Layer, Mask, layer_from_dict, layers_to_json


def _c(*srgb):
    return [float(x) for x in srgb_to_acescg([srgb])[0]]


def _skin_base():
    return [
        Layer(
            "Skin tone",
            channels={
                "albedo": {
                    "noise": {"scale": 0.04, "octaves": 4, "seed": 3},
                    "lo": _c(0.80, 0.60, 0.50),
                    "hi": _c(0.72, 0.50, 0.42),
                },
                "roughness": {"noise": {"scale": 0.02, "octaves": 3, "seed": 5}, "lo": 0.42, "hi": 0.6},
                "specular": {"value": 0.5},
            },
        ),
        Layer(
            "Crease redness",
            opacity=0.5,
            channels={"albedo": {"value": _c(0.70, 0.36, 0.33)}},
            masks=[Mask("ao", lo=0.05, hi=0.5, contrast=0.5)],
        ),
        Layer("Pores", channels={"normal": {"bump": {"scale": 0.004, "octaves": 2, "strength": 0.15, "seed": 9}}}),
        Layer(
            "Oily highlights",
            opacity=0.6,
            channels={"roughness": {"value": 0.32}},
            masks=[Mask("curvature", {"side": "convex"}, lo=0.0, hi=0.5)],
        ),
    ]


def _steel(name="Steel"):
    return Layer(
        name,
        channels={
            "albedo": {
                "noise": {"scale": 0.05, "octaves": 3, "seed": 1},
                "lo": _c(0.52, 0.53, 0.55),
                "hi": _c(0.62, 0.62, 0.63),
            },
            "roughness": {"noise": {"scale": 0.02, "octaves": 4, "seed": 2}, "lo": 0.22, "hi": 0.4},
            "specular": {"value": 1.0},
        },
    )


def _painted_metal_worn():
    return [
        _steel(),
        Layer(
            "Paint",
            channels={
                "albedo": {
                    "noise": {"scale": 0.08, "octaves": 3, "seed": 4},
                    "lo": _c(0.20, 0.23, 0.16),
                    "hi": _c(0.24, 0.27, 0.19),
                },
                "roughness": {"value": 0.62},
                "specular": {"value": 0.5},
            },
        ),
        Layer(
            "Edge wear",
            channels={
                "albedo": {"value": _c(0.66, 0.66, 0.67)},
                "roughness": {"value": 0.28},
                "specular": {"value": 1.0},
            },
            masks=[
                Mask("curvature", {"side": "convex"}, lo=0.08, hi=0.35, contrast=1.0),
                Mask("noise", {"scale": 0.008, "octaves": 4, "seed": 11}, op="multiply", lo=0.3, hi=0.6),
            ],
        ),
        Layer(
            "Grime",
            opacity=0.7,
            channels={"albedo": {"value": _c(0.35, 0.30, 0.24)}, "roughness": {"value": 0.85}},
            blend={"albedo": "multiply"},
            masks=[
                Mask("ao", lo=0.15, hi=0.6),
                Mask("noise", {"scale": 0.02, "seed": 6}, op="multiply", lo=0.2, hi=0.8),
            ],
        ),
    ]


def _rust():
    return [
        Layer(
            "Rust",
            channels={
                "albedo": {
                    "noise": {"scale": 0.01, "octaves": 5, "seed": 21},
                    "lo": _c(0.30, 0.13, 0.06),
                    "hi": _c(0.55, 0.28, 0.12),
                },
                "roughness": {"value": 0.88},
                "specular": {"value": 0.35},
                "normal": {"bump": {"scale": 0.003, "octaves": 3, "strength": 0.6, "seed": 22}},
            },
            masks=[
                Mask("noise", {"scale": 0.04, "octaves": 5, "seed": 23}, lo=0.5, hi=0.65),
                Mask("ao", op="max", lo=0.2, hi=0.6),
            ],
        )
    ]


def _dust():
    return [
        Layer(
            "Dust",
            channels={
                "albedo": {"value": _c(0.62, 0.58, 0.52)},
                "roughness": {"value": 0.92},
                "specular": {"value": 0.3},
            },
            masks=[
                Mask("facing", {"direction": [0, 0, 1], "power": 2.0}, lo=0.3, hi=0.9),
                Mask("noise", {"scale": 0.03, "seed": 31}, op="multiply", lo=0.25, hi=0.75),
            ],
        )
    ]


def _dirt_cavities():
    return [
        Layer(
            "Cavity dirt",
            opacity=0.8,
            channels={"albedo": {"value": _c(0.30, 0.25, 0.20)}, "roughness": {"value": 0.8}},
            blend={"albedo": "multiply"},
            masks=[Mask("ao", lo=0.1, hi=0.55, contrast=0.5)],
        )
    ]


def _bare_steel():
    s = _steel("Bare steel")
    s.channels["normal"] = {"bump": {"scale": 0.002, "octaves": 2, "strength": 0.15, "seed": 41}}
    return [s]


SMART_MATERIALS = {
    "skin_base": ("Skin tone with mottling, redness in creases, pores and oily convex areas", _skin_base),
    "painted_metal_worn": (
        "Painted steel, paint worn off the edges, grime in cavities (props, guns)",
        _painted_metal_worn,
    ),
    "bare_steel": ("Machined steel with fine grain", _bare_steel),
    "rust": ("Rust patches, more in cavities, with pitting", _rust),
    "dust": ("Dust settled on upward-facing surfaces", _dust),
    "dirt_cavities": ("Dark dirt in occluded creases", _dirt_cavities),
}


def smart_material_layers(name_or_path: str) -> list[Layer]:
    """Fresh layers of a built-in smart material, or of a saved one (.json)."""
    if name_or_path in SMART_MATERIALS:
        return SMART_MATERIALS[name_or_path][1]()
    p = Path(name_or_path)
    if p.suffix == ".json" and p.exists():
        data = json.loads(p.read_text())
        return [layer_from_dict(d) for d in data["layers"]]
    raise ValueError(f"unknown smart material {name_or_path!r}; built-ins: {sorted(SMART_MATERIALS)}")


def save_smart_material(layers: list[Layer], path: str | Path, description: str = "") -> Path:
    """Save fill layers and their generator masks as a reusable smart material."""
    keep = []
    for layer in layers:
        if layer.kind != "fill":
            continue
        masks = [m for m in layer.masks if m.kind != "paint"]
        keep.append(
            Layer(
                layer.name, "fill", layer.enabled, layer.opacity, dict(layer.channels), dict(layer.blend), masks=masks
            )
        )
    stack, arrays = layers_to_json(keep)
    if arrays:  # triplanar images: keep them inline so the file stands alone
        stack = _inline(stack, arrays)
    path = Path(path)
    path.write_text(
        json.dumps({"format": "splatpaint-smart-material", "description": description, "layers": stack}, indent=1)
    )
    return path


def _inline(obj, arrays):
    if isinstance(obj, dict):
        if set(obj) == {"$array"}:
            return arrays[obj["$array"]].tolist()
        return {k: _inline(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_inline(v, arrays) for v in obj]
    return obj
