# SPDX-License-Identifier: GPL-3.0-or-later
"""Splat Painter commands for the CLI and the MCP server (``paint_*``).

They work on a project file (``.splatpaint.npz``) that the Blender add-on reads and
writes too, so an artist and an agent can take turns. Structured arguments are
JSON strings. Pixel coordinates in ``paint_stroke`` are image coordinates of the
``paint_render`` preview from the same view (origin top left).

This module needs the rest of splatchar (USD, Pillow); the Blender add-on never
imports it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..commands import command
from .layers import Layer, Mask, evaluate, layer_from_dict, layer_mask
from .scene import PaintScene


def _json(value, default):
    if value in (None, ""):
        return default
    return json.loads(value) if isinstance(value, str) else value


def _summary(sc: PaintScene) -> dict:
    return {
        "splats": len(sc),
        "bakes": sorted(sc.bakes),
        "channels": sc.channel_names(),
        "layers": [
            {
                "index": i,
                "name": layer.name,
                "kind": layer.kind,
                "enabled": layer.enabled,
                "opacity": layer.opacity,
                "channels": layer.channel_names(),
                "masks": [m.kind for m in layer.masks],
            }
            for i, layer in enumerate(sc.layers)
        ],
        "meta": sc.meta,
    }


# ---------------------------------------------------------------- packages
def scene_from_package(path: str) -> PaintScene:
    """Rest-pose paint scene from a character package's skin splats."""
    from ..package import read_character, sheet_rest_world
    from ..sheet import SheetSplats
    from ..splats import quat_to_matrix, rest_world, triangle_frames

    ch = read_character(path)
    s = ch.splats
    if s is None:
        raise ValueError("this package has no skin splats")
    if isinstance(s, SheetSplats):
        pos, rot, scl = sheet_rest_world(ch.sheet, s)
        binding = "sheet"
        normal = None
        ex = s.extra
        if all(f"paint_normal_{a}" in ex for a in "tbn"):
            local = np.stack([ex[f"paint_normal_{a}"] for a in "tbn"], 1)
            normal = np.einsum("nij,nj->ni", quat_to_matrix(rot), local)
    else:
        pos, rot, scl = rest_world(ch.body.points, s)
        binding = "triangle"
        normal = None
        if s.normal is not None:
            R0, _ = triangle_frames(ch.body.points, s.triangle)
            normal = np.einsum("nij,nj->ni", R0, s.normal)
    base = {"albedo": s.albedo}
    if s.roughness is not None:
        base["roughness"] = s.roughness
    if s.specular is not None:
        base["specular"] = s.specular
    if normal is not None:
        base["normal"] = normal
    for k, v in s.extra.items():
        if not k.startswith("paint_normal_"):
            base[k] = np.asarray(v, np.float64)
    meta = {"source": str(Path(path).resolve()), "kind": "package", "binding": binding, "name": ch.name}
    return PaintScene(pos, rot, scl, s.opacity, base=base, meta=meta)


def apply_to_character(ch, sc: PaintScene, channels: dict[str, np.ndarray]):
    """Write evaluated channels into the character's skin splats (in place)."""
    from ..sheet import SheetSplats
    from ..splats import quat_to_matrix, triangle_frames

    s = ch.splats
    if len(s) != len(sc):
        raise ValueError(f"the package has {len(s)} skin splats but the paint project has {len(sc)}")
    s.albedo = np.clip(channels["albedo"], 0, None)
    s.roughness = np.clip(channels["roughness"], 0, 1)
    s.specular = np.clip(channels["specular"], 0, 1)
    n = channels["normal"]
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if isinstance(s, SheetSplats):
        local = np.einsum("nji,nj->ni", quat_to_matrix(s.rest_orientation), n)
        for i, a in enumerate("tbn"):
            s.extra[f"paint_normal_{a}"] = local[:, i]
    else:
        R0, _ = triangle_frames(ch.body.points, s.triangle)
        local = np.einsum("nji,nj->ni", R0, n)
        s.normal = local
    for k, v in channels.items():
        if k not in ("albedo", "roughness", "specular", "normal"):
            v = np.asarray(v, np.float64)
            if v.ndim == 1:
                s.extra[k] = v
            else:
                for i in range(v.shape[1]):
                    s.extra[f"{k}_{i}"] = v[:, i]


# ---------------------------------------------------------------- views and images
def _camera(sc: PaintScene, view: dict, size: tuple[int, int] | None = None):
    from ..appearance.camera import Camera, frame_points

    if "K" in view:
        return Camera.from_json(view)
    w, h = size or (int(view.get("size", 512)),) * 2
    return frame_points(sc.positions, float(view.get("azimuth", 0)), float(view.get("elevation", 10)), w, h)


def _viewcam(cam):
    from .brush import ViewCam

    return ViewCam.from_opencv(cam.K, cam.world_to_camera, cam.width, cam.height)


def _read_raw_image(path: str) -> np.ndarray:
    """(H, W, C) float 0..1, no colour conversion (for roughness, masks, normals)."""
    from PIL import Image

    p = Path(path)
    if p.suffix.lower() == ".npy":
        a = np.load(p).astype(np.float64)
        return a if a.ndim == 3 else a[..., None]
    im = Image.open(p)
    a = np.asarray(im)
    scale = 65535.0 if a.dtype == np.uint16 or im.mode.startswith("I;16") else 255.0
    a = a.astype(np.float64) / scale
    return a if a.ndim == 3 else a[..., None]


def _read_channel_image(path: str, channel: str, colorspace: str = "") -> tuple[np.ndarray, np.ndarray | None]:
    """(values image, alpha or None). Albedo images become linear ACEScg; normal maps
    (0..1 encoded) become vectors; anything else stays raw."""
    from ..appearance.color import read_image

    raw = _read_raw_image(path)
    alpha = raw[..., 3] if raw.shape[-1] == 4 else None
    if channel == "albedo":
        return read_image(path, colorspace or None), alpha
    if channel == "normal":
        return raw[..., :3] * 2 - 1, alpha
    return raw[..., :3], alpha


def _paint_layer(sc: PaintScene, index: int | None, name: str) -> Layer:
    if index is not None and index >= 0:
        layer = sc.layers[index]
        if layer.kind != "paint":
            raise ValueError(f"layer {index} ({layer.name}) is a fill layer, not a paint layer")
        return layer
    for layer in reversed(sc.layers):
        if layer.kind == "paint" and layer.name == name:
            return layer
    layer = Layer(name, "paint")
    sc.layers.append(layer)
    return layer


# ---------------------------------------------------------------- commands
@command
def paint_new(source: str, out: str, bake: str = "curvature,ao", edge_width: float = 0.01) -> dict:
    """Start a splat paint project from a character package (.usda) or a 3DGS .ply.

    bake: comma-separated bakes to run now (curvature, ao); edge_width (metres) sets how
    broad an edge the curvature bake sees."""
    sc = PaintScene.from_ply(source) if source.lower().endswith(".ply") else scene_from_package(source)
    _bake(sc, bake, edge_width)
    sc.save(out)
    return {"project": str(out), **_summary(sc)}


def _bake(sc: PaintScene, which: str, edge_width: float = 0.01, ao_distance: float = 0.0, ao_rays: int = 24):
    from .bake import bake_ao, bake_curvature

    done = {}
    for name in [w.strip() for w in (which or "").split(",") if w.strip()]:
        if name == "curvature":
            sc.bakes["curvature"] = bake_curvature(
                sc.positions, sc.normals, sc.opacity, edge_width=float(edge_width), radius=sc.radius
            )
        elif name == "ao":
            sc.bakes["ao"] = bake_ao(
                sc.positions, sc.normals, radius=sc.radius, distance=float(ao_distance) or None, rays=int(ao_rays)
            )
        else:
            raise ValueError(f"unknown bake {name!r}; use curvature, ao")
        v = sc.bakes[name]
        done[name] = {"min": float(v.min()), "mean": float(v.mean()), "max": float(v.max())}
    return done


@command
def paint_bake(
    project: str, which: str = "curvature,ao", edge_width: float = 0.01, ao_distance: float = 0.0, ao_rays: int = 24
) -> dict:
    """Bake curvature and/or ambient occlusion from the splats (masks and smart materials use them)."""
    sc = PaintScene.load(project)
    done = _bake(sc, which, edge_width, ao_distance, ao_rays)
    sc.save(project)
    return {"project": project, "baked": done}


@command
def paint_info(project: str) -> dict:
    """Layers, channels and bakes of a splat paint project, and the built-in smart materials."""
    from .smart import SMART_MATERIALS

    sc = PaintScene.load(project)
    return {**_summary(sc), "smart_materials": {k: v[0] for k, v in SMART_MATERIALS.items()}}


@command
def paint_add_layer(project: str, layer: str, index: int = -1) -> dict:
    """Add a layer from JSON, e.g. {"name": "Freckles", "kind": "fill", "channels": {"albedo":
    {"value": [0.3, 0.15, 0.08]}}, "masks": [{"kind": "noise", "params": {"scale": 0.005}, "lo": 0.6, "hi": 0.7}]}.

    index: position in the stack (-1 = top)."""
    sc = PaintScene.load(project)
    lay = layer_from_dict(_json(layer, {}))
    if index < 0:
        sc.layers.append(lay)
    else:
        sc.layers.insert(index, lay)
    sc.save(project)
    return _summary(sc)


@command
def paint_set_layer(project: str, index: int, changes: str) -> dict:
    """Change a layer's fields from JSON (name, enabled, opacity, channels, blend, masks)."""
    sc = PaintScene.load(project)
    lay = sc.layers[index]
    for k, v in _json(changes, {}).items():
        if k == "masks":
            v = [Mask(**m) for m in v]
        if not hasattr(lay, k):
            raise ValueError(f"layers have no field {k!r}")
        setattr(lay, k, v)
    lay.__post_init__()
    sc.save(project)
    return _summary(sc)


@command
def paint_remove_layer(project: str, index: int) -> dict:
    """Remove a layer from the stack."""
    sc = PaintScene.load(project)
    sc.layers.pop(index)
    sc.save(project)
    return _summary(sc)


@command
def paint_add_mask(project: str, layer: int, mask: str) -> dict:
    """Add a mask to a layer from JSON, e.g. {"kind": "curvature", "params": {"side": "convex"}, "lo": 0.1,
    "hi": 0.4, "op": "multiply"}. Kinds: paint, curvature, ao, noise, height, facing, region, bake, constant."""
    sc = PaintScene.load(project)
    sc.layers[layer].masks.append(Mask(**_json(mask, {})))
    sc.save(project)
    return _summary(sc)


@command
def paint_remove_mask(project: str, layer: int, index: int) -> dict:
    """Remove a mask from a layer."""
    sc = PaintScene.load(project)
    sc.layers[layer].masks.pop(index)
    sc.save(project)
    return _summary(sc)


@command
def paint_smart_material(project: str, name: str, opacity: float = 1.0) -> dict:
    """Add a smart material's layers on top (built-in name, or a saved .json)."""
    from .smart import smart_material_layers

    sc = PaintScene.load(project)
    new = smart_material_layers(name)
    for lay in new:
        lay.opacity *= float(opacity)
    sc.layers.extend(new)
    sc.save(project)
    return _summary(sc)


@command
def paint_save_smart_material(project: str, out_json: str, layers: str = "", description: str = "") -> dict:
    """Save fill layers (all, or a comma-separated list of indices) as a reusable smart material."""
    from .smart import save_smart_material

    sc = PaintScene.load(project)
    pick = [sc.layers[int(i)] for i in layers.split(",") if i.strip()] if layers else sc.layers
    save_smart_material(pick, out_json, description)
    return {"smart_material": out_json, "layers": [lay.name for lay in pick if lay.kind == "fill"]}


@command
def paint_project_image(
    project: str,
    image: str,
    view: str = '{"azimuth": 0, "elevation": 10}',
    channel: str = "albedo",
    layer_name: str = "Projected",
    colorspace: str = "",
    min_facing: float = 0.15,
) -> dict:
    """Project an image (concept art, AI-made texture, photo) through a view onto the visible splats.

    view: an OpenCV camera {"K", "world_to_camera", "width", "height"} (as in captures.json),
    or {"azimuth", "elevation"} for the same framing as paint_render. The image's own size is
    used for the orbit view. The paint goes into a paint layer named layer_name (created if missing).
    A PNG alpha channel limits the projection to a cut-out."""
    sc = PaintScene.load(project)
    img, alpha = _read_channel_image(image, channel, colorspace)
    cam = _camera(sc, _json(view, {}), (img.shape[1], img.shape[0]))
    lay = _paint_layer(sc, None, layer_name)
    from .brush import project_image

    n = project_image(sc, _viewcam(cam), img, lay, channel, alpha=alpha, min_facing=float(min_facing))
    sc.save(project)
    return {"painted_splats": n, "layer": lay.name, "camera": cam.to_json()}


@command
def paint_stroke(
    project: str,
    points: str,
    value: str,
    channel: str = "albedo",
    view: str = '{"azimuth": 0, "elevation": 10, "size": 512}',
    radius_px: float = 20.0,
    strength: float = 1.0,
    hardness: float = 0.5,
    layer: int = -1,
    layer_name: str = "Paint",
    target: str = "channel",
    erase: bool = False,
) -> dict:
    """Paint a brush stroke along pixel points [[x, y], ...] of a view (top-left origin, as in
    paint_render's image), so an agent can paint what it sees.

    value: JSON, an RGB list in linear ACEScg for albedo or a number. target: channel (paint the
    value) or mask (reveal the layer through its paint mask; erase hides it)."""
    from .brush import brush_weights, paint_dab, paint_mask_dab, visible_splats

    sc = PaintScene.load(project)
    v = _json(view, {})
    cam = _camera(sc, v)
    vc = _viewcam(cam)
    if target == "mask":
        lay = sc.layers[layer]
    else:
        lay = _paint_layer(sc, layer if layer >= 0 else None, layer_name)
    vis = visible_splats(sc, vc)
    pts = np.asarray(_json(points, []), np.float64).reshape(-1, 2)
    # dabs every third of a radius along the stroke
    dabs = [pts[0]] if len(pts) else []
    for a, b in zip(pts[:-1], pts[1:], strict=False):
        k = max(int(np.ceil(np.linalg.norm(b - a) / (radius_px / 3))), 1)
        dabs += [a + (b - a) * (i / k) for i in range(1, k + 1)]
    touched = set()
    val = _json(value, 1.0)
    for d in dabs:
        idx, w = brush_weights(sc, vc, (d[0], cam.height - d[1]), radius_px, strength, hardness, visible=vis)
        if target == "mask":
            paint_mask_dab(lay.paint_mask(), len(sc), idx, w, erase=erase)
        else:
            paint_dab(lay, sc, channel, val, idx, w, erase=erase)
        touched.update(idx.tolist())
    sc.save(project)
    return {"dabs": len(dabs), "splats_touched": len(touched), "layer": lay.name}


@command
def paint_render(
    project: str,
    out_png: str,
    channel: str = "albedo",
    azimuth: float = 0.0,
    elevation: float = 10.0,
    size: int = 512,
    mask_layer: int = -1,
) -> dict:
    """Render the evaluated paint (unlit) from an orbit view: albedo, roughness, specular, normal,
    a bake (curvature, ao) or, with channel=mask, the mask of layer mask_layer."""
    from ..appearance.color import write_png
    from ..appearance.raster import rasterize_surfels
    from .colors import srgb_to_acescg
    from .scene import quat_to_matrix

    sc = PaintScene.load(project)
    ch = evaluate(sc)
    if channel == "albedo":
        col = ch["albedo"]
    else:
        if channel == "mask":
            v = layer_mask(sc, sc.layers[mask_layer])
        elif channel == "normal":
            v = ch["normal"] * 0.5 + 0.5
        elif channel in sc.bakes:
            v = sc.bakes[channel] * 0.5 + 0.5 if channel == "curvature" else sc.bakes[channel]
        else:
            v = ch[channel]
        v = np.asarray(v, np.float64)
        col = srgb_to_acescg(np.clip(v if v.ndim == 2 else np.repeat(v[:, None], 3, 1), 0, 1))
    cam = _camera(sc, {"azimuth": azimuth, "elevation": elevation}, (int(size), int(size)))
    scales = sc.scales.copy()
    r = rasterize_surfels(cam, sc.positions, quat_to_matrix(sc.rotations), scales, sc.opacity)
    write_png(out_png, r.image(col, np.zeros(3)), alpha=r.alpha())
    return {"image": out_png, "channel": channel, "camera": cam.to_json()}


@command
def paint_export_ply(project: str, out: str) -> dict:
    """Export the evaluated paint as a 3DGS PLY (albedo as colour, plus roughness, specular, normal)."""
    sc = PaintScene.load(project)
    sc.to_ply(out, evaluate(sc))
    return {"ply": out, "splats": len(sc)}


@command
def paint_apply(project: str, package: str = "", note: str = "") -> dict:
    """Evaluate the stack and publish a new character package version with the painted material.

    package: the package the project came from (default: the project's source)."""
    from ..package import publish, read_character

    sc = PaintScene.load(project)
    path = package or sc.meta.get("source", "")
    if not path or not str(path).endswith((".usda", ".usd", ".usdc")):
        raise ValueError("this project did not come from a character package; pass package=")
    ch = read_character(path)
    apply_to_character(ch, sc, evaluate(sc))
    root = Path(path).resolve().parent.parent.parent
    pub = publish(ch, root, note=note or f"painted ({len(sc.layers)} layers)")
    return {"path": str(pub.path), "version": pub.version, "breaking": pub.breaking, "splats": len(sc)}
