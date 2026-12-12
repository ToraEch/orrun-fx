# SPDX-License-Identifier: GPL-3.0-or-later
"""Appearance commands: the same functions back the CLI, the MCP server and later the UI.

Arguments that hold structure (poses, lightings) are JSON strings so the CLI and
MCP can pass them the same way.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..commands import command


def _json(value, default):
    if value in (None, ""):
        return default
    return json.loads(value) if isinstance(value, str) else value


def _char_root(path: str) -> Path:
    """The folder that holds the character folder: <root>/<Name>/<version>/<name>.usda."""
    return Path(path).resolve().parent.parent.parent


@command
def render_character(
    path: str,
    out_png: str,
    lighting: str = "studio",
    pose: str = "",
    azimuth: float = 0.0,
    elevation: float = 10.0,
    size: int = 512,
) -> dict:
    """Render the character's skin splats relit, posed, from one view to a PNG.

    lighting: a preset (flat, studio, sunset, overcast), an .hdr file, or JSON like
    {"preset": "sunset", "rotate_deg": 90}. pose: JSON {joint: [x, y, z] degrees};
    field-riding (sheet) skin is posed by the flesh solver, so it slides and sags."""
    from ..package import read_character
    from .bindings import posed_nodes, render_view_fn, rest_points_of
    from .camera import frame_points
    from .color import write_png
    from .lighting import Lighting
    from .render import render

    ch = read_character(path)
    if ch.splats is None:
        raise ValueError("this package has no skin splats")
    lt_spec = lighting if not lighting.strip().startswith("{") else json.loads(lighting)
    lt = Lighting.from_spec(lt_spec)
    posed, posed_n = posed_nodes(ch, _json(pose, {}))
    pts = rest_points_of(ch) if posed is None else posed
    cam = frame_points(pts, float(azimuth), float(elevation), int(size), int(size))
    view = render_view_fn(ch)(posed, posed_n, ch.splats)
    img, alpha = render(cam, view, ch.splats, lt)
    write_png(out_png, img, alpha=alpha)
    return {"image": str(out_png), "lighting": lt.name, "size": int(size), "coverage": float((alpha > 0.5).mean())}


@command
def render_captures(
    path: str,
    out_dir: str,
    views: int = 8,
    elevations: str = "[10, -20, 45]",
    lighting: str = "flat",
    light_stage: int = 0,
    size: int = 256,
    pose: str = "",
) -> dict:
    """Render a capture set of the character (synthetic capture): images, cameras and lighting
    in a captures.json folder that fit_appearance reads. light_stage > 0 adds that many
    single-light frames per camera, for fitting roughness, specular and normals. pose:
    JSON {joint: [x, y, z] degrees} to capture the character posed (recorded per capture)."""
    from ..package import read_character
    from .bindings import posed_nodes, render_view_fn, rest_points_of
    from .camera import orbit
    from .color import write_png
    from .lighting import Lighting
    from .lighting import light_stage as stage_light
    from .render import render

    ch = read_character(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pose_spec = _json(pose, {})
    posed, posed_n = posed_nodes(ch, pose_spec)
    pts = rest_points_of(ch) if posed is None else posed
    sv = render_view_fn(ch)(posed, posed_n, ch.splats)
    rng = np.random.default_rng(0)
    entries = []
    for i, cam in enumerate(orbit(pts, int(views), int(size), int(size), elevations=tuple(_json(elevations, [10])))):
        frames = [("base", lighting)]
        to_cam = cam.center - pts.mean(0)
        to_cam /= np.linalg.norm(to_cam)
        for j in range(int(light_stage)):
            d = to_cam + rng.normal(0, 0.8, 3)
            frames.append((f"ls{j}", stage_light(d).to_json()))
        for tag, spec in frames:
            lt = Lighting.from_spec(spec)
            img, _ = render(cam, sv, ch.splats, lt)
            name = f"cam{i:02d}_{tag}"
            np.save(out / f"{name}.npy", img.astype(np.float32))
            entry = {"name": name, "image": f"{name}.npy", "camera": cam.to_json(), "lighting": lt.to_json()}
            if pose_spec:
                entry["pose"] = pose_spec
            entries.append(entry)
    (out / "captures.json").write_text(
        json.dumps({"colorspace": "acescg", "background": [0, 0, 0], "captures": entries}, indent=1), encoding="utf-8"
    )
    write_png(out / "preview.png", np.load(out / f"{entries[0]['name']}.npy"))
    return {"folder": str(out), "captures": len(entries)}


@command
def fit_appearance(
    path: str,
    captures: str,
    out_dir: str = "",
    note: str = "",
    iterations: int = 4,
    fit_material: bool = True,
    fit_normals: bool = True,
    unknown_lighting: bool = False,
    albedo_reference: str = "",
) -> dict:
    """Fit relightable albedo, roughness, specular and normals onto the skin splats from a
    captures folder, and publish the result as a new package version.

    unknown_lighting: ignore the lighting in captures.json and estimate it (AI-made
    views, casual photos). albedo_reference: JSON [r, g, b], the expected mean
    albedo in linear ACEScg, which fixes brightness and tint when lighting is unknown."""
    from ..package import publish, read_character
    from .bindings import rest_points_of
    from .fit import FitOptions, load_captures
    from .fit import fit_appearance as fit

    ch = read_character(path)
    caps = load_captures(captures, ch)
    if unknown_lighting:
        for c in caps:
            c.lighting = None
    meta = json.loads((Path(captures) / "captures.json").read_text(encoding="utf-8"))
    ref = _json(albedo_reference, meta.get("albedo_reference"))
    opts = FitOptions(
        iterations=int(iterations),
        fit_material=bool(fit_material),
        fit_normals=bool(fit_normals),
        albedo_reference=None if ref is None else np.asarray(ref, np.float64),
    )
    ch.splats, report = fit(rest_points_of(ch), ch.splats, caps, opts, sheet=ch.sheet)
    ch.source = f"{ch.source}; appearance fitted from {Path(captures).name}".strip("; ")
    pub = publish(ch, out_dir or _char_root(path), note=note or f"appearance from {Path(captures).name}")
    report.pop("estimated_lighting", None)
    return {"path": str(pub.path), "version": pub.version, **report}


@command
def make_concept_kit(path: str, out_dir: str, views: int = 4, size: int = 768, albedo_reference: str = "") -> dict:
    """Write normal, depth and mask maps of the rest body from several views, plus a
    captures.json template: generate one image per view from a concept with any image
    model, then run fit_appearance on the folder (lighting is estimated)."""
    from ..package import read_character
    from .concept import make_concept_kit as kit

    ch = read_character(path)
    b = ch.body
    return kit(
        b.points,
        b.face_counts,
        b.face_indices,
        out_dir,
        int(views),
        int(size),
        albedo_reference=_json(albedo_reference, None),
    )


@command
def densify_for_stretch(path: str, poses: str = "", max_factor: int = 9, out_dir: str = "", note: str = "") -> dict:
    """Add splats where the skin stretches most over the given poses (JSON list of
    {joint: [x, y, z] degrees}; default: the character's extreme poses), so splats are
    no bigger at full stretch than at rest. Field-riding (sheet) skin is posed by the flesh
    solver and split along the direction it stretches. Publishes a new version."""
    from ..package import publish, read_character
    from ..splats import SplatSet
    from .bindings import is_sheet_bound
    from .gate import default_poses
    from .render import pose_points
    from .stretch import densify, densify_sheet_for_stretch, plan_density

    ch = read_character(path)
    pose_list = _json(poses, None) or list(default_poses(ch).values())
    before = len(ch.splats)
    if is_sheet_bound(ch):
        ch.splats, rep = densify_sheet_for_stretch(ch, pose_list, int(max_factor))
        used = rep["max_factor_used"]
    elif isinstance(ch.splats, SplatSet):
        posed = [p for p in (pose_points(ch, ps) for ps in pose_list) if p is not None]
        factor = plan_density(ch.body.points, ch.splats, posed, int(max_factor))
        ch.splats, _ = densify(ch.splats, factor)
        used = int(factor.max())
    else:
        raise ValueError("this package has no skin splats to densify")
    pub = publish(ch, out_dir or _char_root(path), note=note or "splats densified for stretch")
    return {
        "path": str(pub.path),
        "version": pub.version,
        "splats_before": before,
        "splats_after": len(ch.splats),
        "max_factor_used": used,
    }


@command
def relight_check(path: str, out_dir: str, poses: str = "", lightings: str = "", size: int = 256) -> dict:
    """Phase 4 gate: render the character under three lightings in extreme poses, write a
    contact sheet, and report holes in the skin and lighting baked into the albedo."""
    from ..package import read_character
    from .gate import DEFAULT_LIGHTINGS
    from .gate import relight_check as check

    ch = read_character(path)
    pose_map = _json(poses, None)
    if isinstance(pose_map, list):
        pose_map = {f"pose_{i}": p for i, p in enumerate(pose_map)}
    return check(ch, out_dir, pose_map, tuple(_json(lightings, DEFAULT_LIGHTINGS)), size=int(size))
