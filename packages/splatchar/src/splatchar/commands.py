# SPDX-License-Identifier: GPL-3.0-or-later
"""The one command API. The CLI, the MCP server and (later) the Blender add-on all
call these functions, so an agent can do anything a person can.

A command takes JSON-friendly arguments and returns a JSON-friendly dict.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np

COMMANDS: dict[str, Callable[..., dict]] = {}


def command(fn: Callable[..., dict]) -> Callable[..., dict]:
    COMMANDS[fn.__name__] = fn
    return fn


def describe(name: str | None = None) -> list[dict[str, Any]]:
    """Name, summary, full description and parameters of every command (or only the one named)."""
    out = []
    for cname, fn in COMMANDS.items():
        if name is not None and cname != name:
            continue
        sig = inspect.signature(fn)
        doc = inspect.getdoc(fn) or ""
        out.append(
            {
                "name": cname,
                "summary": doc.split("\n")[0],
                "description": doc,
                "params": {
                    k: {
                        "default": None if p.default is inspect.Parameter.empty else p.default,
                        "required": p.default is inspect.Parameter.empty,
                    }
                    for k, p in sig.parameters.items()
                },
            }
        )
    return out


@command
def create_stub_character(out_dir: str, name: str = "StubArm", note: str = "") -> dict:
    """Publish the stub arm character (skinned tube, two muscles, fat, splats) as a new package version."""
    from .package import publish
    from .stub import stub_arm

    ch = stub_arm(name)
    pub = publish(ch, out_dir, note=note or "stub arm")
    return {
        "path": str(pub.path),
        "version": pub.version,
        "number": pub.number,
        "breaking": pub.breaking,
        "points": len(ch.body.points),
        "splats": len(ch.splats),
        "muscles": len(ch.muscles),
    }


@command
def validate(path: str) -> dict:
    """Check a package against the format spec; returns structured errors and warnings."""
    from .validate import validate_path

    issues = [i.to_dict() for i in validate_path(path)]
    errors = [i for i in issues if i["severity"] == "error"]
    return {"ok": not errors, "errors": len(errors), "warnings": len(issues) - len(errors), "issues": issues}


@command
def package_info(path: str) -> dict:
    """Summarise a package: format, version, joint, muscle and splat counts, bounds."""
    from pxr import Usd, UsdGeom

    from . import conventions as C

    try:
        stage = Usd.Stage.Open(str(path))
    except Exception:
        stage = None
    if stage is None:
        raise FileNotFoundError(path)
    root = stage.GetDefaultPrim()
    rp = root.GetPath()

    def attr(prim_path, name):
        p = stage.GetPrimAtPath(prim_path)
        a = p.GetAttribute(name) if p else None
        return a.Get() if a else None

    body = UsdGeom.Mesh(stage.GetPrimAtPath(rp.AppendPath(f"{C.GEO}/{C.BODY}")))
    pts = np.asarray(body.GetPointsAttr().Get() or [], np.float64)
    joints = attr(rp.AppendPath(C.SKEL), "joints") or []
    muscles = stage.GetPrimAtPath(rp.AppendPath(f"{C.ANATOMY}/{C.MUSCLES}"))
    splat_pos = attr(rp.AppendPath(f"{C.SPLATS}/{C.SKIN_SPLATS}"), "positions") or []
    return {
        "name": root.GetName(),
        "format": attr(rp, f"{C.NS}:format"),
        "formatVersion": attr(rp, f"{C.NS}:formatVersion"),
        "version": attr(rp, f"{C.NS}:version"),
        "points": len(pts),
        "joints": len(joints),
        "muscles": len(muscles.GetChildren()) if muscles else 0,
        "splats": len(splat_pos),
        "bounds": [pts.min(0).tolist(), pts.max(0).tolist()] if len(pts) else None,
        "metersPerUnit": UsdGeom.GetStageMetersPerUnit(stage),
        "upAxis": str(UsdGeom.GetStageUpAxis(stage)),
    }


def _json(v, default):
    """Commands take JSON text from the CLI and objects from MCP; accept both."""
    if v is None or v == "":
        return default
    if isinstance(v, str):
        import json

        return json.loads(v)
    return v


def _issues(ch) -> dict:
    from .anatomy_rules import check_character

    issues = [i.to_dict() for i in check_character(ch)]
    errors = [i for i in issues if i["severity"] == "error"]
    return {"ok": not errors, "errors": len(errors), "warnings": len(issues) - len(errors), "issues": issues}


def _republish(path: str, ch, note: str) -> dict:
    from pathlib import Path

    from .package import publish

    pub = publish(ch, Path(path).resolve().parent.parent.parent, note=note)
    return {"path": str(pub.path), "version": pub.version, "breaking": pub.breaking, "anatomy": _issues(ch)}


@command
def create_anatomy_character(
    out_dir: str,
    kind: str = "arm",
    name: str = "",
    note: str = "",
    fit: bool = False,
    check: bool = True,
    detail: str = "full",
) -> dict:
    """Publish an anatomy character: "arm" (human chest and left arm, 14 muscles), "four_arms" (a creature)
    or "full_body" (every Z-Anatomy bone, muscle and organ on Meta MHR's skeleton). With fit, muscles and
    fat are sized to MHR's body shape first (a few minutes for the full body); check runs the anatomy
    validator (about two minutes for the full body). For the full body, detail="background" gives
    the reduced body for background characters (about half the field rows, skin within about 1 mm)."""
    from .arm import anatomy_arm, limbed_creature
    from .package import publish

    fit = _flag(fit)
    if kind == "arm":
        ch = anatomy_arm(name or "AnatomyArm")
    elif kind == "four_arms":
        ch = limbed_creature(2, name=name or "FourArms")
    elif kind == "full_body":
        from .full_body import zanatomy_body

        ch = zanatomy_body(name or "FullBody", detail=detail)
    else:
        raise ValueError("kind must be 'arm', 'four_arms' or 'full_body'")
    out: dict = {}
    if fit:
        from .fit import fit_body
        from .muscles import triangles, vertex_normals

        pts = np.asarray(ch.body.points, np.float64)
        ch, res = fit_body(ch, pts, vertex_normals(pts, triangles(ch.body)), iterations=12)
        out["fit_rms_mm"] = {"before": round(res.rms_before * 1000, 2), "after": round(res.rms_after * 1000, 2)}
    pub = publish(ch, out_dir, note=note or f"anatomy {kind}")
    out.update({"path": str(pub.path), "version": pub.version, "muscles": len(ch.muscles)})
    if _flag(check):
        out["anatomy"] = _issues(ch)
    return out


def _flag(v) -> bool:
    """A boolean from MCP (bool) or the CLI (text)."""
    return v if isinstance(v, bool) else str(v).lower() not in ("", "0", "false", "no")


@command
def check_anatomy(path: str) -> dict:
    """Run the anatomy rules on a package: actuation, attachments, overlaps, skin, limits, human ranges."""
    from .package import read_character

    return _issues(read_character(path))


@command
def joint_ranges() -> dict:
    """Human range of motion and segment proportions the validator uses."""
    from .anatomy_rules import HUMAN_ROM, HUMAN_SEGMENTS, ROM_SLACK

    return {"rom_degrees": HUMAN_ROM, "slack_degrees": ROM_SLACK, "segment_share_of_height": HUMAN_SEGMENTS}


@command
def muscle_report(path: str, pose: str = "", activations: str = "") -> dict:
    """Muscle lengths, belly shortening, bulge and skin offset at a pose ({joint: {dof: degrees}}) with activations."""
    from .muscles import MuscleField, deform_skin, pose_world
    from .package import read_character

    ch = read_character(path)
    world = pose_world(ch, _json(pose, {}))
    act = _json(activations, {})
    field = MuscleField(ch)
    f = field.at_pose(world, act)
    _, off = deform_skin(ch, world, act, field)
    return {
        "muscles": {
            n: {
                "length_m": round(st.length, 5),
                "belly_ratio": round(st.belly_ratio, 4),
                "radius_scale": round(st.radius_scale, 4),
                "volume_error": round(st.volume / field.rest_volume[n] - 1.0, 6),
            }
            for n, st in f.muscles.items()
        },
        "skin_offset_mm": {"max_out": round(float(off.max()) * 1000, 2), "max_in": round(float(-off.min()) * 1000, 2)},
    }


@command
def moment_arms(path: str, joint: str, dof: str, angle: float = 0.0) -> dict:
    """Each muscle's moment arm (mm) about one joint degree of freedom; positive turns it the positive way."""
    from .anatomy_rules import crossed_joints, moment_arm
    from .package import read_character

    ch = read_character(path)
    out = {}
    for m in ch.muscles:
        if joint in crossed_joints(ch.skeleton, m.origin_joint, m.insertion_joint):
            out[m.name] = round(float(moment_arm(ch, m, joint, dof, at=float(angle))) * 1000, 2)
    return {"joint": joint, "dof": dof, "angle": float(angle), "moment_arms_mm": out}


@command
def add_muscle(
    path: str,
    name: str,
    origin_joint: str,
    insertion_joint: str,
    origin_offset: str,
    insertion_offset: str,
    peak_radius: float = 0.012,
    profile: str = "fusiform",
    tendon_fraction: float = 0.2,
    blend_radius: float = 0.01,
    via: str = "",
    note: str = "",
) -> dict:
    """Add a muscle (offsets in metres in each joint's bind frame, via as [[joint, [x, y, z]], ...]),
    publish a new version and return the anatomy issues."""
    from .anatomy import Muscle
    from .package import read_character

    ch = read_character(path)
    if any(m.name == name for m in ch.muscles):
        raise ValueError(f"muscle {name!r} already exists")
    shape = np.array([0.25, 0.8, 1.0, 0.75, 0.2]) * float(peak_radius)
    ch.muscles.append(
        Muscle(
            name,
            origin_joint,
            insertion_joint,
            origin_offset=tuple(float(x) for x in _json(origin_offset, [0, 0, 0])),
            insertion_offset=tuple(float(x) for x in _json(insertion_offset, [0, 0, 0])),
            profile=profile,
            radii=shape,
            blend_radius=float(blend_radius),
            tendon_fraction=float(tendon_fraction),
            via=[(j, tuple(float(x) for x in o)) for j, o in _json(via, [])],
        )
    )
    return _republish(path, ch, note or f"add muscle {name}")


@command
def set_muscle(
    path: str,
    name: str,
    radius_scale: float = 1.0,
    tendon_fraction: float = -1.0,
    blend_radius: float = -1.0,
    note: str = "",
) -> dict:
    """Scale a muscle's thickness (keeps its shape) or change its tendon share or blend radius
    (negative = unchanged); publishes a new version."""
    from .package import read_character

    ch = read_character(path)
    m = next((m for m in ch.muscles if m.name == name), None)
    if m is None:
        raise KeyError(f"no muscle {name!r}")
    m.radii = m.radii * float(radius_scale)
    m.rest_volume = None  # recomputed from the new shape
    if tendon_fraction >= 0:
        m.tendon_fraction = float(tendon_fraction)
    if blend_radius >= 0:
        m.blend_radius = float(blend_radius)
    return _republish(path, ch, note or f"edit muscle {name}")


@command
def remove_muscle(path: str, name: str, note: str = "") -> dict:
    """Remove a muscle and publish a new (breaking) version."""
    from .package import read_character

    ch = read_character(path)
    if not any(m.name == name for m in ch.muscles):
        raise KeyError(f"no muscle {name!r}")
    ch.muscles = [m for m in ch.muscles if m.name != name]
    return _republish(path, ch, note or f"remove muscle {name}")


@command
def set_joint_limits(path: str, joint: str, dof: str, min_deg: float, max_deg: float, note: str = "") -> dict:
    """Set a joint degree of freedom's limits (degrees from the rest pose); publishes a new version."""
    from .package import read_character

    ch = read_character(path)
    spec = ch.joint_spec(joint)
    d = next((d for d in spec.dofs if d.name == dof), None) if spec else None
    if d is None:
        raise KeyError(f"no dof {dof!r} on {joint!r}")
    if float(min_deg) > float(max_deg):
        raise ValueError("min_deg > max_deg")
    d.min_deg, d.max_deg = float(min_deg), float(max_deg)
    return _republish(path, ch, note or f"limits {joint} {dof}")


@command
def render_anatomy(path: str, out_png: str, poses: str = "", view: str = "front", size: int = 384) -> dict:
    """Render bones and muscles (left) and the skin (right, red where muscles push it out) for each pose:
    [{"angles": {joint: {dof: deg}}, "activations": {muscle: 0..1}}, ...]."""
    from .package import read_character
    from .preview import render_anatomy as _render

    ch = read_character(path)
    out = _render(ch, out_png, _json(poses, [{}]), view=view, size=int(size))
    return {"png": str(out)}


def write_obj(path: str, points: np.ndarray, faces: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# splatchar field body surface, metres, Z up\n")
        fh.writelines(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n" for p in points)
        fh.writelines("f " + " ".join(str(int(i) + 1) for i in f) + "\n" for f in faces)


def read_obj(path: str) -> tuple[np.ndarray, list[list[int]]]:
    pts, faces = [], []
    for line in open(path, encoding="utf-8"):
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            pts.append([float(x) for x in t[1:4]])
        elif t[0] == "f":
            faces.append([int(x.split("/")[0]) - 1 for x in t[1:]])
    return np.array(pts), faces


def _target_surface(target: str):
    """Outer surface points and normals of a target: an OBJ mesh or a package's body mesh."""
    from .anatomy_rules import winding_number
    from .muscles import triangles, vertex_normals
    from .package import Body, read_character

    if target.lower().endswith(".obj"):
        pts, faces = read_obj(target)
        body = Body(pts, np.array([len(f) for f in faces]), np.array([i for f in faces for i in f]))
    else:
        body = read_character(target).body
    P = np.asarray(body.points, np.float64)
    T = triangles(body)
    N = vertex_normals(P, T)
    keep = winding_number(P, P, T) < 1.0  # drop points buried inside overlapping shells
    return P[keep], N[keep]


@command
def body_report(path: str) -> dict:
    """The field body at rest: parts, organ list, fat range, surface area and enclosed volume."""
    from .body import BodyField
    from .package import read_character

    ch = read_character(path)
    b = BodyField(ch).at_pose()
    pts, quads = b.mesh(0.008)
    tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    p = pts[tri]
    area = float(0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())
    vol = float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)
    return {
        "rows": len(b.fat),
        "muscles": len(ch.muscles),
        "organs": [o.name for o in ch.organs],
        "fat_mm": {"min": round(float(b.fat.min()) * 1000, 1), "max": round(float(b.fat.max()) * 1000, 1)},
        "skin_blend_mm": round(b.skin_k * 1000, 1),
        "surface_area_m2": round(area, 4),
        "volume_litres": round(vol * 1000, 2),
    }


@command
def export_body_surface(path: str, out_obj: str, voxel: float = 0.006, inner: bool = False) -> dict:
    """Write the field body's skin (or, with inner, the bones, organs and muscles) as an OBJ mesh."""
    from .body import BodyField
    from .package import read_character

    b = BodyField(read_character(path)).at_pose()
    pts, quads = b.mesh(float(voxel), inner=bool(inner) and str(inner).lower() not in ("false", "0"))
    write_obj(out_obj, pts, quads)
    return {"obj": out_obj, "points": len(pts), "faces": len(quads)}


@command
def fit_body_shape(path: str, target: str, iterations: int = 20, note: str = "") -> dict:
    """Size muscles and fat so the field body matches a target surface (an OBJ mesh or another
    package's body mesh, already in this character's frame and pose); publishes a new version."""
    from .fit import fit_body
    from .package import read_character

    ch = read_character(path)
    pts, nrm = _target_surface(target)
    fitted, res = fit_body(ch, pts, nrm, iterations=int(iterations))
    out = _republish(path, fitted, note or "fit body shape")
    out.update(
        {
            "rms_mm_before": round(res.rms_before * 1000, 2),
            "rms_mm_after": round(res.rms_after * 1000, 2),
            "muscle_scales": {k: round(v, 3) for k, v in res.scales.items()},
            "fat_mm": {k: round(v * 1000, 1) for k, v in res.fat.items()},
        }
    )
    return out


@command
def add_organ(
    path: str,
    name: str,
    joint: str,
    points: str,
    radii: str,
    kind: str = "other",
    density: float = 1050.0,
    softness: float = 0.5,
    note: str = "",
) -> dict:
    """Add an organ: a chain of spheres along points (metres, in the joint's bind frame) with radii;
    publishes a new version."""
    from .anatomy import Organ
    from .package import read_character

    ch = read_character(path)
    if any(o.name == name for o in ch.organs):
        raise ValueError(f"organ {name!r} already exists")
    ch.organs.append(
        Organ(
            name,
            joint,
            _json(points, []),
            _json(radii, []),
            kind=kind,
            density=float(density),
            softness=float(softness),
        )
    )
    return _republish(path, ch, note or f"add organ {name}")


@command
def render_body(path: str, out_png: str, poses: str = "", view: str = "front", size: int = 384) -> dict:
    """Render the field body for each pose: inside (bones, organs, muscles) left, skin right."""
    from .package import read_character
    from .preview import render_field_body

    ch = read_character(path)
    out = render_field_body(ch, out_png, _json(poses, [{}]), view=view, size=int(size))
    return {"png": str(out)}


@command
def create_mhr_character(
    out_dir: str,
    name: str = "MHRBody",
    lod: int = 1,
    splats: int = 200000,
    binding: str = "sheet",
    assets: str = "",
    note: str = "",
) -> dict:
    """Publish Meta's MHR body (A-pose, metres, Z up) with skin surfels as a new package version.

    ``binding``: "sheet" (field-riding: surfels on skin-sheet particles, format v0.2) or "triangle"
    (surfels on the body mesh triangles). Needs the MHR assets (rig.npz, lod<N>.npz):
    ``pip install mhr && mhr-download-assets --lod 1``, then pass their folder as ``assets`` or set
    MHR_ASSETS."""
    from .mhr import MHRModel
    from .package import publish
    from .surfels import seed_surfels

    if binding not in ("sheet", "triangle"):
        raise ValueError("binding must be 'sheet' or 'triangle'")
    m = MHRModel.load(assets or None, int(lod))
    ch = m.character(name)
    if int(splats) > 0:
        ch.splats = seed_surfels(ch.body.points, m.faces, int(splats))
        if binding == "sheet":
            from .sheet import bind_to_sheet, seed_sheet
            from .splats import quat_to_matrix, rest_world

            ch.sheet = seed_sheet(ch.body.points, m.faces, 0.008, ch.body.joint_indices, ch.body.joint_weights)
            pos, quat, scale = rest_world(ch.body.points, ch.splats)
            s = ch.splats
            ch.splats = bind_to_sheet(
                ch.sheet,
                pos,
                quat_to_matrix(quat)[:, :, 2],
                scale,
                s.opacity,
                s.albedo,
                roughness=s.roughness,
                specular=s.specular,
            )
    pub = publish(ch, out_dir, note=note or f"MHR LOD {lod} body, {binding} binding")
    return {
        "path": str(pub.path),
        "version": pub.version,
        "points": len(ch.body.points),
        "joints": len(ch.skeleton.joints),
        "splats": len(ch.splats) if ch.splats is not None else 0,
        "binding": binding,
        "sheet_particles": len(ch.sheet) if ch.sheet is not None else 0,
        "height_cm": ch.measurements["height_cm"],
        "arm_angle_deg": round(m.arm_angle_deg(), 2),
    }


@command
def run_frame_benchmark(
    out_dir: str,
    sizes: str = "background,hero",
    frames: int = 24,
    muscle_scale: float = 1.0,
    assets: str = "",
    render: str = "auto",
    field: str = "zanatomy",
) -> dict:
    """Frame time per stage (field, skin sim, splat posing, 1080p render) and GPU memory on the MHR body.

    ``sizes``: comma-separated names from background (20k particles, 100k surfels) and hero
    (200k particles, 1.5M surfels). ``field``: zanatomy (the full Z-Anatomy body, ~11k rows) or
    proxy (~1k round-cone muscles around the MHR bones)."""
    import warp as wp

    from . import bench

    wp.config.log_level = 30  # keep Warp's banner out of JSON output
    chosen = {k: bench.SIZES[k] for k in (s.strip() for s in sizes.split(",")) if k}
    want = render.lower()
    try:
        import torch

        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    if want == "yes" and not cuda:
        raise RuntimeError("render='yes' needs torch with CUDA and gsplat")
    return bench.run_bench(
        out_dir, chosen, assets, float(muscle_scale), int(frames), render=want != "no" and cuda, field=field
    )


@command
def run_stretch_spike(out_dir: str, splats: int = 200000, lod: int = 1, assets: str = "", render: str = "auto") -> dict:
    """Phase 1 gate: surfels on the MHR body under 1.5x skin stretch; reports holes and smearing.

    ``render``: "auto" renders with gsplat when CUDA is available, "yes" requires it, "no" skips it."""
    from . import spike

    report = spike.run(out_dir, n_splats=int(splats), lod=int(lod), assets=assets or None)
    want = render.lower()
    if want != "no":
        try:
            import torch

            cuda = torch.cuda.is_available()
        except ImportError:
            cuda = False
        if cuda:
            from .render import render_spike

            setup = spike.mhr_setup(int(splats), int(lod), assets or None)
            report["render"] = render_spike(setup, f"{out_dir}/images")
        elif want == "yes":
            raise RuntimeError("render='yes' needs torch with CUDA and gsplat")
    summary = {k: v for k, v in report.items() if k != "cases"}
    summary["cases"] = {
        k: {"bound": v["bound"], "naive_hole_fraction": v["naive"]["hole_fraction"]} for k, v in report["cases"].items()
    }
    summary["ok"] = report["pass"]
    return summary


@command
def flesh_settings() -> dict:
    """Default settings of the fat and skin simulation (springs in hertz, lengths in metres)."""
    from .flesh.solver import FleshSettings

    return {"settings": FleshSettings().to_dict()}


@command
def run_flesh_gate(
    settings: dict | None = None,
    flex_deg: float = 110.0,
    swing_deg: float = 35.0,
    move_s: float = 0.35,
    hold_s: float = 2.0,
    device: str = "",
    cache_path: str = "",
    sheet_spacing: float = 0.0,
) -> dict:
    """Run the phase 3 gate on the stub arm (skin slides over a flexing biceps, jiggle settles).

    ``settings`` overrides FleshSettings fields, for tuning. ``cache_path`` also writes the
    run as a USD point cache (mesh runs only). ``sheet_spacing`` > 0 runs on a meshless skin sheet
    seeded at that spacing in metres. Needs the gpu extra (warp-lang; runs on CPU too)."""
    import json

    from .flesh.gate import run_gate, write_cache
    from .flesh.solver import FleshSettings

    if isinstance(settings, str):  # from the command line
        settings = json.loads(settings) if settings else None
    r = run_gate(
        FleshSettings(**(settings or {})),
        device or None,
        flex_deg=flex_deg,
        swing_deg=swing_deg,
        move_s=move_s,
        hold_s=hold_s,
        record=bool(cache_path),
        sheet_spacing=sheet_spacing,
    )
    if cache_path and not sheet_spacing:
        r["cache_path"] = write_cache(r, cache_path)
    r.pop("frames", None)
    r.pop("kinetic_energy", None)
    r["jiggle_by_frame_mm"] = [round(float(j), 4) for j in r["jiggle_by_frame_mm"]]
    r["ok"] = r["passed"]
    return r


@command
def list_commands() -> dict:
    """List every command with its parameters."""
    return {"commands": describe()}


def run(command_name: str, /, **kwargs) -> dict:
    if command_name not in COMMANDS:
        raise KeyError(f"unknown command {command_name!r}; known: {', '.join(sorted(COMMANDS))}")
    return COMMANDS[command_name](**kwargs)


from .appearance import commands as _appearance_commands  # noqa: E402,F401  registers appearance commands
from .create import commands as _create_commands  # noqa: E402,F401  registers character creation commands
from .family import commands as _family_commands  # noqa: E402,F401  registers family traits commands
from .model import commands as _model_commands  # noqa: E402,F401  registers field modeling commands
from .paint import commands as _paint_commands  # noqa: E402,F401  registers paint commands
