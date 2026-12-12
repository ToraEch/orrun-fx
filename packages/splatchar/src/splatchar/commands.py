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


def describe() -> list[dict[str, Any]]:
    """Name, summary and parameters of every command."""
    out = []
    for name, fn in COMMANDS.items():
        sig = inspect.signature(fn)
        out.append(
            {
                "name": name,
                "summary": (inspect.getdoc(fn) or "").split("\n")[0],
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
def create_anatomy_character(out_dir: str, kind: str = "arm", name: str = "", note: str = "") -> dict:
    """Publish an anatomy test character: "arm" (human chest and left arm, 14 muscles) or "four_arms" (a creature)."""
    from .arm import anatomy_arm, limbed_creature
    from .package import publish

    if kind == "arm":
        ch = anatomy_arm(name or "AnatomyArm")
    elif kind == "four_arms":
        ch = limbed_creature(2, name=name or "FourArms")
    else:
        raise ValueError("kind must be 'arm' or 'four_arms'")
    pub = publish(ch, out_dir, note=note or f"anatomy {kind}")
    return {"path": str(pub.path), "version": pub.version, "muscles": len(ch.muscles), "anatomy": _issues(ch)}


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


@command
def list_commands() -> dict:
    """List every command with its parameters."""
    return {"commands": describe()}


def run(command_name: str, /, **kwargs) -> dict:
    if command_name not in COMMANDS:
        raise KeyError(f"unknown command {command_name!r}; known: {', '.join(sorted(COMMANDS))}")
    return COMMANDS[command_name](**kwargs)


from .appearance import commands as _appearance_commands  # noqa: E402,F401  registers appearance commands
