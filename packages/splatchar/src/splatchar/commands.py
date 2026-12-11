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


@command
def list_commands() -> dict:
    """List every command with its parameters."""
    return {"commands": describe()}


def run(command_name: str, /, **kwargs) -> dict:
    if command_name not in COMMANDS:
        raise KeyError(f"unknown command {command_name!r}; known: {', '.join(sorted(COMMANDS))}")
    return COMMANDS[command_name](**kwargs)
