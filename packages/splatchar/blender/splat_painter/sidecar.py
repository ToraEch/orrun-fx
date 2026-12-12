# SPDX-License-Identifier: GPL-3.0-or-later
"""Run splatchar commands outside Blender (the add-on's sidecar).

Blender's Python has no USD, Warp or scipy, so posing a character with the flesh solver,
seeding surfels on a field model and re-seeding after remodeling run in the user's
splatchar environment through its CLI, on the same project file the add-on edits. The
CLI prints the command's JSON result; anything printed before it (a library banner) is
skipped.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess

import bpy


class SidecarError(RuntimeError):
    pass


def command_line() -> list[str]:
    prefs = bpy.context.preferences.addons.get(__package__)
    cmd = getattr(getattr(prefs, "preferences", None), "splatchar_command", "")
    cmd = cmd or os.environ.get("SPLATCHAR_COMMAND", "") or "splatchar"
    return shlex.split(cmd)


def run(command: str, timeout: float = 900.0, **kwargs) -> dict:
    args = command_line() + [command.replace("_", "-")]
    for k, v in kwargs.items():
        if v is None:
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v)
        args += ["--" + k.replace("_", "-"), str(v)]
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        raise SidecarError(f"cannot run {args[0]!r}: set the splatchar command in the add-on preferences") from e
    if p.returncode != 0:
        tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
        raise SidecarError(f"{command} failed: " + " | ".join(tail))
    out = p.stdout
    start = out.find("{\n")
    if start < 0:
        start = out.find("{")
    try:
        return json.loads(out[start:])
    except (ValueError, json.JSONDecodeError) as e:
        raise SidecarError(f"{command}: could not read its result") from e
