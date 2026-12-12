# SPDX-License-Identifier: GPL-3.0-or-later
"""Import Audio2Face blendshape animation onto any Blender mesh's shape keys, by ARKit name.

Runs inside Blender (bpy only). Reads what Audio2Face writes:

* JSON blendshape export: ``{"exportFps": 30, "numFrames": N, "facsNames": [...], "weightMat": [[...], ...]}``
  (``fps`` is also accepted; 30 is assumed when no rate is given);
* CSV: a ``timeCode`` (seconds) column, then one column per shape, named ``blendShapes.JawOpen`` or ``JawOpen``.

Names are matched to the 52 ARKit names case-insensitively (``JawOpen``, ``jawOpen`` and ``blendShapes.jawOpen``
are the same). A ``name_map`` (dict, or a function returning a name or None) points channels at differently named
shape keys; channels the mesh lacks are reported, never guessed. Keys are written at the scene's frame rate,
resampled from the file's, starting at ``start_frame``.

    import a2f_import
    a2f_import.apply(bpy.data.objects["Head"], a2f_import.load("line_042_a2f.json"), start_frame=101)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ARKIT = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft",
    "eyeWideLeft", "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    "eyeSquintRight", "eyeWideRight", "jawForward", "jawLeft", "jawRight", "jawOpen", "mouthClose", "mouthFunnel",
    "mouthPucker", "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "browDownLeft",
    "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft",
    "cheekSquintRight", "noseSneerLeft", "noseSneerRight", "tongueOut",
)  # fmt: skip
_CANON = {n.lower(): n for n in ARKIT}


def canonical(name: str) -> str:
    """ARKit spelling of a channel name; names outside ARKit are returned without their prefix."""
    n = str(name).strip()
    for prefix in ("blendshapes.", "facs_", "a2f_"):
        if n.lower().startswith(prefix):
            n = n[len(prefix):]
    return _CANON.get(n.lower(), n)


def load(path: str | Path) -> dict:
    """{"fps": float, "names": [...], "frames": [[w, ...], ...]} from an A2F JSON or CSV export."""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if len(rows) < 2:
            raise ValueError(f"{p.name}: no frames")
        head = rows[0]
        tcol = next((i for i, h in enumerate(head) if h.strip().lower() in ("timecode", "time", "time_code")), None)
        cols = [i for i in range(len(head)) if i != tcol and head[i].strip().lower() not in ("frame", "")]
        times = [float(r[tcol]) for r in rows[1:]] if tcol is not None else None
        frames = [[float(r[i]) for i in cols] for r in rows[1:]]
        fps = 30.0
        if times and len(times) > 1:
            fps = (len(times) - 1) / (times[-1] - times[0]) if times[-1] > times[0] else 30.0
        return {"fps": fps, "names": [canonical(head[i]) for i in cols], "frames": frames,
                "start": times[0] if times else 0.0}
    d = json.loads(p.read_text(encoding="utf-8"))
    names = d.get("facsNames") or d.get("names")
    mat = d.get("weightMat") or d.get("weights")
    if not names or mat is None:
        raise ValueError(f"{p.name}: not an Audio2Face blendshape export (needs facsNames and weightMat)")
    if any(len(r) != len(names) for r in mat):
        raise ValueError(f"{p.name}: every weightMat row must have {len(names)} values")
    return {"fps": float(d.get("exportFps") or d.get("fps") or 30.0), "names": [canonical(n) for n in names],
            "frames": mat, "start": 0.0}


def _target(name: str, keys, name_map):
    if name_map is not None:
        m = name_map(name) if callable(name_map) else name_map.get(name, name)
        if m is None:
            return None
        name = m
    if name in keys:
        return name
    low = {k.lower(): k for k in keys}
    return low.get(name.lower())


def apply(obj, data: dict, start_frame: int = 1, name_map=None, strength: float = 1.0, scene=None,
          clear: bool = True) -> dict:
    """Key ``obj``'s shape keys from ``data`` (see ``load``). Returns what matched and what is missing."""
    import bpy

    scene = scene or bpy.context.scene
    sk = obj.data.shape_keys if getattr(obj.data, "shape_keys", None) else None
    if sk is None:
        raise ValueError(f"{obj.name} has no shape keys")
    keys = [k.name for k in sk.key_blocks]
    scene_fps = scene.render.fps / scene.render.fps_base
    src_fps = float(data["fps"])
    frames = data["frames"]
    n = len(frames)
    if n == 0:
        return {"matched": [], "missing": [], "frames": 0}
    duration = (n - 1) / src_fps
    out_n = int(round(duration * scene_fps)) + 1
    if not sk.animation_data:
        sk.animation_data_create()
    if sk.animation_data.action is None:
        sk.animation_data.action = bpy.data.actions.new(f"{obj.name}_a2f")
    action = sk.animation_data.action
    matched, missing = [], []
    offset = float(data.get("start", 0.0)) * scene_fps
    for j, name in enumerate(data["names"]):
        target = _target(name, keys, name_map)
        if target is None:
            missing.append(name)
            continue
        path = f'key_blocks["{target}"].value'
        fc = _fcurve(action, path, sk)
        if clear:
            fc.keyframe_points.clear()
        col = [float(r[j]) for r in frames]
        co = []
        for k in range(out_n):
            t = k / scene_fps * src_fps
            i = min(int(t), n - 1)
            w = t - i
            v = col[i] if i + 1 >= n else col[i] * (1 - w) + col[i + 1] * w
            co += [start_frame + offset + k, max(0.0, min(1.0, v * strength))]
        fc.keyframe_points.add(out_n)
        fc.keyframe_points.foreach_set("co", co)
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.update()
        matched.append(target)
    return {"matched": matched, "missing": missing, "frames": out_n, "fps": scene_fps,
            "unanimated_arkit": [a for a in ARKIT if _target(a, keys, name_map) and _target(a, keys, name_map)
                                 not in matched]}


def _fcurve(action, path, owner):
    fcs = getattr(action, "fcurves", None)
    if fcs is not None and hasattr(fcs, "find"):  # Blender up to 4.x, and actions with legacy fcurves
        try:
            fc = fcs.find(path)
            return fc or fcs.new(path)
        except (RuntimeError, AttributeError, TypeError):
            pass
    # Blender 4.4+ layered actions: let keyframe_insert create the channel, then find it
    owner.keyframe_insert(path, frame=0)
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                fc = bag.fcurves.find(path)
                if fc:
                    return fc
    raise RuntimeError(f"cannot create an F-curve for {path}")
