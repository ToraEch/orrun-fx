# SPDX-License-Identifier: GPL-3.0-or-later
"""Export a Blender scene for the Orrun FX acoustics baker. Runs inside Blender; needs only bpy and numpy.

    blender -b set.blend --python export_acoustics.py -- --out set_acoustics.npz [--frame 101]

or ``orrunfx-audio export-blend set.blend set_acoustics.npz`` (which finds Blender and runs this).

What it writes (the ``AcousticScene`` .npz format):

* every visible, renderable mesh (modifiers applied, world space, metres) as triangles;
* a label per triangle saying what it is made of, from the first of these that is set:
  object ``orrun_acoustic``, material ``orrun_acoustic``, object ``orrun_preset``, material ``orrun_preset``
  (the sim-ready tags), the material's name, the object's name. Orrun FX resolves labels to acoustic
  materials (``concrete``, ``carpet``, ...) and reports any that fell back to ``generic``;
* sources: Speaker objects, and objects with a truthy ``orrun_sound_source`` property;
* listeners: cameras, and objects with a truthy ``orrun_listener`` property.

Objects with ``orrun_acoustics = "ignore"`` (or in a collection whose name ends in ``_noacoustics``) are left out.
"""

from __future__ import annotations

import json
import sys

import bpy
import numpy as np

FORMAT = 1


def _prop(idblock, key):
    try:
        v = idblock.get(key) if idblock is not None else None
    except (AttributeError, TypeError):
        return None
    return str(v) if v not in (None, "") else None


def _label(obj, mat) -> str:
    for v in (_prop(obj, "orrun_acoustic"), _prop(mat, "orrun_acoustic"), _prop(obj, "orrun_preset"),
              _prop(mat, "orrun_preset"), mat.name if mat is not None else None, obj.name):
        if v:
            return v
    return "generic"


def _ignored(obj) -> bool:
    if _prop(obj, "orrun_acoustics") == "ignore":
        return True
    return any(c.name.lower().endswith("_noacoustics") for c in obj.users_collection)


def _frame_axes(obj, scale):
    m = obj.matrix_world
    pos = np.array(m.translation) * scale
    rot = np.array(m.to_3x3().normalized())
    ahead = -rot[:, 2]  # cameras, speakers and lights look down their local -Z
    up = rot[:, 1]
    return pos.tolist(), ahead.tolist(), up.tolist()


def export(path: str, frame: int | None = None, scene=None) -> dict:
    scene = scene or bpy.context.scene
    if frame is not None:
        scene.frame_set(frame)
    scale = float(scene.unit_settings.scale_length or 1.0)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    verts, tris, lidx = [], [], []
    labels: list[str] = []
    sources, listeners, skipped = [], [], []
    nv = 0
    for obj in scene.objects:
        if obj.hide_render or not obj.visible_get():
            continue
        if obj.type == "CAMERA" or _prop(obj, "orrun_listener"):
            p, a, u = _frame_axes(obj, scale)
            listeners.append({"name": obj.name, "position": p, "ahead": a, "up": u})
            if obj.type == "CAMERA":
                continue
        if obj.type == "SPEAKER" or _prop(obj, "orrun_sound_source"):
            p, a, u = _frame_axes(obj, scale)
            sources.append({"name": obj.name, "position": p, "ahead": a, "up": u})
            if obj.type == "SPEAKER":
                continue
        if obj.type not in ("MESH", "CURVE", "SURFACE", "META", "FONT") or _ignored(obj):
            if obj.type in ("MESH",):
                skipped.append(obj.name)
            continue
        ev = obj.evaluated_get(depsgraph)
        try:
            mesh = ev.to_mesh()
        except RuntimeError:
            continue
        if mesh is None:
            continue
        try:
            mesh.calc_loop_triangles()
            n, t = len(mesh.vertices), len(mesh.loop_triangles)
            if not n or not t:
                continue
            co = np.empty(n * 3, np.float64)
            mesh.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            mw = np.array(ev.matrix_world)
            co = (co @ mw[:3, :3].T + mw[:3, 3]) * scale
            tv = np.empty(t * 3, np.int64)
            mesh.loop_triangles.foreach_get("vertices", tv)
            mi = np.empty(t, np.int64)
            mesh.loop_triangles.foreach_get("material_index", mi)
            slot_labels = []
            slots = obj.material_slots
            for k in range(max(1, len(slots))):
                mat = slots[k].material if k < len(slots) else None
                lab = _label(obj, mat)
                if lab not in labels:
                    labels.append(lab)
                slot_labels.append(labels.index(lab))
            mi = np.clip(mi, 0, len(slot_labels) - 1)
            verts.append(co)
            tris.append(tv.reshape(-1, 3) + nv)
            lidx.append(np.asarray(slot_labels, np.int64)[mi])
            nv += n
        finally:
            ev.to_mesh_clear()
    V = np.concatenate(verts) if verts else np.zeros((0, 3))
    T = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
    LI = np.concatenate(lidx) if lidx else np.zeros(0, np.int64)
    doc = {"labels": labels, "sources": sources, "listeners": listeners, "overrides": {},
           "meta": {"format": FORMAT, "blend": bpy.data.filepath, "scene": scene.name, "frame": scene.frame_current,
                    "unit_scale": scale, "blender": bpy.app.version_string, "skipped": skipped}}
    np.savez_compressed(path, vertices=V, triangles=T.astype(np.int32), label_index=LI.astype(np.int32),
                        doc=np.array(json.dumps(doc)))
    return {"path": path, "triangles": int(len(T)), "labels": labels, "sources": len(sources),
            "listeners": len(listeners)}


def main(argv: list[str]) -> None:
    import argparse

    p = argparse.ArgumentParser(prog="export_acoustics")
    p.add_argument("--out", required=True)
    p.add_argument("--frame", type=int)
    a = p.parse_args(argv)
    print("ORRUNFX_ACOUSTICS " + json.dumps(export(a.out, a.frame)))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
