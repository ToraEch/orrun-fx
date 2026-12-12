# SPDX-License-Identifier: GPL-3.0-or-later
"""Dump the Z-Anatomy meshes splatchar uses to one .npz (run inside Blender's Python).

    pip install bpy==5.0.1   # Python 3.11
    python -I tools/zanatomy/dump_blend.py Z-Anatomy/Startup.blend zanatomy_dump.npz

Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy) is CC BY-SA 4.0,
based on BodyParts3D (c) The Database Center for Life Science, CC BY-SA 2.1 JP.
Its non-commercial parts are never read: the internal ear (CC BY-NC-SA 4.0) and
the kidney (CC BY-NC 4.0), including the renal pelvis and the suprarenal glands
that sit on it.
"""

import sys

import bpy
import numpy as np

COLLECTIONS = {
    "1: Skeletal system": "bone",
    "2: Muscular insertions": "attachment",
    "3: Joints": "joint",
    "4: Muscular system": "muscle",
    "8: Visceral systems": "organ",
    "9: Regions of human body": "skin",
}
# organs from other collections, by exact name or name prefix
EXTRA = {
    "5: Cardiovascular system": ("organ", ("Right atrium", "Left atrium", "Right ventricle", "Left ventricle")),
    "6: Lymphoid organs": ("organ", ("Spleen", "Left lobe of thymus", "Right lobe of thymus")),
    "7: Nervous system & Sense organs": ("organ", ("Sclera.", "White matter of telencephalon.")),
}
# non-commercial or not wanted
EXCLUDE = ("kidney", "renal", "suprarenal", "internal ear", "cochlea", "vestibule", "semicircular", "hair")


def excluded(o) -> bool:
    names = [o.name.lower()]
    p = o.parent
    while p:
        names.append(p.name.lower())
        p = p.parent
    return any(x in n for n in names for x in EXCLUDE)


def main(blend: str, out: str) -> None:
    bpy.ops.wm.open_mainfile(filepath=blend)
    picked = []
    for cname, kind in COLLECTIONS.items():
        picked += [(kind, o) for o in bpy.data.collections[cname].all_objects]
    for cname, (kind, names) in EXTRA.items():
        picked += [(kind, o) for o in bpy.data.collections[cname].all_objects if o.name.startswith(names)]
    data, meta, seen = {}, [], set()
    for kind, o in picked:
        if o.type != "MESH" or o.name in seen or o.name.endswith((".j", ".g")) or excluded(o):
            continue
        seen.add(o.name)
        m = o.data
        n = len(m.vertices)
        if n < 8:
            continue
        co = np.empty(n * 3)
        m.vertices.foreach_get("co", co)
        M = np.array(o.matrix_world)
        co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        m.calc_loop_triangles()
        tri = np.empty(len(m.loop_triangles) * 3, np.int32)
        m.loop_triangles.foreach_get("vertices", tri)
        chain, p = [], o.parent
        while p:
            chain.append(p.name)
            p = p.parent
        k = len(meta)
        data[f"v{k}"] = co.astype(np.float32)
        data[f"t{k}"] = tri.reshape(-1, 3)
        meta.append((kind, o.name, "|".join(chain)))
    np.savez_compressed(out, meta=np.array(meta), **data)
    print(f"{len(meta)} meshes -> {out}")


if __name__ == "__main__":
    main(sys.argv[-2], sys.argv[-1])
