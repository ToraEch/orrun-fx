# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan Skin Import and Skin Adjust: a scan's colour map as editable biophysical skin on a Field model
(``orrunfx.character.scan_skin``; plan docs/plans/scan-skin-import.md).

Scan Skin Import reads an .obj (+ .mtl) or .gltf/.glb scan, fits melanin, blood, epidermis thickness, hair cover and
roughness to its colour map and keeps the result as a brick store with skin tiles under the files' content hash (the
first import of a big scan takes minutes; after that it opens from the cache). Skin Adjust tans, flushes, ages,
glosses or shaves such a field: a copy of its tiles, the input is untouched.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
from pathlib import Path

from ..fields.model import FieldError, FieldModel
from .field_nodes import FIELD_IN, FIELD_OUT, _need
from .nodegraph import GraphError, node
from .params import ParamSpec

VERSION = 1  # of the node's cache key
EXTS = (".obj", ".gltf", ".glb")
_LOCK = threading.Lock()


def scan_files(path: Path) -> list[Path]:
    """The scan file and every file it reads."""
    from ..character import scan_skin as SS
    from . import import_nodes as IN

    if path.suffix.lower() != ".obj":
        return IN._files(path)
    files = [path]
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("mtllib"):
            m = path.parent / ln.split(None, 1)[1].strip()
            if m.is_file():
                files.append(m)
                for d in SS.read_mtl(m).values():
                    files += [path.parent / n for n in d.values() if (path.parent / n).is_file()]
    return list(dict.fromkeys(files))


def content_key(path: Path, scale: float, detail: float, face: bool, flip: str) -> str:
    from ..character import scan_skin as SS
    from . import import_nodes as IN

    h = hashlib.sha256(f"v{VERSION}-{SS.code_hash()}-s{scale!r}-d{detail!r}-f{face}-{flip}".encode())
    total = 0
    for p in scan_files(path):
        total += p.stat().st_size
        if total > IN.MAX_BYTES:
            raise ValueError(f"{path.name}: the scan's files are over {IN.MAX_BYTES >> 30} GB")
        with open(p, "rb") as fh:
            for block in iter(lambda fh=fh: fh.read(1 << 22), b""):
                h.update(block)
    return "scan-" + h.hexdigest()[:30]


def import_scan_store(path: str | Path, scale: float = 1.0, detail: float = 0.2, face: bool = True,
                      flip: str = "auto", log=lambda _s: None):
    """The scan's skin store (opened from the import cache, else fitted now). Returns (store, key)."""
    from ..character import scan_skin as SS
    from . import import_nodes as IN
    from . import progress

    path = Path(path)
    if path.suffix.lower() not in EXTS or not path.is_file():
        raise ValueError(f"{path.name}: Scan Skin Import reads .obj, .gltf and .glb files")
    if not (0 < float(scale) < 1e6) or not (0.05 <= float(detail) <= 2.0):
        raise ValueError("scale must be above 0 and the cell from 0.05 to 2 mm")
    key = content_key(path, float(scale), float(detail), bool(face), flip)
    st = IN._STORES.get(key)
    if st is not None:
        return st, key
    with _LOCK:
        st = IN._STORES.get(key)
        if st is not None:
            return st, key
        folder = IN.cache_dir() / key
        if (folder / "meta.json").is_file():
            st = SS.open_scan(folder)
        else:
            progress.report(0, 3, f"reading {path.name}")
            maps = SS.load_scan(path)
            progress.report(1, 3, f"fitting skin to {path.name}")
            st = SS.import_scan(maps, cell_mm=float(detail), face=bool(face), flip=flip, scale=float(scale), log=log)
            st.name = path.stem
            progress.report(2, 3, "saving the import")
            tmp = folder.with_name(folder.name + f".part{os.getpid()}")
            SS.save_scan(st, tmp)
            IN._save_meshes(tmp / IN.MESHES, [st.scan_mesh])
            try:
                tmp.rename(folder)
            except OSError:
                shutil.rmtree(tmp, ignore_errors=True)
            st = SS.open_scan(folder)
            progress.report(3, 3, "")
        IN._STORES[key] = st
    return st, key


@node("scan_skin_import", "Scan Skin Import", "field", "field", outputs=[FIELD_OUT],
      params={"path": ParamSpec("File", text=True, max_len=4096,
                                help="A scan: an .obj (with its .mtl and colour map) or a .gltf/.glb with a base "
                                     "colour texture"),
              "scale": ParamSpec("Scale", "", 1e-4, 1e4, 0.01, 10.0, 0.01, 4,
                                 help="The file's units in metres (scans are mostly in metres: 1; centimetres: 0.01)"),
              "cell": ParamSpec("Cell", "mm", 0.05, 2.0, 0.1, 1.0, 0.05, 2,
                                help="Brick cell in millimetres (0.2 keeps a good scan's pores; bigger is faster)"),
              "face": ParamSpec("Face", "", 0, 1, 0, 1, 1, 0, integer=True,
                                help="1: a head (oily T-zone gets a lower roughness); 0: any other skin"),
              "flip_v": ParamSpec("Flip V", "", 0, 2, 0, 2, 1, 0, integer=True,
                                  help="0: decide from the scan's UV seams, 1: keep V, 2: mirror V")},
      defaults={"path": "", "scale": 1.0, "cell": 0.2, "face": 1, "flip_v": 0},
      summary="A scan's colour map as editable skin (melanin, blood, hair, roughness)")  # fmt: skip
def _scan_skin_import(ctx, inputs, p):
    """A scan in as a field with biophysical skin tiles: its colour map is fitted to the layered skin model, so
    the skin can be tanned, flushed or aged (Skin Adjust) and still renders as skin."""
    from .import_nodes import StoreShape, load_meshes

    path = str(p["path"]).strip()
    if not path:
        raise GraphError(f"node {ctx.node_id!r}: pick a scan file (File)")
    flip = ("auto", "off", "on")[int(p["flip_v"])]
    try:
        st, key = import_scan_store(Path(path).expanduser(), float(p["scale"]), float(p["cell"]), bool(p["face"]),
                                    flip)
    except (OSError, ValueError, KeyError, IndexError) as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    shape = StoreShape(st, key, load_meshes(st.folder) if st.folder is not None else None).register()
    try:
        return {"field": FieldModel({ctx.node_id: {"kind": "external", "ref": shape.ref}}, ctx.node_id)}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None


@node("skin_adjust", "Skin Adjust", "field", "field", inputs=[FIELD_IN], outputs=[FIELD_OUT],
      params={"tan": ParamSpec("Tan", "", -1.0, 1.0, -1.0, 1.0, 0.05, 2,
                               help="More melanin (and a little thicker epidermis) up, less down"),
              "flush": ParamSpec("Flush", "", -1.0, 1.0, -1.0, 1.0, 0.05, 2,
                                 help="More blood and oxygen (flushed, warm) up, paler down"),
              "age": ParamSpec("Age", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2,
                               help="Thinner epidermis, less blood, patchy melanin, rougher skin"),
              "gloss": ParamSpec("Gloss", "", -1.0, 1.0, -1.0, 1.0, 0.05, 2,
                                 help="Smoother, oilier skin up; drier and rougher down"),
              "hair": ParamSpec("Hair", "", 0.0, 2.0, 0.0, 2.0, 0.05, 2,
                                help="Scale of the scan's hair (stubble, brows): 0 shaves it, 1 keeps it")},
      defaults={"tan": 0.0, "flush": 0.0, "age": 0.0, "gloss": 0.0, "hair": 1.0},
      summary="Tan, flush, age or shave a scanned skin")  # fmt: skip
def _skin_adjust(ctx, inputs, p):
    """A copy of the incoming scanned skin with its melanin, blood, thickness, roughness and hair changed."""
    from splatchar.model.recipe import EXTERNALS

    from ..character import scan_skin as SS
    from .import_nodes import StoreShape, store_of

    f = _need(ctx, inputs)
    neutral = all(float(p[k]) == v for k, v in SS.NEUTRAL.items())
    if neutral:
        return {"field": f}
    st = store_of(f)
    if st is None or not SS.is_scan_skin(st):
        raise GraphError(f"node {ctx.node_id!r}: the field has no scanned skin (wire Scan Skin Import into it)")
    h = hashlib.sha256((f.key().encode() if callable(getattr(f, "key", None)) else str(f.key).encode()))
    h.update(repr(tuple(round(float(p[k]), 6) for k in SS.NEUTRAL)).encode())
    key = "skinadj-" + h.hexdigest()[:24]
    shape = EXTERNALS.get("import-" + key)
    if shape is None:
        out = SS.adjust_skin(st, tan=float(p["tan"]), flush=float(p["flush"]), age=float(p["age"]),
                             gloss=float(p["gloss"]), hair=float(p["hair"]))
        root = f.nodes[f.root]
        src = EXTERNALS.get(root.get("ref"))
        shape = StoreShape(out, key, getattr(src, "meshes", None)).register()
    try:
        return {"field": FieldModel({ctx.node_id: {"kind": "external", "ref": shape.ref}}, ctx.node_id)}
    except FieldError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
