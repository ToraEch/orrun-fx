# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode commands (M1, MCP group ``edit``): pick and select named features, add ops to a Field Edit node,
repair red ops, key an op on the Timeline, expand and collapse Field Edit nodes. Stage's Edit mode calls the same
commands, so everything a person does by hand an agent can do and undo. Each change is one undo step.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from . import edit as ED
from . import features as F

EDIT_COMMANDS = ("field_pick", "field_select", "field_features", "field_edit_op", "field_edit_ops", "field_edit_set",
                 "field_edit_repair", "field_edit_key", "field_edit_expand", "field_edit_collapse", "field_measure",
                 "field_to_cage", "field_cage_import", "field_import", "field_export", "field_import_scan",
                 "field_skin_adjust")  # fmt: skip
EDIT_READS = ("field_pick", "field_select", "field_features", "field_edit_ops", "field_measure", "field_export")
EXPORT_FORMATS = ("gltf", "usd", "mtlx")
HOW = ("loop", "ring", "grow", "shrink", "similar", "linked", "all")
REPAIRS = ("rebind", "disable", "enable", "move", "remove", "rollback", "clear_rollback")
# ops that take several features of one cage as ONE op (``with``): Blender's region extrude, a bridge's two faces
REGION = ("move", "rotate", "scale", "extrude", "inset", "bridge", "merge", "dissolve", "slide", "crease")


def _promotable() -> tuple:
    from .cage_ops import PROMOTABLE

    return PROMOTABLE


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _parts(store) -> list:
    """A store's own bricks and its assembly's stores (what an import made)."""
    from ..core.import_nodes import store_instances

    return store_instances(store)


def _names(v, what="names") -> list[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v) or len(v) > 10_000:
        raise _err(f"{what} must be a list of feature names such as ['hull.+z']")
    return v


class FieldEditCommands:
    """Edit mode's commands; mixed into the Engine (core/commands.py), which brings what is declared here."""

    if TYPE_CHECKING:
        scene: Any

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def undo(self) -> Any: ...
        def _ray(self, origin: Any, direction: Any) -> tuple: ...

    # -- reading ------------------------------------------------------------------------------------------
    def _edit_field(self, node: str, frame: float = 0.0):
        f = self.field(node, frame=float(frame))
        if f is None:
            raise _err(f"node {node!r} does not output a field (or cannot cook)")
        return f

    def field_pick(self, node: str, origin: list, direction: list, mode: str = "face", frame: float = 0.0) -> dict:
        """The vertex, edge, face or part (``mode``) of ``node``'s field under the ray from ``origin`` along
        ``direction``: its name (hull.+z, hull.+z|hull.-y, hull.+x+y+z, hull), kind, owner shape, middle point
        and normal; a face also says how thick the wall behind it is."""
        from . import select as S
        from .model import FieldError

        f = self._edit_field(node, frame)
        try:
            feat = S.pick(f, *self._ray(origin, direction), mode)
        except FieldError as e:
            raise _err(str(e)) from None
        out = feat.describe()
        if feat.kind == "face" and feat.normal is not None:
            w = ED.wall_thickness(f, feat.point, feat.normal)
            out["wall"] = None if w is None else round(w, 7)
        return out

    def field_select(self, node: str, names: list, how: str, by: str = "normal", face: str = "",
                     frame: float = 0.0) -> dict:
        """Blender's selection set on named features of ``node``'s field. ``how``: loop (Alt click; ``face`` says
        which side of an edge), ring (Ctrl+Alt), grow (Ctrl +), shrink (Ctrl -), similar (Shift G, ``by`` normal,
        area, length, owner or kind), linked (Ctrl L), all (every visible feature of the kind of ``names[0]``, or
        faces). Answers the new selection."""
        from . import select as S
        from .model import FieldError

        names = _names(names)
        if how not in HOW:
            raise _err(f"how must be one of {', '.join(HOW)}")
        r = self._edit_field(node, frame).recipe()
        try:
            if how == "all":
                kind = F.kind_of(names[0]) if names else "face"
                got = [f.name for f in F.all_features(r, kind) if F.visible(r, f)]
            elif how in ("grow", "shrink", "linked"):
                got = {"grow": S.grow, "shrink": S.shrink, "linked": S.linked}[how](r, names)
            elif how == "similar":
                got = S.similar(r, names, by)
            else:
                got = []
                for nm in names:
                    for x in (S.loop(r, nm, face or None) if how == "loop" else S.ring(r, nm)):
                        if x not in got:
                            got.append(x)
        except FieldError as e:
            raise _err(str(e)) from None
        return {"selection": got, "count": len(got)}

    def field_features(self, node: str, kind: str = "", frame: float = 0.0) -> dict:
        """Every visible named feature of ``node``'s field (``kind`` face, edge, corner or part narrows it), with
        its middle point and normal: what Edit mode's overlays draw."""
        if kind not in ("", "face", "edge", "corner", "part"):
            raise _err("kind must be face, edge, corner or part (or empty for all)")
        r = self._edit_field(node, frame).recipe()
        feats = [f for f in F.all_features(r, kind or None) if F.visible(r, f)]
        return {"features": [f.describe() for f in feats], "count": len(feats)}

    def field_measure(self, node: str, names: list, frame: float = 0.0) -> dict:
        """Live readouts for a selection: a face's wall thickness, an edge's length and, at an inside corner, the
        stress concentration Kt (1 + 2 sqrt(step / fillet radius), 6 when sharp); a part's size."""
        from .model import FieldError

        names = _names(names)
        f = self._edit_field(node, frame)
        r = f.recipe()
        rows = []
        for nm in names[:64]:
            try:
                feat = F.resolve(r, nm)
            except FieldError as e:
                rows.append({"name": nm, "error": str(e)})
                continue
            row = feat.describe()
            if feat.kind == "face" and feat.normal is not None:
                w = ED.wall_thickness(f, feat.point, feat.normal)
                row["wall"] = None if w is None else round(w, 7)
            if feat.kind == "edge" and not feat.info.get("rim"):
                inside = not ED._convex(ED._Work(f.nodes, f.root), feat.point, feat.info["d"], feat.info["n0"],
                                        feat.info["n1"])  # fmt: skip
                row["inside_corner"] = inside
                if inside:
                    rad = _fillet_at(self.scene.graph, node, nm)
                    step = min(_extent_from_edge(r, feat, 0), _extent_from_edge(r, feat, 1))
                    row["fillet"] = rad
                    row["stress_kt"] = round(ED.stress_factor(step, rad), 3)
            if feat.kind == "part":
                lo, hi = r._node_bounds(feat.owner)
                row["size"] = [round(float(b - a), 7) for a, b in zip(lo, hi, strict=True)]
            rows.append(row)
        return {"readouts": rows}

    # -- poly cages (M2) ------------------------------------------------------------------------------------
    def field_to_cage(self, node: str, faces: int = 300, levels: int = 3) -> dict:
        """Convert to Cage: a poly cage of about ``faces`` faces made from ``node``'s field and fitted to it, so the
        shape stays the same but every face, edge and corner can be box-modelled by hand. Adds Field Quad Remesh
        (the clean quads, sharp edges kept as creases) and Field Cage after the node; wires that left it now leave
        the cage. One undo step."""
        if node not in self.scene.graph["nodes"]:
            raise _err(f"no node {node!r}")
        if isinstance(faces, bool) or not isinstance(faces, int) or not 16 <= faces <= 20_000:
            raise _err("faces must be a whole number from 16 to 20000")
        if isinstance(levels, bool) or not isinstance(levels, int) or not 1 <= levels <= 5:
            raise _err("levels must be a whole number from 1 to 5")
        self._edit_field(node)
        out: dict = {}

        def change(gr):
            from .commands import _insert_after

            cage = gr.add_node("field_cage", gr.unique_id(f"{node}_cage", numbered=False),
                               {"levels": levels, "fit": True})  # fmt: skip
            quads = gr.add_node("field_quad_remesh", gr.unique_id(f"{node}_quads", numbered=False),
                                {"faces": faces, "layout": "fine", "uvs": False})  # fmt: skip
            _insert_after(gr, node, cage, "field")
            gr.connect(node, "field", quads, "field")
            gr.connect(quads, "geometry", cage, "mesh")
            out.update(cage=cage, quads=quads)

        self._edit(f"convert {node} to a cage", change)
        f = self.field(out["cage"])
        if f is None:
            self.undo()
            raise _err(f"{node} could not be made into a cage (see the Field Cage node's message)")
        c = f.recipe().nodes[out["cage"]]["cage"]
        out.update(faces=len(c["faces"]), creases=len(c["creases"]))
        return out

    def field_cage_import(self, path: str, name: str = "", scale: float = 1.0, levels: int = 3) -> dict:
        """Bring a low-poly mesh (an OBJ file: Blender's box-modelling cages, game meshes) in as a Field Cage node
        holding the cage: n-gons kept, points welded, faces named after the OBJ's groups (``g``/``o``), every edge
        smooth (OBJ carries no creases: set them with Shift+E or the crease op). A dense mesh (over 20,000 faces) is refused: it belongs
        in a mesh field, not a cage. ``scale`` turns the file's units into metres. One undo step."""
        import os

        from splatchar.model import cage_edit as CE

        if not isinstance(path, str) or not path.lower().endswith(".obj"):
            raise _err("path must be an .obj file")
        if not os.path.isfile(path):
            raise _err(f"no file at {path}")
        if os.path.getsize(path) > 64 * 1024 * 1024:
            raise _err("that OBJ is over 64 MB: a cage is a low-poly mesh")
        if not (isinstance(scale, (int, float)) and not isinstance(scale, bool) and 0 < scale < 1e6):
            raise _err("scale must be a number above 0")
        if not (isinstance(levels, int) and not isinstance(levels, bool) and 1 <= levels <= 5):
            raise _err("levels must be a whole number from 1 to 5")
        try:
            V, polys, names = read_obj(path)
        except (ValueError, IndexError, UnicodeDecodeError) as e:
            raise _err(f"that OBJ doesn't read: {e}") from None
        if len(polys) > 20_000:
            raise _err(f"{len(polys):,} faces is a dense mesh, not a cage (at most 20,000)")
        try:
            c = CE.from_polygons(np.asarray(V) * float(scale), polys, names)
        except CE.CageError as e:
            raise _err(f"{os.path.basename(path)}: {e}") from None
        nid = name or os.path.splitext(os.path.basename(path))[0].replace(" ", "_").replace(".", "_") or "cage"
        out: dict = {}

        def change(gr):
            nn = gr.add_node("field_cage", gr.unique_id(nid, numbered=False), {"cage": json.dumps(c.to_dict()),
                                                                              "levels": int(levels)})  # fmt: skip
            gr.data["display"] = nn
            out.update(node=nn)

        self._edit(f"import {os.path.basename(path)} as a cage", change)
        out.update(faces=len(c.faces), verts=len(c.verts))
        return out

    def field_export(self, node: str, path: str, faces: int = 5000, size: int = 2048, formats: list | None = None,
                     frame: float = 0.0) -> dict:
        """Export ``node``'s field as a textured mesh: clean quads with UVs (Field Quad Remesh's F6 remesher) and the
        surface tiles baked onto them as texture maps (base colour + opacity, ORM, normal, emission, coat weight,
        height), written as glTF 2.0 (KHR_materials_*), OpenUSD and MaterialX OpenPBR. ``path``: a folder, or a file
        whose stem names the files (``prop.gltf``). A field that is not an import with tiles exports its shape with
        plain maps. ``size``: texture side in texels. Changes nothing in the scene."""
        import os

        from ..core import import_nodes as IN
        from ..core.brick_nodes import field_store
        from ..unified import quadmesh as QM
        from ..unified import texture_export as TE

        if not isinstance(path, str) or not path.strip():
            raise _err("path must be a folder or a .gltf / .usda / .mtlx file name")
        if isinstance(faces, bool) or not isinstance(faces, int) or not 16 <= faces <= 200_000:
            raise _err("faces must be a whole number from 16 to 200000")
        if isinstance(size, bool) or not isinstance(size, int) or size not in (256, 512, 1024, 2048, 4096, 8192):
            raise _err("size must be 256, 512, 1024, 2048, 4096 or 8192")
        fm = list(EXPORT_FORMATS) if formats is None else formats
        if not isinstance(fm, list) or not fm or any(x not in EXPORT_FORMATS for x in fm):
            raise _err(f"formats must be a list from {list(EXPORT_FORMATS)}")
        f = self._edit_field(node, frame)
        path = os.path.abspath(os.path.expanduser(path.strip()))
        stem, ext = os.path.splitext(os.path.basename(path))
        if ext.lower() in (".gltf", ".usda", ".usd", ".mtlx"):
            folder, name = os.path.dirname(path), stem
        else:
            folder, name = path, node
        lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
        ext3 = hi - lo
        area = 2.0 * float(ext3[0] * ext3[1] + ext3[1] * ext3[2] + ext3[0] * ext3[2])
        if not (np.isfinite(area) and area > 0):
            raise _err(f"{node} has no extent to export (an empty, flat or endless field?)")
        res = int(np.clip(np.ceil(4 * float(np.max(ext3)) / np.sqrt(0.6 * area / faces)), 32, 1024))
        shape = field_store(f, res, node)
        try:
            qm = QM.remesh(shape, f, faces=faces)
        except ValueError as e:
            raise _err(f"{node}: {e}") from None
        placed = IN.textured_parts(f)  # imports, moved or joined: each read in its own space
        tiles = placed if placed else shape
        try:
            out = TE.export(tiles, qm, folder, name, size=size, formats=tuple(fm))
        except OSError as e:
            raise _err(f"could not write {folder}: {e}") from None
        res_out: dict[str, object] = {k: str(out[k]) for k in fm}
        res_out.update(maps=out["maps"], faces=len(qm.F), textured=bool(placed), folder=folder)
        return res_out

    def field_import(self, path: str, name: str = "", scale: float = 1.0, detail: float = 0.75) -> dict:
        """Bring a textured prop in as a Field Import node and show it: a .gltf or .glb with PBR textures (base
        colour, metal + roughness, occlusion, normal map) or a saved brick store folder. The prop is baked into
        bricks with surface tiles now (minutes for a big prop, then cached), which Rendered shades with.
        ``scale`` turns the file's units into metres; ``detail`` is tile texels per texture texel. One undo step."""
        import os

        from ..core import import_nodes as IN

        if not isinstance(path, str) or not path.strip():
            raise _err("path must be a .gltf or .glb file, or a brick store folder")
        path = os.path.abspath(os.path.expanduser(path.strip()))  # the node keeps it: a scene opens from anywhere
        if not (os.path.isdir(path) or path.lower().endswith(IN.EXTS)):
            raise _err("path must be a .gltf or .glb file, or a brick store folder")
        if not (os.path.isdir(path) or os.path.isfile(path)):
            raise _err(f"no file at {path}")
        for k, v, lo, hi in (("scale", scale, 1e-4, 1e4), ("detail", detail, 0.1, 4.0)):
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi):
                raise _err(f"{k} must be a number from {lo:g} to {hi:g}")
        base = os.path.basename(path.rstrip("/\\"))
        try:
            st, _key = IN.import_store(path, float(scale), float(detail))
        except (OSError, ValueError, KeyError, IndexError) as e:
            raise _err(f"{base}: {e}") from None
        stem = os.path.splitext(base)[0]
        nid = name or stem.replace(" ", "_").replace(".", "_") or "prop"
        out: dict = {"stores": max(1, len(st.refs)),
                     "tiles": sum(r.levels[0].ntiles for r, _m in _parts(st) if r.levels),
                     "bricks": sum(len(r.levels[0]) for r, _m in _parts(st) if r.levels)}

        def change(gr):
            nn = gr.add_node("field_import", gr.unique_id(nid, numbered=False),
                             {"path": path, "scale": float(scale), "detail": float(detail)})
            gr.data["display"] = nn
            out.update(node=nn)

        self._edit(f"import {os.path.basename(path)}", change)
        return out

    def field_import_scan(self, path: str, name: str = "", scale: float = 1.0, cell: float = 0.2, face: bool = True,
                          flip_v: str = "auto") -> dict:
        """Bring a scan in as a Scan Skin Import node and show it: an .obj (with its .mtl and colour map) or a
        .gltf/.glb. Its colour map is fitted to the layered skin model now (minutes for an 8k head, then cached):
        melanin, blood, epidermis thickness, hair cover and roughness become maps on the field, so the skin can be
        tanned, flushed or aged with ``field_skin_adjust`` and still renders as skin. ``scale`` turns the file's units
        into metres; ``cell`` is the brick cell in mm (0.2 keeps pores); ``face``: a head (T-zone gloss); ``flip_v``:
        "auto" (decided from the UV seams), "off" or "on". One undo step."""
        import os

        from ..core import scan_skin_nodes as SN

        if not isinstance(path, str) or not path.strip():
            raise _err("path must be an .obj, .gltf or .glb scan")
        path = os.path.abspath(os.path.expanduser(path.strip()))
        if not path.lower().endswith(SN.EXTS) or not os.path.isfile(path):
            raise _err(f"path must be an existing .obj, .gltf or .glb file, got {path}")
        if flip_v not in ("auto", "off", "on"):
            raise _err("flip_v must be 'auto', 'off' or 'on'")
        for k, v, lo, hi in (("scale", scale, 1e-4, 1e4), ("cell", cell, 0.05, 2.0)):
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi):
                raise _err(f"{k} must be a number from {lo:g} to {hi:g}")
        base = os.path.basename(path)
        try:
            st, _key = SN.import_scan_store(path, float(scale), float(cell), bool(face), flip_v)
        except (OSError, ValueError, KeyError, IndexError) as e:
            raise _err(f"{base}: {e}") from None
        nid = name or os.path.splitext(base)[0].replace(" ", "_").replace(".", "_") or "scan"
        info = getattr(st, "scan_info", {})
        out: dict = {"bricks": len(st.levels[0]), "tiles": st.levels[0].ntiles, "uv_flipped": info.get("flipped_v"),
                     "hair_share": round(float(info.get("hair_share", 0.0)), 4),
                     "thin_epidermis_share": round(float(info.get("thin_share", 0.0)), 4)}

        def change(gr):
            nn = gr.add_node("scan_skin_import", gr.unique_id(nid, numbered=False),
                             {"path": path, "scale": float(scale), "cell": float(cell), "face": int(bool(face)),
                              "flip_v": ("auto", "off", "on").index(flip_v)})
            gr.data["display"] = nn
            out.update(node=nn)

        self._edit(f"import scan {base}", change)
        return out

    def field_skin_adjust(self, node: str, tan: float = 0.0, flush: float = 0.0, age: float = 0.0, gloss: float = 0.0,
                          hair: float = 1.0) -> dict:
        """Tan, flush, age, gloss or shave a scanned skin: sets the Skin Adjust node after ``node`` (one is put there
        on first use; a Skin Adjust node itself is set in place). ``tan`` and ``flush`` -1..1 (melanin; blood and
        oxygen), ``age`` 0..1 (thinner epidermis, less blood, patchy melanin, rougher), ``gloss`` -1..1, ``hair``
        0..2 (scale of the scan's stubble and brows). One undo step."""
        from ..core.nodegraph import NODE_TYPES
        from .commands import _insert_after

        g0 = self.scene.graph
        if not isinstance(node, str) or node not in g0["nodes"]:
            raise _err(f"no node {node!r}")
        vals = {"tan": tan, "flush": flush, "age": age, "gloss": gloss, "hair": hair}
        for k, (lo, hi) in {"tan": (-1, 1), "flush": (-1, 1), "age": (0, 1), "gloss": (-1, 1), "hair": (0, 2)}.items():
            v = vals[k]
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi):
                raise _err(f"{k} must be a number from {lo} to {hi}")
        if g0["nodes"][node]["type"] != "skin_adjust":
            if "field" not in [s.type for s in NODE_TYPES[g0["nodes"][node]["type"]].outputs]:
                raise _err(f"node {node!r} has no field")
        out: dict = {}

        def change(gr):
            h = node if gr.nodes[node]["type"] == "skin_adjust" else None
            if h is None:
                h = gr.add_node("skin_adjust", gr.unique_id(f"{node}_skin", numbered=False), {})
                _insert_after(gr, node, h, "field")
            for k, v in vals.items():
                gr.set_param(h, k, float(v))
            out["node"] = h

        self._edit(f"adjust skin of {node}", change)
        return {"node": out["node"], **{k: float(v) for k, v in vals.items()}}

    # -- the op list ----------------------------------------------------------------------------------------
    def _edit_node(self, node: str) -> str | None:
        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        return node if g["nodes"][node]["type"] == "field_edit" else None

    def field_edit_ops(self, node: str, frame: float = 0.0) -> dict:
        """The ops of Field Edit node ``node`` with each one's state now: ok, moved (its feature was renamed
        upstream; the same place was used), red (with the reason), blocked (by a red op that made its shape), off,
        or rolled back. Also the counts and the node's one-line story."""
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        p = self.scene.graph["nodes"][node]["params"]
        ops = ED.parse(p.get("ops", "[]"))
        f = self.field(node, frame=float(frame))
        rep = (ED.report_of(f) if f is not None else None) or []
        counts = {s: sum(1 for r in rep if r["status"] == s) for s in ED.STATUS}
        return {"ops": ops, "report": rep, "rollback": int(p.get("rollback", -1)), "counts": counts,
                "story": story(ops, rep)}  # fmt: skip

    def field_edit_op(self, node: str, op: str, target: str | list, value=None, at: int | str | list = -1,
                      frame: float = 0.0, **options) -> dict:  # fmt: skip
        """Add one Edit mode op on a named feature of ``node``'s field: move (a face along its normal by
        ``value`` m, or a part by [x, y, z]), rotate (a part by [x, y, z] degrees about its centre or
        ``pivot``), scale (a part by [x, y, z] factors), extrude (a flat face by ``value`` m; negative cuts a
        pocket), inset (``thickness`` m in from the face's border, then ``value`` m out or in), bevel (an edge,
        radius ``value``, ``profile`` round/chamfer/smooth/curve, ``segments`` 0 = exact, ``shape`` 0-1 for
        curve), loopcut (across a box edge: ``count`` cuts, ``slide`` -1..1), rip (open a blended seam), fill
        (Grid Fill: close the hole a cutter made), delete (a part), knife on a flat face (``path`` [[x, y, z], ...]
        on it: back to the first point for a closed loop, else a line from edge to edge; the cut-out region becomes
        part ``<op id>`` with caps +z/-z, its cap facing out comes back in ``selection``). Poly cage ops (M2, after
        the op ``cage``): move, rotate and scale of faces, edges and corners (``falloff`` {radius, curve,
        connected}: proportional editing), knife (``path`` [{at: corner or edge, t}]), bridge (two faces), slide (an edge loop, ``value`` -1..1), merge (corners,
        ``at`` centre/first/last/[x,y,z] instead of a position; a part: by distance ``value``), dissolve (faces, edges or corners), spin
        (a face, ``value`` degrees, ``steps``, ``axis``, ``pivot``), crease (edges, weight 0-1), cage (turn a part
        into a clean poly cage: opt-in). An op a primitive can't express is refused ("Convert to Cage first"); the
        cage is never made by itself (``promoted`` stays empty). Ops go into the Field Edit node ``node`` or a new one placed after it;
        ``at`` inserts at that position (0 = first). Moving a face that an extrude or inset made changes that op's
        depth instead of adding one. An op that can't apply now is refused with the reason. ``target`` may be a
        list of names: one op each, all in one undo step (``ids`` in the result); on a cage the region ops (move,
        rotate, scale, extrude, inset, bridge, merge, dissolve, slide, crease) take them as one op (``with``)."""
        from .model import FieldError

        if op == "merge" and at is not None and not isinstance(at, int):  # merge's ``at`` is where, not a position
            options["at"], at = at, -1
        if not isinstance(at, int) or isinstance(at, bool):
            raise _err("at is the position in the op list (a whole number); only merge takes a point there")
        targets = [target] if isinstance(target, str) else list(target) if isinstance(target, (list, tuple)) else None
        if not targets or not all(isinstance(t, str) for t in targets):
            raise _err("target must be a feature name such as hull.+z, or a list of them")
        allowed = {"thickness", "profile", "segments", "shape", "count", "slide", "pivot", "with", "falloff", "path",
                   "at", "steps", "axis"}  # fmt: skip
        extra = set(options) - allowed
        if extra:
            raise _err(f"unknown options {sorted(extra)}; ops take {sorted(allowed)}")
        g = self.scene.graph
        host = self._edit_node(node)
        f = self._edit_field(node, frame)
        r0 = f.recipe()
        feats = []
        for t in targets:
            try:
                feats.append(F.resolve(r0, t))
            except FieldError as e:
                raise _err(str(e)) from None
        ops = ED.parse(g["nodes"][host]["params"].get("ops", "[]")) if host else []
        if op == "knife" and isinstance(options.get("path"), list):
            options["path"] = _knife_ts(f, node, options["path"])
        # turning the outer face of an extrude turns the block it made (a field can't tilt one face: rake a grip)
        if op == "rotate" and host and all(ft.kind == "face" for ft in feats):
            makers = {o["id"]: o for o in ops if o["op"] == "extrude"}
            if all(ft.owner in makers and F.split(t)[1] == F.split(makers[ft.owner]["target"])[1]
                   for t, ft in zip(targets, feats, strict=True)):  # fmt: skip
                if len(targets) == 1 and options.get("pivot") is None:  # hinge on the face it grew from
                    role = F.split(targets[0])[1]
                    back = ("-" if role[0] == "+" else "+") + role[1:]
                    options["pivot"] = [round(float(v), 9) for v in F.resolve(r0, f"{feats[0].owner}.{back}").point]
                targets = list(dict.fromkeys(ft.owner for ft in feats))
                feats = [F.resolve(r0, t) for t in targets]
        # moving the face an extrude or inset made: that op gets deeper instead
        if len(targets) == 1 and op == "move" and feats[0].kind == "face" and host and isinstance(value, (int, float)):
            maker = next((i for i, o in enumerate(ops) if o["id"] == feats[0].owner and o["op"] in ("extrude", "inset")),
                         None)  # fmt: skip
            role = F.split(targets[0])[1]
            src_role = F.split(F.rename(ops[maker]["target"], {}))[1] if maker is not None else None
            if maker is not None and role == src_role:
                now = ED.value_at(ops[maker], float(frame))  # keyed: what it is at this frame
                done = self.field_edit_set(host, maker, {"value": float(now or 0.0) + float(value)}, frame)
                done.setdefault("ids", [ops[maker]["id"]])
                return done

        def made(t, feat):
            new = {"op": op, "target": t, **options}
            if value is not None:
                new["value"] = value
            if feat.normal is not None or feat.kind != "part":
                new["anchor"] = {"p": [round(float(v), 9) for v in feat.point]}
                if feat.normal is not None:
                    new["anchor"]["n"] = [round(float(v), 6) for v in feat.normal]
            return new

        # the poly cage: a dry run says which shapes an op needs as cages; those get a cage op first (one undo step)
        owners = list(dict.fromkeys(o for ft in feats for o in [ft.owner]))
        probe = [{**made(t, ft), "id": f"{node}:probe{k}"} for k, (t, ft) in enumerate(zip(targets, feats, strict=True))]
        try:
            for k, o in enumerate(probe):
                ED.check(o, k)
            _, rep0 = ED.apply(f, probe, f"{node}:probe")
        except FieldError as e:
            raise _err(str(e)) from None
        want = [ft.owner for ft, rw in zip(feats, rep0, strict=False) if rw.get("needs_cage")]
        if want:  # the poly cage is opt-in (free-form shapes): never made behind the user's back
            why = next(rw.get("reason", "") for rw in rep0 if rw.get("needs_cage"))
            how = ("Convert to Cage first (Alt+E 3, or the search palette) to edit it free-form"
                   if r0.nodes.get(want[0], {}).get("kind") in _promotable() else "this shape can't be made into a cage")
            raise _err(f"{why}. {how}")
        promote: list[str] = []
        on_cage = all(r0.nodes.get(o, {}).get("kind") == "cage" or o in promote for o in owners)
        if on_cage and op in REGION and len(targets) > 1 and len(owners) == 1:
            news = [made(targets[0], feats[0])]
            news[0]["with"] = targets[1:]
        else:
            news = [made(t, ft) for t, ft in zip(targets, feats, strict=True)]
        cages = [{"op": "cage", "target": o} for o in promote]
        out: dict = {}

        def change(gr):
            nonlocal host
            if host is None:
                host = gr.add_node("field_edit", gr.unique_id(f"{node}_edit", numbered=False), {})
                from .commands import _insert_after

                _insert_after(gr, node, host, "field")
            cur = ED.parse(gr.nodes[host]["params"].get("ops", "[]"))
            pos = len(cur) if at is None or at < 0 else min(int(at), len(cur))
            allnew = cages + news
            bar = int(gr.nodes[host]["params"].get("rollback", -1))
            if bar >= 0:  # new ops go in just before the rollback bar (as in Fusion and Onshape): they apply now
                pos = min(pos, bar)
                gr.set_param(host, "rollback", bar + len(allnew))
            for k, new in enumerate(allnew):
                new["id"] = _new_id(host, cur)
                try:
                    ED.check(new, len(cur))
                except FieldError as e:
                    from ..core.nodegraph import GraphError

                    raise GraphError(str(e)) from None
                cur.insert(pos + k, new)
            gr.set_param(host, "ops", json.dumps(cur))
            first = pos + len(cages)
            out.update(node=host, index=first, id=news[0]["id"], ids=[n["id"] for n in news],
                       promoted=list(promote))  # fmt: skip

        label = f"{op} {targets[0]}" if len(targets) == 1 else f"{op} {len(targets)} {feats[0].kind}s"
        if promote:
            label += f" ({', '.join(promote)} now a cage)"
        self._edit(label, change)
        f2 = self.field(out["node"], frame=float(frame))
        rep = (ED.report_of(f2) if f2 is not None else None) or []
        first = out["index"]
        rows = [rep[first + k] if first + k < len(rep) else None for k in range(len(news))]
        crow = [rep[first - len(cages) + k] if 0 <= first - len(cages) + k < len(rep) else None
                for k in range(len(cages))]  # fmt: skip
        bad = next((r for r in crow + rows if r is None or r["status"] not in ("ok", "moved")), "none")
        if bad != "none":
            self.undo()
            t = bad["target"] if bad else targets[0]
            raise _err(f"{op} {t}: {bad['reason'] if bad else 'the op could not be applied'}")
        out["row"] = rows[0]
        out["rows"] = rows
        # what to select next: a cage keeps the names of faces it extrudes or insets (M1 primitives make new ones)
        if op in ("extrude", "inset") and on_cage:
            out["selection"] = list(targets)
        if op == "knife" and feats[0].kind == "face" and f2 is not None:  # the cut-out region's cap, ready to push
            r2 = f2.recipe()
            caps = [f"{out['id']}.{c}" for c in ("+z", "-z")]
            nn = np.asarray(feats[0].normal, float)
            out["selection"] = [max(caps, key=lambda c: float(np.asarray(F.resolve(r2, c).normal) @ nn))]
        return out

    def field_edit_set(self, node: str, index: int, changes: dict, frame: float = 0.0) -> dict:
        """Change op ``index`` of Field Edit node ``node``: its ``value``, ``thickness``, ``profile``,
        ``segments``, ``shape``, ``count``, ``slide`` (Edge Slide on a loop cut), ``pivot`` or ``target``
        (rebind by hand). One undo step; refused if the op would turn red."""
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        if not isinstance(changes, dict) or not changes:
            raise _err("changes must be an object such as {\"value\": 0.02}")
        allowed = {"value", "thickness", "profile", "segments", "shape", "count", "slide", "pivot", "target", "with",
                   "falloff", "path", "at", "steps", "axis"}  # fmt: skip
        if set(changes) - allowed:
            raise _err(f"an op's {sorted(set(changes) - allowed)} can't be set; settable: {sorted(allowed)}")
        ops = ED.parse(self.scene.graph["nodes"][node]["params"].get("ops", "[]"))
        i = self._index(ops, index)
        before = self._status(node, frame, i)
        op = {**copy.deepcopy(ops[i]), **changes}
        if "value" in changes and (op.get("keys") or {}).get("value"):  # a keyed value: key it at this frame
            keys = [k for k in op["keys"]["value"] if k[0] != float(frame)] + [[float(frame), changes["value"]]]
            op["keys"] = {"value": sorted(keys, key=lambda k: k[0])}
        try:
            ED.check(op, i)
        except Exception as e:  # noqa: BLE001 - FieldError
            raise _err(str(e)) from None
        ops[i] = op
        self._set_ops(node, ops, f"set op {i + 1} of {node}")
        row = self._status(node, frame, i)
        if row["status"] not in ("ok", "moved") and before["status"] in ("ok", "moved"):
            self.undo()
            raise _err(f"op {i + 1}: {row['reason']}")
        return {"node": node, "index": i, "op": op, "row": row}

    def field_edit_repair(self, node: str, index: int, action: str, to: int = 0, frame: float = 0.0) -> dict:
        """Fix a red op (or any op) of Field Edit node ``node``: ``rebind`` aims it at the nearest feature of
        the same kind to where it was made; ``disable`` / ``enable``; ``move`` it to position ``to``;
        ``remove`` it; ``rollback`` applies only the ops before ``index`` (the rollback bar), ``clear_rollback``
        applies them all again. One undo step."""
        from .model import FieldError

        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        if action not in REPAIRS:
            raise _err(f"action must be one of {', '.join(REPAIRS)}")
        p = self.scene.graph["nodes"][node]["params"]
        ops = ED.parse(p.get("ops", "[]"))
        if action == "clear_rollback":
            self._edit(f"clear the rollback of {node}", lambda g: g.set_param(node, "rollback", -1))
            return {"node": node, "rollback": -1}
        i = self._index(ops, index)
        if action == "rollback":
            self._edit(f"roll {node} back to op {i + 1}", lambda g: g.set_param(node, "rollback", i))
            return {"node": node, "rollback": i}
        bar = int(p.get("rollback", -1))
        new_bar = bar
        if action in ("disable", "enable"):
            ops[i] = {**ops[i], "on": action == "enable"}
        elif action == "remove":
            ops.pop(i)
            if bar > i:  # the bar stays between the same ops
                new_bar = bar - 1
        elif action == "move":
            if isinstance(to, bool) or not isinstance(to, int) or not 0 <= to < len(ops):
                raise _err(f"to must be a position from 0 to {len(ops) - 1}")
            ops.insert(to, ops.pop(i))
            if bar >= 0:  # the bar stays between the same neighbours; the moved op lands where it was put
                rest = bar - (1 if i < bar else 0)
                new_bar = rest + 1 if (to < rest or (to == rest and i < bar)) else rest
        else:  # rebind
            a = ops[i].get("anchor") or {}
            if "p" not in a:
                raise _err(f"op {i + 1} has no anchor (it was typed, not made in the viewport): set its target")
            up = self._upstream_field(node, frame, i)
            try:
                kind = F.kind_of(ops[i]["target"])
                got = ED.nearest(up.recipe(), kind, np.asarray(a["p"], np.float64),
                                 np.asarray(a["n"], np.float64) if a.get("n") else None)  # fmt: skip
            except FieldError as e:
                raise _err(str(e)) from None
            if got is None:
                raise _err(f"op {i + 1}: no {kind} facing that way is left to rebind to")
            ops[i] = {**ops[i], "target": got.name, "anchor": {"p": [round(float(v), 9) for v in got.point],
                      **({"n": [round(float(v), 6) for v in got.normal]} if got.normal is not None else {})}}  # fmt: skip
        label = f"{action} op {i + 1} of {node}"
        if new_bar != bar:
            def change(g):
                g.set_param(node, "ops", json.dumps(ops))
                g.set_param(node, "rollback", new_bar)

            self._edit(label, change)
        else:
            self._set_ops(node, ops, label)
        return {"node": node, "ops": ops, "rollback": new_bar, "report": self.field_edit_ops(node, frame)["report"]}

    def field_edit_key(self, node: str, index: int, frame: float, value=None, remove: bool = False) -> dict:
        """Key op ``index``'s value at ``frame`` (the Timeline shows it like any key; between keys the value
        is linear, past the ends held). ``value`` defaults to the op's value now; ``remove`` deletes that key."""
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        if isinstance(frame, bool) or not isinstance(frame, (int, float)) or not np.isfinite(frame):
            raise _err("frame must be a number")
        ops = ED.parse(self.scene.graph["nodes"][node]["params"].get("ops", "[]"))
        i = self._index(ops, index)
        op = copy.deepcopy(ops[i])
        keys = [k for k in (op.get("keys") or {}).get("value", []) if k[0] != frame]
        if remove:
            if len(keys) == len((op.get("keys") or {}).get("value", [])):
                raise _err(f"op {i + 1} has no key at frame {frame:g}")
        else:
            v = ED.value_at(op, float(frame)) if value is None else value
            if v is None:
                raise _err(f"op {i + 1} ({op['op']}) has no value to key")
            keys.append([float(frame), v])
        keys.sort(key=lambda k: k[0])
        if keys:
            op["keys"] = {"value": keys}
        else:
            op.pop("keys", None)
        ED.check(op, i)
        ops[i] = op
        self._set_ops(node, ops, f"{'unkey' if remove else 'key'} op {i + 1} of {node} at {frame:g}")
        return {"node": node, "index": i, "keys": keys}

    def field_edit_expand(self, node: str) -> dict:
        """Turn Field Edit node ``node`` into one Field Edit node per op, in a chain (the graph tells each step
        apart); collapse puts them back. Shapes the ops made keep their names, so nothing changes in the result."""
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")
        p = self.scene.graph["nodes"][node]["params"]
        ops = ED.parse(p.get("ops", "[]"))
        if len(ops) < 2:
            raise _err(f"{node} has {len(ops)} op: nothing to expand")
        if int(p.get("rollback", -1)) >= 0:
            raise _err(f"{node} has a rollback bar: clear it first (each expanded node would apply its op)")
        # each op keeps aiming at what it hits now: names a loop cut moved to its pieces are written out, since the
        # rename table lives inside one node's cook
        f = self.field(node)
        rep = (ED.report_of(f) if f is not None else None) or []
        ops = [{**op, "target": rep[k]["resolved"]} if k < len(rep) and rep[k]["status"] == "ok"
               and rep[k].get("resolved") else op for k, op in enumerate(ops)]  # fmt: skip
        made = []

        def change(g):
            from .commands import _insert_after

            g.set_param(node, "ops", json.dumps(ops[:1]))
            last = node
            for op in ops[1:]:
                nid = g.add_node("field_edit", g.unique_id(f"{node}_op", numbered=True), {"ops": json.dumps([op])})
                _insert_after(g, last, nid, "field")
                made.append(nid)
                last = nid

        self._edit(f"expand {node}", change)
        return {"nodes": [node, *made]}

    def field_edit_collapse(self, node: str) -> dict:
        """Join the chain of Field Edit nodes ``node`` is in (each feeding only the next) back into one."""
        g0 = self.scene.graph
        if self._edit_node(node) is None:
            raise _err(f"{node!r} is not a Field Edit node")

        def single_in(n):
            ls = [lk for lk in g0["links"] if lk["to"] == n and lk["in"] == "field"]
            return ls[0]["from"] if len(ls) == 1 else None

        def single_out(n):
            ls = [lk for lk in g0["links"] if lk["from"] == n]
            return ls[0]["to"] if len(ls) == 1 else None

        def is_edit(n):
            return n is not None and g0["nodes"].get(n, {}).get("type") == "field_edit"

        head = node
        while is_edit(single_in(head)) and single_out(single_in(head)) == head:
            head = single_in(head)
        chain = [head]
        while is_edit(single_out(chain[-1])) and single_in(single_out(chain[-1])) == chain[-1]:
            chain.append(single_out(chain[-1]))
        if len(chain) < 2:
            raise _err(f"{node} has no Field Edit node right before or after it to collapse with")
        barred = [n for n in chain if int(g0["nodes"][n]["params"].get("rollback", -1)) >= 0]
        if barred:
            raise _err(f"{', '.join(barred)} {'has' if len(barred) == 1 else 'have'} a rollback bar: clear it first")
        ops = [op for n in chain for op in ED.parse(g0["nodes"][n]["params"].get("ops", "[]"))]

        def change(g):
            g.set_param(head, "ops", json.dumps(ops))
            g.set_param(head, "rollback", -1)
            tail = chain[-1]
            outs = [lk for lk in g.links if lk["from"] == tail]
            for lk in outs:
                g.disconnect(tail, lk["out"], lk["to"], lk["in"])
            disp = g.data.get("display") in chain
            for n in chain[1:]:
                g.remove_node(n)
            for lk in outs:
                g.connect(head, lk["out"], lk["to"], lk["in"])
            if disp:
                g.data["display"] = head

        self._edit(f"collapse {len(chain)} Field Edit nodes", change)
        return {"node": head, "ops": len(ops), "removed": chain[1:]}

    # -- helpers --------------------------------------------------------------------------------------------
    @staticmethod
    def _index(ops: list, index) -> int:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(ops):
            raise _err(f"index must be an op number from 0 to {len(ops) - 1}" if ops else "the node has no ops")
        return index

    def _set_ops(self, node: str, ops: list, label: str) -> None:
        self._edit(label, lambda g: g.set_param(node, "ops", json.dumps(ops)))

    def _status(self, node: str, frame: float, i: int) -> dict:
        f = self.field(node, frame=float(frame))
        rep = (ED.report_of(f) if f is not None else None) or []
        return rep[i] if i < len(rep) else {"status": "red", "reason": "the node does not cook"}

    def _upstream_field(self, node: str, frame: float, i: int):
        """What op ``i`` of the node sees: the node's input with ops before ``i`` applied."""
        g = self.scene.graph
        src = next((lk["from"] for lk in g["links"] if lk["to"] == node and lk["in"] == "field"), None)
        if src is None:
            raise _err(f"nothing is wired into {node}")
        up = self._edit_field(src, frame)
        ops = ED.parse(g["nodes"][node]["params"].get("ops", "[]"))
        out, _ = ED.apply(up, ops[:i], f"{node}:probe", float(frame))
        return out


def read_obj(path: str) -> tuple[list, list, list]:
    """Points, polygons and a name per polygon (its ``g`` or ``o`` group with a running number) from an OBJ."""
    V, polys, names = [], [], []
    group = "f"
    count: dict[str, int] = {}
    with open(path, encoding="utf-8", errors="strict") as fh:
        for line in fh:
            t = line.split()
            if not t:
                continue
            if t[0] == "v":
                V.append([float(x) for x in t[1:4]])
            elif t[0] in ("g", "o") and len(t) > 1:
                group = "_".join(t[1:]).replace(".", "_").replace("|", "_").replace("#", "_") or "f"
            elif t[0] == "f":
                idx = []
                for x in t[1:]:
                    k = int(x.split("/")[0])
                    idx.append(k - 1 if k > 0 else len(V) + k)
                if any(not 0 <= k < len(V) for k in idx):
                    raise ValueError(f"a face refers to point {max(idx) + 1}, but there are {len(V)}")
                polys.append(idx)
                n = count.get(group, 0)
                names.append(f"{group}#{n}")
                count[group] = n + 1
    return V, polys, names


def _new_id(host: str, ops: list) -> str:
    used = {o["id"] for o in ops}
    k = len(ops) + 1
    while f"{host}:{k}" in used:
        k += 1
    return f"{host}:{k}"


def _fillet_at(graph: dict, node: str, edge: str) -> float:
    """The radius of a bevel op on that edge in the Field Edit node ``node`` (0 if none)."""
    n = graph["nodes"].get(node) or {}
    if n.get("type") != "field_edit":
        return 0.0
    try:
        ops = ED.parse(n["params"].get("ops", "[]"))
    except Exception:  # noqa: BLE001
        return 0.0
    rad = [float(o["value"]) for o in ops if o["op"] == "bevel" and o["target"] == edge and o.get("on", True)]
    return rad[-1] if rad else 0.0


def _extent_from_edge(r, feat: F.Feature, j: int) -> float:
    """How far face ``j`` of an edge runs away from the edge (the step height at an inside corner)."""
    try:
        face = F.face(r, feat.name.split("|")[j])
    except Exception:  # noqa: BLE001
        return 0.0
    u, v = face.info.get("u"), face.info.get("v")
    if u is None:
        return 0.0
    d = feat.info["d"]
    w = u if abs(np.dot(u / max(np.linalg.norm(u), 1e-12), d)) < 0.5 else v
    return float(2.0 * np.linalg.norm(w))


def story(ops: list[dict], report: list[dict]) -> str:
    """The node's one-line story: what it does and how many ops are in trouble."""
    if not ops:
        return "No edits yet: Tab into Edit mode and work on the part"
    words = {"move": "moves", "rotate": "turns", "scale": "scales", "extrude": "extrudes", "inset": "insets",
             "bevel": "bevels", "loopcut": "loop-cuts", "rip": "rips", "fill": "fills", "delete": "deletes",
             "cage": "cages", "knife": "cuts", "bridge": "bridges", "slide": "slides", "merge": "merges",
             "dissolve": "dissolves", "spin": "spins", "crease": "creases"}  # fmt: skip
    seen: list[str] = []
    for o in ops:
        w = words[o["op"]]
        if w not in seen:
            seen.append(w)
    head = ", ".join(seen[:4]) + (" and more" if len(seen) > 4 else "")
    red = sum(1 for r in report if r["status"] == "red")
    blocked = sum(1 for r in report if r["status"] == "blocked")
    tail = f"{len(ops)} edit{'s' if len(ops) != 1 else ''}"
    if red or blocked:
        tail += f", {red} red" + (f", {blocked} blocked" if blocked else "")
    cages = [o["target"] for o in ops if o["op"] == "cage" and o.get("on", True)]
    badge = f" · cage: {', '.join(cages)}" if cages else ""
    return f"{head[0].upper()}{head[1:]} named faces and edges ({tail}){badge}"


def _knife_ts(f, node: str, path: list) -> list:
    """Knife points given as {at: edge, p: [x, y, z]} (a click in the viewport) become {at, t}: where along the
    cage edge, from its first corner. A primitive's edge is measured on the cage it turns into."""
    from .model import FieldError

    if not any(isinstance(q, dict) and "p" in q for q in path):
        return path
    owners = []
    for q in path:
        if isinstance(q, dict) and isinstance(q.get("at"), str):
            owners += [o for o in F.owners_of(q["at"]) if o not in owners]
    r = f.recipe()
    todo = [o for o in owners if r.nodes.get(o, {}).get("kind") in _promotable()]
    if todo:
        probe = [{"op": "cage", "target": o, "id": f"{node}:kn{k}"} for k, o in enumerate(todo)]
        try:
            f2, _ = ED.apply(f, probe, f"{node}:kn")
        except FieldError as e:
            raise _err(str(e)) from None
        r = f2.recipe()
    out = []
    for q in path:
        if not (isinstance(q, dict) and "p" in q):
            out.append(q)
            continue
        try:
            ft = F.resolve(r, q["at"])
            pt = np.asarray(q["p"], np.float64).reshape(3)
        except (FieldError, ValueError, TypeError) as e:
            raise _err(f"knife point {q.get('at')}: {e}") from None
        if ft.kind == "corner":
            out.append({"at": q["at"]})
            continue
        if ft.kind != "edge" or "E" not in ft.info or not ft.info.get("cage"):
            raise _err(f"{q['at']}: a cut goes through corners and single cage edges")
        t = float((pt - ft.info["E"]) @ ft.info["d"]) / max(float(ft.info["s1"]), 1e-12)
        out.append({"at": q["at"], "t": round(float(np.clip(t, 0.02, 0.98)), 4)})
    return out
