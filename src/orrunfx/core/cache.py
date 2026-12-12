# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame caches written as plain-text USD (.usda).

Phase 1 writes USDA directly so there is no dependency on the USD libraries;
Blender, Houdini and usdview all open it. Rigid bodies become animated Cube
xforms, the fluid becomes an animated Points prim, a character's simulated skin an animated
Mesh on its body mesh's topology.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class CacheRecorder:
    def __init__(self):
        self.frames: list[dict] = []
        self.fps = 24.0
        self.faces: dict = {}  # character name -> (face_counts, face_indices) or None

    def clear(self) -> None:
        self.frames = []

    def record(self, sim) -> None:
        self.fps = sim.scene.settings.fps
        f = {"frame": sim.frame}
        if "rigid" in sim.solvers:
            f["bodies"] = sim.solvers["rigid"].body_transforms().copy()
            deb = getattr(sim.solvers["rigid"], "debris", None)
            if deb is not None:
                x, r, _ = deb.chunks()
                f["debris"] = (x.copy(), r.copy())
                f["dust"] = deb.dust()[0].copy()
        if "fluid" in sim.solvers:
            f["points"] = sim.solvers["fluid"].positions().copy()
        if "character" in sim.solvers:
            ch = sim.solvers["character"]
            f["skins"] = {r.obj.name: ch.skin_mesh(r.obj.name)[0].astype(np.float32) for r in ch.runs}
            self.faces = {r.obj.name: ch.skin_faces(r.obj.name) for r in ch.runs}
        if "metal" in sim.solvers:
            m = sim.solvers["metal"]
            f["sheets"] = {sh.name: m.positions(sh.name).astype(np.float32) for sh in m.sheets}
            self.sheet_faces = {sh.name: m.triangles(sh.name) for sh in m.sheets}
        if self.frames and self.frames[-1]["frame"] == f["frame"]:
            self.frames[-1] = f
        else:
            self.frames.append(f)

    def write_usda(self, path: str, scene) -> dict:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        start, end = self.frames[0]["frame"], self.frames[-1]["frame"]
        out = [
            "#usda 1.0",
            "(",
            '    defaultPrim = "World"',
            f"    startTimeCode = {start}",
            f"    endTimeCode = {end}",
            f"    timeCodesPerSecond = {self.fps:g}",
            '    upAxis = "Z"',
            "    metersPerUnit = 1",
            ")",
            "",
            'def Xform "World"',
            "{",
        ]
        if scene.tank is not None:
            # the static tank, as a guide cube (not rendered by default) that renderers rebuild as glass
            lo, hi = np.array(scene.tank.lo, float), np.array(scene.tank.hi, float)
            out += [
                '    def Cube "tank" (',
                '        customData = {string orrunfx = "tank"}',
                "    )",
                "    {",
                "        double size = 2",
                '        uniform token purpose = "guide"',
                f"        double3 xformOp:translate = ({_v((lo + hi) / 2)})",
                f"        float3 xformOp:scale = ({_v((hi - lo) / 2)})",
                '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "    }",
            ]
        boxes = [b for b in scene.rigid_boxes if b.solver == "rigid"]
        idents = _unique_idents([b.name for b in boxes] + [f.name for f in scene.fluids[:1]])
        for i, b in enumerate(boxes):
            out += [
                f'    def Xform "{idents[i]}"',
                "    {",
                "        double3 xformOp:translate.timeSamples = {",
                *[f"            {f['frame']}: ({_v(f['bodies'][i, :3])})," for f in self.frames],
                "        }",
                "        quatf xformOp:orient.timeSamples = {",
                *[f"            {f['frame']}: ({_q(f['bodies'][i, 3:])})," for f in self.frames],
                "        }",
                '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                '        def Cube "geo"',
                "        {",
                "            double size = 2",
                f"            float3 xformOp:scale = ({_v(b.half_extents)})",
                '            uniform token[] xformOpOrder = ["xformOp:scale"]',
                "        }",
                "    }",
            ]
        out += self._breakables_usda(scene, len(boxes), idents)
        out += self._debris_usda()
        out += self._sheets_usda(scene, idents)
        if any("points" in f for f in self.frames):
            fluid = scene.fluids[0]
            width = fluid.spacing
            out += [
                f'    def Points "{idents[len(boxes)]}"',
                "    {",
                "        point3f[] points.timeSamples = {",
                *[f"            {f['frame']}: [{', '.join(f'({_v(x)})' for x in f['points'])}]," for f in self.frames],
                "        }",
                f"        float[] widths = [{width:g}]",
                '        uniform token widths:interpolation = "constant"',
                "    }",
            ]
        names = list(dict.fromkeys(n for f in self.frames for n in f.get("skins", {})))
        for name, ident in zip(names, _unique_idents([f"{n}_skin" for n in names]), strict=True):
            out += _skin_prim(name, ident, [f for f in self.frames if name in f.get("skins", {})], self.faces.get(name))
        out.append("}")
        p.write_text("\n".join(out) + "\n", encoding="utf-8")
        return {"path": str(p), "frames": len(self.frames), "start": start, "end": end}


    def _sheets_usda(self, scene, used: list[str]) -> list[str]:
        """Each metal sheet as one animated Mesh (the dented plate; a renderer gives it its thickness)."""
        faces = getattr(self, "sheet_faces", {})
        names = [m.name for m in scene.metal_sheets if m.name in faces and any("sheets" in f for f in self.frames)]
        if not names:
            return []
        idents = _unique_idents(list(used) + names)[len(used):]
        thick = {m.name: m.thickness for m in scene.metal_sheets}
        out: list[str] = []
        for ident, name in zip(idents, names, strict=True):
            tri = faces[name]
            out += [f'    def Mesh "{ident}" (', '        customData = {string orrunfx = "metal_sheet"}', "    )", "    {",
                    f"        int[] faceVertexCounts = [{', '.join('3' for _ in range(len(tri)))}]",
                    f"        int[] faceVertexIndices = [{', '.join(str(int(i)) for i in tri.ravel())}]",
                    "        uniform bool doubleSided = 1",
                    f"        float primvars:orrunfx:thickness = {thick[name]:g}",
                    "        point3f[] points.timeSamples = {"]
            for f in self.frames:
                pts = f.get("sheets", {}).get(name)
                if pts is not None:
                    out.append(f"            {f['frame']}: [{', '.join(f'({_v(x)})' for x in pts)}],")
            out += ["        }", "    }"]
        return out

    def _debris_usda(self) -> list[str]:
        """Debris chunks and dust as animated Points ("debris" with each chunk's width, "dust" with a fine
        constant width); pyro and renderers take them from here."""
        if not any("debris" in f for f in self.frames):
            return []
        out: list[str] = []
        for name, width in (("breakDebris", None), ("breakDust", 0.004)):
            out += [f'    def Points "{name}" (', f'        customData = {{string orrunfx = "{name}"}}', "    )", "    {",
                    "        point3f[] points.timeSamples = {"]
            for f in self.frames:
                pts = f.get(name[5:].lower())
                if name == "breakDebris" and pts is not None:
                    pts = pts[0]
                if pts is None:
                    continue
                out.append(f"            {f['frame']}: [{', '.join(f'({_v(x)})' for x in pts)}],")
            out.append("        }")
            if width is None:
                out.append("        float[] widths.timeSamples = {")
                for f in self.frames:
                    if f.get("debris") is not None:
                        out.append(f"            {f['frame']}: [{', '.join(f'{2 * float(r):.4g}' for r in f['debris'][1])}],")
                out.append("        }")
            else:
                out.append(f"        float[] widths = [{width:g}]")
                out.append('        uniform token widths:interpolation = "constant"')
            out.append("    }")
        return out

    def _breakables_usda(self, scene, first: int, used: list[str]) -> list[str]:
        """Each breakable as an Xform of pieces: each piece an animated Xform holding its render mesh, with
        the broken faces in a GeomSubset named "interior" (bind the inside look to it)."""
        brs = [b for b in getattr(scene, "breakables", []) if b.solver == "rigid"]
        if not brs or not all("bodies" in f for f in self.frames):
            return []
        from ..destruction.build import break_up, material_of

        out: list[str] = []
        names = _unique_idents(used + [b.name for b in brs])[len(used):]
        body = first
        for b, ident in zip(brs, names, strict=True):
            fr = break_up(b)
            mat = material_of(b)
            out += [
                f'    def Xform "{ident}" (',
                f'        customData = {{string orrunfx = "breakable"; string material = "{mat.name}"; '
                f'string look = "{mat.look}"; string interior = "{mat.interior}"}}',
                "    )",
                "    {",
            ]
            for p in fr.pieces:
                k = body + p.index
                if k >= len(self.frames[0]["bodies"]):
                    break
                inner = [int(i) for i in np.nonzero(p.interior)[0]]
                out += [
                    f'        def Xform "piece_{p.index:04d}"',
                    "        {",
                    "            double3 xformOp:translate.timeSamples = {",
                    *[f"                {f['frame']}: ({_v(f['bodies'][k, :3])})," for f in self.frames],
                    "            }",
                    "            quatf xformOp:orient.timeSamples = {",
                    *[f"                {f['frame']}: ({_q(f['bodies'][k, 3:])})," for f in self.frames],
                    "            }",
                    '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                    '            def Mesh "geo"',
                    "            {",
                    f"                int[] faceVertexCounts = [{', '.join(['3'] * len(p.faces))}]",
                    f"                int[] faceVertexIndices = [{', '.join(str(int(i)) for i in p.faces.ravel())}]",
                    f"                point3f[] points = [{', '.join(f'({_v(x)})' for x in p.vertices)}]",
                    '                uniform token subdivisionScheme = "none"',
                ]
                if inner:
                    out += [
                        '                def GeomSubset "interior"',
                        "                {",
                        '                    uniform token elementType = "face"',
                        '                    uniform token familyName = "materialBind"',
                        f"                    int[] indices = [{', '.join(map(str, inner))}]",
                        "                }",
                    ]
                out += ["            }", "        }"]
            out.append("    }")
            body += len(fr.pieces)
        return out
def _skin_prim(name: str, ident: str, frames: list[dict], faces) -> list[str]:
    """A character's skin: an animated Mesh with the body's faces, or Points for a meshless skin sheet."""
    pts = [f"            {f['frame']}: [{', '.join(f'({_p(x)})' for x in f['skins'][name])}]," for f in frames]
    head = [f'    def {"Mesh" if faces is not None else "Points"} "{ident}" (',
            f'        customData = {{string orrunfx = "character"; string character = {_str(name)}}}',
            "    )", "    {"]  # fmt: skip
    if faces is not None:
        counts, indices = faces
        head += [
            f"        int[] faceVertexCounts = [{', '.join(str(int(c)) for c in counts)}]",
            f"        int[] faceVertexIndices = [{', '.join(str(int(i)) for i in indices)}]",
            '        uniform token subdivisionScheme = "none"',
        ]
    else:
        head += ["        float[] widths = [0.004]", '        uniform token widths:interpolation = "constant"']
    return [*head, "        point3f[] points.timeSamples = {", *pts, "        }", "    }"]


def _str(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def _p(a) -> str:
    # skin moves by fractions of a millimetre: 7 significant digits keep 1 micrometre at 2 m
    return ", ".join(f"{float(x):.7g}" for x in a)


def _v(a) -> str:
    return ", ".join(f"{float(x):.5g}" for x in a)


def _q(xyzw) -> str:
    # Warp stores quaternions as (x, y, z, w); USD quatf literals are (w, x, y, z)
    x, y, z, w = (float(c) for c in xyzw)
    return f"{w:.6g}, {x:.6g}, {y:.6g}, {z:.6g}"


def _ident(name: str) -> str:
    # USD prim names: ASCII letters, digits and _ only, not starting with a digit
    s = "".join(c if (c.isascii() and c.isalnum()) or c == "_" else "_" for c in name)
    return s if s and not s[0].isdigit() else f"_{s}"


def _unique_idents(names: list[str]) -> list[str]:
    """Prim names for objects; names that clean up the same ("a b", "a_b") get _2, _3..."""
    out: list[str] = []
    used: set[str] = set()
    for n in names:
        base = ident = _ident(n)
        k = 2
        while ident in used:
            ident, k = f"{base}_{k}", k + 1
        used.add(ident)
        out.append(ident)
    return out


__all__ = ["CacheRecorder", "np"]
