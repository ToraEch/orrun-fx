# SPDX-License-Identifier: GPL-3.0-or-later
"""Pattern commands of the command API (MCP group ``pattern``): edit a garment's flat pattern.

The 2D pattern window sends exactly these commands, so a person and an agent edit patterns the same way
and every edit is one undo step. Each edit works on a copy of the garment, re-meshes it at the garment's
resolution to check it still makes cloth, and only then replaces the old one; a refused edit changes nothing.
Results carry ``warnings``: sentences about anything the edit could not carry over exactly.

Units: pattern coordinates (u, v) in metres. Edge i of a panel runs from outline point i to point i + 1.
"""

from __future__ import annotations

import copy
import math
from typing import Any

from . import edit as E

PATTERN_COMMANDS = (
    "describe_pattern", "add_panel", "remove_panel", "set_panel", "duplicate_panel", "transform_panel",
    "move_pattern_points", "set_pattern_point", "insert_pattern_point", "delete_pattern_point",
    "set_edge_curve", "bend_edge", "add_dart", "add_hole", "add_fold", "add_notch", "remove_pattern_item",
    "add_seam", "remove_seam", "flip_seam",
)  # fmt: skip


def _r(x: float) -> float:
    return round(float(x), 5)


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class PatternCommands:
    # -- plumbing ------------------------------------------------------------------------
    def _garment(self, garment: str):
        from ..scene.scene import Garment

        obj = self._find(garment)
        if not isinstance(obj, Garment):
            raise _err(f"{garment!r} is not a garment")
        return obj

    def _pattern_edit(self, garment: str, label: str, fn) -> list[str]:
        """Run fn(garment copy, attachments copy, snaps copy) -> warnings; check the result meshes; commit."""
        from ..core.commands import _check_materials
        from .pattern import build_garment

        old = self._garment(garment)
        g = copy.deepcopy(old)
        att = copy.deepcopy(self.scene.attachments)
        snaps = copy.deepcopy(self.scene.snaps)
        try:
            warns = fn(g, att, snaps) or []
            if g.panels:
                build_garment(g.panels, g.seams, g.resolution, g.tacks)
            _check_materials(g)
        except E.EditError as e:
            raise _err(str(e)) from None
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise _err(f"the pattern would not make cloth: {e}") from None
        self._checkpoint(label)
        i = self.scene.garments.index(old)
        self.scene.garments[i] = g  # swap, never change in place: the UI thread may be drawing the old one
        self.scene.attachments = att
        self.scene.snaps = snaps
        self._invalidate()
        return warns

    def _panel_result(self, garment: str, panel: str | None, warns: list[str]) -> dict:
        out: dict[str, Any] = {"garment": garment, "warnings": warns}
        if panel is not None:
            g = self._garment(garment)
            names = [p.name for p in g.panels]
            if panel in names:
                out["panel"] = _describe_panel(g, g.panels[names.index(panel)])
        return out

    # -- reading -------------------------------------------------------------------------
    def describe_pattern(self, garment: str) -> dict:
        """The garment's flat pattern: every panel (outline points, edges with lengths and what they are
        sewn to, curves, darts, holes, fold lines, notches, fabric, where it sits in the 2D window and in 3D)
        and every seam with its edge lengths and a check (matched, gathered, twisted?). Lengths in metres."""
        g = self._garment(garment)
        return {
            "garment": g.name,
            "resolution": g.resolution,
            "panels": [_describe_panel(g, p) for p in g.panels],
            "seams": E.seam_report(g),
            "tacks": [{"a": t.a, "b": t.b} for t in g.tacks],
        }

    # -- panels --------------------------------------------------------------------------
    def add_panel(self, garment: str, name: str, outline: list | None = None, shape: str = "rectangle",
                  size: list[float] | None = None, sides: int = 6, layout: list[float] | None = None,
                  position: list[float] | None = None, rotation: list[float] | None = None,
                  material: str | None = None) -> dict:  # fmt: skip
        """Add a panel to a garment. Give its outline ([[u, v], ...] in metres), or a shape: rectangle,
        ellipse (four Bézier edges) or polygon (``sides``), ``size`` [width, height] (default 0.4 x 0.6).
        layout: where it sits in the 2D window; position / rotation (XYZ degrees): where it starts in 3D.
        material: a fabric from list_materials (default: the garment's first panel's)."""
        from ..scene.scene import Panel

        def fn(g, _att, _snaps):
            if not isinstance(name, str) or not name or ":" in name or name in [p.name for p in g.panels]:
                raise E.EditError(f"{name!r} cannot name a panel: it is empty, has a ':' or is taken")
            curves = None
            if outline is not None:
                pts = [E._uv(q) for q in outline]
                if len(pts) < 3:
                    raise E.EditError("an outline needs at least three points")
            else:
                pts, curves = E.shape_outline(shape, size if size is not None else (0.4, 0.6), sides)
            lay = None if layout is None else E._uv(layout, "layout")  # None: in the row after the others
            mat = material or (g.panels[0].material if g.panels else "cotton")
            g.panels.append(Panel(name, pts, position=tuple(position or (0.0, 0.0, 1.0)),
                                  rotation=tuple(rotation or (90.0, 0.0, 0.0)), material=mat, curves=curves,
                                  layout=lay))  # fmt: skip
            return []

        return self._panel_result(garment, name, self._pattern_edit(garment, f"add panel {name}", fn))

    def remove_panel(self, garment: str, panel: str) -> dict:
        """Remove a panel, with its seams, tacks, pins and snaps."""
        warns = self._pattern_edit(garment, f"remove panel {panel}",
                                   lambda g, att, sn: E.remove_panel(g, panel, att, sn))  # fmt: skip
        return self._panel_result(garment, None, warns)

    def set_panel(self, garment: str, panel: str, name: str | None = None, material: str | None = None,
                  layout: list[float] | None = None, position: list[float] | None = None,
                  rotation: list[float] | None = None, wrap_radius: float | None = None) -> dict:  # fmt: skip
        """Change a panel: rename it (every seam and pin follows), its fabric (see list_materials), where it
        sits in the 2D window (layout), or where it starts in 3D (position, rotation in XYZ degrees, wrap_radius
        to roll it around the body)."""

        def fn(g, att, sn):
            p = g.panels[E.panel_index(g, panel)]
            if material is not None:
                p.material = material
            if layout is not None:
                p.layout = E._uv(layout, "layout")
            for key, val in (("position", position), ("rotation", rotation)):
                if val is not None:
                    if len(val) != 3 or not all(isinstance(x, int | float) and math.isfinite(x) for x in val):
                        raise E.EditError(f"{key} needs 3 finite numbers")
                    setattr(p, key, tuple(float(x) for x in val))
            if wrap_radius is not None:
                if wrap_radius < 0:
                    raise E.EditError("wrap_radius cannot be negative")
                p.wrap_radius = float(wrap_radius)
            if name is not None and name != panel:
                return E.rename_panel(g, panel, name, att, sn)
            return []

        warns = self._pattern_edit(garment, f"edit panel {panel}", fn)
        return self._panel_result(garment, name or panel, warns)

    def duplicate_panel(self, garment: str, panel: str, name: str, mirror: str = "none") -> dict:
        """Copy a panel (seams are not copied). mirror "u" flips it left to right (a left sleeve from a right
        one) and links the copy as its mirror; "v" flips it top to bottom; "none" copies it as it is."""
        if mirror not in ("none", "u", "v"):
            raise _err('mirror is "none", "u" or "v"')

        def fn(g, _att, _sn):
            src = g.panels[E.panel_index(g, panel)]
            if not isinstance(name, str) or not name or ":" in name or name in [p.name for p in g.panels]:
                raise E.EditError(f"{name!r} cannot name a panel: it is empty, has a ':' or is taken")
            p = copy.deepcopy(src)
            p.name = name
            if src.layout is not None:  # placed by hand: put the copy just right of it
                width = max(q[0] for q in src.outline) - min(q[0] for q in src.outline)
                p.layout = (src.layout[0] + width + 0.1, src.layout[1])
            else:
                p.layout = None
            p.mirror = panel if mirror != "none" else ""
            g.panels.append(p)
            if mirror != "none":
                E.transform_panel(g, name, [[-1, 0], [0, 1]] if mirror == "u" else [[1, 0], [0, -1]])
                pos = list(p.position)
                pos[0] = -pos[0] if mirror == "u" else pos[0]
                p.position = tuple(pos)
            return []

        return self._panel_result(garment, name, self._pattern_edit(garment, f"duplicate {panel}", fn))

    def transform_panel(self, garment: str, panel: str, rotate: float = 0.0, scale: list[float] | None = None,
                        flip: str = "none") -> dict:  # fmt: skip
        """Turn (degrees, counter-clockwise), scale ([su, sv]) or flip ("u" or "v") a panel's pattern about its
        centre; holes, fold lines and curve handles go with it. Scaling changes the cloth's size."""
        import numpy as np

        if flip not in ("none", "u", "v"):
            raise _err('flip is "none", "u" or "v"')

        def fn(g, _att, _sn):
            p = g.panels[E.panel_index(g, panel)]
            su, sv = E._uv(scale if scale is not None else (1.0, 1.0), "scale")
            if su <= 0 or sv <= 0:
                raise E.EditError("scale must be positive (use flip to mirror)")
            a = math.radians(float(rotate))
            m = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.diag([su, sv])
            if flip != "none":
                m = np.diag([-1.0, 1.0] if flip == "u" else [1.0, -1.0]) @ m
            pts = np.asarray(p.outline, float)
            return E.transform_panel(g, panel, m, tuple(pts.mean(0)))

        return self._panel_result(garment, panel, self._pattern_edit(garment, f"transform {panel}", fn))

    # -- points --------------------------------------------------------------------------
    def move_pattern_points(self, garment: str, panel: str, points: list[int], offset: list[float]) -> dict:
        """Move outline points of a panel by offset [du, dv] metres (their curve handles move with them)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"move points of {panel}", lambda g, *_: E.move_points(g, panel, list(points), offset)))

    def set_pattern_point(self, garment: str, panel: str, point: int, uv: list[float]) -> dict:
        """Put one outline point at [u, v] metres exactly."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"move point {panel}:{point}", lambda g, *_: E.set_point(g, panel, point, uv)))

    def insert_pattern_point(self, garment: str, panel: str, edge: int, at: float = 0.5) -> dict:
        """Split an edge with a new outline point at share ``at`` (0 to 1) of its length. The new point is
        point edge + 1; later edges are renumbered and every seam, dart, notch and pin follows them."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"add point to {panel}:{edge}",
            lambda g, att, sn: E.insert_point(g, panel, edge, at, att, sn)))

    def delete_pattern_point(self, garment: str, panel: str, point: int) -> dict:
        """Remove an outline point; its two edges join into one straight edge (refused if both are sewn)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"delete point {panel}:{point}",
            lambda g, att, sn: E.delete_point(g, panel, point, att, sn)))

    # -- edges ---------------------------------------------------------------------------
    def set_edge_curve(self, garment: str, panel: str, edge: int, c1: list[float] | None = None,
                       c2: list[float] | None = None) -> dict:  # fmt: skip
        """Make an edge a cubic Bézier with control points c1 and c2 ([u, v] metres), or straight (omit both)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"curve {panel}:{edge}", lambda g, *_: E.set_curve(g, panel, edge, c1, c2)))

    def bend_edge(self, garment: str, panel: str, edge: int, amount: float) -> dict:
        """Bow an edge by ``amount`` metres at its middle: positive outward, negative inward (a scooped neckline)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"bend {panel}:{edge}", lambda g, *_: E.bend_edge(g, panel, edge, amount)))

    # -- inside the panel ----------------------------------------------------------------
    def add_dart(self, garment: str, panel: str, edge: int, at: float = 0.5, width: float = 0.03,
                 depth: float = 0.1) -> dict:  # fmt: skip
        """Cut a dart into a straight edge: ``width`` metres across where it meets the edge (its middle at share
        ``at``), its tip ``depth`` metres in. Sewing closes it, so the flat panel takes a curve."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"dart on {panel}:{edge}", lambda g, *_: E.add_dart(g, panel, edge, at, width, depth)))

    def add_hole(self, garment: str, panel: str, at: list[float], size: float = 0.01) -> dict:
        """Punch a square hole ``size`` metres across at [u, v] (a belt's hole for a prong, an eyelet)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"hole in {panel}", lambda g, *_: E.add_hole(g, panel, at, size)))

    def add_fold(self, garment: str, panel: str, start: list[float], end: list[float], angle: float = 180.0) -> dict:
        """Add an internal line from start to end ([u, v]) that the mesh follows, resting folded by ``angle``
        degrees (the part left of the line turns towards the panel's front; 0 is a plain internal line)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"fold line on {panel}", lambda g, *_: E.add_fold(g, panel, start, end, angle)))

    def add_notch(self, garment: str, panel: str, edge: int, at: float = 0.5) -> dict:
        """Mark a notch at share ``at`` of an edge, to line seams up by (it does not change the cloth)."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"notch on {panel}:{edge}", lambda g, *_: E.add_notch(g, panel, edge, at)))

    def remove_pattern_item(self, garment: str, panel: str, what: str, index: int) -> dict:
        """Remove one dart, hole, fold line, notch or inner dart of a panel: what is darts, holes, folds,
        notches or inner_darts; index counts from 0 as describe_pattern lists them."""
        return self._panel_result(garment, panel, self._pattern_edit(
            garment, f"remove {what} of {panel}", lambda g, *_: E.remove_item(g, panel, what, index)))

    # -- seams ---------------------------------------------------------------------------
    def add_seam(self, garment: str, a: str, a_edge: int, b: str, b_edge: int, reverse: bool = True) -> dict:
        """Sew edge a_edge of panel a to edge b_edge of panel b. reverse (usual for two panels facing each
        other) joins the start of edge a to the end of edge b. Edges of different lengths gather."""
        warns = self._pattern_edit(garment, f"sew {a}:{a_edge} to {b}:{b_edge}",
                                   lambda g, *_: E.add_seam(g, a, a_edge, b, b_edge, reverse))  # fmt: skip
        out = self._panel_result(garment, None, warns)
        out["seams"] = E.seam_report(self._garment(garment))
        return out

    def remove_seam(self, garment: str, index: int) -> dict:
        """Remove seam number ``index`` (as describe_pattern lists them)."""

        def fn(g, *_):
            if not isinstance(index, int) or not 0 <= index < len(g.seams):
                raise E.EditError(f"the garment has {len(g.seams)} seams; there is no seam {index!r}")
            del g.seams[index]
            return []

        out = self._panel_result(garment, None, self._pattern_edit(garment, f"remove seam {index}", fn))
        out["seams"] = E.seam_report(self._garment(garment))
        return out

    def flip_seam(self, garment: str, index: int) -> dict:
        """Turn a seam's direction around (fixes a twisted seam: describe_pattern marks those "twisted?")."""

        def fn(g, *_):
            if not isinstance(index, int) or not 0 <= index < len(g.seams):
                raise E.EditError(f"the garment has {len(g.seams)} seams; there is no seam {index!r}")
            g.seams[index].reverse = not g.seams[index].reverse
            return []

        out = self._panel_result(garment, None, self._pattern_edit(garment, f"flip seam {index}", fn))
        out["seams"] = E.seam_report(self._garment(garment))
        return out


def _describe_panel(g, p) -> dict:
    from .pattern import polygon_area

    lengths = E.edge_lengths(p)
    curved = {int(r[0]) for r in p.curves or ()}
    sewn: dict[int, list[str]] = {}
    for i, s in enumerate(g.seams):
        if s.a == p.name:
            sewn.setdefault(s.a_edge, []).append(f"seam {i}: {s.b}:{s.b_edge}")
        if s.b == p.name:
            sewn.setdefault(s.b_edge, []).append(f"seam {i}: {s.a}:{s.a_edge}")
    return {
        "name": p.name,
        "material": p.material,
        "outline": [[_r(u), _r(v)] for u, v in p.outline],
        "edges": [{"index": i, "length": _r(L), "curved": i in curved, "sewn": sewn.get(i, [])}
                  for i, L in enumerate(lengths)],  # fmt: skip
        "area": _r(abs(polygon_area(p.outline))),
        "curves": [[_r(x) for x in r] for r in p.curves or ()],
        "darts": [[_r(x) for x in r] for r in p.darts or ()],
        "holes": [[_r(x) for x in r] for r in p.holes or ()],
        "folds": [[_r(x) for x in r] for r in p.folds or ()],
        "notches": [[_r(x) for x in r] for r in p.notches or ()],
        "inner_darts": [[_r(x) for x in r] for r in getattr(p, "inner_darts", None) or ()],
        "layout": [_r(x) for x in E.layouts(g)[p.name]],
        "mirror": p.mirror,
        "position": [_r(x) for x in p.position],
        "rotation": [_r(x) for x in p.rotation],
        "wrap_radius": _r(p.wrap_radius),
    }
