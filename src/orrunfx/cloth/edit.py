# SPDX-License-Identifier: GPL-3.0-or-later
"""Editing sewing patterns: the operations behind the 2D pattern window and the pattern commands.

Each function takes a ``Garment`` (and the scene's attachments and snaps that point into it), changes
them in place and returns a list of warnings (plain sentences) for anything the edit could not carry
over exactly. Callers work on a copy and swap it in, so a refused edit changes nothing.

Edge numbers matter: seams, darts, curves, notches, attachments ("panel:edge", "panel:edge:k",
"panel:@s"), tacks and snaps all name outline edges by number. Inserting or deleting a corner renumbers
the edges after it, and every reference follows. A reference to a point "panel:edge:k" keeps its k (the
k-th meshed point along the edge from its start; negative k counts back from its end): after a split the
point stays on the part of the edge it counted from, so it may move along the cloth, and a warning says so.

Coordinates are pattern (u, v) metres. ``Panel.layout`` only moves a panel in the 2D window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import pattern as PT


# A segment of an old edge mapped onto a new one: old shares [lo, hi] go to new shares [new_lo, new_hi].
@dataclass(frozen=True)
class _Seg:
    edge: int
    lo: float
    hi: float
    new_lo: float
    new_hi: float

    def map(self, s: float) -> float:
        if self.hi - self.lo <= 0:
            return self.new_lo
        return self.new_lo + (s - self.lo) / (self.hi - self.lo) * (self.new_hi - self.new_lo)


class EditError(ValueError):
    """An edit that cannot be made; the message says why."""


# -- lookups ---------------------------------------------------------------------------
def panel_index(garment, name: str) -> int:
    for i, p in enumerate(garment.panels):
        if p.name == name:
            return i
    raise EditError(f"garment {garment.name!r} has no panel {name!r}; it has {[p.name for p in garment.panels]}")


def _curve_rows(panel) -> dict[int, tuple[float, float, float, float]]:
    return {int(r[0]): tuple(float(x) for x in r[1:5]) for r in (panel.curves or ())}


def _set_curves(panel, rows: dict[int, tuple]) -> None:
    panel.curves = [(e, *rows[e]) for e in sorted(rows)] or None


def _check_edge(panel, edge: int) -> None:
    if not isinstance(edge, int) or not 0 <= edge < len(panel.outline):
        raise EditError(f"panel {panel.name!r} has edges 0 to {len(panel.outline) - 1}, not {edge!r}")


def _check_point(panel, point: int) -> None:
    if not isinstance(point, int) or not 0 <= point < len(panel.outline):
        raise EditError(f"panel {panel.name!r} has points 0 to {len(panel.outline) - 1}, not {point!r}")


def _uv(value, what: str = "point") -> tuple[float, float]:
    try:
        u, v = (float(x) for x in value)
    except (TypeError, ValueError):
        raise EditError(f"{what} must be two numbers (u, v) in metres, got {value!r:.60}") from None
    if not (math.isfinite(u) and math.isfinite(v)):
        raise EditError(f"{what} must be finite")
    return u, v


def layouts(garment, gap: float = 0.1) -> dict[str, tuple[float, float]]:
    """Where each panel's (0, 0) sits in the 2D window: its own ``layout``, or else its place in a row of all
    the panels left to right, ``gap`` apart, bottoms level. A panel's row place never depends on which others
    were moved by hand, so moving one leaves the rest where they are."""
    out, cursor = {}, 0.0
    for p in garment.panels:
        poly = PT.outline_polygon(p.outline, p.curves)
        lo, hi = poly.min(0), poly.max(0)
        auto = (cursor - float(lo[0]), -float(lo[1]))
        cursor += float(hi[0] - lo[0]) + gap
        out[p.name] = tuple(float(x) for x in p.layout) if p.layout is not None else auto
    return out


def edge_lengths(panel) -> list[float]:
    return PT.edge_lengths(panel.outline, panel.curves)


# -- renumbering -----------------------------------------------------------------------
def _remap(garment, panel_name: str, seg_map: dict[int, list[_Seg]], attachments, snaps) -> list[str]:
    """Move every reference to the panel's edges onto the new edges. ``seg_map``: old edge -> segments."""
    warns: list[str] = []
    p = garment.panels[panel_index(garment, panel_name)]

    def first(e):
        return seg_map[e][0].edge

    def last(e):
        return seg_map[e][-1].edge

    def longest(e):
        return max(seg_map[e], key=lambda s: s.hi - s.lo).edge

    def at(e, s):
        for seg in seg_map[e]:
            if seg.lo - 1e-12 <= s <= seg.hi + 1e-12:
                return seg.edge, seg.map(s)
        return seg_map[e][-1].edge, seg_map[e][-1].map(s)

    # seams: an edge that was split keeps its seam on its longer part
    for s in garment.seams:
        for side in ("a", "b"):
            if getattr(s, side) == panel_name:
                old = getattr(s, f"{side}_edge")
                setattr(s, f"{side}_edge", longest(old))
                if len(seg_map[old]) > 1:
                    warns.append(f"the seam on {panel_name}:{old} now sews only the longer part of the split edge")
    # notches (edge, share)
    if getattr(p, "notches", None):
        p.notches = [at(int(e), float(s)) for e, s in p.notches]
    # darts (edge, at, width, depth): both legs must land on one new edge
    if p.darts:
        out = []
        for e, s, w, d in p.darts:
            ne, ns = at(int(e), float(s))
            out.append((ne, ns, w, d))
        p.darts = out
    # point references "panel:edge:k" and edge references "panel:edge"
    def where(w: str) -> list[str]:
        parts = w.split(":")
        if parts[0] != panel_name or len(parts) < 2 or parts[1].startswith("@"):
            return [w]
        e = int(parts[1])
        if e not in seg_map:
            return [w]
        if len(parts) == 2:
            return [f"{panel_name}:{seg.edge}" for seg in seg_map[e]]
        k = int(parts[2])
        new = first(e) if k >= 0 else last(e)
        if len(seg_map[e]) > 1:
            warns.append(f"point {w} now counts along edge {new} only")
        return [f"{panel_name}:{new}:{k}"]

    new_att = []
    for a in attachments:
        if a.object == garment.name:
            for w in where(a.where):
                new_att.append(type(a)(**{**vars(a), "where": w}))
        else:
            new_att.append(a)
    attachments[:] = new_att
    for t in garment.tacks:
        t.a, t.b = where(t.a)[0], where(t.b)[0]
    for sn in snaps:
        if sn.a == garment.name:
            sn.a_where = where(sn.a_where)[0]
        if sn.b == garment.name and sn.b_where:
            sn.b_where = where(sn.b_where)[0]
    return warns


def _uniq(warns: list[str]) -> list[str]:
    return list(dict.fromkeys(warns))


# -- corners ---------------------------------------------------------------------------
def move_points(garment, panel: str, points: list[int], offset) -> list[str]:
    """Move outline corners by (du, dv); the Bézier handles next to a moved corner move with it."""
    p = garment.panels[panel_index(garment, panel)]
    du, dv = _uv(offset, "offset")
    if not points:
        raise EditError("name at least one point to move")
    pts = sorted(set(points))
    for i in pts:
        _check_point(p, i)
    outline = [tuple(q) for q in p.outline]
    n = len(outline)
    for i in pts:
        outline[i] = (outline[i][0] + du, outline[i][1] + dv)
    rows = _curve_rows(p)
    for e, (c1u, c1v, c2u, c2v) in list(rows.items()):
        if e in pts:
            c1u, c1v = c1u + du, c1v + dv
        if (e + 1) % n in pts:
            c2u, c2v = c2u + du, c2v + dv
        rows[e] = (c1u, c1v, c2u, c2v)
    p.outline = outline
    _set_curves(p, rows)
    return []


def set_point(garment, panel: str, point: int, uv) -> list[str]:
    """Put one corner at (u, v) exactly (numeric entry)."""
    p = garment.panels[panel_index(garment, panel)]
    _check_point(p, point)
    u, v = _uv(uv)
    return move_points(garment, panel, [point], (u - p.outline[point][0], v - p.outline[point][1]))


def _split_bezier(a, c1, c2, b, s: float):
    a, c1, c2, b = (np.asarray(x, float) for x in (a, c1, c2, b))
    q0, q1, q2 = a + (c1 - a) * s, c1 + (c2 - c1) * s, c2 + (b - c2) * s
    r0, r1 = q0 + (q1 - q0) * s, q1 + (q2 - q1) * s
    m = r0 + (r1 - r0) * s
    return (a, q0, r0, m), (m, r1, q2, b)


def _bezier_param(a, c1, c2, b, share: float) -> float:
    """The curve parameter at a share of the curve's arc length."""
    t = np.linspace(0.0, 1.0, 513)
    pts = PT._bezier(np.asarray(a, float), np.asarray(c1, float), np.asarray(c2, float), np.asarray(b, float), t)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return float(np.interp(share * arc[-1], arc, t))


def insert_point(garment, panel: str, edge: int, at: float = 0.5, attachments=(), snaps=()) -> list[str]:
    """Split an edge with a new corner at share ``at`` of its length. The new corner is point edge + 1."""
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    at = float(at)
    if not 0.0 < at < 1.0:
        raise EditError("at is a share of the edge, between 0 and 1 (not at either end)")
    n = len(p.outline)
    a, b = np.asarray(p.outline[edge], float), np.asarray(p.outline[(edge + 1) % n], float)
    rows = _curve_rows(p)
    new_rows = {}
    for e, c in rows.items():
        if e == edge:
            s = _bezier_param(a, c[0:2], c[2:4], b, at)
            first, second = _split_bezier(a, c[0:2], c[2:4], b, s)
            mid = first[3]
            new_rows[e] = (*first[1], *first[2])
            new_rows[e + 1] = (*second[1], *second[2])
        else:
            new_rows[e + 1 if e > edge else e] = c
    if edge in rows:
        point = tuple(float(x) for x in mid)
    else:
        point = tuple(float(x) for x in a + (b - a) * at)
    p.outline = [*map(tuple, p.outline[: edge + 1]), point, *map(tuple, p.outline[edge + 1 :])]
    _set_curves(p, new_rows)
    seg_map = {e: [_Seg(e if e < edge else e + 1, 0.0, 1.0, 0.0, 1.0)] for e in range(n)}
    seg_map[edge] = [_Seg(edge, 0.0, at, 0.0, 1.0), _Seg(edge + 1, at, 1.0, 0.0, 1.0)]
    # a dart keeps its place: its share is recomputed on the part of the edge it now lies on
    return _uniq(_remap(garment, panel, seg_map, attachments, snaps))


def delete_point(garment, panel: str, point: int, attachments=(), snaps=()) -> list[str]:
    """Remove a corner: its two edges become one straight edge (a curve on either is dropped)."""
    p = garment.panels[panel_index(garment, panel)]
    _check_point(p, point)
    n = len(p.outline)
    if n <= 3:
        raise EditError(f"panel {panel!r} has only three corners; a panel needs at least three")
    before, after = (point - 1) % n, point  # the edges ending and starting at the corner
    sewn = [s for s in garment.seams if (s.a == panel and s.a_edge in (before, after))
            or (s.b == panel and s.b_edge in (before, after))]  # fmt: skip
    if len({(s.a_edge if s.a == panel else s.b_edge) for s in sewn}) > 1:
        raise EditError(f"both edges at point {point} of {panel!r} are sewn; remove one seam first")
    warns = []
    rows = _curve_rows(p)
    if before in rows or after in rows:
        warns.append(f"the curve on an edge at point {point} was dropped: the joined edge is straight")
    L1, L2 = float(np.linalg.norm(np.subtract(p.outline[point], p.outline[before]))), \
        float(np.linalg.norm(np.subtract(p.outline[(point + 1) % n], p.outline[point])))  # fmt: skip

    def new_index(old_point: int) -> int:
        return old_point if old_point < point else old_point - 1

    merged = new_index(before) if before != point else None
    seg_map = {}
    for e in range(n):
        if e in (before, after):
            continue
        seg_map[e] = [_Seg(new_index(e), 0.0, 1.0, 0.0, 1.0)]
    share = L1 / max(L1 + L2, 1e-12)
    seg_map[before] = [_Seg(merged, 0.0, 1.0, 0.0, share)]
    seg_map[after] = [_Seg(merged, 0.0, 1.0, share, 1.0)]
    # darts on the joined edges: keep them where they are in metres along the new straight edge
    if p.darts:
        kept = []
        for e, s, w, d in p.darts:
            e = int(e)
            if e in (before, after):
                pos = (float(s) * L1) if e == before else (L1 + float(s) * L2)
                kept.append((e, pos / max(L1 + L2, 1e-12), w, d))
            else:
                kept.append((e, s, w, d))
        p.darts = kept
    new_rows = {new_index(e): c for e, c in rows.items() if e not in (before, after)}
    p.outline = [tuple(q) for i, q in enumerate(p.outline) if i != point]
    _set_curves(p, new_rows)
    # darts were already moved to "merged" shares above, so map their edge without touching the share
    darts = p.darts
    p.darts = None
    warns += _remap(garment, panel, seg_map, attachments, snaps)
    if darts:
        p.darts = [(seg_map[int(e)][0].edge, s, w, d) for e, s, w, d in darts]
    return _uniq(warns)


# -- edges -----------------------------------------------------------------------------
def set_curve(garment, panel: str, edge: int, c1=None, c2=None) -> list[str]:
    """Make an edge a cubic Bézier with control points c1 and c2, or straight again (both None)."""
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    rows = _curve_rows(p)
    if c1 is None and c2 is None:
        rows.pop(edge, None)
    else:
        if c1 is None or c2 is None:
            raise EditError("a curve needs both control points, c1 and c2 (or neither, to straighten the edge)")
        if any(int(d[0]) == edge for d in p.darts or ()):
            raise EditError(f"edge {edge} of {panel!r} has a dart; darts go on straight edges")
        rows[edge] = (*_uv(c1, "c1"), *_uv(c2, "c2"))
    _set_curves(p, rows)
    return []


def bend_edge(garment, panel: str, edge: int, amount: float) -> list[str]:
    """Bow an edge outward (positive) or inward (negative) by ``amount`` metres at its middle: a quick curve."""
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    n = len(p.outline)
    a, b = np.asarray(p.outline[edge], float), np.asarray(p.outline[(edge + 1) % n], float)
    t = b - a
    L = float(np.linalg.norm(t))
    if L <= 0:
        raise EditError("the edge has no length")
    sign = 1.0 if PT.polygon_area(p.outline) > 0 else -1.0
    out = -sign * np.array([-t[1], t[0]]) / L  # away from the panel's inside
    k = float(amount) * 4.0 / 3.0  # a cubic's middle sits 3/4 of the way to its handles' offset
    return set_curve(garment, panel, edge, tuple(a + t / 3 + out * k), tuple(a + 2 * t / 3 + out * k))


# -- inside the panel ------------------------------------------------------------------
def add_dart(garment, panel: str, edge: int, at: float, width: float, depth: float) -> list[str]:
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    if edge in _curve_rows(p):
        raise EditError(f"edge {edge} of {panel!r} is curved; darts go on straight edges")
    p.darts = [*(p.darts or ()), (edge, float(at), float(width), float(depth))]
    return []


def add_hole(garment, panel: str, at, size: float) -> list[str]:
    p = garment.panels[panel_index(garment, panel)]
    u, v = _uv(at, "at")
    p.holes = [*(p.holes or ()), (u, v, float(size))]
    return []


def add_fold(garment, panel: str, start, end, angle: float = 180.0) -> list[str]:
    """An internal line the mesh follows, resting folded by ``angle`` degrees (0: a plain internal line)."""
    p = garment.panels[panel_index(garment, panel)]
    p.folds = [*(p.folds or ()), (*_uv(start, "start"), *_uv(end, "end"), float(angle))]
    return []


def add_notch(garment, panel: str, edge: int, at: float) -> list[str]:
    """A notch: a mark on an edge to line seams up by (it does not change the cloth)."""
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    if not 0.0 <= float(at) <= 1.0:
        raise EditError("at is a share of the edge, 0 to 1")
    p.notches = [*(p.notches or ()), (edge, float(at))]
    return []


ITEMS = ("darts", "holes", "folds", "notches", "inner_darts")


def remove_item(garment, panel: str, what: str, index: int) -> list[str]:
    if what not in ITEMS:
        raise EditError(f"what is one of {list(ITEMS)}")
    p = garment.panels[panel_index(garment, panel)]
    rows = list(getattr(p, what, None) or ())
    if not isinstance(index, int) or not 0 <= index < len(rows):
        raise EditError(f"panel {panel!r} has {len(rows)} {what}; there is no number {index!r}")
    del rows[index]
    setattr(p, what, rows or None)
    return []


# -- panels ----------------------------------------------------------------------------
def shape_outline(shape: str, size, sides: int = 6) -> tuple[list[tuple[float, float]], list | None]:
    """A new panel's outline (centred on 0, 0) and its curves: rectangle, ellipse (four Bézier edges), polygon."""
    w, h = _uv(size, "size")
    if w <= 0 or h <= 0:
        raise EditError("size must be positive")
    if shape == "rectangle":
        return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], None
    if shape == "ellipse":
        k = 0.5522847498  # four cubics make a near-perfect circle with handles this far along each tangent
        rx, ry = w / 2, h / 2
        pts = [(rx, 0.0), (0.0, ry), (-rx, 0.0), (0.0, -ry)]
        curves = [(0, rx, k * ry, k * rx, ry), (1, -k * rx, ry, -rx, k * ry),
                  (2, -rx, -k * ry, -k * rx, -ry), (3, k * rx, -ry, rx, -k * ry)]  # fmt: skip
        return pts, curves
    if shape == "polygon":
        if not isinstance(sides, int) or not 3 <= sides <= 64:
            raise EditError("a polygon has 3 to 64 sides")
        return [(w / 2 * math.cos(2 * math.pi * i / sides - math.pi / 2),
                 h / 2 * math.sin(2 * math.pi * i / sides - math.pi / 2)) for i in range(sides)], None  # fmt: skip
    raise EditError("shape is rectangle, ellipse or polygon (or give the outline)")


def rename_panel(garment, panel: str, new: str, attachments=(), snaps=()) -> list[str]:
    p = garment.panels[panel_index(garment, panel)]
    if not new or ":" in new or new in [q.name for q in garment.panels]:
        raise EditError(f"{new!r} cannot name a panel: it is empty, has a ':' or is taken")
    p.name = new
    for s in garment.seams:
        s.a = new if s.a == panel else s.a
        s.b = new if s.b == panel else s.b

    def fix(w: str) -> str:
        head, sep, rest = w.partition(":")
        return f"{new}{sep}{rest}" if head == panel and sep else w

    for a in attachments:
        if a.object == garment.name:
            a.where = fix(a.where)
    for t in garment.tacks:
        t.a, t.b = fix(t.a), fix(t.b)
    for sn in snaps:
        if sn.a == garment.name:
            sn.a_where = fix(sn.a_where)
        if sn.b == garment.name:
            sn.b_where = fix(sn.b_where)
    for q in garment.panels:
        if getattr(q, "mirror", "") == panel:
            q.mirror = new
    return []


def remove_panel(garment, panel: str, attachments, snaps) -> list[str]:
    i = panel_index(garment, panel)
    if len(garment.panels) == 1:
        raise EditError("a garment needs at least one panel; delete the garment instead")
    warns = []
    n_seams = len(garment.seams)
    garment.seams = [s for s in garment.seams if panel not in (s.a, s.b)]
    if len(garment.seams) != n_seams:
        warns.append(f"removed {n_seams - len(garment.seams)} seam(s) of {panel!r}")

    def on(w: str) -> bool:
        return w.partition(":")[0] == panel

    garment.tacks = [t for t in garment.tacks if not (on(t.a) or on(t.b))]
    attachments[:] = [a for a in attachments if not (a.object == garment.name and on(a.where))]
    snaps[:] = [sn for sn in snaps if not ((sn.a == garment.name and on(sn.a_where))
                                           or (sn.b == garment.name and on(sn.b_where)))]  # fmt: skip
    del garment.panels[i]
    for q in garment.panels:
        if getattr(q, "mirror", "") == panel:
            q.mirror = ""
    return warns


# -- seams -----------------------------------------------------------------------------
def add_seam(garment, a: str, a_edge: int, b: str, b_edge: int, reverse: bool = True, stiffness=None) -> list[str]:
    from ..scene.scene import Seam

    pa, pb = garment.panels[panel_index(garment, a)], garment.panels[panel_index(garment, b)]
    _check_edge(pa, a_edge)
    _check_edge(pb, b_edge)
    if (a, a_edge) == (b, b_edge):
        raise EditError("a seam cannot sew an edge to itself")
    for s in garment.seams:
        if {(s.a, s.a_edge), (s.b, s.b_edge)} == {(a, a_edge), (b, b_edge)}:
            raise EditError(f"{a}:{a_edge} and {b}:{b_edge} are already sewn together")
    kw = {} if stiffness is None else {"stiffness": float(stiffness)}
    garment.seams.append(Seam(a, int(a_edge), b, int(b_edge), bool(reverse), **kw))
    la, lb = edge_lengths(pa)[a_edge], edge_lengths(pb)[b_edge]
    if min(la, lb) > 0 and max(la, lb) / min(la, lb) > 1.05:
        return [f"the edges differ in length ({la * 100:.1f} cm and {lb * 100:.1f} cm): the longer one gathers"]
    return []


def seam_report(garment) -> list[dict]:
    """Each seam with its two edge lengths and a check: matched, gathered, or twisted (crossed)."""
    out = []
    for i, s in enumerate(garment.seams):
        try:
            pa, pb = garment.panels[panel_index(garment, s.a)], garment.panels[panel_index(garment, s.b)]
            la, lb = edge_lengths(pa)[s.a_edge], edge_lengths(pb)[s.b_edge]
        except (EditError, IndexError):
            out.append({"index": i, "a": s.a, "a_edge": s.a_edge, "b": s.b, "b_edge": s.b_edge, "status": "broken"})
            continue
        ratio = max(la, lb) / max(min(la, lb), 1e-9)
        status = "matched" if ratio <= 1.05 else "gathered"
        # two panels facing each other (same winding) sew start to end: reverse. Same-panel or mirrored
        # (opposite winding) pairs sew start to start. The other choice twists the seam.
        same_winding = (PT.polygon_area(pa.outline) > 0) == (PT.polygon_area(pb.outline) > 0)
        if s.reverse != same_winding:
            status = "twisted?"
        out.append({"index": i, "a": s.a, "a_edge": s.a_edge, "b": s.b, "b_edge": s.b_edge, "reverse": s.reverse,
                    "a_length": round(la, 5), "b_length": round(lb, 5), "status": status})  # fmt: skip
    return out


# -- whole-panel transforms ------------------------------------------------------------
def transform_panel(garment, panel: str, matrix, about=(0.0, 0.0)) -> list[str]:
    """Apply a 2x2 matrix to everything drawn in the panel (outline, handles, holes, folds, inner darts)
    about a point. A mirror (negative determinant) reverses the outline's order to keep its winding."""
    p = garment.panels[panel_index(garment, panel)]
    M = np.asarray(matrix, float).reshape(2, 2)
    c = np.asarray(_uv(about, "about"))

    def tr(u, v):
        q = M @ (np.array([u, v]) - c) + c
        return float(q[0]), float(q[1])

    rows = _curve_rows(p)
    p.outline = [tr(*q) for q in p.outline]
    rows = {e: (*tr(c1u, c1v), *tr(c2u, c2v)) for e, (c1u, c1v, c2u, c2v) in rows.items()}
    if p.holes:
        p.holes = [(*tr(u, v), d) for u, v, d in p.holes]
    if p.folds:
        p.folds = [(*tr(u0, v0), *tr(u1, v1), a) for u0, v0, u1, v1, a in p.folds]
    if getattr(p, "inner_darts", None):
        p.inner_darts = [(*tr(r[0], r[1]), *r[2:]) for r in p.inner_darts]
    _set_curves(p, rows)
    return []
