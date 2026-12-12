# SPDX-License-Identifier: GPL-3.0-or-later
"""The 2D pattern window: a garment's flat panels, drawn and edited the way a pattern maker works.

It draws the garment straight from the scene (panels at their ``layout`` in the window, curved edges,
darts, holes, fold lines, notches, and every seam in its own colour on both of its edges) and turns what
the user does into pattern commands (cloth/commands.py) through ``command``. It never edits the scene
itself, so an agent can do everything this window does, and every edit is one undo step.

Tools (keys in brackets): Select [Q] moves panels, picks edges and seams; Edit Points [W] drags corners and
curve handles, double-click an edge adds a point, Delete removes one; Curve [C] bows an edge by dragging it;
Rectangle [R], Ellipse [E] and Polygon [P] draw new panels; Seam [S] sews two edges (click one, then the other);
Dart [D], Hole [H], Notch [N] and Internal Line [L] add those to a panel. Wheel zooms, middle or right drag pans,
Home frames the pattern.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..cloth import pattern as PT
from ..cloth.edit import layouts
from .cloth_view import fabric_rgb
from .theme import TOKENS

# tool id, icon, label, key, hint
TOOLS = (
    ("select", "restrict_select_off", "Select", "Q", "Select: drag a panel to move it; click an edge or a seam"),
    ("points", "vertexsel", "Edit Points", "W",
     "Edit points: drag corners or curve handles; double-click an edge to add a point; Delete removes one"),
    ("curve", "outliner_data_curve", "Curve", "C", "Curve: drag an edge sideways to bow it; drag it back to straighten"),
    ("rectangle", "mesh_plane", "Rectangle", "R", "Rectangle: drag to draw a new panel"),
    ("ellipse", "mesh_circle", "Ellipse", "E", "Ellipse: drag to draw a round panel"),
    ("polygon", "greasepencil", "Polygon", "P", "Polygon: click the corners; double-click or Enter to close"),
    ("seam", "snap_edge", "Seam", "S", "Seam: click an edge, then the edge to sew it to"),
    ("dart", "sharpcurve", "Dart", "D", "Dart: click a straight edge where the dart goes"),
    ("hole", "mod_mask", "Hole", "H", "Hole: click inside a panel"),
    ("notch", "snap_midpoint", "Notch", "N", "Notch: click an edge to mark it"),
    ("line", "mod_simpledeform", "Internal Line", "L", "Internal line: drag across a panel (a fold line)"),
)  # fmt: skip
TOOL_IDS = tuple(t[0] for t in TOOLS)

# seam colours: distinct hues that read on the dark window and on every fabric fill
SEAM_COLOURS = ("#ffb347", "#5fd4b4", "#f59ac8", "#7fb2ff", "#c9e265", "#ff7f6e", "#b78cff", "#4cd2e6",
                "#ffd94d", "#9be3a7", "#ff9fd0", "#9fb4ff")  # fmt: skip
PICK_PX = 7.0  # how close the cursor must be to an edge or point to pick it


def fabric_colour(material: str) -> QColor:
    """A steady, muted fill colour per fabric, so panels of one fabric match at a glance."""
    return QColor.fromRgbF(*fabric_rgb(material))


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Distance from p to segment ab, and the share along it of the nearest point."""
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-30), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab))), t


class PatternEditor(QWidget):
    command = Signal(str, dict)  # a pattern command and its arguments, for the window to send
    panelSelected = Signal(str, str)  # garment, panel ("" for none)
    message = Signal(str)  # a short notice for the status bar
    toolChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(240, 200)
        self.scene = None
        self.garment: str | None = None
        self.tool = "select"
        self.scale = 600.0  # pixels per metre
        self.origin = QPointF(60.0, 400.0)  # screen position of pattern (0, 0)
        self.selected_panel: str | None = None
        self.selected_points: list[int] = []
        self.selected_edge: tuple[str, int] | None = None
        self.selected_seam: int | None = None
        self.hover: dict | None = None
        self.show_edge_numbers = True
        self._drag: dict | None = None
        self._pan: QPointF | None = None
        self._poly: list[tuple[float, float]] = []
        self._seam_first: tuple[str, int] | None = None
        self._framed = False
        self._layouts: dict[str, tuple[float, float]] = {}
        self.auto_frame = True  # keep the pattern framed as the window resizes, until the user zooms or pans

    # -- data ------------------------------------------------------------------------------
    def set_scene(self, scene) -> None:
        self.scene = scene
        names = self.garment_names()
        if self.garment not in names:
            self.garment = names[0] if names else None
            self._framed = False
            self.selected_panel = None
        g = self.current()
        self._layouts = layouts(g) if g is not None else {}
        if g is not None and self.selected_panel not in [p.name for p in g.panels]:
            self.selected_panel = None
            self.selected_points = []
        if g is not None and self.selected_seam is not None and self.selected_seam >= len(g.seams):
            self.selected_seam = None
        if not self._framed and g is not None and self.width() > 50:
            self.frame_all()
        self.update()

    def garment_names(self) -> list[str]:
        return [g.name for g in self.scene.garments] if self.scene is not None else []

    def set_garment(self, name: str) -> None:
        if name in self.garment_names() and name != self.garment:
            self.garment = name
            self.selected_panel = None
            self.selected_points = []
            self.selected_seam = None
            g = self.current()
            self._layouts = layouts(g) if g is not None else {}
            self.frame_all()

    def current(self):
        if self.scene is None or self.garment is None:
            return None
        for g in self.scene.garments:
            if g.name == self.garment:
                return g
        return None

    def set_tool(self, tool: str) -> None:
        if tool not in TOOL_IDS:
            return
        self.tool = tool
        self._poly = []
        self._seam_first = None
        self._drag = None
        self.setCursor(Qt.ArrowCursor if tool in ("select", "points", "curve") else Qt.CrossCursor)
        self.toolChanged.emit(tool)
        self.message.emit(next(t[4] for t in TOOLS if t[0] == tool))
        self.update()

    def _send(self, command: str, /, **args) -> None:
        self.command.emit(command, args)

    # -- geometry ----------------------------------------------------------------------------
    def to_screen(self, u: float, v: float) -> QPointF:
        return QPointF(self.origin.x() + u * self.scale, self.origin.y() - v * self.scale)

    def to_pattern(self, pos: QPointF) -> np.ndarray:
        return np.array([(pos.x() - self.origin.x()) / self.scale, (self.origin.y() - pos.y()) / self.scale])

    def _offset(self, p) -> np.ndarray:
        """Where the panel's (0, 0) sits in the window, with any drag in progress."""
        off = np.asarray(self._layouts.get(p.name, (0.0, 0.0)), float)
        d = self._drag
        if d and d["kind"] == "panel" and d["panel"] == p.name:
            off = off + d["delta"]
        return off

    def _outline(self, p) -> np.ndarray:
        """The panel's corners in window coordinates (with a point drag previewed)."""
        pts = np.asarray(p.outline, float).copy()
        d = self._drag
        if d and d["kind"] == "points" and d["panel"] == p.name:
            pts[d["points"]] += d["delta"]
        return pts + self._offset(p)

    def _curves(self, p) -> dict[int, np.ndarray]:
        """Edge -> its two control points in window coordinates (with drags previewed)."""
        off = self._offset(p)
        rows = {int(r[0]): np.array(r[1:5], float).reshape(2, 2) + off for r in p.curves or ()}
        d = self._drag
        if d and d["panel"] == p.name:
            n = len(p.outline)
            if d["kind"] == "points":
                for e in list(rows):
                    if e in d["points"]:
                        rows[e][0] += d["delta"]
                    if (e + 1) % n in d["points"]:
                        rows[e][1] += d["delta"]
            elif d["kind"] == "handle":
                rows[d["edge"]][d["which"]] = d["start_ctrl"] + d["delta"]
            elif d["kind"] == "bend" and d.get("ctrl") is not None:
                rows[d["edge"]] = d["ctrl"]
        return rows

    def _edge_poly(self, p, e: int, pts=None, curves=None) -> np.ndarray:
        pts = self._outline(p) if pts is None else pts
        curves = self._curves(p) if curves is None else curves
        a, b = pts[e], pts[(e + 1) % len(pts)]
        if e in curves:
            c = curves[e]
            return PT._bezier(a, c[0], c[1], b, np.linspace(0.0, 1.0, 33))
        return np.array([a, b])

    def _panel_poly(self, p) -> np.ndarray:
        pts, curves = self._outline(p), self._curves(p)
        return np.concatenate([self._edge_poly(p, e, pts, curves)[:-1] for e in range(len(pts))])

    def _qpoly(self, arr) -> QPolygonF:
        return QPolygonF([self.to_screen(float(u), float(v)) for u, v in arr])

    def frame_all(self) -> None:
        g = self.current()
        if g is None or not g.panels:
            self.update()
            return
        allp = np.concatenate([self._panel_poly(p) for p in g.panels])
        lo, hi = allp.min(0), allp.max(0)
        w, h = max(self.width(), 100), max(self.height(), 100)
        span = np.maximum(hi - lo, 0.05)
        self.scale = float(min((w - 80) / span[0], (h - 90) / span[1]))
        c = (lo + hi) / 2
        self.origin = QPointF(w / 2 - c[0] * self.scale, h / 2 + 12 + c[1] * self.scale)
        self._framed = True
        self.update()

    # -- picking -----------------------------------------------------------------------------
    def pick(self, pos: QPointF) -> dict | None:
        """What is under the cursor: a curve handle, a corner, a seam, an edge or a panel (in that order)."""
        g = self.current()
        if g is None:
            return None
        q = self.to_pattern(pos)
        tol = PICK_PX / self.scale
        if self.tool in ("points", "curve"):
            for p in reversed(g.panels):
                for e, c in self._curves(p).items():
                    for which in (0, 1):
                        if np.linalg.norm(c[which] - q) < tol:
                            return {"kind": "handle", "panel": p.name, "edge": e, "which": which}
        if self.tool == "points":
            for p in reversed(g.panels):
                pts = self._outline(p)
                d = np.linalg.norm(pts - q, axis=1)
                i = int(np.argmin(d))
                if d[i] < tol:
                    return {"kind": "point", "panel": p.name, "point": i}
        best = None
        for p in reversed(g.panels):
            pts, curves = self._outline(p), self._curves(p)
            for e in range(len(pts)):
                poly = self._edge_poly(p, e, pts, curves)
                seg_len = np.linalg.norm(np.diff(poly, axis=0), axis=1)
                total = float(seg_len.sum()) or 1e-12
                walked = 0.0
                for k in range(len(poly) - 1):
                    dist, t = _seg_dist(q, poly[k], poly[k + 1])
                    if dist < tol and (best is None or dist < best[0]):
                        best = (dist, {"kind": "edge", "panel": p.name, "edge": e,
                                       "at": (walked + t * seg_len[k]) / total})  # fmt: skip
                    walked += seg_len[k]
        if best is not None:
            hit = best[1]
            for i, s in enumerate(g.seams):
                if (s.a, s.a_edge) == (hit["panel"], hit["edge"]) or (s.b, s.b_edge) == (hit["panel"], hit["edge"]):
                    hit["seam"] = i
                    break
            return hit
        for p in reversed(g.panels):
            if PT._inside(q[None], self._panel_poly(p))[0]:
                return {"kind": "panel", "panel": p.name}
        return None

    # -- mouse -------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        self.setFocus()
        if e.button() in (Qt.MiddleButton, Qt.RightButton):
            if e.button() == Qt.RightButton and self.tool == "polygon" and self._poly:
                self._poly.pop()
                self.update()
                return
            self._pan = e.position()
            self.auto_frame = False
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() != Qt.LeftButton:
            return
        pos = e.position()
        q = self.to_pattern(pos)
        hit = self.pick(pos)
        g = self.current()
        t = self.tool
        if t in ("rectangle", "ellipse", "line"):
            if t == "line" and (hit is None or "panel" not in hit):
                self.message.emit("Internal line: start inside a panel")
                return
            self._drag = {"kind": "draw", "start": q, "end": q, "panel": (hit or {}).get("panel")}
            return
        if t == "polygon":
            self._poly.append((float(q[0]), float(q[1])))
            self.update()
            return
        if g is None:
            self.message.emit("No garment yet: draw a panel with Rectangle, Ellipse or Polygon to start one")
            return
        if t == "select":
            self._select(hit, e.modifiers())
            if hit and hit["kind"] in ("panel", "edge"):
                self._drag = {"kind": "panel", "panel": hit["panel"], "start": q, "delta": np.zeros(2), "moved": False}
        elif t == "points":
            if hit and hit["kind"] == "point":
                if e.modifiers() & Qt.ShiftModifier and hit["panel"] == self.selected_panel:
                    pts = set(self.selected_points) ^ {hit["point"]}
                    self.selected_points = sorted(pts)
                elif hit["point"] not in self.selected_points or hit["panel"] != self.selected_panel:
                    self.selected_points = [hit["point"]]
                self._set_panel(hit["panel"])
                if self.selected_points:
                    self._drag = {"kind": "points", "panel": hit["panel"], "points": list(self.selected_points),
                                  "start": q, "delta": np.zeros(2), "moved": False}  # fmt: skip
            elif hit and hit["kind"] == "handle":
                p = self._panel(hit["panel"])
                start = np.array([r[1:5] for r in p.curves if int(r[0]) == hit["edge"]][0], float).reshape(2, 2)
                self._drag = {**hit, "start": q, "delta": np.zeros(2), "start_ctrl": start[hit["which"]].copy(),
                              "ctrls": start, "moved": False}  # fmt: skip
            else:
                self._select(hit, e.modifiers())
                self.selected_points = []
        elif t == "curve":
            if hit and hit["kind"] == "handle":
                p = self._panel(hit["panel"])
                start = np.array([r[1:5] for r in p.curves if int(r[0]) == hit["edge"]][0], float).reshape(2, 2)
                self._drag = {**hit, "start": q, "delta": np.zeros(2), "start_ctrl": start[hit["which"]].copy(),
                              "ctrls": start, "moved": False}  # fmt: skip
            elif hit and hit["kind"] == "edge":
                self._drag = {"kind": "bend", "panel": hit["panel"], "edge": hit["edge"], "start": q,
                              "delta": np.zeros(2), "amount": 0.0, "ctrl": None, "moved": False}  # fmt: skip
        elif t == "seam":
            if not hit or hit["kind"] != "edge":
                self.message.emit("Seam: click on an edge")
                return
            if self._seam_first is None:
                self._seam_first = (hit["panel"], hit["edge"])
                self.message.emit(f"Seam: now click the edge to sew {hit['panel']}:{hit['edge']} to")
            else:
                a, b = self._seam_first, (hit["panel"], hit["edge"])
                self._seam_first = None
                if a == b:
                    self.message.emit("Seam: pick a different edge")
                else:
                    pa, pb = self._panel(a[0]), self._panel(b[0])
                    same = (PT.polygon_area(pa.outline) > 0) == (PT.polygon_area(pb.outline) > 0)
                    self._send("add_seam", garment=g.name, a=a[0], a_edge=a[1], b=b[0], b_edge=b[1], reverse=same)
        elif t == "dart":
            if hit and hit["kind"] == "edge":
                p = self._panel(hit["panel"])
                L = PT.edge_lengths(p.outline, p.curves)[hit["edge"]]
                span = np.ptp(np.asarray(p.outline, float), axis=0)
                width = float(min(0.03, 0.25 * L))
                depth = float(min(0.1, 0.35 * float(min(span))))
                self._send("add_dart", garment=g.name, panel=p.name, edge=hit["edge"], at=round(hit["at"], 4),
                           width=round(width, 4), depth=round(depth, 4))  # fmt: skip
            else:
                self.message.emit("Dart: click on a straight edge")
        elif t == "hole":
            if hit and "panel" in hit:
                p = self._panel(hit["panel"])
                uv = q - np.asarray(self._layouts[p.name], float)
                self._send("add_hole", garment=g.name, panel=p.name, at=[round(float(x), 4) for x in uv], size=0.01)
        elif t == "notch":
            if hit and hit["kind"] == "edge":
                self._send("add_notch", garment=g.name, panel=hit["panel"], edge=hit["edge"], at=round(hit["at"], 4))
        self.update()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._pan is not None:
            self.origin += pos - self._pan
            self._pan = pos
            self.update()
            return
        q = self.to_pattern(pos)
        d = self._drag
        if d is None:
            hover = self.pick(pos)
            if hover != self.hover:
                self.hover = hover
                self.update()
            if self.tool == "polygon" and self._poly:
                self.update()
            self._cursor = q
            return
        if d["kind"] == "draw":
            d["end"] = q
        else:
            d["delta"] = q - d["start"]
            d["moved"] = d["moved"] or float(np.linalg.norm(d["delta"])) * self.scale > 2.0
            if d["kind"] == "bend":
                self._preview_bend(d, q)
        self.update()

    def _preview_bend(self, d, q) -> None:
        p = self._panel(d["panel"])
        n = len(p.outline)
        off = np.asarray(self._layouts[p.name], float)
        a = np.asarray(p.outline[d["edge"]], float) + off
        b = np.asarray(p.outline[(d["edge"] + 1) % n], float) + off
        t = b - a
        L = float(np.linalg.norm(t)) or 1e-12
        sign = 1.0 if PT.polygon_area(p.outline) > 0 else -1.0
        out = -sign * np.array([-t[1], t[0]]) / L
        amount = float(np.dot(q - (a + b) / 2, out))
        d["amount"] = amount if abs(amount) * self.scale > 3.0 else 0.0
        k = d["amount"] * 4.0 / 3.0
        d["ctrl"] = np.array([a + t / 3 + out * k, a + 2 * t / 3 + out * k]) if d["amount"] else None

    def mouseReleaseEvent(self, e):
        if self._pan is not None:
            self._pan = None
            self.set_tool(self.tool)  # restores the tool's cursor
            return
        d, self._drag = self._drag, None
        g = self.current()
        if d is None:
            return
        r4 = lambda arr: [round(float(x), 5) for x in arr]
        if d["kind"] == "draw":
            self._finish_draw(d)
        elif g is None or not d.get("moved"):
            pass
        elif d["kind"] == "panel":
            p = self._panel(d["panel"])
            self._send("set_panel", garment=g.name, panel=p.name, layout=r4(np.asarray(self._layouts[p.name]) + d["delta"]))
        elif d["kind"] == "points":
            self._send("move_pattern_points", garment=g.name, panel=d["panel"], points=d["points"], offset=r4(d["delta"]))
        elif d["kind"] == "handle":
            c = d["ctrls"].copy()
            c[d["which"]] = d["start_ctrl"] + d["delta"]
            self._send("set_edge_curve", garment=g.name, panel=d["panel"], edge=d["edge"], c1=r4(c[0]), c2=r4(c[1]))
        elif d["kind"] == "bend":
            if d["amount"]:
                self._send("bend_edge", garment=g.name, panel=d["panel"], edge=d["edge"], amount=round(d["amount"], 5))
            else:
                self._send("set_edge_curve", garment=g.name, panel=d["panel"], edge=d["edge"])
        self.update()

    def mouseDoubleClickEvent(self, e):
        g = self.current()
        if self.tool == "polygon":
            self._close_polygon()
            return
        hit = self.pick(e.position())
        if g is not None and self.tool == "points" and hit and hit["kind"] == "edge" and 0.02 < hit["at"] < 0.98:
            self._send("insert_pattern_point", garment=g.name, panel=hit["panel"], edge=hit["edge"],
                       at=round(hit["at"], 4))  # fmt: skip

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.auto_frame:
            self.frame_all()

    def wheelEvent(self, e):
        self.auto_frame = False
        f = 1.15 ** (e.angleDelta().y() / 120.0)
        pos = e.position()
        before = self.to_pattern(pos)
        self.scale = float(np.clip(self.scale * f, 20.0, 20000.0))
        after = self.to_pattern(pos)
        self.origin += QPointF((after[0] - before[0]) * self.scale, -(after[1] - before[1]) * self.scale)
        self.update()

    def event(self, e):
        # keys this window uses win over the main window's shortcuts while it has focus (W, X, Delete, F...)
        if e.type() == QEvent.ShortcutOverride and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            if e.text().upper() in {t[3] for t in TOOLS} or e.key() in (
                    Qt.Key_Delete, Qt.Key_Backspace, Qt.Key_X, Qt.Key_F, Qt.Key_Home, Qt.Key_Escape,
                    Qt.Key_Return, Qt.Key_Enter):  # fmt: skip
                e.accept()
                return True
        return super().event(e)

    def keyPressEvent(self, e):
        k = e.key()
        g = self.current()
        for tid, _icon, _label, key, _hint in TOOLS:
            if e.text().upper() == key and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
                self.set_tool(tid)
                return
        if k == Qt.Key_Home:
            self.auto_frame = True
            self.frame_all()
        elif k in (Qt.Key_Return, Qt.Key_Enter) and self.tool == "polygon":
            self._close_polygon()
        elif k == Qt.Key_Escape:
            self._poly = []
            self._seam_first = None
            self._drag = None
            self.update()
        elif k in (Qt.Key_Delete, Qt.Key_Backspace, Qt.Key_X) and g is not None:
            self.delete_selected()
        elif k == Qt.Key_F and g is not None and self.selected_seam is not None:
            self._send("flip_seam", garment=g.name, index=self.selected_seam)
        else:
            super().keyPressEvent(e)

    def delete_selected(self) -> None:
        g = self.current()
        if g is None:
            return
        if self.tool == "points" and self.selected_panel and len(self.selected_points) == 1:
            self._send("delete_pattern_point", garment=g.name, panel=self.selected_panel, point=self.selected_points[0])
            self.selected_points = []
        elif self.selected_seam is not None:
            self._send("remove_seam", garment=g.name, index=self.selected_seam)
            self.selected_seam = None
        elif self.selected_panel:
            self._send("remove_panel", garment=g.name, panel=self.selected_panel)

    # -- helpers -----------------------------------------------------------------------------
    def _panel(self, name: str):
        g = self.current()
        return next(p for p in g.panels if p.name == name)

    def _set_panel(self, name: str | None) -> None:
        if name != self.selected_panel:
            self.selected_panel = name
            self.panelSelected.emit(self.garment or "", name or "")

    def _select(self, hit, modifiers=None) -> None:
        self.selected_edge = None
        self.selected_seam = None
        if hit is None:
            self._set_panel(None)
            return
        self._set_panel(hit.get("panel"))
        if hit["kind"] == "edge":
            self.selected_edge = (hit["panel"], hit["edge"])
            if "seam" in hit:
                self.selected_seam = hit["seam"]
            p = self._panel(hit["panel"])
            L = PT.edge_lengths(p.outline, p.curves)[hit["edge"]]
            extra = f", sewn by seam {hit['seam']} (Delete removes it, F flips it)" if "seam" in hit else ""
            self.message.emit(f"{hit['panel']} edge {hit['edge']}: {L * 100:.1f} cm{extra}")

    def _new_panel_name(self, base: str) -> str:
        g = self.current()
        names = {p.name for p in g.panels} if g is not None else set()
        i = 1
        while f"{base}{i}" in names:
            i += 1
        return f"{base}{i}"

    def _new_garment(self, panel: dict) -> None:
        names = set(self.scene.object_names()) if self.scene is not None else set()
        i = 1
        while f"garment{i}" in names:
            i += 1
        self.garment = f"garment{i}"
        self._framed = True
        self.command.emit("create_object", {"kind": "garment", "name": self.garment, "panels": [panel]})

    def _add_panel(self, **args) -> None:
        g = self.current()
        if g is None:
            from ..cloth.edit import shape_outline

            pts, curves = (args["outline"], None) if "outline" in args else shape_outline(args["shape"], args["size"])
            self._new_garment({"name": "panel1", "outline": [list(q) for q in pts], "layout": args["layout"],
                               "position": [0.0, 0.0, 1.0], "rotation": [90.0, 0.0, 0.0], "curves": curves})  # fmt: skip
            return
        self._send("add_panel", garment=g.name, name=self._new_panel_name("panel"), **args)

    def _finish_draw(self, d) -> None:
        a, b = d["start"], d["end"]
        size = np.abs(b - a)
        if self.tool == "line":
            if float(np.linalg.norm(b - a)) * self.scale < 6:
                return
            g = self.current()
            p = self._panel(d["panel"])
            off = np.asarray(self._layouts[p.name], float)
            self._send("add_fold", garment=g.name, panel=p.name, start=[round(float(x), 5) for x in a - off],
                       end=[round(float(x), 5) for x in b - off], angle=0.0)  # fmt: skip
            return
        if min(size) * self.scale < 6:
            self.message.emit("Drag to draw a panel")
            return
        centre = (a + b) / 2
        self._add_panel(shape=self.tool, size=[round(float(x), 4) for x in size],
                        layout=[round(float(x), 4) for x in centre])  # fmt: skip

    def _close_polygon(self) -> None:
        pts = np.array(self._poly, float)
        self._poly = []
        if len(pts) >= 2 and np.linalg.norm(pts[-1] - pts[-2]) * self.scale < 4:
            pts = pts[:-1]  # the double-click's second press lands on the last corner
        if len(pts) < 3 or abs(PT.polygon_area(pts)) < 1e-6:
            self.message.emit("A polygon panel needs at least three corners")
            self.update()
            return
        centre = pts.mean(0)
        outline = [[round(float(x), 5) for x in q] for q in pts - centre]
        self._add_panel(outline=outline, layout=[round(float(x), 5) for x in centre])
        self.update()

    # -- drawing -----------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(TOKENS["node.back"]))
        self._draw_grid(p)
        g = self.current()
        if g is None:
            p.setPen(QColor(TOKENS["text.faint"]))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "No garment in the scene.\nDraw a panel with Rectangle (R), Ellipse (E) or Polygon (P) to start one,\n"
                       "or load the Cloth Gate preset.")
        else:
            for panel in g.panels:
                self._draw_panel(p, g, panel)
            self._draw_seams(p, g)
            if self.tool in ("points", "curve"):
                for panel in g.panels:
                    self._draw_handles(p, panel)
        self._draw_tool_preview(p)
        self._draw_scale_bar(p)
        p.end()

    def _draw_grid(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        lo, hi = self.to_pattern(QPointF(0, h)), self.to_pattern(QPointF(w, 0))
        for step, colour in ((0.01, "node.grid"), (0.1, "vp.grid")):
            if step * self.scale < 6:
                continue
            p.setPen(QPen(QColor(TOKENS[colour]), 1))
            for u in np.arange(math.floor(lo[0] / step) * step, hi[0], step):
                x = self.to_screen(u, 0).x()
                p.drawLine(QPointF(x, 0), QPointF(x, h))
            for v in np.arange(math.floor(lo[1] / step) * step, hi[1], step):
                y = self.to_screen(0, v).y()
                p.drawLine(QPointF(0, y), QPointF(w, y))

    def _draw_panel(self, p: QPainter, g, panel) -> None:
        poly = self._panel_poly(panel)
        sel = panel.name == self.selected_panel
        hov = self.hover is not None and self.hover.get("panel") == panel.name
        fill = fabric_colour(panel.material)
        if sel:
            fill = fill.lighter(125)
        path = QPainterPath()
        path.addPolygon(self._qpoly(poly))
        path.closeSubpath()
        off = self._offset(panel)
        for u, v, d in panel.holes or ():
            path.addRect(QRectF(self.to_screen(u + off[0] - d / 2, v + off[1] + d / 2), self.to_screen(u + off[0] + d / 2, v + off[1] - d / 2)))
        path.setFillRule(Qt.OddEvenFill)
        p.setBrush(fill)
        p.setPen(QPen(QColor(TOKENS["active"] if sel else ("#ffffff" if hov else "#d8d8d8")), 2.0 if sel else 1.2))
        p.drawPath(path)
        pts, curves = self._outline(panel), self._curves(panel)
        n = len(pts)
        # darts: the two legs from the edge in to the tip
        sign = 1.0 if PT.polygon_area(panel.outline) > 0 else -1.0
        p.setBrush(Qt.NoBrush)
        for e, at, width, depth in panel.darts or ():
            e = int(e)
            if e >= n:
                continue
            a, b = pts[e], pts[(e + 1) % n]
            t = b - a
            L = float(np.linalg.norm(t)) or 1e-12
            t /= L
            inward = sign * np.array([-t[1], t[0]])
            mid = a + t * at * L
            l0, l1, tip = mid - t * width / 2, mid + t * width / 2, mid + inward * depth
            p.setPen(QPen(QColor(TOKENS["node.back"]), 3.0))
            p.drawLine(self.to_screen(*l0), self.to_screen(*l1))
            p.setPen(QPen(QColor("#ffffff"), 1.2))
            p.drawPolyline(self._qpoly([l0, tip, l1]))
        # fold and internal lines
        for u0, v0, u1, v1, ang in panel.folds or ():
            p.setPen(QPen(QColor("#e8e8e8"), 1.0, Qt.DashLine))
            p.drawLine(self.to_screen(u0 + off[0], v0 + off[1]), self.to_screen(u1 + off[0], v1 + off[1]))
        for r in getattr(panel, "inner_darts", None) or ():
            u, v, w, ln = (float(x) for x in r[:4])
            c = off + (u, v)
            p.setPen(QPen(QColor("#ffffff"), 1.0))
            p.drawPolygon(self._qpoly([c + (0, ln / 2), c + (w / 2, 0), c - (0, ln / 2), c - (w / 2, 0)]))
        # notches: a short tick into the panel
        for e, at in panel.notches or ():
            e = int(e)
            if e >= n:
                continue
            ep = self._edge_poly(panel, e, pts, curves)
            seg = np.linalg.norm(np.diff(ep, axis=0), axis=1)
            arc = np.concatenate([[0], np.cumsum(seg)])
            s = at * arc[-1]
            k = int(np.clip(np.searchsorted(arc, s) - 1, 0, len(seg) - 1))
            tt = (s - arc[k]) / max(seg[k], 1e-12)
            m = ep[k] + (ep[k + 1] - ep[k]) * tt
            tan = (ep[k + 1] - ep[k]) / max(seg[k], 1e-12)
            inward = sign * np.array([-tan[1], tan[0]])
            p.setPen(QPen(QColor("#ffffff"), 2.0))
            p.drawLine(self.to_screen(*m), self.to_screen(*(m + inward * 10 / self.scale)))
        # hovered or selected edge
        for target, colour, width in ((self.selected_edge, TOKENS["active"], 3.0),
                                      ((self.hover["panel"], self.hover["edge"]) if self.hover and self.hover.get("kind") == "edge"
                                       else None, "#ffffff", 2.4),
                                      (self._seam_first, TOKENS["accent"], 3.6)):  # fmt: skip
            if target and target[0] == panel.name and target[1] < n:
                p.setPen(QPen(QColor(colour), width))
                p.drawPolyline(self._qpoly(self._edge_poly(panel, target[1], pts, curves)))
        # edge numbers and the panel's name
        f = QFont(self.font())
        f.setPointSizeF(8.0)
        p.setFont(f)
        centre = (poly.min(0) + poly.max(0)) / 2  # the box's middle: curved edges' many samples would pull a mean
        if self.show_edge_numbers and self.scale > 120:
            p.setPen(QColor(TOKENS["text.faint"]))
            for e in range(n):
                ep = self._edge_poly(panel, e, pts, curves)
                mid = ep[len(ep) // 2] if len(ep) > 2 else ep.mean(0)
                d = centre - mid
                d = d / (np.linalg.norm(d) or 1.0) * 11 / self.scale
                s = self.to_screen(*(mid + d))
                p.drawText(QRectF(s.x() - 12, s.y() - 7, 24, 14), Qt.AlignCenter, str(e))
        f.setPointSizeF(9.5)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(TOKENS["text.hi"]))
        s = self.to_screen(*centre)
        label = panel.name + ("  ⇋ " + panel.mirror if panel.mirror else "")
        p.drawText(QRectF(s.x() - 90, s.y() - 18, 180, 16), Qt.AlignCenter, label)
        f.setBold(False)
        f.setPointSizeF(8.0)
        p.setFont(f)
        p.setPen(QColor(TOKENS["text.dim"]))
        p.drawText(QRectF(s.x() - 90, s.y() - 1, 180, 14), Qt.AlignCenter, panel.material)

    def _draw_seams(self, p: QPainter, g) -> None:
        from ..cloth.edit import seam_report

        report = {r["index"]: r for r in seam_report(g)}
        names = {q.name: q for q in g.panels}
        for i, s in enumerate(g.seams):
            if s.a not in names or s.b not in names:
                continue
            pa, pb = names[s.a], names[s.b]
            if s.a_edge >= len(pa.outline) or s.b_edge >= len(pb.outline):
                continue
            col = QColor(SEAM_COLOURS[i % len(SEAM_COLOURS)])
            sel = i == self.selected_seam
            ea, eb = self._edge_poly(pa, s.a_edge), self._edge_poly(pb, s.b_edge)
            p.setPen(QPen(col, 5.0 if sel else 3.2, Qt.SolidLine, Qt.RoundCap))
            p.drawPolyline(self._qpoly(ea))
            p.drawPolyline(self._qpoly(eb))
            # where each edge starts: the pairing direction (a's start meets b's end when reversed)
            for poly, start in ((ea, True), (eb, not s.reverse)):
                q = poly[0] if start else poly[-1]
                p.setBrush(col)
                p.drawEllipse(self.to_screen(*q), 3.2, 3.2)
            ma, mb = ea[len(ea) // 2] if len(ea) > 2 else ea.mean(0), eb[len(eb) // 2] if len(eb) > 2 else eb.mean(0)
            twisted = report.get(i, {}).get("status") == "twisted?"
            pen = QPen(QColor(TOKENS["state.error"]) if twisted else col, 1.4 if not sel else 2.2, Qt.DashLine)
            p.setPen(pen)
            p.drawLine(self.to_screen(*ma), self.to_screen(*mb))
            m = (ma + mb) / 2
            sm = self.to_screen(*m)
            p.setPen(QColor(TOKENS["text.hi"]))
            p.setBrush(QColor(0, 0, 0, 150))
            r = QRectF(sm.x() - 9, sm.y() - 8, 18, 16)
            p.drawRoundedRect(r, 4, 4)
            p.drawText(r, Qt.AlignCenter, str(i))

    def _draw_handles(self, p: QPainter, panel) -> None:
        pts = self._outline(panel)
        curves = self._curves(panel)
        n = len(pts)
        p.setPen(QPen(QColor(TOKENS["text.faint"]), 1.0))
        for e, c in curves.items():
            a, b = pts[e], pts[(e + 1) % n]
            p.drawLine(self.to_screen(*a), self.to_screen(*c[0]))
            p.drawLine(self.to_screen(*b), self.to_screen(*c[1]))
            for q in c:
                p.setBrush(QColor(TOKENS["accent"]))
                p.drawEllipse(self.to_screen(*q), 3.5, 3.5)
        if self.tool != "points":
            return
        for i, q in enumerate(pts):
            sel = panel.name == self.selected_panel and i in self.selected_points
            hov = self.hover and self.hover.get("kind") == "point" and self.hover["panel"] == panel.name and self.hover["point"] == i
            s = self.to_screen(*q)
            p.setPen(QPen(QColor("#000000"), 1.0))
            p.setBrush(QColor(TOKENS["active"] if sel else ("#ffffff" if hov else "#cfcfcf")))
            p.drawRect(QRectF(s.x() - 3.5, s.y() - 3.5, 7, 7))

    def _draw_tool_preview(self, p: QPainter) -> None:
        d = self._drag
        if d and d["kind"] == "draw":
            a, b = d["start"], d["end"]
            p.setPen(QPen(QColor(TOKENS["accent"]), 1.5, Qt.DashLine))
            p.setBrush(QColor(71, 114, 179, 50))
            r = QRectF(self.to_screen(*a), self.to_screen(*b)).normalized()
            if self.tool == "rectangle":
                p.drawRect(r)
            elif self.tool == "ellipse":
                p.drawEllipse(r)
            else:
                p.drawLine(self.to_screen(*a), self.to_screen(*b))
            size = np.abs(b - a)
            p.setPen(QColor(TOKENS["text.hi"]))
            txt = (f"{np.linalg.norm(b - a) * 100:.1f} cm" if self.tool == "line"
                   else f"{size[0] * 100:.1f} × {size[1] * 100:.1f} cm")  # fmt: skip
            p.drawText(r.bottomRight() + QPointF(6, 14), txt)
        if d and d["kind"] in ("points", "panel") and d.get("moved"):
            p.setPen(QColor(TOKENS["text.hi"]))
            s = self.to_screen(*(d["start"] + d["delta"]))
            p.drawText(s + QPointF(10, -10), f"Δ {d['delta'][0] * 100:+.1f}, {d['delta'][1] * 100:+.1f} cm")
        if d and d["kind"] == "bend":
            s = self.to_screen(*(d["start"] + d["delta"]))
            p.setPen(QColor(TOKENS["text.hi"]))
            p.drawText(s + QPointF(10, -10), f"bow {d['amount'] * 100:+.1f} cm" if d["amount"] else "straight")
        if self.tool == "polygon" and self._poly:
            pts = list(self._poly)
            cur = getattr(self, "_cursor", None)
            if cur is not None:
                pts.append((float(cur[0]), float(cur[1])))
            p.setPen(QPen(QColor(TOKENS["accent"]), 1.5, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(self._qpoly(pts))
            for q in self._poly:
                s = self.to_screen(*q)
                p.setBrush(QColor(TOKENS["accent"]))
                p.drawEllipse(s, 3.5, 3.5)

    def _draw_scale_bar(self, p: QPainter) -> None:
        # the largest round length that fits in about 120 pixels
        for metres in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005):
            if metres * self.scale <= 140:
                break
        px = metres * self.scale
        x0, y = 14.0, self.height() - 16.0
        p.setPen(QPen(QColor(TOKENS["text.dim"]), 1.5))
        p.drawLine(QPointF(x0, y), QPointF(x0 + px, y))
        p.drawLine(QPointF(x0, y - 4), QPointF(x0, y + 4))
        p.drawLine(QPointF(x0 + px, y - 4), QPointF(x0 + px, y + 4))
        label = f"{metres * 100:g} cm" if metres < 1 else f"{metres:g} m"
        p.drawText(QPointF(x0 + px + 8, y + 4), label)
