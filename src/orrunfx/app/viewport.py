# SPDX-License-Identifier: GPL-3.0-or-later
"""First viewport: a software-drawn 3D view of the shared scene.

It draws the tank, rigid boxes and fluid particles from the latest
snapshot with an orbit camera. It is a stand-in until the GPU (Slang)
viewport arrives; the camera and drawing API stay the same.

Mouse: left-drag orbits, right-drag or middle-drag pans, wheel zooms.
F frames the scene.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QLabel, QWidget

from . import character_view as CV
from .theme import TOKENS

# Unit cube corners and faces (outward normals), for drawing boxes.
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
_FACES = [
    ((0, 1, 3, 2), (-1, 0, 0)), ((4, 6, 7, 5), (1, 0, 0)),
    ((0, 4, 5, 1), (0, -1, 0)), ((2, 3, 7, 6), (0, 1, 0)),
    ((0, 2, 6, 4), (0, 0, -1)), ((1, 5, 7, 3), (0, 0, 1)),
]  # fmt: skip
_LIGHT = np.array([0.35, -0.5, 0.8]) / np.linalg.norm([0.35, -0.5, 0.8])


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


class OrbitCamera:
    def __init__(self):
        self.target = np.zeros(3)
        self.yaw = math.radians(58.0)  # front-left three-quarter view
        self.pitch = math.radians(24.0)
        self.distance = 2.5
        self.fov = math.radians(40.0)

    def eye(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        # view direction: positive pitch looks down at the scene from above
        d = np.array([cp * math.cos(self.yaw), cp * math.sin(self.yaw), -math.sin(self.pitch)])
        return self.target - d * self.distance

    def basis(self):
        f = self.target - self.eye()
        f /= np.linalg.norm(f)
        r = np.cross(f, [0.0, 0.0, 1.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        return f, r, u

    def project(self, p: np.ndarray, w: int, h: int):
        """World points (N, 3) -> screen (N, 2) and view depth (N,)."""
        f, r, u = self.basis()
        rel = np.atleast_2d(p) - self.eye()
        z = rel @ f
        zc = np.maximum(z, 1e-4)
        s = 0.5 * h / math.tan(0.5 * self.fov)
        sx = w * 0.5 + (rel @ r) / zc * s
        sy = h * 0.5 - (rel @ u) / zc * s
        return np.stack([sx, sy], 1), z

    VIEWS = {  # yaw, pitch in degrees
        "persp": (58.0, 24.0),
        "front": (90.0, 0.0),  # looking along +Y
        "side": (180.0, 0.0),  # looking along -X
        "top": (90.0, 85.9),  # just under the pitch limit
    }

    def set_view(self, name: str) -> None:
        yaw, pitch = self.VIEWS[name]
        self.yaw, self.pitch = math.radians(yaw), math.radians(pitch)

    def ray(self, x: float, y: float, w: int, h: int):
        """Camera ray through a pixel: (origin, unit direction). Inverse of project()."""
        f, r, u = self.basis()
        s = 0.5 * h / math.tan(0.5 * self.fov)
        d = f + ((x - w * 0.5) / s) * r + ((h * 0.5 - y) / s) * u
        return self.eye(), d / np.linalg.norm(d)

    def frame(self, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.target = (lo + hi) / 2
        radius = np.linalg.norm(hi - lo) / 2
        self.distance = radius / math.sin(0.5 * self.fov) * 1.05


class ViewportControls:
    """Display toggles and camera views shared by the software and GPU viewports."""

    TOOLS = ("select", "move", "add")

    def _init_controls(self) -> None:
        self.tool = "select"
        # set by the window: on_pick(name | None), on_move(name, delta xyz), on_add(position xyz)
        self.on_pick = self.on_move = self.on_add = None
        self.ghost: tuple[str, np.ndarray] | None = None  # object being dragged, and its offset
        self._tool_drag = None
        self.show_grid = True
        self.show_tank = True
        self.show_particles = True
        self.show_bodies = True
        self.hidden: set[str] = set()  # object names hidden from the outliner's eye toggle
        self.character_show = "mesh"  # mesh, surfels or compare (two views side by side, one camera)
        self._compare_labels: list[QLabel] = []
        # how the scene is shaded (Z pie, header buttons): lit (film look), solid (fast studio light) or debug
        self.shading = "lit"
        self.film = None
        # display and template flags: what the displayed node and template nodes look like (geo_overlay)
        self.overlay_display = None  # OverlayMesh | None
        self.overlay_templates: list = []
        self.handles: list = []  # parameter handles (handles_view.Gizmo), drawn on top of everything
        self.on_handle = None  # set by the window: on_handle(gizmo, part, args, final)
        self._handle_drag = None  # (handles_view.Drag, last args)
        self.setMouseTracking(True)  # hover lights up handle parts

    SHADINGS = ("solid", "lit", "debug")

    def set_shading(self, mode: str) -> None:
        if mode not in self.SHADINGS:
            raise ValueError(f"unknown shading {mode!r}")
        if mode == "lit" and getattr(self, "ready", False) and self.film is None:
            mode = "solid"  # no float render targets on this GPU
        self.shading = mode
        self.update()

    # -- views: one, or two side by side in Compare ------------------------------------------
    def views(self) -> list[tuple[int, int, tuple[str, ...]]]:
        """(x, width, what it draws) for each view across the widget."""
        w = max(1, self.width())
        parts = CV.shows(self.character_show)
        if len(parts) == 1:
            return [(0, w, parts[0])]
        half = w // 2
        return [(0, half, parts[0]), (half, w - half, parts[1])]

    def view_at(self, x: float) -> tuple[int, int]:
        """(left edge, width) of the view under pixel column x."""
        for x0, vw, _ in self.views():
            if x < x0 + vw:
                return x0, vw
        x0, vw, _ = self.views()[-1]
        return x0, vw

    def characters(self) -> dict:
        snap = self.snapshot
        chars = snap.characters if snap is not None and getattr(snap, "characters", None) else {}
        return {n: c for n, c in chars.items() if n not in self.hidden}

    def update_compare_labels(self) -> None:
        """Labels over each half in Compare: which output it shows, or why it is empty."""
        views = self.views()
        compare = len(views) > 1
        if compare and not self._compare_labels:
            for _ in range(2):
                lab = QLabel(self)
                lab.setObjectName("compareLabel")
                lab.setAttribute(Qt.WA_TransparentForMouseEvents)
                self._compare_labels.append(lab)
            self._compare_divider = QWidget(self)
            self._compare_divider.setStyleSheet(f"background: {TOKENS['bg.app']};")
            self._compare_divider.setAttribute(Qt.WA_TransparentForMouseEvents)
        for lab in self._compare_labels:
            lab.setVisible(compare)
        if hasattr(self, "_compare_divider"):
            self._compare_divider.setVisible(compare)
        if not compare:
            return
        chars = self.characters()
        texts = []
        for _x0, _vw, what in views:
            if "mesh" in what:
                n = sum(len(c["mesh"]["triangles"]) for c in chars.values() if c.get("mesh"))
                texts.append(("pipe.poly", "POLY  ·  posed mesh", f"{n:,} triangles" if n else "no mesh yet"))
            else:
                n = sum(len(c["surfels"]["centres"]) for c in chars.values() if c.get("surfels"))
                texts.append(("pipe.splat", "SPLAT  ·  posed surfels",
                              f"{n:,} surfels" if n else "no surfels yet: a dim mesh stands in until the character core makes them"))
        for lab, (x0, vw, _), (token, title, sub) in zip(self._compare_labels, views, texts, strict=True):
            lab.setText(f"<span style='color:{TOKENS[token]}; font-weight:600'>{title}</span>"
                        f"<br><span style='color:{TOKENS['text.dim']}'>{sub}</span>")
            lab.adjustSize()
            lab.move(x0 + 12, 10)
            lab.raise_()
        self._compare_divider.setGeometry(views[1][0] - 1, 0, 2, self.height())
        self._compare_divider.raise_()

    def character_bounds(self):
        return CV.bounds(self.characters())

    def set_display(self, what: str, on: bool) -> None:
        setattr(self, f"show_{what}", bool(on))
        self.update()

    def frame_all(self) -> None:
        """Frame the tank, the objects and the characters together."""
        if self.scene is None:
            return
        lo, hi = [], []
        if self.scene.tank is not None:
            lo.append(np.array(self.scene.tank.lo, float))
            hi.append(np.array(self.scene.tank.hi, float))
        elif self.scene.rigid_boxes or self.scene.fluids:
            pts = [np.array(b.position) for b in self.scene.rigid_boxes]
            pts += [np.array(f.lo) for f in self.scene.fluids] + [np.array(f.hi) for f in self.scene.fluids]
            lo.append(np.min(pts, 0) - 0.1)
            hi.append(np.max(pts, 0) + 0.1)
        cb = self.character_bounds()
        if cb is not None:
            lo.append(np.asarray(cb[0], float) - 0.05)
            hi.append(np.asarray(cb[1], float) + 0.05)
        if lo:
            self.camera.frame(np.min(lo, 0), np.max(hi, 0))
        self.update()

    def set_view(self, name: str) -> None:
        self.camera.set_view(name)
        self.frame_all()

    # -- mouse: MMB / Alt+LMB orbit, Shift+MMB / RMB pan, wheel zoom, LMB uses the tool ------
    def _ray(self, pos):
        x0, vw = self.view_at(pos.x())  # in Compare each half is its own view of the same camera
        return self.camera.ray(pos.x() - x0, pos.y(), max(1, vw), max(1, self.height()))

    def _handle_at(self, pos):
        from . import handles_view as HV

        if not self.handles:
            return None
        x0, vw = self.view_at(pos.x())
        return HV.pick(self.handles, self.camera, max(1, vw), max(1, self.height()), pos.x() - x0, pos.y())

    def mousePressEvent(self, e):
        alt = e.modifiers() & Qt.AltModifier
        if e.button() == Qt.LeftButton and not alt:
            hit = self._handle_at(e.position())
            if hit is not None:  # a handle under the mouse wins over the tool
                from . import handles_view as HV

                g, part = hit
                g.hot = part
                drag = HV.Drag(g, part, self.camera, max(1, self.height()), self._ray(e.position()),
                               (e.position().x(), e.position().y()))
                self._handle_drag = (drag, None)
                self.update()
                return
        if e.button() == Qt.LeftButton and not alt and self.scene is not None:
            self._tool_press(e)
            return
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and alt):
            mode = "pan" if e.modifiers() & Qt.ShiftModifier else "orbit"
        else:
            mode = "pan"
        self._drag = (mode, e.position())

    def mouseReleaseEvent(self, e):
        self._drag = None
        if self._handle_drag is not None:
            drag, args = self._handle_drag
            self._handle_drag = None
            if args is not None and self.on_handle:
                self.on_handle(drag.g, drag.part, args, True)
            self.update()
            return
        if self._tool_drag is not None:
            name, _, _ = self._tool_drag
            offset = self.ghost[1] if self.ghost else None
            self._tool_drag, self.ghost = None, None
            self.update()
            if offset is not None and np.linalg.norm(offset) > 1e-6 and self.on_move:
                self.on_move(name, [float(v) for v in offset])

    def mouseMoveEvent(self, e):
        if self._handle_drag is not None:
            drag, _ = self._handle_drag
            args = drag.args(self._ray(e.position()), (e.position().x(), e.position().y()))
            if args is not None:
                self._handle_drag = (drag, args)
                if self.on_handle:
                    self.on_handle(drag.g, drag.part, args, False)
            self.update()
            return
        if not e.buttons() and self.handles:  # hover: light up the part under the mouse
            hit = self._handle_at(e.position())
            hot = (hit[0], hit[1]) if hit else (None, None)
            changed = False
            for g in self.handles:
                want = hot[1] if g is hot[0] else None
                if g.hot != want:
                    g.hot, changed = want, True
            if changed:
                self.setCursor(Qt.PointingHandCursor if hit else Qt.ArrowCursor)
                self.update()
        if self._tool_drag is not None:
            self._tool_move(e)
            return
        if not self._drag:
            return
        mode, last = self._drag
        d = e.position() - last
        self._drag = (mode, e.position())
        if mode == "orbit":
            self.camera.yaw -= d.x() * 0.008
            self.camera.pitch = min(1.5, max(-0.2, self.camera.pitch + d.y() * 0.008))
        else:
            _, r, u = self.camera.basis()
            k = self.camera.distance * 0.0015
            self.camera.target += (-d.x() * r + d.y() * u) * k
        self.update()

    def _tool_press(self, e):
        from .picking import pick, ray_plane_z

        o, d = self._ray(e.position())
        if self.tool == "add":
            floor = self.scene.tank.lo[2] if self.scene.tank is not None else 0.0
            hit = ray_plane_z(o, d, floor)
            if hit is not None and self.on_add:
                top = self.scene.tank.hi[2] if self.scene.tank is not None else floor + 1.0
                self.on_add([float(hit[0]), float(hit[1]), float(floor + 0.85 * (top - floor))])
            return
        name = pick(self.scene, self.snapshot, o, d, self.hidden)
        if self.on_pick:
            self.on_pick(name)
        if self.tool == "move" and name is not None:
            from .picking import object_boxes

            centre = next(c for n, c, _, _ in object_boxes(self.scene, self.snapshot, self.hidden) if n == name)
            start = ray_plane_z(o, d, centre[2])
            self._tool_drag = (name, start, e.position())
            self.ghost = (name, np.zeros(3))

    def _tool_move(self, e):
        from .picking import ray_plane_z

        name, start, press = self._tool_drag
        if e.modifiers() & Qt.ShiftModifier:  # Shift: move up and down
            dz = -(e.position().y() - press.y()) * self.camera.distance * 0.002
            self.ghost = (name, np.array([0.0, 0.0, dz]))
        elif start is not None:
            o, d = self._ray(e.position())
            hit = ray_plane_z(o, d, start[2])
            if hit is not None:
                off = hit - start
                off[2] = 0.0
                self.ghost = (name, off)
        self.update()

    def ghost_offset(self, name: str) -> np.ndarray | None:
        return self.ghost[1] if self.ghost and self.ghost[0] == name else None


class Viewport(ViewportControls, QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.camera = OrbitCamera()
        self.snapshot = None
        self.scene = None
        self.selected: str | None = None
        self._init_controls()
        self._drag = None

    # -- data -----------------------------------------------------------------------
    def set_scene(self, scene) -> None:
        self.scene = scene
        if scene is not None and scene.tank is not None:
            self.camera.frame(scene.tank.lo, scene.tank.hi)
        self.update()

    def set_snapshot(self, snap) -> None:
        self.snapshot = snap
        self.update_compare_labels()
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.update_compare_labels()

    # -- drawing --------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        h = self.height()
        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0, QColor(TOKENS["vp.top"]))
        g.setColorAt(1, QColor(TOKENS["vp.bottom"]))
        p.fillRect(self.rect(), g)
        for x0, w, what in self.views():
            p.save()
            p.setClipRect(x0, 0, w, h)
            p.translate(x0, 0)
            if self.show_grid:
                self._draw_grid(p, w, h)
            tank = self.show_tank and self.scene is not None and self.scene.tank is not None
            if tank:
                self._draw_tank(p, w, h, back=True)
            self._draw_contents(p, w, h, what)
            if tank:
                self._draw_tank(p, w, h, back=False)
            self._draw_overlay(p, w, h)
            self._draw_axes(p, h)
            p.restore()
        p.end()

    def _segments(self, p, pts: np.ndarray, w, h, colour: QColor, width: float) -> None:
        """Line pairs, projected and drawn ``width`` logical pixels wide (Qt scales by the pixel ratio)."""
        if len(pts) < 2:
            return
        pts = pts[: (len(pts) // 2) * 2][:400_000]
        xy, z = self.camera.project(pts, w, h)
        ok = (z[0::2] > 0.01) & (z[1::2] > 0.01)
        a, b = xy[0::2][ok], xy[1::2][ok]
        from PySide6.QtCore import QLineF

        p.setPen(QPen(colour, width, Qt.SolidLine, Qt.SquareCap))
        p.drawLines([QLineF(*a[i], *b[i]) for i in range(len(a))])

    def _draw_overlay(self, p, w, h) -> None:
        from . import geo_overlay as O

        cross = max(self.camera.distance * 0.012, 1e-4)
        tc = QColor(TOKENS["geo.template"])
        tc.setAlphaF(0.45)
        for t in self.overlay_templates:
            for pts in (t.edges, t.boxes, O.crosses(t.crosses, cross)):
                self._segments(p, pts, w, h, tc, 1.0)
        m = self.overlay_display
        if m is not None:
            self._segments(p, m.edges, w, h, QColor(TOKENS["geo.display"]), 1.0)
            self._segments(p, O.crosses(m.crosses, cross), w, h, QColor(TOKENS["geo.points"]), 1.5)
            self._segments(p, m.boxes, w, h, QColor(TOKENS["geo.points"]), 1.5)
        self._draw_handles(p, w, h)

    def _draw_handles(self, p, w, h) -> None:
        """Parameter handles, on top of everything (the software viewport draws in logical pixels)."""
        for g in self.handles:
            for s in g.shapes(self.camera, h):
                c = QColor(TOKENS[s.token])
                c.setAlphaF(s.alpha)
                if len(s.lines):
                    self._segments(p, s.lines, w, h, c, s.width)
                if len(s.dots):
                    pts, z = self.camera.project(s.dots, w, h)
                    p.setPen(Qt.NoPen)
                    p.setBrush(c)
                    for q, zz in zip(pts, z, strict=True):
                        if zz > 1e-3:
                            p.drawRect(QRectF(q[0] - s.dot / 2, q[1] - s.dot / 2, s.dot, s.dot))
                    p.setBrush(Qt.NoBrush)

    def _line(self, p, a, b, w, h):
        pts, z = self.camera.project(np.array([a, b]), w, h)
        if (z > 0.01).all():
            p.drawLine(QPointF(*pts[0]), QPointF(*pts[1]))

    def _draw_grid(self, p, w, h):
        c = self.camera.target
        step, n = 0.1, 20
        x0, y0 = round(c[0] / step) * step, round(c[1] / step) * step
        for i in range(-n, n + 1):
            major = (round((x0 / step) + i) % 5) == 0
            p.setPen(QPen(QColor(TOKENS["vp.grid.major" if major else "vp.grid"]), 1))
            self._line(p, (x0 + i * step, y0 - n * step, 0), (x0 + i * step, y0 + n * step, 0), w, h)
            major = (round((y0 / step) + i) % 5) == 0
            p.setPen(QPen(QColor(TOKENS["vp.grid.major" if major else "vp.grid"]), 1))
            self._line(p, (x0 - n * step, y0 + i * step, 0), (x0 + n * step, y0 + i * step, 0), w, h)

    def _tank_edges(self):
        lo, hi = np.array(self.scene.tank.lo), np.array(self.scene.tank.hi)
        c = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
        return c, edges, (lo + hi) / 2

    def _draw_tank(self, p, w, h, back: bool):
        corners, edges, centre = self._tank_edges()
        eye = self.camera.eye()
        for a, b in edges:
            mid = (corners[a] + corners[b]) / 2
            # edges farther than the centre are drawn behind the contents, dimmer
            is_back = np.linalg.norm(mid - eye) > np.linalg.norm(centre - eye)
            if is_back != back:
                continue
            col = QColor(TOKENS["text.faint"] if back else TOKENS["text.dim"])
            col.setAlpha(110 if back else 170)
            p.setPen(QPen(col, 1.2))
            self._line(p, corners[a], corners[b], w, h)

    def _draw_contents(self, p, w, h, what=("mesh",)):
        items = []  # (depth, kind, payload) drawn back to front
        snap = self.snapshot
        eye = self.camera.eye()
        fwd = self.camera.basis()[0]
        for name, c in self.characters().items():  # characters: triangles (kind 2) or surfels (kind 3)
            ghost = "surfels" in what and not c.get("surfels")  # no surfels yet: a dim mesh stands in
            if ("mesh" in what or ghost) and c.get("mesh"):
                pts3 = c["mesh"]["points"]
                tris = c["mesh"]["triangles"]
                xy, z = self.camera.project(pts3, w, h)
                a, b, cc = pts3[tris[:, 0]], pts3[tris[:, 1]], pts3[tris[:, 2]]
                n = np.cross(b - a, cc - a)
                centre = (a + b + cc) / 3
                facing = np.einsum("ij,ij->i", n, eye - centre) > 0
                front = facing & (z[tris] > 0.01).all(1)
                nn = n[front] / np.maximum(np.linalg.norm(n[front], axis=1, keepdims=True), 1e-12)
                shade = (0.35 + 0.65 * np.clip(nn @ _LIGHT, 0, 1)) * (0.5 if ghost else 1.0)
                depth = (centre[front] - eye) @ fwd
                for t, s_, d in zip(tris[front], shade, depth, strict=True):
                    items.append((d, 2, (xy[t], s_, name == self.selected)))
            if "surfels" in what and c.get("surfels"):
                sf = c["surfels"]
                xy, z = self.camera.project(sf["centres"], w, h)
                lit = 0.45 + 0.55 * np.clip(sf["normals"] @ _LIGHT, 0, 1)
                for i in range(len(xy)):
                    items.append((z[i], 3, (xy[i], z[i], float(sf["radii"][i]), sf["albedo"][i] * lit[i])))
        fluid_hidden = self.scene is not None and any(f.name in self.hidden for f in self.scene.fluids)
        if self.show_particles and not fluid_hidden and snap is not None and snap.points is not None and len(snap.points):
            off = self.ghost_offset(self.scene.fluids[0].name) if self.scene is not None and self.scene.fluids else None
            pts, z = self.camera.project(snap.points + (off if off is not None else 0.0), w, h)
            sp = snap.speeds if snap.speeds is not None else np.zeros(len(pts))
            for i in range(len(pts)):
                items.append((z[i], 0, (pts[i], z[i], sp[i])))
        if not self.show_bodies:
            pass
        elif snap is not None and snap.bodies is not None and self.scene is not None:
            for i, b in enumerate(self.scene.rigid_boxes):
                if i < len(snap.bodies) and b.name not in self.hidden:
                    xf = snap.bodies[i].copy()
                    off = self.ghost_offset(b.name)
                    if off is not None:
                        xf[:3] += off
                    pos = xf[:3]
                    zc = (pos - self.camera.eye()) @ self.camera.basis()[0]
                    items.append((zc, 1, (b, xf)))
        elif self.scene is not None:
            for b in [b for b in self.scene.rigid_boxes if b.name not in self.hidden]:  # not built: start positions
                pos = np.array(b.position)
                zc = (pos - self.camera.eye()) @ self.camera.basis()[0]
                items.append((zc, 1, (b, np.array([*b.position, 0, 0, 0, 1.0]))))
        items.sort(key=lambda it: -it[0])
        fluid = QColor(TOKENS["solver.fluid"])
        s = 0.5 * h / math.tan(0.5 * self.camera.fov)
        radius = 0.4 * (self.scene.fluids[0].spacing if self.scene and self.scene.fluids else 0.04)
        zs = [it[0] for it in items if it[1] == 0]
        znear, zfar = (min(zs), max(zs)) if zs else (0.0, 1.0)
        p.setPen(Qt.NoPen)
        for _, kind, payload in items:
            if kind == 0:
                xy, z, speed = payload
                if z <= 0.01:
                    continue
                r = max(1.0, radius * s / z)
                depth = (z - znear) / max(zfar - znear, 1e-6)  # 0 near, 1 far
                shade = 1.0 - 0.45 * depth
                t = min(1.0, speed / 1.5)  # faster particles glow lighter, like foam
                col = QColor.fromRgbF(
                    min(1.0, (fluid.redF() + (1 - fluid.redF()) * t * 0.8) * shade),
                    min(1.0, (fluid.greenF() + (1 - fluid.greenF()) * t * 0.8) * shade),
                    min(1.0, (fluid.blueF() + (1 - fluid.blueF()) * t * 0.5) * shade),
                    0.28 + 0.4 * t,
                )
                p.setBrush(col)
                p.drawEllipse(QPointF(*xy), r, r)
            elif kind == 2:  # a character triangle, clay shaded
                poly, shade, sel = payload
                col = QColor(TOKENS["char.clay"])
                col = QColor.fromRgbF(min(1, col.redF() * shade), min(1, col.greenF() * shade),
                                      min(1, col.blueF() * shade), 1.0)  # fmt: skip
                p.setBrush(col)
                p.setPen(QPen(QColor(TOKENS["active"]) if sel else col, 0.6))
                p.drawPolygon(QPolygonF([QPointF(*v) for v in poly]))
                p.setPen(Qt.NoPen)
            elif kind == 3:  # a surfel, as a round splat facing the camera
                xy, z, radius3, rgb = payload
                if z <= 0.01:
                    continue
                r = max(0.8, radius3 * s / z)
                p.setBrush(QColor.fromRgbF(*np.clip(rgb[:3], 0, 1), 0.9))
                p.drawEllipse(QPointF(*xy), r, r)
            else:
                self._draw_box(p, w, h, *payload)

    def _draw_box(self, p, w, h, box, xf):
        R = quat_to_matrix(xf[3:])
        world = (_CORNERS * np.array(box.half_extents)) @ R.T + xf[:3]
        pts, z = self.camera.project(world, w, h)
        if (z < 0.01).any():
            return
        eye = self.camera.eye()
        base = QColor(TOKENS["solver.rigid"])
        selected = box.name == self.selected
        for idx, n in _FACES:
            n = R @ np.array(n, float)
            centre = world[list(idx)].mean(0)
            if np.dot(n, eye - centre) <= 0:
                continue
            shade = 0.45 + 0.55 * max(0.0, float(n @ _LIGHT))
            col = QColor.fromRgbF(base.redF() * shade, base.greenF() * shade, base.blueF() * shade, 1.0)
            p.setBrush(QBrush(col))
            edge = QColor(TOKENS["active"]) if selected else QColor(0, 0, 0, 90)
            p.setPen(QPen(edge, 2.0 if selected else 1.0))
            p.drawPolygon(QPolygonF([QPointF(*pts[k]) for k in idx]))
        p.setPen(Qt.NoPen)

    def _draw_axes(self, p, h):
        # small orientation gizmo, bottom left
        f, r, u = self.camera.basis()
        o = QPointF(36, h - 36)
        for axis, colour, label in (((1, 0, 0), "#ff5c7a", "X"), ((0, 1, 0), "#3ddc97", "Y"), ((0, 0, 1), "#4cc2ff", "Z")):
            a = np.array(axis, float)
            d = QPointF(a @ r * 20, -(a @ u) * 20)
            p.setPen(QPen(QColor(colour), 2))
            p.drawLine(o, o + d)
            p.drawText(o + d * 1.35 + QPointF(-4, 4), label)

    # -- interaction -----------------------------------------------------------------------
    def wheelEvent(self, e):
        self.camera.distance *= 0.9 ** (e.angleDelta().y() / 120.0)
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_F:
            self.frame_all()
        else:
            super().keyPressEvent(e)
