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
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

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

    def set_display(self, what: str, on: bool) -> None:
        setattr(self, f"show_{what}", bool(on))
        self.update()

    def frame_all(self) -> None:
        if self.scene is None:
            return
        if self.scene.tank is not None:
            self.camera.frame(self.scene.tank.lo, self.scene.tank.hi)
        elif self.scene.rigid_boxes or self.scene.fluids:
            pts = [np.array(b.position) for b in self.scene.rigid_boxes]
            pts += [np.array(f.lo) for f in self.scene.fluids] + [np.array(f.hi) for f in self.scene.fluids]
            self.camera.frame(np.min(pts, 0) - 0.1, np.max(pts, 0) + 0.1)
        self.update()

    def set_view(self, name: str) -> None:
        self.camera.set_view(name)
        self.frame_all()

    # -- mouse: MMB / Alt+LMB orbit, Shift+MMB / RMB pan, wheel zoom, LMB uses the tool ------
    def _ray(self, pos):
        return self.camera.ray(pos.x(), pos.y(), max(1, self.width()), max(1, self.height()))

    def mousePressEvent(self, e):
        alt = e.modifiers() & Qt.AltModifier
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
        if self._tool_drag is not None:
            name, _, _ = self._tool_drag
            offset = self.ghost[1] if self.ghost else None
            self._tool_drag, self.ghost = None, None
            self.update()
            if offset is not None and np.linalg.norm(offset) > 1e-6 and self.on_move:
                self.on_move(name, [float(v) for v in offset])

    def mouseMoveEvent(self, e):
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
        self.update()

    # -- drawing --------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0, QColor(TOKENS["vp.top"]))
        g.setColorAt(1, QColor(TOKENS["vp.bottom"]))
        p.fillRect(self.rect(), g)
        if self.show_grid:
            self._draw_grid(p, w, h)
        tank = self.show_tank and self.scene is not None and self.scene.tank is not None
        if tank:
            self._draw_tank(p, w, h, back=True)
        self._draw_contents(p, w, h)
        if tank:
            self._draw_tank(p, w, h, back=False)
        self._draw_axes(p, h)
        p.end()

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

    def _draw_contents(self, p, w, h):
        items = []  # (depth, kind, payload) drawn back to front
        snap = self.snapshot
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
