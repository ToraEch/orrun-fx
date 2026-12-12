# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport handles on screen: what to draw for each handle, which part the mouse is on, and what a drag
means in world space. The maths of what a drag does to the parameters lives in core/handles.py.

Handles keep the same size on screen at any zoom (about ``SIZE`` logical pixels), and their lines are
drawn thick and scaled by the screen's pixel ratio by the viewports, so they are easy to see and grab on
a 4K screen. X, Y and Z use the usual red, green and blue; the part under the mouse turns ``handle.hot``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core import handles as H

SIZE = 90.0  # handle length on screen, logical pixels
LINE_W = 2.5  # logical pixels
DOT_W = 10.0
PICK_PX = 9.0  # how close the mouse must be to grab a part, logical pixels
AXIS_TOKENS = ("axis.x", "axis.y", "axis.z")
PLANE_AXIS = {"yz": 0, "xz": 1, "xy": 2}  # a plane square takes the colour of the axis it does not move


@dataclass
class Shape:
    part: str
    token: str  # theme colour
    lines: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # world segments as point pairs
    dots: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # world points drawn as squares
    width: float = LINE_W
    dot: float = DOT_W
    alpha: float = 1.0


def world_per_px(camera, point, h: int) -> float:
    """World length of one logical pixel at ``point``'s depth."""
    f, _, _ = camera.basis()
    z = max(float((np.asarray(point, float) - camera.eye()) @ f), 1e-4)
    return z * math.tan(0.5 * camera.fov) / (0.5 * max(h, 1))


def circle(centre, axis, radius, n: int = 64) -> np.ndarray:
    u, w = H.ring_basis(np.asarray(axis, float))
    t = np.linspace(0, 2 * math.pi, n + 1)
    pts = centre + radius * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w)
    return np.stack([pts[:-1], pts[1:]], axis=1).reshape(-1, 3)


class Gizmo:
    """One handle of one node, as the viewport draws it."""

    def __init__(self, node: str, node_type: str, desc: dict):
        self.node, self.node_type, self.desc = node, node_type, desc
        self.hot: str | None = None  # part under the mouse or being dragged

    @property
    def name(self) -> str:
        return self.desc["name"]

    def unit(self, camera, h: int) -> float:
        return SIZE * world_per_px(camera, self.desc["origin"], h)

    def shapes(self, camera, h: int) -> list[Shape]:
        d, k = self.desc, self.desc["kind"]
        o = np.asarray(d["origin"], float)
        L = self.unit(camera, h)
        eye = np.eye(3)
        out: list[Shape] = []
        if k == "move":
            for i, a in enumerate(H.AXES):
                tip = o + eye[i] * L
                out.append(Shape(a, AXIS_TOKENS[i], lines=np.array([o + eye[i] * L * 0.18, tip]),
                                 dots=np.array([tip])))
            for p, i in PLANE_AXIS.items():
                c = o + sum(eye[H.AXES.index(a)] for a in p) * L * 0.32
                out.append(Shape(p, AXIS_TOKENS[i], dots=np.array([c]), dot=DOT_W * 0.9, alpha=0.8))
            out.append(Shape("center", "handle.center", dots=np.array([o]), dot=DOT_W * 1.2))
        elif k == "box":
            lo, hi = np.asarray(d["lo"], float), np.asarray(d["hi"], float)
            from .geo_overlay import BOX_EDGES

            out.append(Shape("", "handle.box", lines=BOX_EDGES * (hi - lo) / 2 + (hi + lo) / 2, width=1.5,
                             alpha=0.85))
            for f, c in d["faces"].items():
                out.append(Shape(f, AXIS_TOKENS[H.AXES.index(f[1])], dots=np.array([c])))
            out.append(Shape("center", "handle.center", dots=np.array([o]), dot=DOT_W * 1.2))
        elif k == "radius":
            r = d["radius"]
            f, _, _ = camera.basis()
            out.append(Shape("radius", "handle.box", lines=circle(o, f, r), width=1.5))
            out.append(Shape("radius", "handle.box", dots=o + np.concatenate([eye, -eye]) * r))
        elif k == "scale":
            s = np.asarray(d["scale"], float)
            for i, a in enumerate(H.AXES):
                tip = o + eye[i] * L * 0.75 * (s[i] if abs(s[i]) > 1e-6 else 1e-6)
                out.append(Shape(a, AXIS_TOKENS[i], lines=np.array([o, tip]), dots=np.array([tip]), dot=DOT_W * 1.1))
            out.append(Shape("uniform", "handle.center", dots=np.array([o]), dot=DOT_W * 1.4))
        elif k == "rotate":
            for i, a in enumerate(H.AXES):
                out.append(Shape(a, AXIS_TOKENS[i], lines=circle(o, np.asarray(d["axes"][a]), L * 0.85)))
        elif k == "vector":
            tip = np.asarray(d["tip"], float)
            out.append(Shape("tip", "handle.box", lines=np.array([o, tip]), dots=np.array([tip])))
        for s in out:
            if s.part and s.part == self.hot:
                s.token, s.alpha = "handle.hot", 1.0
        return out

    def pick(self, camera, w: int, h: int, x: float, y: float) -> tuple[str, float] | None:
        """The part under the screen point (logical pixels) and its distance, or None."""
        best = None
        for s in self.shapes(camera, h):
            if not s.part:
                continue
            if len(s.dots):
                pts, z = camera.project(s.dots, w, h)
                for p, zz in zip(pts, z, strict=True):
                    dist = math.hypot(p[0] - x, p[1] - y) - s.dot * 0.5
                    if zz > 1e-3 and dist <= PICK_PX and (best is None or dist < best[1] - 1e-9):
                        best = (s.part, dist - 1.0)  # dots win over lines at the same distance
            if len(s.lines):
                pts, z = camera.project(s.lines, w, h)
                for a, b, za, zb in zip(pts[::2], pts[1::2], z[::2], z[1::2], strict=True):
                    if za <= 1e-3 or zb <= 1e-3:
                        continue
                    dist = _seg_dist(np.array([x, y]), a, b) - s.width * 0.5
                    if dist <= PICK_PX and (best is None or dist < best[1]):
                        best = (s.part, dist)
        return best


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(ab @ ab, 1e-12), 0, 1))
    return float(np.linalg.norm(p - (a + ab * t)))


def pick(gizmos: list[Gizmo], camera, w, h, x, y) -> tuple[Gizmo, str] | None:
    best = None
    for g in gizmos:
        got = g.pick(camera, w, h, x, y)
        if got is not None and (best is None or got[1] < best[2]):
            best = (g, got[0], got[1])
    return (best[0], best[1]) if best else None


# -- turning mouse rays into world points ------------------------------------------------------------
def closest_on_line(o, a, ro, rd) -> float | None:
    """Parameter t of the point o + a t nearest to the ray ro + rd s; None when they are parallel."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    w0 = np.asarray(o, float) - ro
    b = float(a @ rd)
    den = 1.0 - b * b
    if den < 1e-6:
        return None
    return float((b * (rd @ w0) - (a @ w0)) / den)


def ray_plane(ro, rd, p0, n) -> np.ndarray | None:
    den = float(np.asarray(n) @ rd)
    if abs(den) < 1e-8:
        return None
    s = float(np.asarray(n) @ (np.asarray(p0) - ro)) / den
    return ro + rd * s if s > 0 else None


class Drag:
    """A drag of one handle part: give it the mouse ray as it moves, get the arguments for move_handle."""

    def __init__(self, gizmo: Gizmo, part: str, camera, h: int, ray, mouse):
        self.g, self.part, self.camera = gizmo, part, camera
        self.desc0 = dict(gizmo.desc)
        self.h = h
        self.mouse0 = np.array([mouse[0], mouse[1]], float)
        self.unit = gizmo.unit(camera, h)
        self.start = self._hit(*ray)

    def _constraint(self):
        """('line', point, dir) or ('plane', point, normal) the drag moves on."""
        d, k, p = self.desc0, self.desc0["kind"], self.part
        o = np.asarray(d["origin"], float)
        f, _, _ = self.camera.basis()
        eye = np.eye(3)
        if k in ("move", "scale") and p in H.AXES:
            return "line", o, eye[H.AXES.index(p)]
        if k == "move" and p in PLANE_AXIS:
            return "plane", o, eye[PLANE_AXIS[p]]
        if k == "box" and p in H.FACES:
            return "line", np.asarray(d["faces"][p], float), eye[H.AXES.index(p[1])]
        if k == "rotate":
            return "plane", o, np.asarray(d["axes"][p], float)
        if k == "vector":
            return "plane", np.asarray(d["tip"], float), f
        return "plane", o, f  # centres, radius dots: in the plane facing the camera

    def _hit(self, ro, rd):
        kind, p0, v = self._constraint()
        if kind == "line":
            t = closest_on_line(p0, v, ro, rd)
            return None if t is None else p0 + v / np.linalg.norm(v) * t
        return ray_plane(ro, rd, p0, v)

    def args(self, ray, mouse) -> dict | None:
        """{"to": [...]} or {"by": ...} for core.handles.drag / move_handle, or None (no usable hit)."""
        d, k, p = self.desc0, self.desc0["kind"], self.part
        o = np.asarray(d["origin"], float)
        if k == "scale" and p == "uniform":  # drag right to grow, left to shrink
            f = max(1e-3, 1.0 + (mouse[0] - self.mouse0[0]) / SIZE)
            return {"to": (o + np.array([f, 0.0, 0.0])).tolist()}
        hit = self._hit(*ray)
        if hit is None or self.start is None:
            return None
        if k == "rotate":
            ax = np.asarray(d["axes"][p], float)
            a0, a1 = H.ring_angle(ax, o, self.start), H.ring_angle(ax, o, hit)
            delta = (a1 - a0 + 180.0) % 360.0 - 180.0
            return {"by": float(delta)}
        if k == "scale":
            i = H.AXES.index(p)
            s0 = d["scale"][i]
            len0 = (self.start - o)[i]
            if abs(len0) < 1e-9:
                return None
            new = s0 * (hit - o)[i] / len0
            return {"to": (o + np.eye(3)[i] * new).tolist()}
        if k in ("radius", "vector"):
            return {"to": hit.tolist()}
        return {"by": (hit - self.start).tolist()}
