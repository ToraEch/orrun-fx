# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures for agents: the scene, a run of frames, a before/after pair and the node graph, as PNG files.

Everything here draws into a QImage with QPainter, off-screen: no window, no GPU, so a headless agent, CI and
the app's worker thread can all call it. The pictures favour what a vision model reads well: flat shading,
strong outlines, object names written next to the objects, and a caption strip with the frame and counts.
Every picture is returned as ``{"image": path, "width", "height", "caption", ...}`` (the image convention in
docs/AGENTS.md); the MCP layer attaches the PNG so the agent sees it.
"""

from __future__ import annotations

import itertools
import math
import os
import tempfile
import threading
from pathlib import Path

import numpy as np

MAX_EDGE = 1568  # Claude's vision works at up to this many pixels on the long edge; more is downscaled anyway
MIN_EDGE = 128
MAX_PARTICLES = 40_000
MAX_TRIANGLES = 60_000
VIEWS = ("persp", "front", "side", "top")
_counter = itertools.count(1)
_lock = threading.Lock()

# colours (the app's theme, repeated so this module never needs the app)
BG_TOP, BG_BOTTOM = "#3d3d3d", "#303030"
GRID, GRID_MAJOR = "#474747", "#545454"
TEXT, TEXT_DIM = "#e6e6e6", "#a6a6a6"
RIGID, FLUID, ACTIVE, ERROR, OK = "#c9a7ff", "#4cc2ff", "#ffa028", "#ff8f9f", "#3ddc97"
CLOTH = ("#f2b880", "#8fd694", "#f28fb1", "#a0c4ff", "#ffd166", "#b5a1e0")  # one per cloth object, in order
HARDWARE, COLLIDER, SKIN = "#cfd6dc", "#7d8590", "#d9a38a"


def ensure_qt():
    """A Qt application for fonts and images. Created off-screen when none exists (only from the main thread)."""
    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication.instance()
    if app is not None:
        return app
    if threading.current_thread() is not threading.main_thread():
        from ..core.commands import CommandError

        raise CommandError("pictures need Qt started on the main thread (orrunfx-mcp does this at start)")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication  # not QGuiApplication: a widget window may come later in-process

    return QApplication(["orrunfx-images"])


def out_path(path: str | os.PathLike | None, stem: str) -> Path:
    """Where a picture goes: the caller's path, or a fresh file in the temp folder."""
    if path:
        if not isinstance(path, (str, os.PathLike)) or "\0" in str(path):
            from ..core.commands import CommandError

            raise CommandError("path must be a file path (text), or left out for a temp file")
        p = Path(path).expanduser()
        if p.suffix.lower() != ".png":
            p = p.with_suffix(".png")
    else:
        with _lock:
            n = next(_counter)
        p = Path(tempfile.gettempdir()) / "orrun-fx-images" / f"{stem}-{os.getpid()}-{n:04d}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def clamp_size(width: int, height: int | None, aspect: float = 16 / 10) -> tuple[int, int]:
    from ..core.commands import CommandError

    if not isinstance(width, int) or isinstance(width, bool) or width < MIN_EDGE:
        raise CommandError(f"width must be a whole number of pixels, at least {MIN_EDGE}")
    if height is not None and (not isinstance(height, int) or isinstance(height, bool) or height < MIN_EDGE):
        raise CommandError(f"height must be a whole number of pixels, at least {MIN_EDGE}")
    h = height or round(width / aspect)
    s = min(1.0, MAX_EDGE / max(width, h))
    return max(MIN_EDGE, round(width * s)), max(MIN_EDGE, round(h * s))


def save(img, path: Path, caption: str, **extra) -> dict:
    if not img.save(str(path), "PNG"):
        from ..core.commands import CommandError

        raise CommandError(f"could not write {path}")
    return {"image": str(path), "width": img.width(), "height": img.height(), "caption": caption, **extra}


# -- the scene ---------------------------------------------------------------------------------------------
class _Cam:
    """The app's orbit camera (same views, same framing), without importing any widget code."""

    VIEWS = {"persp": (58.0, 24.0), "front": (90.0, 0.0), "side": (180.0, 0.0), "top": (90.0, 85.9)}

    def __init__(self, view: str, lo, hi, w: int, h: int):
        yaw, pitch = self.VIEWS[view]
        self.yaw, self.pitch, self.fov = math.radians(yaw), math.radians(pitch), math.radians(40.0)
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.target = (lo + hi) / 2
        radius = max(float(np.linalg.norm(hi - lo)) / 2, 0.05)
        fov = min(self.fov, 2 * math.atan(math.tan(self.fov / 2) * w / h))  # fit the narrower side
        self.distance = radius / math.sin(0.5 * fov) * 1.08
        self.w, self.h = w, h
        cp = math.cos(self.pitch)
        self.f = np.array([cp * math.cos(self.yaw), cp * math.sin(self.yaw), -math.sin(self.pitch)])
        self.r = np.cross(self.f, [0.0, 0.0, 1.0])
        self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.r, self.f)
        self.eye = self.target - self.f * self.distance
        self.s = 0.5 * h / math.tan(0.5 * self.fov)

    def project(self, p):
        rel = np.atleast_2d(np.asarray(p, float)) - self.eye
        z = rel @ self.f
        zc = np.maximum(z, 1e-4)
        return np.stack([self.w * 0.5 + (rel @ self.r) / zc * self.s, self.h * 0.5 - (rel @ self.u) / zc * self.s], 1), z


_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
_FACES = (((0, 1, 3, 2), (-1, 0, 0)), ((4, 6, 7, 5), (1, 0, 0)), ((0, 4, 5, 1), (0, -1, 0)),
          ((2, 3, 7, 6), (0, 1, 0)), ((0, 2, 6, 4), (0, 0, -1)), ((1, 5, 7, 3), (0, 0, 1)))  # fmt: skip
_LIGHT = np.array([0.35, -0.5, 0.8]) / np.linalg.norm([0.35, -0.5, 0.8])


def _quat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def _euler(deg) -> np.ndarray:
    ax, ay, az = np.radians(deg)
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def gather(engine) -> dict:
    """What is in the scene right now, as plain arrays: the one place that knows how solvers store state."""
    scene, sim = engine.scene, engine.sim
    out = {"boxes": [], "particles": None, "speeds": None, "spacing": 0.04, "cloth": [], "colliders": [],
           "fluid_blocks": [], "warnings": []}  # fmt: skip
    solvers = sim.solvers if sim is not None else {}
    # rigid boxes: simulated transforms when built, start poses otherwise
    rigid = solvers.get("rigid")
    xf = rigid.body_transforms() if rigid is not None else None
    for i, b in enumerate(scene.rigid_boxes):
        if xf is not None and i < len(xf):
            out["boxes"].append((b.name, np.asarray(b.half_extents, float), xf[i, :3], _quat(xf[i, 3:]), RIGID))
        else:
            out["boxes"].append((b.name, np.asarray(b.half_extents, float), np.asarray(b.position, float),
                                 _euler(getattr(b, "rotation", (0, 0, 0))), RIGID))  # fmt: skip
    anim = solvers.get("anim")
    axf = anim.body_transforms() if anim is not None else None
    for i, b in enumerate(getattr(scene, "animated_boxes", [])):
        if axf is not None and i < len(axf):
            out["boxes"].append((b.name, np.asarray(b.half_extents, float), axf[i, :3], _quat(axf[i, 3:]), COLLIDER))
        elif b.keys:
            k = b.keys[0]
            out["boxes"].append((b.name, np.asarray(b.half_extents, float), np.asarray(k.position, float),
                                 _euler(getattr(k, "rotation", (0, 0, 0))), COLLIDER))  # fmt: skip
    fluid = solvers.get("fluid")
    if fluid is not None:
        out["particles"] = np.asarray(fluid.positions())
        out["speeds"] = np.linalg.norm(fluid.v.numpy(), axis=1)
        out["spacing"] = scene.fluids[0].spacing if scene.fluids else 0.04
    else:
        out["fluid_blocks"] = [(f.name, np.asarray(f.lo, float), np.asarray(f.hi, float)) for f in scene.fluids]
    cloth = solvers.get("cloth")
    if cloth is not None:
        try:
            objects = getattr(cloth, "objects", {})
            for i, name in enumerate(objects):
                out["cloth"].append((name, np.asarray(cloth.positions(name), float),
                                     np.asarray(cloth.triangles(name), int), CLOTH[i % len(CLOTH)]))  # fmt: skip
            q = cloth.body_transforms()
            body_of = getattr(cloth, "body_of", {})
            for h in scene.hardware:
                if h.name in body_of and any(h.half_extents):
                    j = body_of[h.name]
                    out["boxes"].append((h.name, np.asarray(h.half_extents, float), q[j, :3], _quat(q[j, 3:]),
                                         HARDWARE))  # fmt: skip
        except Exception as e:  # noqa: BLE001 - a picture with a note beats no picture
            out["warnings"].append(f"cloth not drawn: {type(e).__name__}: {e}")
    else:
        for h in scene.hardware:
            if any(h.half_extents):
                out["boxes"].append((h.name, np.asarray(h.half_extents, float), np.asarray(h.position, float),
                                     _euler(h.rotation), HARDWARE))  # fmt: skip
    posed = set()
    try:  # characters, posed at this frame (the shared core's skin, or an imported package's body)
        from ..app.character_view import gather as characters

        for name, c in characters(engine).items():
            if c.get("mesh") is not None and len(c["mesh"]["triangles"]):
                out["cloth"].append((name, np.asarray(c["mesh"]["points"], float),
                                     np.asarray(c["mesh"]["triangles"], int), SKIN))  # fmt: skip
                posed.add(name)
    except Exception as e:  # noqa: BLE001
        out["warnings"].append(f"characters not drawn: {type(e).__name__}: {e}")
    for m in getattr(scene, "mesh_colliders", []):
        if m.name not in posed and m.points and m.triangles:
            out["colliders"].append((m.name, np.asarray(m.points, float) + np.asarray(m.position, float),
                                     np.asarray(m.triangles, int), COLLIDER))  # fmt: skip
    return out


def _bounds(scene, g) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    if scene.tank is not None:
        pts += [scene.tank.lo, scene.tank.hi]
    for _, half, pos, R, _c in g["boxes"]:
        pts += list((_CORNERS * half) @ R.T + pos)
    if g["particles"] is not None and len(g["particles"]):
        pts += [g["particles"].min(0), g["particles"].max(0)]
    for _, lo, hi in g["fluid_blocks"]:
        pts += [lo, hi]
    for _, p, _t, _c in g["cloth"] + g["colliders"]:
        if len(p):
            pts += [p.min(0), p.max(0)]
    if not pts:
        return np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.0])
    a = np.array(pts, float)
    a = a[np.isfinite(a).all(1)]
    if not len(a):
        return np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.0])
    return a.min(0), a.max(0)


def _decimate(tris: np.ndarray, limit: int) -> np.ndarray:
    return tris if len(tris) <= limit else tris[np.linspace(0, len(tris) - 1, limit).astype(int)]


def render_scene(engine, view: str = "persp", width: int = 1024, height: int | None = None,
                 path=None, labels: bool = True, title: str = "") -> dict:
    """Draw the scene as it is now (simulated state when built) to a PNG."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPen, QPolygonF

    from ..core.commands import CommandError

    if view not in VIEWS:
        raise CommandError(f"view must be one of {', '.join(VIEWS)}, not {view!r}")
    ensure_qt()
    w, h = clamp_size(width, height)
    scene, g = engine.scene, gather(engine)
    lo, hi = _bounds(scene, g)
    cam = _Cam(view, lo, hi, w, h)
    img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    grad = QLinearGradient(0, 0, 0, h)
    grad.setColorAt(0, QColor(BG_TOP))
    grad.setColorAt(1, QColor(BG_BOTTOM))
    p.fillRect(0, 0, w, h, grad)

    def line(a, b, colour, width_px=1.0):
        xy, z = cam.project([a, b])
        if (z > 0.01).all():
            p.setPen(QPen(QColor(colour), width_px))
            p.drawLine(QPointF(*xy[0]), QPointF(*xy[1]))

    # ground grid at z = 0, 0.1 m squares (the caption says so)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1], 0.5)) * 0.75 + 0.2
    c = cam.target
    step = 0.1 if span < 3 else 1.0
    n = int(span / step) + 1
    x0, y0 = round(c[0] / step) * step, round(c[1] / step) * step
    for i in range(-n, n + 1):
        major = round(x0 / step + i) % 5 == 0
        line((x0 + i * step, y0 - n * step, 0), (x0 + i * step, y0 + n * step, 0), GRID_MAJOR if major else GRID)
        major = round(y0 / step + i) % 5 == 0
        line((x0 - n * step, y0 + i * step, 0), (x0 + n * step, y0 + i * step, 0), GRID_MAJOR if major else GRID)

    tank_edges = []
    if scene.tank is not None:
        tlo, thi = np.array(scene.tank.lo), np.array(scene.tank.hi)
        corners = [np.array([x, y, z]) for x in (tlo[0], thi[0]) for y in (tlo[1], thi[1]) for z in (tlo[2], thi[2])]
        tank_edges = [(corners[a], corners[b]) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
        centre = (tlo + thi) / 2
        for a, b in tank_edges:  # back edges first, dim
            if np.linalg.norm((a + b) / 2 - cam.eye) > np.linalg.norm(centre - cam.eye):
                line(a, b, "#5a5a5a", 1.2)

    items = []  # (depth, polygon points, fill QColor, outline QColor | None) drawn back to front
    for name, half, pos, R, colour in g["boxes"]:
        world = (_CORNERS * half) @ R.T + pos
        xy, z = cam.project(world)
        if (z < 0.01).any():
            continue
        base = QColor(colour)
        for idx, nrm in _FACES:
            nrm = R @ np.array(nrm, float)
            ctr = world[list(idx)].mean(0)
            if np.dot(nrm, cam.eye - ctr) <= 0:
                continue
            sh = 0.45 + 0.55 * max(0.0, float(nrm @ _LIGHT))
            items.append((float((ctr - cam.eye) @ cam.f), xy[list(idx)],
                          QColor.fromRgbF(base.redF() * sh, base.greenF() * sh, base.blueF() * sh), QColor(0, 0, 0, 110)))
    for name, pts, tris, colour in g["cloth"] + g["colliders"]:
        if not len(tris):
            continue
        tris = _decimate(tris, MAX_TRIANGLES)
        a, b, cc = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        nrm = np.cross(b - a, cc - a)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        sh = 0.35 + 0.65 * np.abs(nrm @ _LIGHT)  # two-sided: cloth has no inside
        xy, z = cam.project(np.concatenate([a, b, cc]))
        k = len(tris)
        sxy = np.stack([xy[:k], xy[k:2 * k], xy[2 * k:]], 1)
        depth = (z[:k] + z[k:2 * k] + z[2 * k:]) / 3
        base = QColor(colour)
        edge = QColor(0, 0, 0, 40) if k < 4000 else None
        for i in np.nonzero((z[:k] > 0.01) & (z[k:2 * k] > 0.01) & (z[2 * k:] > 0.01))[0]:
            s = float(sh[i])
            items.append((float(depth[i]), sxy[i], QColor.fromRgbF(base.redF() * s, base.greenF() * s, base.blueF() * s),
                          edge))  # fmt: skip
    for name, flo, fhi in g["fluid_blocks"]:  # fluid not built yet: its block, see-through
        half, pos = (fhi - flo) / 2, (fhi + flo) / 2
        world = _CORNERS * half + pos
        xy, z = cam.project(world)
        if (z > 0.01).all():
            col = QColor(FLUID)
            col.setAlphaF(0.25)
            for idx, _n in _FACES:
                items.append((float((world[list(idx)].mean(0) - cam.eye) @ cam.f), xy[list(idx)], col, QColor(FLUID)))
    parts = g["particles"]
    if parts is not None and len(parts):
        sel = np.arange(len(parts))
        if len(parts) > MAX_PARTICLES:
            sel = np.linspace(0, len(parts) - 1, MAX_PARTICLES).astype(int)
        xy, z = cam.project(parts[sel])
        sp = g["speeds"][sel] if g["speeds"] is not None else np.zeros(len(sel))
        fc = QColor(FLUID)
        r_world = 0.45 * g["spacing"] * (1 + 0.6 * (len(parts) > MAX_PARTICLES))
        for i in np.nonzero(z > 0.01)[0]:
            t = min(1.0, float(sp[i]) / 1.5)
            col = QColor.fromRgbF(min(1.0, fc.redF() + (1 - fc.redF()) * t * 0.8),
                                  min(1.0, fc.greenF() + (1 - fc.greenF()) * t * 0.8),
                                  min(1.0, fc.blueF() + (1 - fc.blueF()) * t * 0.5), 0.35 + 0.4 * t)  # fmt: skip
            items.append((float(z[i]), (xy[i], max(1.0, r_world * cam.s / float(z[i]))), col, None))
    items.sort(key=lambda it: -it[0])
    for _d, geo, fill, edge in items:
        p.setBrush(fill)
        p.setPen(QPen(edge, 1.0) if edge is not None else Qt.NoPen)
        if isinstance(geo, tuple):
            p.drawEllipse(QPointF(*geo[0]), geo[1], geo[1])
        else:
            p.drawPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in geo]))
    if scene.tank is not None:
        for a, b in tank_edges:
            if np.linalg.norm((a + b) / 2 - cam.eye) <= np.linalg.norm(centre - cam.eye):
                line(a, b, TEXT_DIM, 1.4)

    font = QFont()
    font.setPixelSize(max(11, round(h / 48)))
    p.setFont(font)
    fm = p.fontMetrics()
    named = []
    if labels:  # names next to things: small vision models read labels far better than shapes
        for name, half, pos, _R, _c in g["boxes"]:
            named.append((name, pos + np.array([0, 0, half[2]])))
        for name, pts, _t, _c in g["cloth"]:
            if len(pts):
                named.append((name, pts[np.argmax(pts[:, 2])]))
        for name, flo, fhi in g["fluid_blocks"]:
            named.append((name, (flo + fhi) / 2))
        if parts is not None and len(parts) and scene.fluids:
            named.append((scene.fluids[0].name, parts[np.argmax(parts[:, 2])]))
        placed: list[QRectF] = []
        for name, at in named[:60]:
            xy, z = cam.project([at])
            if z[0] <= 0.01:
                continue
            tw, th = fm.horizontalAdvance(name) + 8, fm.height() + 2
            r = QRectF(xy[0][0] - tw / 2, xy[0][1] - th - 6, tw, th)
            for _ in range(6):  # nudge up past labels already placed
                if not any(r.intersects(o) for o in placed):
                    break
                r.translate(0, -th - 1)
            placed.append(r)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 150))
            p.drawRoundedRect(r, 3, 3)
            p.setPen(QColor(TEXT))
            p.drawText(r, Qt.AlignCenter, name)

    # orientation gizmo
    o = QPointF(34, h - 34)
    for axis, colour, label in (((1, 0, 0), "#ff5c7a", "X"), ((0, 1, 0), "#3ddc97", "Y"), ((0, 0, 1), "#4cc2ff", "Z")):
        a = np.array(axis, float)
        d = QPointF(float(a @ cam.r) * 20, -float(a @ cam.u) * 20)
        p.setPen(QPen(QColor(colour), 2))
        p.drawLine(o, o + d)
        p.drawText(o + d * 1.4 + QPointF(-4, 4), label)

    sim = engine.sim
    frame = sim.frame if sim is not None else 0
    t = sim.time if sim is not None else 0.0
    counts = []
    if scene.rigid_boxes:
        counts.append(f"{len(scene.rigid_boxes)} rigid")
    if parts is not None and len(parts):
        counts.append(f"{len(parts):,} fluid particles")
    elif scene.fluids:
        counts.append(f"{len(scene.fluids)} fluid (not built)")
    n_cloth = sum(1 for *_x, colour in g["cloth"] if colour != SKIN)
    n_char = len(g["cloth"]) - n_cloth
    if n_char:
        counts.append(f"{n_char} character{'s' if n_char > 1 else ''}")
    if n_cloth:
        counts.append(f"{n_cloth} cloth")
    elif scene.garments or scene.straps:
        counts.append(f"{len(scene.garments) + len(scene.straps)} cloth (not built)")
    head = (title + " · " if title else "") + f"frame {frame} · {t:.2f} s · {view} view"
    caption = head + (" · " + ", ".join(counts) if counts else "") + f" · grid {step:g} m"
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(0, 0, 0, 140))
    p.drawRect(QRectF(0, 0, w, fm.height() + 10))
    p.setPen(QColor(TEXT))
    p.drawText(QRectF(8, 0, w - 16, fm.height() + 10), Qt.AlignVCenter | Qt.AlignLeft, caption)
    p.end()
    return save(img, out_path(path, f"scene-{view}"), caption, frame=frame, view=view, warnings=g["warnings"],
                labelled=[n for n, _ in named])


# -- several pictures in one -----------------------------------------------------------------------------
def tile(paths: list[str], labels: list[str], cols: int, width: int, path=None, stem: str = "sheet",
         caption: str = "") -> dict:
    """Pictures in a grid, each with its label in a corner."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter

    ensure_qt()
    imgs = [QImage(str(x)) for x in paths]
    if any(i.isNull() for i in imgs):
        from ..core.commands import CommandError

        bad = [str(x) for x, i in zip(paths, imgs, strict=True) if i.isNull()]
        raise CommandError(f"cannot read {', '.join(bad)} as an image")
    cols = max(1, min(cols, len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    aspect = imgs[0].width() / max(1, imgs[0].height())
    W = min(width, MAX_EDGE)
    cw = (W - 4 * (cols + 1)) // cols
    ch = round(cw / aspect)
    H = rows * ch + 4 * (rows + 1)
    if H > MAX_EDGE:  # keep the long edge inside what a vision model looks at
        s = MAX_EDGE / H
        cw, ch = int(cw * s), int(ch * s)
        W, H = cols * cw + 4 * (cols + 1), rows * ch + 4 * (rows + 1)
    out = QImage(W, H, QImage.Format_ARGB32_Premultiplied)
    out.fill(QColor("#1d1d1d"))
    p = QPainter(out)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    font = QFont()
    font.setPixelSize(max(12, ch // 12))
    font.setBold(True)
    p.setFont(font)
    for k, (im, label) in enumerate(zip(imgs, labels, strict=True)):
        x, y = 4 + (k % cols) * (cw + 4), 4 + (k // cols) * (ch + 4)
        p.drawImage(QRectF(x, y, cw, ch), im)
        lw = p.fontMetrics().horizontalAdvance(label) + 12  # bottom right: clear of the axis gizmo
        r = QRectF(x + cw - lw - 4, y + ch - p.fontMetrics().height() - 8, lw, p.fontMetrics().height() + 4)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 170))
        p.drawRoundedRect(r, 3, 3)
        p.setPen(QColor(ACTIVE))
        p.drawText(r, Qt.AlignCenter, label)
    p.end()
    return save(out, out_path(path, stem), caption or " | ".join(labels), tiles=labels)


def compare(before: str, after: str, labels: tuple[str, str] = ("before", "after"), width: int = 1536,
            path=None) -> dict:
    """Before, after, and where they differ (changed pixels lit up), side by side."""
    from PySide6.QtGui import QImage

    ensure_qt()
    a, b = QImage(str(before)), QImage(str(after))
    if a.isNull() or b.isNull():
        from ..core.commands import CommandError

        raise CommandError(f"cannot read {before if a.isNull() else after} as an image")
    b = b.scaled(a.width(), a.height()).convertToFormat(QImage.Format_RGB32)
    a = a.convertToFormat(QImage.Format_RGB32)
    pa, pb = _pixels(a), _pixels(b)
    diff = np.abs(pa.astype(np.int16) - pb.astype(np.int16)).max(2)
    changed = diff > 24
    heat = (pb.astype(np.float32) * 0.25).astype(np.uint8)
    heat[changed] = np.array([0x28, 0xa0, 0xff], np.uint8)  # BGR order of Format_RGB32: orange
    tmp = out_path(None, "diff")
    _image(heat).save(str(tmp), "PNG")
    frac = float(changed.mean())
    if frac == 0:
        where = "no visible change"
    else:
        ys, xs = np.nonzero(changed)
        hh, ww = changed.shape
        cx, cy = xs.mean() / ww, ys.mean() / hh
        where = (f"{frac:.1%} of pixels changed, mostly {'top' if cy < 0.4 else 'bottom' if cy > 0.6 else 'middle'}-"
                 f"{'left' if cx < 0.4 else 'right' if cx > 0.6 else 'centre'}")
    out = tile([before, after, str(tmp)], [labels[0], labels[1], "changed"], 3, width, path, "compare",
               f"{labels[0]} | {labels[1]} | changed pixels in orange: {where}")
    tmp.unlink(missing_ok=True)
    out["changed_fraction"] = round(frac, 4)
    return out


def _pixels(img) -> np.ndarray:
    ptr = img.constBits()
    arr = np.frombuffer(ptr, np.uint8, count=img.sizeInBytes()).reshape(img.height(), img.bytesPerLine())
    return arr[:, : img.width() * 4].reshape(img.height(), img.width(), 4)[:, :, :3].copy()


def _image(bgr: np.ndarray):
    from PySide6.QtGui import QImage

    h, w, _ = bgr.shape
    rgba = np.concatenate([bgr, np.full((h, w, 1), 255, np.uint8)], 2).copy()
    return QImage(rgba.data, w, h, w * 4, QImage.Format_RGB32).copy()


# -- the node graph -----------------------------------------------------------------------------------------
def render_graph(graph: dict, width: int = 1536, path=None) -> dict:
    """The node graph as boxes and wires, with each node's type, its key settings and any problem in red.

    ``graph`` is what ``describe_graph`` returns."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen

    ensure_qt()
    nodes = graph.get("nodes", [])
    links = graph.get("links") or graph.get("edges") or []
    pos = {}
    for i, n in enumerate(nodes):
        xy = n.get("pos") or n.get("position")
        pos[n["id"]] = np.array(xy if xy else (220.0 * (i % 5), 140.0 * (i // 5)), float)
    NW, NH = 170.0, 56.0  # the node editor's width; a little shorter than its row spacing
    if pos:
        a = np.array(list(pos.values()))
        lo, hi = a.min(0) - 40, a.max(0) + np.array([NW, NH]) + 40
    else:
        lo, hi = np.zeros(2), np.array([400.0, 200.0])
    span = hi - lo
    w, h = clamp_size(width, None, aspect=max(0.5, min(3.0, span[0] / max(span[1], 1))))
    s = min(w / span[0], (h - 30) / span[1])
    img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    img.fill(QColor("#282828"))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)

    def at(xy):
        return QPointF(float((xy[0] - lo[0]) * s), float((xy[1] - lo[1]) * s + 30))

    issues = {}
    for msg in graph.get("warnings", []) + graph.get("errors", []):
        text = msg if isinstance(msg, str) else msg.get("message", str(msg))
        node = None if isinstance(msg, str) else msg.get("node")
        for nid in pos:
            if node == nid or (node is None and f"'{nid}'" in text):
                issues.setdefault(nid, text)
    for e in links:
        f, t = e.get("from"), e.get("to")
        if f in pos and t in pos:
            a, b = at(pos[f] + (NW, NH / 2)), at(pos[t] + (0, NH / 2))
            path_ = QPainterPath(a)
            dx = max(40.0, (b.x() - a.x()) / 2)
            path_.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
            coupling = "coupl" in str(e.get("in", "")) or "coupl" in str(e.get("out", ""))
            p.setPen(QPen(QColor(ACTIVE if coupling else "#9a9a9a"), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path_)
    title = QFont()
    title.setPixelSize(max(10, int(13 * s)))
    title.setBold(True)
    small = QFont()
    small.setPixelSize(max(9, int(10 * s)))
    for n in nodes:
        nid = n["id"]
        r = QRectF(at(pos[nid]), at(pos[nid] + (NW, NH)))
        bad = nid in issues
        p.setPen(QPen(QColor(ERROR if bad else "#1a1a1a"), 2.5 if bad else 1))
        p.setBrush(QColor("#3c3c3c"))
        p.drawRoundedRect(r, 5, 5)
        p.setBrush(QColor(_type_colour(n.get("type", ""))))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(r.x(), r.y(), r.width(), r.height() * 0.38), 5, 5)
        p.setFont(title)
        p.setPen(QColor("#111111"))
        p.drawText(r.adjusted(6, 0, -4, -r.height() * 0.62), Qt.AlignVCenter | Qt.AlignLeft, str(nid))
        p.setFont(small)
        p.setPen(QColor(TEXT))
        params = n.get("params", {})
        key = ", ".join(f"{k}={_short(v)}" for k, v in list(params.items())[:2])
        p.drawText(r.adjusted(6, r.height() * 0.40, -4, -2), Qt.AlignLeft | Qt.TextWordWrap,
                   f"{n.get('type', '')}  {key}" if key else n.get("type", ""))
    p.setFont(small)
    p.setPen(QColor(TEXT))
    caption = f"node graph: {len(nodes)} nodes, {len(links)} wires" + (
        f"; {len(issues)} with problems (red): " + "; ".join(f"{k}: {v}" for k, v in issues.items()) if issues else "")
    p.drawText(QRectF(8, 4, w - 16, 24), Qt.AlignVCenter | Qt.AlignLeft, caption[:200])
    p.end()
    return save(img, out_path(path, "graph"), caption, problems=issues)


def _type_colour(t: str) -> str:
    if "solver" in t:
        return "#e0a040"
    if t in ("output",):
        return "#a0a0a0"
    if any(k in t for k in ("fluid", "tank")):
        return FLUID
    if any(k in t for k in ("box", "rigid")):
        return RIGID
    return "#8fd694"


def _short(v) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, list | tuple):
        return "(" + ", ".join(_short(x) for x in v[:3]) + (", …" if len(v) > 3 else "") + ")"
    s = str(v)
    return s if len(s) < 18 else s[:16] + "…"
