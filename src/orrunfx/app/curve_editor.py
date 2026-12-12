# SPDX-License-Identifier: GPL-3.0-or-later
"""The Curves editor: a node's animated channels as curves over frames (Blender's Graph Editor, Houdini's
Animation Editor).

Keys are diamonds. Drag a key to move it (Shift: value only, Ctrl: frame only); double-click on a channel's
curve to add a key there; right-click a key to change its interpolation or delete it; X deletes the selected
key. With several channels each is scaled to fit (N toggles, like Blender's Normalize). Expression
channels draw as dashed curves (they cannot be dragged: edit the expression). Home frames everything.

Like every editor here, it only reports edits: the window turns them into the ``set_keyframes``,
``set_keyframe`` and ``delete_keyframe`` commands an agent can call too.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QWidget

from ..core.animation import INTERPOLATIONS
from .theme import TOKENS

CHANNEL_COLOURS = ("#ffc857", "#c9a7ff", "#f59ac8", "#4cc2ff", "#e6e6e6", "#ff9f5a", "#9be564", "#b8b8ff")
AXIS_COLOURS = {"x": "#ff5c5c", "y": "#7bd88f", "z": "#6cb6ff"}  # Blender's axis colours
KEY_R = 6.0
MARGIN = 36.0


class CurveEditor(QWidget):
    keysEdited = Signal(str, str, list)  # node, channel, new keys
    keyAdded = Signal(str, str, float, float)  # node, channel, frame, value
    keyDeleted = Signal(str, str, float)  # node, channel, frame
    frameRequested = Signal(int)  # click on the ruler: move the playhead
    message = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.node: str | None = None
        self.channels: dict[str, dict] = {}  # channel -> {"keys": [...], "expression": str|None, "samples": [...]}
        self.frame = 0
        self.view = [0.0, 48.0, -1.0, 1.0]  # frame min/max, value min/max
        self._drag = None  # (channel, key index, start mouse, original keys)
        self._pan = None
        self.selected: tuple[str, int] | None = None
        self.user_view = False
        self.normalize = True  # with several channels, each is scaled to -1..1 so all are readable
        self.ranges: dict[str, tuple[float, float]] = {}

    # -- model ----------------------------------------------------------------------------------------
    def set_channels(self, node: str | None, channels: dict[str, dict], frame_range: tuple[float, float]) -> None:
        if node != self.node:
            self.user_view = False
            self.selected = None
        self.node, self.channels = node, channels
        self._ranges()
        if not self.user_view:
            self.frame_all(frame_range)
        self.update()

    def set_frame(self, frame: int) -> None:
        if frame != self.frame:
            self.frame = frame
            self.update()

    def _ranges(self) -> None:
        self.ranges = {}
        for chan, c in self.channels.items():
            vals = [v for _, v in c.get("samples", [])] + [k[1] for k in c.get("keys", [])]
            lo, hi = (min(vals), max(vals)) if vals else (-1.0, 1.0)
            if hi - lo < 1e-9:
                lo, hi = lo - 1.0, hi + 1.0
            self.ranges[chan] = (lo, hi)

    @property
    def normalized(self) -> bool:
        return self.normalize and len(self.channels) > 1

    def norm(self, chan: str | None, v: float) -> float:
        if not self.normalized or chan is None:
            return v
        lo, hi = self.ranges.get(chan, (-1.0, 1.0))
        return (v - lo) / (hi - lo) * 2 - 1

    def denorm(self, chan: str | None, v: float) -> float:
        if not self.normalized or chan is None:
            return v
        lo, hi = self.ranges.get(chan, (-1.0, 1.0))
        return (v + 1) / 2 * (hi - lo) + lo

    def set_normalize(self, on: bool) -> None:
        self.normalize = on
        self.user_view = False
        self.frame_all()

    def frame_all(self, frame_range: tuple[float, float] | None = None) -> None:
        f0, f1 = frame_range or (self.view[0], self.view[1])
        vals = [self.norm(ch, v) for ch, c in self.channels.items() for _, v in c.get("samples", [])]
        vals += [self.norm(ch, k[1]) for ch, c in self.channels.items() for k in c.get("keys", [])]
        frames = [k[0] for c in self.channels.values() for k in c.get("keys", [])]
        if frames:
            f0, f1 = min(f0, *frames), max(f1, *frames)
        lo, hi = (min(vals), max(vals)) if vals else (-1.0, 1.0)
        if hi - lo < 1e-6:
            lo, hi = lo - 1.0, hi + 1.0
        pad = (hi - lo) * 0.12
        self.view = [float(f0), float(max(f1, f0 + 1)), lo - pad, hi + pad]
        self.update()

    # -- mapping ---------------------------------------------------------------------------------------
    def _plot(self) -> QRectF:
        return QRectF(MARGIN + 18, 20, max(10.0, self.width() - MARGIN - 30), max(10.0, self.height() - 34))

    def to_px(self, f: float, v: float, chan: str | None = None) -> QPointF:
        r = self._plot()
        f0, f1, v0, v1 = self.view
        v = self.norm(chan, v)
        return QPointF(r.left() + (f - f0) / (f1 - f0) * r.width(), r.bottom() - (v - v0) / (v1 - v0) * r.height())

    def from_px(self, p: QPointF, chan: str | None = None) -> tuple[float, float]:
        r = self._plot()
        f0, f1, v0, v1 = self.view
        v = v0 + (r.bottom() - p.y()) / r.height() * (v1 - v0)
        return f0 + (p.x() - r.left()) / r.width() * (f1 - f0), self.denorm(chan, v)

    def colour(self, channel: str, i: int) -> QColor:
        axis = channel.rpartition(".")[2] if "." in channel else ""
        return QColor(AXIS_COLOURS.get(axis, CHANNEL_COLOURS[i % len(CHANNEL_COLOURS)]))

    def key_at(self, p: QPointF) -> tuple[str, int] | None:
        for chan, c in self.channels.items():
            for i, k in enumerate(c.get("keys", [])):
                q = self.to_px(k[0], k[1], chan)
                if abs(q.x() - p.x()) <= KEY_R + 3 and abs(q.y() - p.y()) <= KEY_R + 3:
                    return chan, i
        return None

    def curve_at(self, p: QPointF) -> str | None:
        f, _ = self.from_px(p)
        best, dist = None, 12.0
        for chan, c in self.channels.items():
            s = c.get("samples", [])
            if not s:
                continue
            j = min(range(len(s)), key=lambda i: abs(s[i][0] - f))
            d = abs(self.to_px(*s[j], chan).y() - p.y())
            if d < dist:
                best, dist = chan, d
        return best

    # -- drawing ---------------------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = TOKENS
        p.fillRect(self.rect(), QColor(t["bg.input"]))
        r = self._plot()
        f0, f1, v0, v1 = self.view
        font = QFont(p.font())
        font.setPixelSize(t["size.xs"])
        p.setFont(font)
        # grid: frames along x, values along y
        fstep = _nice((f1 - f0) / max(2, r.width() / 70))
        vstep = _nice((v1 - v0) / max(2, r.height() / 36))
        p.setPen(QPen(QColor(t["border"]), 1))
        f = math.ceil(f0 / fstep) * fstep
        while f <= f1:
            x = self.to_px(f, 0).x()
            p.setPen(QPen(QColor(t["border"]), 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(QColor(t["text.faint"]))
            p.drawText(QRectF(x - 30, 2, 60, 16), Qt.AlignCenter, f"{f:g}")
            f += fstep
        v = math.ceil(v0 / vstep) * vstep
        while v <= v1:
            y = self.to_px(0, v).y()
            p.setPen(QPen(QColor(t["border"]), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(t["text.faint"]))
            if not self.normalized:  # normalized curves share no single value scale
                p.drawText(QRectF(0, y - 8, MARGIN + 12, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.4g}")
            v += vstep
        if not self.channels:
            p.setPen(QColor(t["text.faint"]))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Select an animated node. Key a parameter with its ◇ button in Properties,\n"
                       "or right-click a field to add an expression.")
        p.setClipRect(r.adjusted(-KEY_R - 2, -KEY_R - 2, KEY_R + 2, KEY_R + 2))
        for i, (chan, c) in enumerate(self.channels.items()):
            col = self.colour(chan, i)
            s = c.get("samples", [])
            if len(s) > 1:
                path = QPainterPath(self.to_px(*s[0], chan))
                for fv in s[1:]:
                    path.lineTo(self.to_px(*fv, chan))
                pen = QPen(col, 2.0)
                if c.get("expression"):
                    pen.setStyle(Qt.DashLine)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
            for j, k in enumerate(c.get("keys", [])):
                q = self.to_px(k[0], k[1], chan)
                sel = self.selected == (chan, j)
                p.setPen(QPen(QColor(0, 0, 0, 200), 1.2))
                p.setBrush(QColor("#ffbe33") if sel else QColor(t["text"]))
                p.drawPolygon(QPolygonF([q + QPointF(0, -KEY_R), q + QPointF(KEY_R, 0), q + QPointF(0, KEY_R),
                                         q + QPointF(-KEY_R, 0)]))
        p.setClipping(False)
        # legend
        x = r.left() + 6
        for i, chan in enumerate(self.channels):
            p.setPen(self.colour(chan, i))
            label = chan + (" (expression)" if self.channels[chan].get("expression") else "")
            if self.normalized:
                lo, hi = self.ranges[chan]
                label += f"  {lo:.3g}…{hi:.3g}"
            p.drawText(QRectF(x, r.top() + 2, 220, 16), Qt.AlignLeft | Qt.AlignVCenter, label)
            x += p.fontMetrics().horizontalAdvance(label) + 16
        # playhead
        px = self.to_px(self.frame, 0).x()
        if r.left() <= px <= r.right():
            p.setPen(QPen(QColor(t["tl.playhead"]), 2))
            p.drawLine(QPointF(px, 0), QPointF(px, self.height()))
        p.end()

    # -- interaction -----------------------------------------------------------------------------------
    def mousePressEvent(self, e):
        pos = e.position()
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and e.modifiers() & Qt.AltModifier):
            self._pan = (pos, list(self.view))
            self.user_view = True
            return
        if e.button() == Qt.RightButton:
            hit = self.key_at(pos)
            if hit:
                self.selected = hit
                self.update()
                self.key_menu(*hit).popup(e.globalPosition().toPoint())
            return
        if e.button() != Qt.LeftButton:
            return
        if pos.y() < self._plot().top():
            self.frameRequested.emit(round(self.from_px(pos)[0]))
            return
        hit = self.key_at(pos)
        self.selected = hit
        if hit:
            chan, i = hit
            self._drag = (chan, i, pos, [list(k) for k in self.channels[chan]["keys"]], e.modifiers())
        self.update()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._pan is not None:
            start, view = self._pan
            r = self._plot()
            df = (pos.x() - start.x()) / r.width() * (view[1] - view[0])
            dv = (pos.y() - start.y()) / r.height() * (view[3] - view[2])
            self.view = [view[0] - df, view[1] - df, view[2] + dv, view[3] + dv]
            self.update()
            return
        if self._drag is None:
            self.setCursor(Qt.PointingHandCursor if self.key_at(pos) else Qt.ArrowCursor)
            return
        chan, i, start, orig, mods = self._drag
        f0, v0 = self.from_px(start, chan)
        f1, v1 = self.from_px(pos, chan)
        keys = [list(k) for k in orig]
        df = 0.0 if mods & Qt.ShiftModifier else round(f1 - f0)
        dv = 0.0 if mods & Qt.ControlModifier else v1 - v0
        new_f = orig[i][0] + df
        if any(k[0] == new_f for j, k in enumerate(orig) if j != i):
            return  # never drop a key onto another
        keys[i] = [new_f, orig[i][1] + dv, orig[i][2]]
        self.channels[chan] = {**self.channels[chan], "keys": sorted(keys, key=lambda k: k[0])}
        self.selected = (chan, self.channels[chan]["keys"].index(keys[i]))
        self.update()

    def mouseReleaseEvent(self, e):
        if self._pan is not None:
            self._pan = None
            return
        if self._drag is not None:
            chan, _, start, orig, _ = self._drag
            self._drag = None
            keys = self.channels[chan]["keys"]
            if keys != orig and self.node:
                self.keysEdited.emit(self.node, chan, [list(k) for k in keys])

    def mouseDoubleClickEvent(self, e):
        if e.button() != Qt.LeftButton or not self.node:
            return
        chan = self.curve_at(e.position())
        if chan is None:
            self.message.emit("Double-click on a curve to add a key there")
            return
        if self.channels[chan].get("expression") and not self.channels[chan].get("keys"):
            self.message.emit(f"{chan} is driven by an expression; edit it in Properties")
            return
        f, _ = self.from_px(e.position())
        f = float(round(f))
        s = self.channels[chan]["samples"]
        v = min(s, key=lambda fv: abs(fv[0] - f))[1] if s else 0.0
        self.keyAdded.emit(self.node, chan, f, v)

    def wheelEvent(self, e):
        k = 0.87 ** (e.angleDelta().y() / 120.0)
        f, v = self.from_px(e.position())
        f0, f1, v0, v1 = self.view
        if e.modifiers() & Qt.ControlModifier:  # values only
            self.view = [f0, f1, v + (v0 - v) * k, v + (v1 - v) * k]
        else:
            self.view = [f + (f0 - f) * k, f + (f1 - f) * k, v0, v1]
        self.user_view = True
        self.update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Home, Qt.Key_F):
            self.user_view = False
            self.frame_all()
        elif e.key() == Qt.Key_N:
            self.set_normalize(not self.normalize)
        elif e.key() in (Qt.Key_X, Qt.Key_Delete) and self.selected and self.node:
            chan, i = self.selected
            self.selected = None
            self.keyDeleted.emit(self.node, chan, float(self.channels[chan]["keys"][i][0]))
        else:
            super().keyPressEvent(e)

    def key_menu(self, chan: str, i: int) -> QMenu:
        m = QMenu(self)
        key = self.channels[chan]["keys"][i]
        m.addSection(f"{chan} @ frame {key[0]:g}")
        for interp in INTERPOLATIONS:
            a = m.addAction(interp.capitalize(), lambda it=interp: self._set_interp(chan, i, it))
            a.setCheckable(True)
            a.setChecked(key[2] == interp)
        m.addSeparator()
        m.addAction("Delete key", lambda: self.keyDeleted.emit(self.node, chan, float(key[0])))
        return m

    def _set_interp(self, chan: str, i: int, interp: str) -> None:
        keys = [list(k) for k in self.channels[chan]["keys"]]
        keys[i][2] = interp
        if self.node:
            self.keysEdited.emit(self.node, chan, keys)


def _nice(x: float) -> float:
    """A round grid step near x: 1, 2 or 5 times a power of ten."""
    if x <= 0 or not math.isfinite(x):
        return 1.0
    e = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if x <= m * e:
            return m * e
    return 10 * e
