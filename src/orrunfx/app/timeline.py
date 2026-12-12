# SPDX-License-Identifier: GPL-3.0-or-later
"""The timeline ruler: frame ticks, playback range, per-solver cache lanes,
markers and a draggable playhead, painted in one widget.

It keeps the QSlider-style API the window already uses (value, setValue,
setRange, valueChanged, cached_to) so it can replace the old slider.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from .theme import TOKENS

LABEL_STEPS = (1, 2, 5, 10, 12, 24, 48, 96, 120, 240, 480, 960, 1200, 2400, 4800, 9600)
MIN_LABEL_PX = 56
PAD = 12  # px left and right of frame 0 and the last frame
RULER_H = 24
LANE_H = 5
LANE_GAP = 3


def label_step(px_per_frame: float, fps: float = 24.0) -> int:
    """Frames between labelled ticks: the smallest 'nice' step at least MIN_LABEL_PX apart.

    Multiples of the frame rate are preferred so labels land on whole seconds.
    """
    nice = sorted(set(LABEL_STEPS) | {int(fps) * k for k in (1, 2, 5, 10, 20, 50) if fps >= 1})
    for s in nice:
        if s * px_per_frame >= MIN_LABEL_PX:
            return s
    return nice[-1]


class TimelineWidget(QWidget):
    valueChanged = Signal(int)  # playhead moved by the user
    rangeChanged = Signal(int, int)  # playback in/out moved by the user
    markerActivated = Signal(int)  # double-click: add or rename a marker at this frame

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(RULER_H + 2 * (LANE_H + LANE_GAP) + 8)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self._min, self._max = 0, 240
        self._value = 0
        self.range_in, self.range_out = 0, 240
        self.cached_to = 0  # frames 0..cached_to are cached (contiguous)
        self.has_cache = False
        self.cooking_to: int | None = None
        self.lanes: list[tuple[str, str]] = []  # (label, colour token) per solver
        self.markers: list[dict] = []  # {"frame", "name", "note"}
        self.keyframes: list[float] = []  # keys of the node being looked at, drawn as diamonds
        self.fps = 24.0
        self._drag: str | None = None  # "playhead", "in", "out"

    # -- QSlider-like API -------------------------------------------------------------
    def value(self) -> int:
        return self._value

    def setValue(self, v: int) -> None:
        v = max(self._min, min(self._max, int(v)))
        if v != self._value:
            self._value = v
            self.update()
            if not self.signalsBlocked():
                self.valueChanged.emit(v)

    def setRange(self, lo: int, hi: int) -> None:
        self._min, self._max = int(lo), max(int(lo) + 1, int(hi))
        self.range_in = max(self._min, min(self.range_in, self._max - 1))
        self.range_out = min(self._max, max(self.range_out, self.range_in + 1))
        self.setValue(self._value)
        self.update()

    def maximum(self) -> int:
        return self._max

    def set_play_range(self, a: int, b: int) -> None:
        a = max(self._min, min(int(a), self._max - 1))
        b = max(a + 1, min(int(b), self._max))
        if (a, b) != (self.range_in, self.range_out):
            self.range_in, self.range_out = a, b
            self.update()
            self.rangeChanged.emit(a, b)

    # -- geometry ----------------------------------------------------------------------
    def px_per_frame(self) -> float:
        return (self.width() - 2 * PAD) / max(1, self._max - self._min)

    def x_of(self, frame: float) -> float:
        return PAD + (frame - self._min) * self.px_per_frame()

    def frame_at(self, x: float) -> int:
        return max(self._min, min(self._max, round((x - PAD) / self.px_per_frame() + self._min)))

    def marker_at(self, x: float, y: float) -> dict | None:
        if y > RULER_H:
            return None
        for m in self.markers:
            if abs(self.x_of(m["frame"]) - x) <= 5:
                return m
        return None

    # -- painting --------------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        t = TOKENS
        p.fillRect(self.rect(), QColor(t["bg.input"]))

        # playback range: everything outside it is dimmed
        xa, xb = self.x_of(self.range_in), self.x_of(self.range_out)
        outside = QColor(0, 0, 0, 150)
        p.fillRect(QRectF(0, 0, xa, h), outside)
        p.fillRect(QRectF(xb, 0, w - xb, h), outside)

        # ruler ticks and labels
        step = label_step(self.px_per_frame(), self.fps)
        minor = max(1, step // (5 if step % 5 == 0 else 4 if step % 4 == 0 else 2 if step % 2 == 0 else step))
        font = QFont(p.font())
        font.setPixelSize(t["size.xs"])
        p.setFont(font)
        faint, dim = QColor(t["text.faint"]), QColor(t["border.strong"])
        f = self._min - self._min % minor
        while f <= self._max:
            x = self.x_of(f)
            major = f % step == 0
            p.setPen(QPen(faint if major else dim, 1))
            p.drawLine(QPointF(x, RULER_H - (9 if major else 4)), QPointF(x, RULER_H))
            if major and x + 4 + p.fontMetrics().horizontalAdvance(str(f)) < w:
                p.drawText(QRectF(x + 3, 2, 60, 14), Qt.AlignLeft | Qt.AlignVCenter, str(f))
            f += minor
        p.setPen(QPen(QColor(t["border"]), 1))
        p.drawLine(QPointF(0, RULER_H + 0.5), QPointF(w, RULER_H + 0.5))

        # cache lanes, one per solver
        y = RULER_H + LANE_GAP + 1
        for _, token in self.lanes or [("", "state.cached")]:
            base = QColor(t[token])
            empty = QColor(base)
            empty.setAlpha(28)
            p.setPen(Qt.NoPen)
            p.setBrush(empty)
            p.drawRoundedRect(QRectF(self.x_of(self._min), y, self.x_of(self._max) - self.x_of(self._min), LANE_H), 2, 2)
            if self.has_cache:
                p.setBrush(base)
                p.drawRoundedRect(QRectF(self.x_of(self._min), y, max(2.0, self.x_of(self.cached_to) - self.x_of(self._min)), LANE_H), 2, 2)
            if self.cooking_to is not None and self.cooking_to > self.cached_to:
                c = QColor(t["state.cooking"])
                c.setAlpha(110)
                p.setBrush(c)
                x0 = self.x_of(self.cached_to)
                p.drawRect(QRectF(x0, y, self.x_of(self.cooking_to) - x0, LANE_H))
            y += LANE_H + LANE_GAP

        # in / out handles
        acc = QColor(t["text.dim"])
        p.setBrush(acc)
        p.setPen(Qt.NoPen)
        for x, sign in ((xa, 1), (xb, -1)):
            p.drawPolygon(QPolygonF([QPointF(x, RULER_H - 10), QPointF(x, RULER_H), QPointF(x + 7 * sign, RULER_H)]))

        # markers: small flags on the ruler
        for m in self.markers:
            x = self.x_of(m["frame"])
            c = QColor(t["tl.marker"])
            c.setAlpha(200)
            p.setPen(QPen(c, 1))
            p.drawLine(QPointF(x, 2), QPointF(x, h - 2))
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawPolygon(QPolygonF([QPointF(x, 2), QPointF(x + 7, 5), QPointF(x, 8)]))

        # keyframes of the selected node: diamonds along the bottom of the ruler (Blender's timeline keys)
        if self.keyframes:
            p.setPen(QPen(QColor(0, 0, 0, 200), 1))
            r = 5.0
            yk = RULER_H - r - 1
            for f in self.keyframes:
                xk = self.x_of(f)
                p.setBrush(QColor("#ffbe33") if f == self._value else QColor(t["text"]))
                p.drawPolygon(QPolygonF([QPointF(xk, yk - r), QPointF(xk + r, yk), QPointF(xk, yk + r),
                                         QPointF(xk - r, yk)]))

        # playhead
        x = self.x_of(self._value)
        a = QColor(t["tl.playhead"])
        p.setPen(QPen(a, 2))
        p.drawLine(QPointF(x, 0), QPointF(x, h))
        p.setPen(Qt.NoPen)
        p.setBrush(a)
        p.drawPolygon(QPolygonF([QPointF(x - 5, 0), QPointF(x + 5, 0), QPointF(x, 7)]))
        p.end()

    # -- interaction ---------------------------------------------------------------------------
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        x, y = e.position().x(), e.position().y()
        near_in = abs(x - self.x_of(self.range_in)) <= 6 and y <= RULER_H
        near_out = abs(x - self.x_of(self.range_out)) <= 6 and y <= RULER_H
        if near_in or near_out:
            self._drag = "in" if near_in and (not near_out or x < self.x_of(self.range_in)) else "out"
            return
        self._drag = "playhead"
        self.setValue(self.frame_at(x))

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        if self._drag == "playhead":
            self.setValue(self.frame_at(x))
        elif self._drag == "in":
            self.set_play_range(self.frame_at(x), self.range_out)
        elif self._drag == "out":
            self.set_play_range(self.range_in, self.frame_at(x))
        else:
            m = self.marker_at(x, y)
            if m:
                tip = f"{m['name'] or 'Marker'}  ·  frame {m['frame']}" + (f"\n{m['note']}" if m.get("note") else "")
                QToolTip.showText(e.globalPosition().toPoint(), tip, self)
            near = y <= RULER_H and min(abs(x - self.x_of(self.range_in)), abs(x - self.x_of(self.range_out))) <= 6
            self.setCursor(Qt.SizeHorCursor if near else Qt.ArrowCursor)

    def mouseReleaseEvent(self, _):
        self._drag = None

    def mouseDoubleClickEvent(self, e):
        m = self.marker_at(e.position().x(), e.position().y())
        self.markerActivated.emit(m["frame"] if m else self.frame_at(e.position().x()))
