# SPDX-License-Identifier: GPL-3.0-or-later
"""The start screen: what a new user sees instead of an empty grid.

A Blender-style splash drawn over the window (the app is already there behind
it): start a new scene from a template, open a recent one, say what you mostly
work on (that picks the workspace the app opens in), and see at a glance whether
this PC is ready (GPU, components). Esc, a click outside the card, or any choice
closes it; "Show at startup" turns it off for good (Help > Start Screen brings it
back). See docs/UI_DESIGN.md, phase U2.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPixmap, QRadialGradient
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .icons import icon
from .theme import TOKENS

# What "I mostly work with…" means: the label, and the workspace the app then opens in.
FOCUS = (("fx", "Effects", "Layout", None),
         ("poly", "Poly characters", "Poly", "pipe.poly"),
         ("splat", "Splat characters", "Splat", "pipe.splat"),
         ("all", "All of it", "Layout", None))  # fmt: skip
MAX_RECENT = 6
DOCS = "https://github.com/ToraEch/orrun-fx/blob/main/docs/"
LEARN = (("Quick start", DOCS + "../README.md"), ("Using it from an AI agent (optional)", DOCS + "AGENTS.md"),
         ("Interface and shortcuts", DOCS + "UI_DESIGN.md"))  # fmt: skip


@dataclass
class Check:
    """One line under "This PC": ok, warn or bad, with a short text and, for warn or bad, a fix action."""

    state: str
    text: str
    action: str = ""  # button text, empty for none
    run: Callable[[], None] | None = None


# -- recent scenes (kept in the app's settings, with a small thumbnail each) ------------------------
def _key(path: str) -> str:
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]


def recent_scenes(settings) -> list[dict]:
    if settings is None:
        return []
    out = []
    for path in settings.value("recent/paths", []) or []:
        thumb = settings.value(f"recent/thumbs/{_key(path)}")
        out.append({"path": path, "name": Path(path).stem, "thumb": thumb, "exists": Path(path).exists()})
    return out


def add_recent(settings, path: str, thumb: QPixmap | None = None) -> None:
    """Put path first in the recent list (with a thumbnail of the view, when given)."""
    if settings is None:
        return
    paths = [p for p in (settings.value("recent/paths", []) or []) if p != path]
    paths.insert(0, path)
    for old in paths[MAX_RECENT:]:
        settings.remove(f"recent/thumbs/{_key(old)}")
    settings.setValue("recent/paths", paths[:MAX_RECENT])
    if thumb is not None and not thumb.isNull():
        data = QByteArray()
        from PySide6.QtCore import QBuffer

        buf = QBuffer(data)
        buf.open(QBuffer.WriteOnly)
        thumb.scaled(320, 200, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation).save(buf, "JPG", 85)
        settings.setValue(f"recent/thumbs/{_key(path)}", data)


class _Banner(QWidget):
    """The top of the card: a calm water-and-light picture drawn in code (no image files to ship)."""

    def __init__(self, version: str):
        super().__init__()
        self.version = version
        self.setFixedHeight(170)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(r.adjusted(0, 0, 0, 12), 12, 12)
        p.setClipPath(clip)
        g = QRadialGradient(r.width() * 0.3, r.height() * 1.15, r.width() * 0.75)
        g.setColorAt(0.0, QColor("#2b6a8f"))
        g.setColorAt(0.45, QColor("#163447"))
        g.setColorAt(1.0, QColor("#0f1a22"))
        p.fillRect(r, g)
        w, h = r.width(), r.height()
        for alpha, y0, amp in ((60, 0.70, 0.07), (95, 0.80, 0.05)):
            path = QPainterPath()
            path.moveTo(0, h * y0)
            for i in range(1, 9):
                x = w * i / 8
                path.quadTo(x - w / 16, h * (y0 + (amp if i % 2 else -amp)), x, h * y0)
            path.lineTo(w, h)
            path.lineTo(0, h)
            c = QColor(TOKENS["solver.fluid"])
            c.setAlpha(alpha)
            p.fillPath(path, c)
        # a box floating on the swell, in the rigid-body colour
        p.save()
        p.translate(w * 0.72, h * 0.6)
        p.rotate(-12)
        p.setBrush(QColor(TOKENS["solver.rigid"]))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(-24, -24, 48, 48), 4, 4)
        p.restore()
        light = QLinearGradient(0, 0, 0, h)
        light.setColorAt(0, QColor(255, 255, 255, 18))
        light.setColorAt(1, QColor(255, 255, 255, 0))
        p.fillRect(r, light)
        p.setClipping(False)
        f = p.font()
        f.setPixelSize(34)
        f.setWeight(f.Weight.Bold)
        p.setFont(f)
        p.setPen(QColor(TOKENS["text.hi"]))
        p.drawText(QRectF(28, h - 86, w, 44), Qt.AlignLeft | Qt.AlignVCenter, "orrun")
        fm = p.fontMetrics()
        x = 28 + fm.horizontalAdvance("orrun")
        p.setPen(QColor(TOKENS["active"]))
        p.drawText(QRectF(x, h - 86, w, 44), Qt.AlignLeft | Qt.AlignVCenter, "·")
        x += fm.horizontalAdvance("·")
        p.setPen(QColor(TOKENS["text.hi"]))
        p.drawText(QRectF(x, h - 86, w, 44), Qt.AlignLeft | Qt.AlignVCenter, "fx")
        f.setPixelSize(13)
        f.setWeight(f.Weight.Normal)
        p.setFont(f)
        p.setPen(QColor(TOKENS["text.dim"]))
        p.drawText(QRectF(30, h - 44, w, 20), Qt.AlignLeft | Qt.AlignVCenter,
                   f"Simulation and characters for film  ·  version {self.version}")


class _RecentTile(QToolButton):
    def __init__(self, item: dict):
        super().__init__()
        self.item = item
        self.setObjectName("recentTile")
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setIconSize(QSize(160, 100))
        pm = QPixmap()
        if item.get("thumb") is not None:
            pm.loadFromData(item["thumb"])
        if pm.isNull():
            pm = QPixmap(160, 100)
            pm.fill(QColor(TOKENS["bg.input"]))
            p = QPainter(pm)
            p.setPen(QColor(TOKENS["text.faint"]))
            p.drawText(pm.rect(), Qt.AlignCenter, "no preview")
            p.end()
        self.setIcon(pm.scaled(160, 100, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))
        self.setText(item["name"] if item.get("exists", True) else f"{item['name']} (missing)")
        self.setEnabled(item.get("exists", True))
        self.setToolTip(item["path"])
        self.setCursor(Qt.PointingHandCursor)


class StartScreen(QWidget):
    """Overlay over the main window. Signals carry what the user picked; the window acts on them."""

    newScene = Signal()
    presetPicked = Signal(str)
    openRequested = Signal()
    recentPicked = Signal(str)
    importCharacter = Signal()
    focusPicked = Signal(str)  # a FOCUS key
    closed = Signal()

    def __init__(self, parent: QWidget, presets: list[tuple[str, str, str]], recent: list[dict],
                 checks: list[Check], focus: str | None, show_at_start: bool, version: str,
                 backdrop: QPixmap | None = None):
        """presets: (key, label, description); focus: the saved FOCUS key, or None the first time."""
        # a still of the window behind, dimmed (a GPU viewport does not show through a translucent widget)
        backdrop = backdrop if backdrop is not None else parent.grab()
        super().__init__(parent)
        self.backdrop = backdrop
        self.setObjectName("startOverlay")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.card = QFrame(self)
        self.card.setObjectName("startCard")
        self.card.setFixedSize(980, 540)
        outer = QVBoxLayout(self.card)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(_Banner(version))
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        outer.addLayout(body, 1)

        # -- new
        col_w, col = self._column("New scene", 250)
        self.new_buttons: dict[str, QPushButton] = {}
        b = self._item("Empty scene", "file_new", "Ctrl+N", primary=True)
        b.clicked.connect(lambda: self._pick(self.newScene.emit))
        col.addWidget(b)
        self.new_buttons["empty"] = b
        for key, label, desc in presets:
            b = self._item(label, "preset", "")
            b.setToolTip(desc)
            b.clicked.connect(lambda _=False, k=key: self._pick(lambda: self.presetPicked.emit(k)))
            col.addWidget(b)
            self.new_buttons[key] = b
        b = self._item("Import character…", "import", "Ctrl+I")
        b.clicked.connect(lambda: self._pick(self.importCharacter.emit))
        col.addWidget(b)
        self.new_buttons["character"] = b
        b = self._item("Open scene…", "file_folder", "Ctrl+O")
        b.clicked.connect(lambda: self._pick(self.openRequested.emit))
        col.addWidget(b)
        self.new_buttons["open"] = b
        col.addStretch(1)
        body.addWidget(col_w)

        # -- recent + focus
        mid_w, mid = self._column("Recent", 0, divider=True)
        self.recent_tiles: list[_RecentTile] = []
        grid = QGridLayout()
        grid.setSpacing(12)
        for i, item in enumerate(recent[:MAX_RECENT]):
            t = _RecentTile(item)
            t.clicked.connect(lambda _=False, p=item["path"]: self._pick(lambda: self.recentPicked.emit(p)))
            grid.addWidget(t, i // 3, i % 3)
            self.recent_tiles.append(t)
        if not recent:
            empty = QLabel("Scenes you save or open show here, with a picture of the view.")
            empty.setObjectName("dim")
            empty.setWordWrap(True)
            mid.addWidget(empty)
        mid.addLayout(grid)
        mid.addSpacing(14)
        mid.addWidget(self._heading("I mostly work with"))
        chips = QHBoxLayout()
        chips.setSpacing(6)
        self.focus_buttons: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for key, label, _ws, token in FOCUS:
            c = QPushButton(label)
            c.setObjectName("chip")
            c.setCheckable(True)
            c.setChecked(key == (focus or "fx"))
            if token:
                c.setProperty("pipeline", token.split(".")[1])
            c.setCursor(Qt.PointingHandCursor)
            c.clicked.connect(lambda _=False, k=key: self.focusPicked.emit(k))
            group.addButton(c)
            chips.addWidget(c)
            self.focus_buttons[key] = c
        chips.addStretch(1)
        mid.addLayout(chips)
        note = QLabel("Fluid, cloth, rigid bodies and destruction are Effects. "
                      "This picks the workspace the app opens in; change it here any time.")
        note.setWordWrap(True)
        note.setObjectName("dim")
        mid.addWidget(note)
        mid.addStretch(1)
        body.addWidget(mid_w, 1)

        # -- this PC + learn
        right_w, right = self._column("This PC", 240, divider=True)
        self.check_rows: list[QWidget] = []
        for c in checks:
            row = QHBoxLayout()
            row.setSpacing(8)
            dot = QLabel()
            dot.setFixedSize(8, 8)
            colour = {"ok": "state.cached", "warn": "state.warning", "bad": "state.error"}[c.state]
            dot.setStyleSheet(f"background: {TOKENS[colour]}; border-radius: 4px;")
            row.addWidget(dot)
            lab = QLabel(c.text)
            lab.setWordWrap(True)
            row.addWidget(lab, 1)
            if c.action and c.run is not None:
                fix = QPushButton(c.action)
                fix.setObjectName("link")
                fix.setCursor(Qt.PointingHandCursor)
                fix.clicked.connect(lambda _=False, f=c.run: self._pick(f))
                row.addWidget(fix)
            holder = QWidget()
            holder.setLayout(row)
            right.addWidget(holder)
            self.check_rows.append(holder)
        right.addSpacing(10)
        right.addWidget(self._heading("Learn"))
        for text, url in LEARN:
            a = QLabel(f'<a href="{url}" style="color:{TOKENS["text.link"]}; text-decoration:none">{text}</a>')
            a.setOpenExternalLinks(True)
            a.setTextInteractionFlags(Qt.TextBrowserInteraction)
            right.addWidget(a)
        right.addStretch(1)
        self.show_at_start = QCheckBox("Show at startup")
        self.show_at_start.setChecked(show_at_start)
        right.addWidget(self.show_at_start)
        body.addWidget(right_w)
        self.resize(parent.size())

    # -- building blocks
    def _column(self, title: str, width: int, divider: bool = False) -> tuple[QFrame, QVBoxLayout]:
        w = QFrame(self.card)
        w.setObjectName("startColumn")
        if divider:
            w.setProperty("divider", True)
        if width:
            w.setFixedWidth(width)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(4)
        lay.addWidget(self._heading(title))
        return w, lay

    @staticmethod
    def _heading(text: str) -> QLabel:
        h = QLabel(text.upper())
        h.setObjectName("startHeading")
        return h

    @staticmethod
    def _item(text: str, icon_name: str, keys: str, primary: bool = False) -> QPushButton:
        b = QPushButton(f"{text}")
        b.setObjectName("startPrimary" if primary else "startItem")
        b.setIcon(icon(icon_name, "text.hi" if primary else "text"))
        b.setCursor(Qt.PointingHandCursor)
        if keys:
            b.setToolTip(f"{text}  ({keys})")
        return b

    def _pick(self, fn: Callable[[], None]) -> None:
        self.close_screen()
        fn()

    # -- behaviour
    def close_screen(self) -> None:
        if self.isVisible():
            self.hide()
            self.closed.emit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.card.move(max(0, (self.width() - self.card.width()) // 2),
                       max(0, (self.height() - self.card.height()) // 2 - 20))

    def paintEvent(self, _e):
        p = QPainter(self)
        p.drawPixmap(self.rect(), self.backdrop)
        p.fillRect(self.rect(), QColor(0, 0, 0, 150))

    def mousePressEvent(self, e):
        if not self.card.geometry().contains(e.position().toPoint()):
            self.close_screen()
        else:
            super().mousePressEvent(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.close_screen()
        else:
            super().keyPressEvent(e)


STYLE = """
QWidget#startCard, QFrame#startCard {{ background: {bg}; border: 1px solid {border}; border-radius: 12px; }}
QFrame#startColumn[divider="true"] {{ border-left: 1px solid {line}; }}
QLabel#startHeading {{ color: {faint}; font-size: 11px; letter-spacing: 1px; padding-bottom: 6px; }}
QPushButton#startItem, QPushButton#startPrimary {{
    text-align: left; padding: 7px 10px; border: none; border-radius: 6px; background: transparent; font-size: 13px; }}
QPushButton#startItem:hover {{ background: {hover}; }}
QPushButton#startPrimary {{ background: {accent}; color: {hi}; }}
QPushButton#startPrimary:hover {{ background: {accent_hover}; }}
QToolButton#recentTile {{ border: 1px solid {border}; border-radius: 6px; padding: 4px; background: {panel}; }}
QToolButton#recentTile:hover {{ border-color: {accent}; }}
QPushButton#chip {{ padding: 6px 12px; border-radius: 14px; background: {raised}; border: none; }}
QPushButton#chip:checked {{ background: {accent}; color: {hi}; }}
QPushButton#chip[pipeline="poly"] {{ color: {poly}; }}
QPushButton#chip[pipeline="splat"] {{ color: {splat}; }}
QPushButton#chip[pipeline="poly"]:checked, QPushButton#chip[pipeline="splat"]:checked {{ color: {hi}; }}
QPushButton#link {{ border: none; background: transparent; color: {link}; padding: 0 2px; }}
"""


def stylesheet(t: dict = TOKENS) -> str:
    return STYLE.format(bg=t["bg.card"], border=t["border.strong"], line=t["border"], faint=t["text.faint"],
                        hover=t["bg.hover"], accent=t["accent"], accent_hover="#5582c4", hi=t["text.hi"],
                        panel=t["bg.panel"], raised=t["bg.raised"], poly=t["pipe.poly"], splat=t["pipe.splat"],
                        link=t["text.link"])  # fmt: skip


__all__ = ["FOCUS", "Check", "StartScreen", "add_recent", "recent_scenes", "stylesheet"]
