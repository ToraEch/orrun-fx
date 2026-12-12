# SPDX-License-Identifier: GPL-3.0-or-later
"""The shelf: tabs of one-click tools floating over the viewport (Houdini's shelf, Blender's look).

Click a tool to use it, or drag Box onto the floor to drop one exactly there. The
shelf moves by its grip, hides from its menu (View > Shelf brings it back), and
tears off into a window of its own with the float button, then docks back the same
way. Tools are data (TOOLS); the window gives each one its action.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QMimeData, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .icons import icon, pixmap
from .theme import TOKENS

MIME = "application/x-orrunfx-tool"


@dataclass(frozen=True)
class Tool:
    tab: str
    key: str
    label: str
    icon: str
    tip: str
    draggable: bool = False  # can be dropped into the viewport at a point


TOOLS: tuple[Tool, ...] = (
    Tool("Create", "box", "Box", "mesh_cube", "Add a rigid box (drag it onto the floor to place it)", True),
    Tool("Create", "fluid", "Fluid", "matfluid", "Add a block of fluid in the tank"),
    Tool("Create", "character", "Character", "outliner_ob_armature", "Import a character package"),
    Tool("Create", "marker", "Marker", "marker_hlt", "Add a marker at this frame  (M)"),
    Tool("Simulate", "play", "Play", "play", "Play or pause  (Space)"),
    Tool("Simulate", "reset", "Reset", "file_refresh", "Back to frame 0  (Home)"),
    Tool("Simulate", "cook", "Cook all", "render_animation", "Cook every frame to the end of the range"),
    Tool("Simulate", "cancel", "Stop", "cancel", "Stop cooking, keeping the frames already cooked  (Esc)"),
    Tool("View", "solid", "Solid", "shading_solid", "Solid shading: fast  (Z)"),
    Tool("View", "lit", "Lit", "shading_rendered", "Lit shading: the film look  (Z)"),
    Tool("View", "debug", "Debug", "shading_wire", "Debug shading: particles by speed  (Z)"),
    Tool("View", "frame", "Frame all", "zoom_all", "Fit everything in the view  (F)"),
)
TABS = tuple(dict.fromkeys(t.tab for t in TOOLS))


class _ToolButton(QToolButton):
    def __init__(self, tool: Tool):
        super().__init__()
        self.tool = tool
        self.setObjectName("shelfTool")
        self.setIcon(icon(tool.icon, size=22))
        self.setIconSize(QSize(22, 22))
        self.setText(tool.label)
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setToolTip(tool.tip)
        self.setAccessibleName(tool.label)
        self.setFixedSize(66, 54)
        self.setCursor(Qt.PointingHandCursor)
        self._press: QPoint | None = None

    def mousePressEvent(self, e):
        self._press = e.position().toPoint() if e.button() == Qt.LeftButton else None
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.tool.draggable and self._press is not None and (e.position().toPoint() - self._press).manhattanLength() > 8:
            self._press = None
            self.setDown(False)
            drag = QDrag(self)
            data = QMimeData()
            data.setData(MIME, self.tool.key.encode())
            drag.setMimeData(data)
            drag.setPixmap(pixmap(self.tool.icon, "text.hi", 32))
            drag.exec(Qt.CopyAction)
            return
        super().mouseMoveEvent(e)


class Shelf(QFrame):
    """The shelf panel. ``used(key)`` fires when a tool is clicked; ``floatToggled(bool)`` when torn off or back."""

    used = Signal(str)
    floatToggled = Signal(bool)
    hideRequested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("shelf")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 6)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setContentsMargins(4, 2, 2, 0)
        top.setSpacing(2)
        self.grip = QLabel("⠿")
        self.grip.setObjectName("shelfGrip")
        self.grip.setToolTip("Drag to move the shelf")
        self.grip.setCursor(Qt.SizeAllCursor)
        top.addWidget(self.grip)
        self.tabs = QTabBar()
        self.tabs.setObjectName("shelfTabs")
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        for t in TABS:
            self.tabs.addTab(t)
        self.tabs.currentChanged.connect(self._show_tab)
        top.addWidget(self.tabs)
        top.addStretch(1)
        self.float_btn = QToolButton()
        self.float_btn.setObjectName("icon")
        self.float_btn.setIcon(icon("window", size=14))
        self.float_btn.setToolTip("Tear the shelf off into its own window (click again to put it back)")
        self.float_btn.setCheckable(True)
        self.float_btn.toggled.connect(self.floatToggled.emit)
        top.addWidget(self.float_btn)
        self.close_btn = QToolButton()
        self.close_btn.setObjectName("icon")
        self.close_btn.setIcon(icon("x", size=14))
        self.close_btn.setToolTip("Hide the shelf (View > Shelf brings it back)")
        self.close_btn.clicked.connect(self.hideRequested.emit)
        top.addWidget(self.close_btn)
        lay.addLayout(top)
        self.pages: dict[str, QWidget] = {}
        self.buttons: dict[str, _ToolButton] = {}
        for tab in TABS:
            page = QWidget()
            g = QGridLayout(page)
            g.setContentsMargins(6, 0, 6, 0)
            g.setSpacing(4)
            for i, tool in enumerate(t for t in TOOLS if t.tab == tab):
                b = _ToolButton(tool)
                b.clicked.connect(lambda _=False, k=tool.key: self.used.emit(k))
                g.addWidget(b, 0, i)
                self.buttons[tool.key] = b
            g.setColumnStretch(len([t for t in TOOLS if t.tab == tab]), 1)
            lay.addWidget(page)
            self.pages[tab] = page
        self._show_tab(0)
        self._drag: QPoint | None = None
        self.grip.installEventFilter(self)

    def _show_tab(self, i: int) -> None:
        for n, (_, page) in enumerate(self.pages.items()):
            page.setVisible(n == i)
        self.adjustSize()

    def set_tab(self, name: str) -> None:
        self.tabs.setCurrentIndex(TABS.index(name))

    # moving by the grip (inside the viewport; a torn-off shelf is moved by its window frame)
    def eventFilter(self, obj, e):
        if obj is self.grip and self.parent() is not None and not self.isWindow():
            t = e.type()
            if t == e.Type.MouseButtonPress:
                self._drag = e.globalPosition().toPoint() - self.pos()
                return True
            if t == e.Type.MouseMove and self._drag is not None:
                p = e.globalPosition().toPoint() - self._drag
                par = self.parentWidget().rect()
                self.move(max(0, min(p.x(), par.width() - self.width())), max(0, min(p.y(), par.height() - self.height())))
                return True
            if t == e.Type.MouseButtonRelease:
                self._drag = None
                return True
        return super().eventFilter(obj, e)


def apply_actions(shelf: Shelf, actions: dict[str, Callable[[], None]]) -> None:
    shelf.used.connect(lambda k: actions[k]())


STYLE = """
QFrame#shelf {{ background: rgba(38, 38, 38, 235); border: 1px solid {border}; border-radius: 8px; }}
QLabel#shelfGrip {{ color: {faint}; padding: 0 4px; font-size: 14px; }}
QTabBar#shelfTabs::tab {{ background: transparent; color: {dim}; padding: 4px 8px; border: none;
    border-bottom: 2px solid transparent; font-size: 11px; }}
QTabBar#shelfTabs::tab:selected {{ color: {hi}; border-bottom: 2px solid {accent}; }}
QTabBar#shelfTabs::tab:hover {{ color: {text}; }}
QToolButton#shelfTool {{ background: {raised}; border: none; border-radius: 6px; font-size: 10px; padding-top: 4px; }}
QToolButton#shelfTool:hover {{ background: {hover}; }}
QToolButton#shelfTool:pressed {{ background: {accent}; }}
"""


def stylesheet(t: dict = TOKENS) -> str:
    return STYLE.format(border=t["border.strong"], faint=t["text.faint"], dim=t["text.dim"], hi=t["text.hi"],
                        accent=t["accent"], text=t["text"], raised=t["bg.raised"], hover=t["bg.button.hover"])


__all__ = ["MIME", "TABS", "TOOLS", "Shelf", "Tool", "apply_actions", "stylesheet"]
