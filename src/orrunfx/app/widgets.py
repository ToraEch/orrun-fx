# SPDX-License-Identifier: GPL-3.0-or-later
"""Building blocks for the Blender-style layout: area headers, property
panels and icon buttons."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from .icons import icon, pixmap


def icon_button(name: str, tip: str, slot=None, checkable: bool = False, object_name: str = "icon",
                size: int = 16, text: str = "") -> QToolButton:
    b = QToolButton()
    b.setObjectName(object_name)
    b.setIcon(icon(name, size=size))
    b.setIconSize(QSize(size, size))
    b.setToolTip(tip)
    b.setAccessibleName(tip.split("  (")[0])
    b.setCheckable(checkable)
    if text:
        b.setText(text)
        b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    if slot is not None:
        (b.toggled if checkable else b.clicked).connect(slot)
    b.setCursor(Qt.PointingHandCursor)
    return b


def join(buttons: list[QToolButton]) -> QWidget:
    """Lay buttons side by side with shared edges, like Blender's aligned rows."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    for i, b in enumerate(buttons):
        b.setObjectName("seg")
        b.setProperty("seg", "first" if i == 0 else "last" if i == len(buttons) - 1 else "mid")
        lay.addWidget(b)
    return w


class AreaHeader(QFrame):
    """The strip at the top of every area: editor icon and name, then its controls."""

    def __init__(self, icon_name: str, title: str):
        super().__init__()
        self.setObjectName("areaHeader")
        self.setFixedHeight(30)
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(8, 2, 6, 2)
        self.lay.setSpacing(4)
        ic = QLabel()
        ic.setPixmap(pixmap(icon_name, "text", 16))
        self.lay.addWidget(ic)
        self.title = QLabel(title)
        self.title.setObjectName("areaTitle")
        self.lay.addWidget(self.title)
        self.lay.addSpacing(8)

    def add(self, w: QWidget) -> QWidget:
        self.lay.addWidget(w)
        return w

    def stretch(self) -> None:
        self.lay.addStretch(1)


class Area(QFrame):
    """A rounded editor block: header on top, body below."""

    def __init__(self, icon_name: str, title: str, body: QWidget | None = None):
        super().__init__()
        self.setObjectName("area")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = AreaHeader(icon_name, title)
        lay.addWidget(self.header)
        self.body_layout = lay
        if body is not None:
            lay.addWidget(body, 1)


class PropPanel(QFrame):
    """Collapsible property panel: a header with a disclosure triangle, then rows."""

    def __init__(self, title: str, open_: bool = True):
        super().__init__()
        self.setObjectName("propPanel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 2, 8, 6)
        lay.setSpacing(4)
        self.toggle = QToolButton()
        self.toggle.setObjectName("panelHeader")
        self.toggle.setText(title)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setIconSize(QSize(10, 10))
        self.toggle.setCheckable(True)
        self.toggle.setChecked(open_)
        self.toggle.toggled.connect(self._set_open)
        lay.addWidget(self.toggle)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 0, 0, 0)
        self.body_layout.setSpacing(3)
        lay.addWidget(self.body)
        self._set_open(open_)

    def _set_open(self, on: bool) -> None:
        self.toggle.setIcon(icon("disclosure_tri_down" if on else "disclosure_tri_right", size=10))
        self.body.setVisible(on)

    @property
    def is_open(self) -> bool:
        return self.toggle.isChecked()
