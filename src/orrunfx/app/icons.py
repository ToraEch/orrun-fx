# SPDX-License-Identifier: GPL-3.0-or-later
"""Icons: Blender's GPL icon set (see icons/blender/README.md), tinted with theme colours."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from .theme import TOKENS

ICON_DIR = Path(__file__).parent / "icons" / "blender"


def available() -> list[str]:
    return sorted(p.stem for p in ICON_DIR.glob("*.svg"))


@lru_cache(maxsize=512)
def pixmap(name: str, colour: str, size: int = 16, ratio: float = 2.0) -> QPixmap:
    """The icon drawn in one colour (hex or token name), keeping its aspect ratio."""
    path = ICON_DIR / f"{name}.svg"
    if not path.exists():
        raise KeyError(f"no icon named {name!r}")
    colour = TOKENS.get(colour, colour)
    px = round(size * ratio)
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    r = QSvgRenderer(str(path))
    vb = r.viewBoxF()
    s = px / max(vb.width(), vb.height())
    w, h = vb.width() * s, vb.height() * s
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    r.render(p, QRectF((px - w) / 2, (px - h) / 2, w, h))
    p.setCompositionMode(QPainter.CompositionMode_SourceIn)
    p.fillRect(pm.rect(), QColor(colour))
    p.end()
    pm.setDevicePixelRatio(ratio)
    return pm


@lru_cache(maxsize=256)
def icon(name: str, colour: str = "text", active: str = "text.hi", size: int = 16) -> QIcon:
    """A QIcon with normal, hover/checked and disabled colours from the theme."""
    ic = QIcon()
    ic.addPixmap(pixmap(name, colour, size), QIcon.Normal, QIcon.Off)
    ic.addPixmap(pixmap(name, active, size), QIcon.Normal, QIcon.On)
    ic.addPixmap(pixmap(name, active, size), QIcon.Active, QIcon.Off)
    ic.addPixmap(pixmap(name, active, size), QIcon.Active, QIcon.On)
    ic.addPixmap(pixmap(name, "text.disabled", size), QIcon.Disabled, QIcon.Off)
    return ic
