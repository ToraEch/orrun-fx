# SPDX-License-Identifier: GPL-3.0-or-later
"""Design tokens and the Qt stylesheet built from them.

Every colour, size and timing in the app comes from TOKENS so the whole UI
stays consistent and can be re-themed in one place (see docs/UI_DESIGN.md).
"""

from __future__ import annotations

TOKENS = {
    # neutral base: near-black with a slight cool tint, never pure black or white
    "bg.app": "#08090c",
    "bg.panel": "#171a21",
    "bg.raised": "#1f232c",
    "bg.input": "#0d0f13",
    "bg.hover": "#272c37",
    "border": "#2c323e",
    "border.strong": "#3a4150",
    "border.focus": "#ff8a3d",
    "text": "#e6e8ee",
    "text.dim": "#aab1c1",
    "text.faint": "#868d9f",
    # one accent for selection and focus
    "accent": "#ff8a3d",
    "accent.soft": "rgba(255, 138, 61, 0.18)",
    # semantic state colours only
    "state.cooking": "#4cc2ff",
    "state.cached": "#3ddc97",
    "state.warning": "#ffc857",
    "state.error": "#ff5c7a",
    # solver colours (outliner badges, viewport overlays)
    "solver.rigid": "#c9a7ff",
    "solver.fluid": "#4cc2ff",
    # viewport
    "vp.top": "#1b2029",
    "vp.bottom": "#0b0d11",
    "vp.grid": "#262c38",
    "vp.grid.major": "#323a49",
    # type scale
    "font.ui": "Inter, 'Segoe UI Variable Text', 'Segoe UI', sans-serif",
    "font.mono": "'JetBrains Mono', 'Cascadia Mono', Consolas, 'DejaVu Sans Mono', monospace",
    "size.xs": 11,
    "size.sm": 12,
    "size.md": 13,
    "size.lg": 15,
    # spacing and shape
    "space.1": 4,
    "space.2": 8,
    "space.3": 12,
    "radius": 6,
    # motion
    "motion.fast": 120,
    "motion.normal": 180,
}


# Text roles and the backgrounds they may sit on. tests/app/test_design_system.py
# checks every pair against WCAG 2.2: 4.5:1 for body text (AA), 3:1 for
# large or bold labels and for non-text UI parts such as focus rings.
CONTRAST_PAIRS = [
    (fg, bg, 4.5)
    for fg in ("text", "text.dim", "text.faint", "accent", "solver.rigid", "solver.fluid",
               "state.cooking", "state.cached", "state.warning", "state.error")
    for bg in ("bg.app", "bg.panel", "bg.raised", "bg.input")
] + [("text", "bg.hover", 4.5), ("text.dim", "bg.hover", 4.5), ("border.focus", "bg.input", 3.0)]  # fmt: skip

# Spacing follows a 4 px grid; every margin and gap in the app is one of these.
SPACING = (2, 4, 8, 12, 16, 24, 32)
# Type scale (px) with a ratio of about 1.15; four sizes cover the whole app.
TYPE_SCALE = (11, 12, 13, 15)
# Smallest pointer target (px), from Fitts's law and WCAG 2.5.8.
MIN_TARGET = 24


def stylesheet(t: dict = TOKENS) -> str:
    return f"""
* {{ font-family: {t["font.ui"]}; font-size: {t["size.md"]}px; color: {t["text"]}; }}
QMainWindow, QWidget#central {{ background: {t["bg.app"]}; }}
QMainWindow::separator {{ background: {t["bg.app"]}; width: 6px; height: 6px; }}
QMainWindow::separator:hover {{ background: {t["accent.soft"]}; }}
QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{
    background: {t["bg.raised"]}; color: {t["text.dim"]}; padding: 7px 10px;
    border: 1px solid {t["border"]}; border-top-left-radius: {t["radius"]}px; border-top-right-radius: {t["radius"]}px;
    font-size: {t["size.xs"]}px; font-weight: 600; letter-spacing: 1px; text-transform: uppercase;
    border-bottom: 1px solid {t["border"]};
}}
QDockWidget > QWidget {{ background: {t["bg.panel"]}; border: 1px solid {t["border"]}; border-top: none;
    border-bottom-left-radius: {t["radius"]}px; border-bottom-right-radius: {t["radius"]}px; }}
QFrame#panel {{ background: {t["bg.panel"]}; border: none; }}
QFrame#viewportFrame {{ border: 1px solid {t["border.strong"]}; border-radius: {t["radius"]}px; background: {t["vp.bottom"]}; }}
QTreeWidget, QListWidget {{
    background: {t["bg.panel"]}; border: none; outline: 0; padding: 4px;
}}
QTreeWidget::item, QListWidget::item {{ padding: 5px 6px; border-radius: {t["radius"]}px; }}
QTreeWidget::item:hover, QListWidget::item:hover {{ background: {t["bg.hover"]}; }}
QTreeWidget::item:selected, QListWidget::item:selected {{ background: {t["accent.soft"]}; color: {t["text"]}; }}
QTreeView {{ show-decoration-selected: 0; selection-background-color: transparent; }}
QTreeView::branch, QTreeView::branch:selected {{ background: transparent; }}
QHeaderView::section {{ background: {t["bg.panel"]}; color: {t["text.faint"]}; border: none; padding: 4px 6px;
    font-size: {t["size.xs"]}px; }}
QLabel#dim {{ color: {t["text.dim"]}; }}
QLabel#faint {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; }}
QLabel#section {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; font-weight: 600; letter-spacing: 1px;
    padding-top: 10px; }}
QLabel#title {{ font-size: {t["size.lg"]}px; font-weight: 600; }}
QLabel#mono, QLabel#frame {{ font-family: {t["font.mono"]}; }}
QLabel#frame {{ font-size: {t["size.lg"]}px; color: {t["text"]}; }}
QLabel#badge {{ border-radius: 4px; padding: 1px 6px; font-size: {t["size.xs"]}px; font-weight: 600; }}
QDoubleSpinBox, QSpinBox, QLineEdit, QComboBox {{
    background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {t["radius"]}px;
    padding: 4px 6px; font-family: {t["font.mono"]}; selection-background-color: {t["accent"]};
}}
QDoubleSpinBox:hover, QLineEdit:hover, QComboBox:hover {{ border-color: {t["text.faint"]}; }}
QDoubleSpinBox:focus, QLineEdit:focus, QComboBox:focus {{ border-color: {t["border.focus"]}; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}
QPushButton, QToolButton {{
    background: {t["bg.raised"]}; border: 1px solid {t["border"]}; border-radius: {t["radius"]}px;
    padding: 5px 12px;
}}
QPushButton:hover, QToolButton:hover {{ background: {t["bg.hover"]}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {t["bg.input"]}; }}
QPushButton#primary, QToolButton#primary {{ background: {t["accent"]}; color: #1a1006; border: none; font-weight: 600; }}
QPushButton#primary:hover, QToolButton#primary:hover {{ background: #ff9d5c; }}
QToolButton#ghost {{ background: transparent; border: none; color: {t["text.dim"]}; padding: 5px 8px; }}
QToolButton#ghost:hover {{ background: {t["bg.hover"]}; color: {t["text"]}; }}
QToolButton#tab {{ background: transparent; border: none; border-radius: 0; color: {t["text.dim"]};
    padding: 8px 12px; border-bottom: 2px solid transparent; }}
QToolButton#tab:checked {{ color: {t["text"]}; border-bottom: 2px solid {t["accent"]}; }}
QFrame#header {{ background: {t["bg.panel"]}; border: 1px solid {t["border"]}; border-radius: {t["radius"]}px; }}
QFrame#timeline {{ background: {t["bg.panel"]}; border: 1px solid {t["border"]}; border-radius: {t["radius"]}px; }}
QFrame#palette {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {t["radius"]}px; }}
QToolButton#palette {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {t["radius"]}px;
    color: {t["text.faint"]}; padding: 5px 10px; text-align: left; }}
QToolButton#palette:hover {{ border-color: {t["border.strong"]}; color: {t["text.dim"]}; }}
QFrame#palettePopup {{ background: {t["bg.raised"]}; border: 1px solid {t["border.strong"]}; border-radius: 8px; }}
QFrame#palettePopup QListWidget {{ background: transparent; border: none; }}
QFrame#palettePopup QListWidget::item {{ padding: 6px 8px; border-radius: 4px; }}
QFrame#palettePopup QListWidget::item:selected {{ background: {t["accent.soft"]}; color: {t["text"]}; }}
QFrame#strip {{ background: {t["bg.panel"]}; border: none; border-bottom: 1px solid {t["border"]};
    border-top-left-radius: {t["radius"]}px; border-top-right-radius: {t["radius"]}px; }}
QToolButton#chip {{ background: {t["bg.raised"]}; border: 1px solid {t["border"]}; border-radius: 12px;
    color: {t["text.dim"]}; padding: 3px 12px; }}
QToolButton#chip:hover {{ border-color: {t["border.strong"]}; color: {t["text"]}; }}
QToolButton#chip:checked {{ background: {t["accent.soft"]}; border-color: {t["accent"]}; color: {t["text"]}; }}
QToolButton#chip:disabled {{ color: {t["text.faint"]}; border-style: dashed; }}
QFrame#rail {{ background: {t["bg.panel"]}; border: none; }}
QFrame#railLeft {{ background: {t["bg.panel"]}; border: none; border-right: 1px solid {t["border"]}; }}
QFrame#railRight {{ background: {t["bg.panel"]}; border: none; border-left: 1px solid {t["border"]}; }}
QToolButton#rail {{ background: transparent; border: 1px solid transparent; border-radius: 4px; color: {t["text.dim"]};
    min-width: 46px; min-height: 26px; font-size: {t["size.xs"]}px; font-weight: 600; }}
QToolButton#rail:hover {{ background: {t["bg.hover"]}; color: {t["text"]}; }}
QToolButton#rail:checked {{ background: {t["accent.soft"]}; color: {t["text"]}; border-color: {t["accent"]}; }}
QToolButton#toggle {{ background: transparent; border: 1px solid {t["border"]}; border-radius: 4px; color: {t["text.dim"]};
    padding: 4px 10px; }}
QToolButton#toggle:checked {{ background: {t["accent.soft"]}; border-color: {t["accent"]}; color: {t["text"]}; }}
QProgressBar#cook {{ background: {t["bg.input"]}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar#cook::chunk {{ background: {t["state.cooking"]}; border-radius: 3px; }}
QStatusBar {{ background: {t["bg.app"]}; color: {t["text.faint"]}; font-size: {t["size.xs"]}px; }}
QStatusBar::item {{ border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t["bg.hover"]}; border-radius: 4px; min-height: 24px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t["bg.hover"]}; border-radius: 4px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QToolTip {{ background: {t["bg.raised"]}; border: 1px solid {t["border"]}; padding: 4px 8px; }}
"""
