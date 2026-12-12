# SPDX-License-Identifier: GPL-3.0-or-later
"""Design tokens and the Qt stylesheet built from them.

The look follows Blender's default theme (GPL-2.0-or-later, Blender Authors),
release/datafiles/userdef/userdef_default_theme.c at commit
065ab41fcccc5451775000235a745af0d48f4cb2. Each value notes the theme field it
comes from; values marked "orrun-fx" are our own, mostly where Blender's
value fails our WCAG contrast checks. Every colour, size and timing in the
app comes from TOKENS so the UI can be re-themed in one place
(see docs/UI_DESIGN.md).
"""

from __future__ import annotations

TOKENS = {
    # surfaces
    "bg.app": "#161616",  # tui.editor_border: the gaps between areas
    "bg.header": "#303030",  # space_*.header
    "bg.panel": "#303030",  # space_*.back (region background)
    "bg.raised": "#3d3d3d",  # tui.panel_back: property panels, menus
    "bg.input": "#1d1d1d",  # wcol_text.inner: text and search fields
    "bg.button": "#545454",  # wcol_regular / wcol_num .inner
    "bg.button.hover": "#656565",  # Blender lightens the inner colour on hover
    "bg.tool": "#282828",  # wcol_toolbar_item.inner
    "bg.tab": "#1d1d1d",  # wcol_tab.inner (inactive workspace tab)
    "bg.tab.active": "#303030",  # wcol_tab.inner_sel
    "bg.hover": "#3a3a3a",  # list row hover (orrun-fx)
    "bg.card": "#262626",  # orrun-fx: dialogs drawn over the window (start screen)
    "border": "#3d3d3d",  # wcol_*.outline
    "border.strong": "#545454",  # orrun-fx: outline on raised surfaces
    "border.focus": "#4772b3",  # wcol_*.inner_sel
    "area.outline": "rgba(255, 255, 255, 0.06)",  # tui.editor_outline
    # text
    "text": "#e6e6e6",  # wcol_*.text
    "text.hi": "#ffffff",  # wcol_*.text_sel
    "text.dim": "#c2c2c2",  # orrun-fx: secondary labels
    "text.faint": "#a8a8a8",  # orrun-fx: hints (Blender's #989898 is below 4.5:1 on panels)
    "text.link": "#8fb3ff",  # orrun-fx: links (the accent is too dark for text on dark panels)
    "text.disabled": "#7a7a7a",  # orrun-fx: disabled controls (WCAG exempts them)
    # selection
    "accent": "#4772b3",  # wcol_*.inner_sel: selection, focus, toggled buttons, playhead
    "accent.soft": "rgba(71, 114, 179, 0.45)",  # outliner selected row
    "active": "#ffa028",  # space_view3d.active: the active object
    "select": "#ed5700",  # space_view3d.select: other selected objects
    # semantic state colours only
    "state.cooking": "#4cc2ff",
    "state.cached": "#3ddc97",
    "state.warning": "#ffc857",
    "state.error": "#ff8f9f",
    # solver colours (outliner icons, cache lanes, viewport)
    "solver.rigid": "#c9a7ff",
    "solver.fluid": "#4cc2ff",
    # character pipelines (orrun-fx): the Poly and Splat workspaces, their tabs, output cards and outliner rows
    "pipe.poly": "#5fd4b4",
    "pipe.splat": "#f59ac8",
    "pipe.poly.soft": "rgba(95, 212, 180, 0.10)",
    "pipe.splat.soft": "rgba(245, 154, 200, 0.10)",
    "char.clay": "#c9bcb1",  # orrun-fx: a character's posed mesh in the viewport (neutral sculpting clay)
    # viewport (space_view3d)
    "vp.top": "#3d3d3d",  # .back
    "vp.bottom": "#303030",  # .back_grad
    "vp.grid": "#474747",  # .grid (#545454 at 50 % over the background)
    "vp.grid.major": "#545454",  # .grid_major
    # displayed and template geometry (display / template node flags)
    "geo.display": "#a7b6c9",  # faces of the displayed node
    "geo.wire": "#1f2a36",  # its edges
    "geo.points": "#7fd3ff",  # its loose points and object boxes
    "geo.template": "#c9a7ff",  # template nodes: a faint wireframe
    # viewport handles (gizmos): Blender's axis colours, a warm box, white when hot
    "axis.x": "#ff3352",
    "axis.y": "#8bdc00",
    "axis.z": "#2890ff",
    "handle.box": "#ffbe33",
    "handle.center": "#e6e6e6",
    "handle.hot": "#ffffff",
    # timeline (space_action)
    "tl.playhead": "#4772b3",  # .playhead
    "tl.marker": "#ffffff",  # .time_marker_selected
    # node editor (space_node)
    "node.back": "#1d1d1d",  # .back over the region colour
    "node.grid": "#2a2a2a",  # .grid, lifted for the dot grid
    "node.body": "#303030",  # node backdrop
    "node.geometry": "#1d725e",  # .nodeclass_geometry: object nodes
    "node.attribute": "#1d2546",  # .nodeclass_attribute: colliders
    "node.filter": "#412b51",  # .nodeclass_filter: solvers
    "node.output": "#3e232a",  # .nodeclass_output
    # type scale (Blender 4 ships Inter)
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
    "radius": 4,  # wcol_*.roundness 0.2 of a 20 px widget
    "radius.area": 6,  # area corners
    # motion
    "motion.fast": 120,
    "motion.normal": 180,
}


# Text roles and the backgrounds they may sit on. tests/app/test_design_system.py
# checks every pair against WCAG 2.2: 4.5:1 for body text (AA), 3:1 for
# large or bold labels and for non-text UI parts such as focus rings.
CONTRAST_PAIRS = [
    (fg, bg, 4.5)
    for fg in ("text", "text.dim", "text.faint", "active", "solver.rigid", "solver.fluid", "pipe.poly", "pipe.splat",
               "state.cooking", "state.cached", "state.warning", "state.error")
    for bg in ("bg.app", "bg.panel", "bg.raised", "bg.input", "bg.tool", "bg.card")
] + [
    ("text", "bg.hover", 4.5), ("text.dim", "bg.hover", 4.5), ("text", "bg.button", 4.5),
    ("text.hi", "accent", 4.5), ("text", "bg.tab", 4.5), ("text.dim", "bg.tab", 4.5),
    ("border.focus", "bg.input", 3.0), ("accent", "bg.app", 3.0),
    ("text.link", "bg.card", 4.5), ("text.link", "bg.panel", 4.5), ("text", "bg.hover", 4.5),
]  # fmt: skip

# Spacing follows a 4 px grid; every margin and gap in the app is one of these.
SPACING = (2, 4, 8, 12, 16, 24, 32)
# Type scale (px) with a ratio of about 1.15; four sizes cover the whole app.
TYPE_SCALE = (11, 12, 13, 15)
# Smallest pointer target (px), from Fitts's law and WCAG 2.5.8.
MIN_TARGET = 24


def stylesheet(t: dict = TOKENS) -> str:
    r, ra = t["radius"], t["radius.area"]
    return f"""
* {{ font-family: {t["font.ui"]}; font-size: {t["size.sm"]}px; color: {t["text"]}; }}
QMainWindow, QWidget#central {{ background: {t["bg.app"]}; }}
QMainWindow::separator {{ background: {t["bg.app"]}; width: 4px; height: 4px; }}
QMainWindow::separator:hover {{ background: {t["accent"]}; }}
QDockWidget > QWidget {{ background: {t["bg.panel"]}; border: none;
    border-bottom-left-radius: {ra}px; border-bottom-right-radius: {ra}px; }}

/* areas: each editor is a rounded block with its own header, like Blender */
QFrame#area {{ background: {t["bg.panel"]}; border: 1px solid {t["area.outline"]}; border-radius: {ra}px; }}
QFrame#areaHeader {{ background: {t["bg.header"]}; border: none; border-bottom: 1px solid {t["bg.app"]};
    border-top-left-radius: {ra}px; border-top-right-radius: {ra}px; }}
QLabel#areaTitle {{ color: {t["text"]}; }}
QFrame#panel, QWidget#panel {{ background: {t["bg.panel"]}; border: none; }}
QFrame#viewportFrame {{ background: {t["vp.bottom"]}; border: 1px solid {t["area.outline"]}; border-radius: {ra}px; }}

/* tabbed areas (outliner | activity) */
QTabBar {{ background: {t["bg.app"]}; }}
QTabBar::tab {{ background: {t["bg.tab"]}; color: {t["text.dim"]}; padding: 4px 12px; border: none;
    border-bottom-left-radius: {r}px; border-bottom-right-radius: {r}px; margin-right: 2px; }}
QTabBar::tab:selected {{ background: {t["bg.panel"]}; color: {t["text.hi"]}; }}
QTabBar::tab:hover {{ color: {t["text"]}; }}

/* top bar */
QFrame#topbar {{ background: {t["bg.tab"]}; border: none; }}
QToolButton#menu {{ background: transparent; border: none; border-radius: {r}px; padding: 4px 6px; color: {t["text"]}; }}
QToolButton#menu:hover, QToolButton#menu:open {{ background: {t["bg.button"]}; }}
QToolButton#menu::menu-indicator {{ image: none; width: 0; }}
QToolButton#tab {{ background: {t["bg.tab"]}; border: none; color: {t["text.dim"]}; padding: 5px 10px;
    border-top-left-radius: {r}px; border-top-right-radius: {r}px; border-bottom-left-radius: 0; border-bottom-right-radius: 0; }}
QToolButton#tab:hover {{ color: {t["text"]}; }}
QToolButton#tab:checked {{ background: {t["bg.tab.active"]}; color: {t["text.hi"]}; }}
QToolButton#tab:disabled {{ color: {t["text.disabled"]}; }}
QToolButton#tab[pipeline="poly"]:checked {{ border-bottom: 2px solid {t["pipe.poly"]}; padding-bottom: 3px; }}
QToolButton#tab[pipeline="splat"]:checked {{ border-bottom: 2px solid {t["pipe.splat"]}; padding-bottom: 3px; }}
QFrame#tabGroup {{ background: {t["border"]}; max-width: 1px; min-width: 1px; margin: 7px 6px 5px 6px; }}
QLabel#tabGroupLabel {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; padding: 0 2px 6px 0; }}
QLabel#pipeChip {{ border-radius: {r}px; padding: 1px 6px; font-size: {t["size.xs"]}px; font-weight: 600; }}
QLabel#pipeChip[pipeline="poly"] {{ color: {t["pipe.poly"]}; background: {t["pipe.poly.soft"]}; }}
QLabel#pipeChip[pipeline="splat"] {{ color: {t["pipe.splat"]}; background: {t["pipe.splat.soft"]}; }}

/* character area: one output card per pipeline, the lit one belongs to the workspace you are in */
QFrame#outputCard {{ background: {t["bg.raised"]}; border: 1px solid transparent; border-left: 3px solid {t["border.strong"]};
    border-radius: {r}px; }}
QFrame#outputCard[lit="true"][pipeline="poly"] {{ border-left-color: {t["pipe.poly"]}; background: {t["bg.hover"]}; }}
QFrame#outputCard[lit="true"][pipeline="splat"] {{ border-left-color: {t["pipe.splat"]}; background: {t["bg.hover"]}; }}
QLabel#cardTitle {{ font-weight: 600; }}
QFrame#emptyState {{ background: {t["bg.raised"]}; border-radius: {ra}px; }}
QFrame#viewportHint {{ background: rgba(22, 22, 22, 0.82); border: 1px solid {t["border"]}; border-radius: {ra}px; }}

/* menus and tooltips (wcol_menu_back, wcol_menu_item, wcol_tooltip) */
QMenu {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {r}px; padding: 4px; }}
QMenu::item {{ padding: 4px 24px 4px 10px; border-radius: 3px; }}
QMenu::item:selected {{ background: {t["accent"]}; color: {t["text.hi"]}; }}
QMenu::item:disabled {{ color: {t["text.disabled"]}; }}
QMenu::separator {{ height: 1px; background: {t["border"]}; margin: 4px 6px; }}
QMenu::icon {{ padding-left: 6px; }}
QToolTip {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; color: {t["text"]}; padding: 4px 8px; }}

/* lists (outliner, activity) */
QTreeWidget, QListWidget {{ background: {t["bg.panel"]}; border: none; outline: 0; padding: 2px; }}
QTreeWidget::item, QListWidget::item {{ padding: 2px 4px; min-height: 20px; }}
QTreeWidget::item:hover, QListWidget::item:hover {{ background: {t["bg.hover"]}; }}
QTreeWidget::item:selected, QListWidget::item:selected {{ background: {t["accent.soft"]}; color: {t["text.hi"]}; }}
QTreeView {{ show-decoration-selected: 1; selection-background-color: transparent; }}
QTreeView::branch {{ background: transparent; }}
QTreeView::branch:selected {{ background: {t["accent.soft"]}; }}

/* labels */
QLabel#dim {{ color: {t["text.dim"]}; }}
QLabel#faint {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; }}
QLabel#section {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; padding-top: 6px; }}
QLabel#title {{ font-size: {t["size.md"]}px; font-weight: 600; }}
QLabel#mono, QLabel#frame {{ font-family: {t["font.mono"]}; }}
QLabel#badge {{ border-radius: {r}px; padding: 1px 6px; font-size: {t["size.xs"]}px; font-weight: 600; }}
QLabel#fieldLabel {{ color: {t["text.dim"]}; }}

/* property panels (tui.panel_header / panel_back) */
QFrame#propPanel {{ background: {t["bg.raised"]}; border: none; border-radius: {r}px; }}
QToolButton#panelHeader {{ background: transparent; border: none; color: {t["text"]}; font-weight: 600;
    padding: 4px 2px; text-align: left; }}
QToolButton#propTab {{ background: transparent; border: none; border-radius: {r}px; padding: 4px; }}
QToolButton#propTab:hover {{ background: {t["bg.button"]}; }}
QToolButton#propTab:checked {{ background: {t["accent"]}; }}

/* fields (wcol_num, wcol_text): numbers sit on button grey, text on dark */
QDoubleSpinBox, QSpinBox {{
    background: {t["bg.button"]}; border: 1px solid {t["border"]}; border-radius: {r}px;
    padding: 2px 6px; min-height: 18px; selection-background-color: {t["accent"]};
}}
QDoubleSpinBox:hover, QSpinBox:hover {{ background: {t["bg.button.hover"]}; }}
QDoubleSpinBox:focus, QSpinBox:focus {{ background: {t["bg.input"]}; border-color: {t["border.focus"]}; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button, QSpinBox::up-button, QSpinBox::down-button {{ width: 0; border: none; }}
QLineEdit, QComboBox {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {r}px;
    padding: 3px 6px; selection-background-color: {t["accent"]}; }}
QLineEdit:focus, QComboBox:focus {{ border-color: {t["border.focus"]}; }}

/* buttons (wcol_regular, wcol_toggle, wcol_toolbar_item) */
QPushButton, QToolButton {{ background: {t["bg.button"]}; border: 1px solid {t["border"]}; border-radius: {r}px;
    padding: 3px 10px; min-height: 18px; }}
QPushButton:hover, QToolButton:hover {{ background: {t["bg.button.hover"]}; }}
QPushButton:pressed, QToolButton:pressed, QToolButton:checked {{ background: {t["accent"]}; color: {t["text.hi"]}; }}
QToolButton:disabled {{ color: {t["text.disabled"]}; }}
QToolButton#primary {{ background: {t["accent"]}; color: {t["text.hi"]}; font-weight: 600; }}
QToolButton#icon {{ background: transparent; border: none; padding: 3px; min-height: 0; }}
QToolButton#icon:hover {{ background: {t["bg.button"]}; }}
QToolButton#icon:checked {{ background: {t["accent"]}; }}
QToolButton#ghost {{ background: transparent; border: none; color: {t["text.dim"]}; padding: 3px 8px; }}
QToolButton#ghost:hover {{ background: {t["bg.button"]}; color: {t["text"]}; }}
QToolButton#toggle {{ background: {t["bg.button"]}; }}
QToolButton#toggle:checked {{ background: {t["accent"]}; color: {t["text.hi"]}; }}
QToolButton#tool {{ background: {t["bg.tool"]}; border: none; border-radius: {r}px; padding: 4px; }}
QToolButton#tool:hover {{ background: {t["bg.button"]}; }}
QToolButton#tool:checked {{ background: {t["accent"]}; }}
/* joined button rows, like Blender's aligned buttons */
QToolButton[seg="first"] {{ border-top-right-radius: 0; border-bottom-right-radius: 0; }}
QToolButton[seg="mid"] {{ border-radius: 0; border-left: none; }}
QToolButton[seg="last"] {{ border-top-left-radius: 0; border-bottom-left-radius: 0; border-left: none; }}

/* search */
QToolButton#palette {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {r}px;
    color: {t["text.faint"]}; padding: 3px 10px; text-align: left; }}
QToolButton#palette:hover {{ border-color: {t["border.strong"]}; color: {t["text.dim"]}; }}
QFrame#palettePopup {{ background: {t["bg.input"]}; border: 1px solid {t["border.strong"]}; border-radius: {ra}px; }}
QFrame#palettePopup QListWidget {{ background: transparent; border: none; }}
QFrame#palettePopup QListWidget::item {{ padding: 2px 4px; border-radius: 3px; }}
QFrame#palettePopup QListWidget::item:selected {{ background: {t["accent"]}; color: {t["text.hi"]}; }}

/* progress (wcol_progress) and status bar */
QProgressBar#cook {{ background: {t["bg.input"]}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar#cook::chunk {{ background: {t["state.cooking"]}; border-radius: 3px; }}
QStatusBar {{ background: {t["bg.tab"]}; color: {t["text.faint"]}; font-size: {t["size.xs"]}px; }}
QStatusBar QLabel {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; }}
QStatusBar::item {{ border: none; }}

/* scroll bars (wcol_scroll) */
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t["bg.button"]}; border-radius: 3px; min-height: 24px; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t["bg.button"]}; border-radius: 3px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""
