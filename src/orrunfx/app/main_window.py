# SPDX-License-Identifier: GPL-3.0-or-later
"""The orrun-fx main window.

The layout follows Blender's default Layout workspace: a top bar with menus
and workspace tabs; the viewport with the timeline under it; the outliner
top-right and the properties editor bottom-right; a status bar. Every area is
a rounded block with its own header. Every edit goes through the command API
on the worker thread; the window only draws snapshots and sends commands.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QEvent, QSettings, QSize, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QColor, QCursor, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..core import animation as A
from ..core import nodegraph as G
from ..core import params as P
from ..core.commands import PRESETS, CommandError, Engine
from ..gas.presets import PYRO_PRESETS
from . import start_screen as SS
from . import workspaces as WS
from .agent_panel import AgentLink, AgentPanel, changes_scene
from .character_panel import CharacterPanel
from .create_panel import CreatePanel, NewCharacterDialog
from .icons import icon
from .node_editor import NodeView
from .curve_editor import CurveEditor
from .palette import CommandPalette, Entry
from .spreadsheet import Spreadsheet
from .theme import TOKENS, stylesheet
from .timeline import TimelineWidget
from .viewport import Viewport
from .widgets import Area, AreaHeader, PropPanel, icon_button, join
from .worker import SimWorker, Snapshot

SCENE_FILTER = "orrun-fx scenes (*.orrun *.json)"
ANIM_COMMANDS = ("set_node_flag", "set_keyframe", "delete_keyframe", "set_keyframes", "set_expression", "clear_animation")
NODE_OWNER = "__node__:"  # prefix of a property field's owner when it edits a graph node


def make_viewport():
    """GPU viewport when OpenGL 3.3 is available, otherwise the software one.

    Set ORRUNFX_VIEWPORT=software to force the fallback.
    """
    import os

    if os.environ.get("ORRUNFX_VIEWPORT", "").lower() != "software":
        try:
            from .gl_viewport import GLViewport, gl_available

            if gl_available():
                return GLViewport()
        except Exception:  # noqa: BLE001 - PyOpenGL missing or driver trouble
            pass
    return Viewport()


WORKSPACES = tuple(w.name for w in WS.WORKSPACES)  # table and docs: workspaces.py, docs/WORKSPACES.md
# Panels each workspace shows until the user rearranges it (then their layout is kept).
WORKSPACE_DOCKS = {w.name: w.docks for w in WS.enabled()}
# character creation commands of the shared character core (docs/WORKSPACES.md "Creating characters")
CREATE_READS = ("character_sliders", "character_presets", "character_tiers")
CREATE_EDITS = ("new_character", "set_character_sliders", "apply_character_preset", "set_character_outputs",
                "create_character_batch", "reroll_character", "promote_character", "publish_character")
CREATE_COMMANDS = CREATE_READS + CREATE_EDITS
LAYOUT_VERSION = 4  # bump when the set of docks changes, so layouts saved by older builds are not restored
VIEWS = (("persp", "view_perspective", "Perspective"), ("front", "axis_front", "Front"),
         ("side", "axis_side", "Side"), ("top", "axis_top", "Top"))  # fmt: skip
DISPLAY = (("grid", "grid", "Grid"), ("tank", "shading_bbox", "Tank"), ("particles", "particles", "Particles"),
           ("bodies", "mesh_cube", "Bodies"))  # fmt: skip
# Viewport shading, as Blender's header shows it (Z opens the same choice as a menu at the mouse)
SHADINGS = (("solid", "shading_solid", "Solid", "Fast studio light: for working on the scene"),
            ("lit", "shading_rendered", "Lit",
             "Film look: soft shadows, liquid surfaces, glass and AgX colour, as a shot would be lit"),
            ("debug", "shading_wire", "Debug", "Solver view: fluid as particles coloured by speed"))  # fmt: skip
TOOLS = (("select", "select_set", "Select  (W): click an object"),
         ("move", "empty_arrows", "Move  (G): drag an object's start position; Shift moves up and down"),
         ("add", "add", "Add box  (Shift+A): click the floor to drop a box"))
# Labels for parameters that have no ParamSpec yet (an imported character's body)
FALLBACK_LABELS = {"position": "Position", "friction": "Friction", "hold": "Hold first pose"}
FALLBACK_HELP = {"hold": "Seconds the body keeps its first pose before the shot plays (dressing sews in that time)",
                 "friction": "How much cloth grips the body (0 slides, 1 sticks)"}
SOLVER_ICON = {"rigid": "mesh_cube", "fluid": "mod_fluidsim", "metal": "mesh_grid", "gas": "force_force"}
# Object properties grouped into panels, as Blender groups Transform, Physics...
PANELS = {
    "rigid_box": (("Transform", ("position", "half_extents")), ("Rigid Body", ("density", "velocity")),
                  ("Sound", ("sound_material",))),
    "fluid_block": (("Domain", ("lo", "hi")), ("Fluid", ("spacing", "density", "viscosity"))),
    "breakable": (("Transform", ("position", "half_extents", "rotation")),
                  ("Material", ("material", "density", "velocity")),
                  ("Fracture", ("pieces", "style", "seed", "impact", "impact_focus", "grain", "detail")),
                  ("Glue", ("glue", "strength", "anchored")), ("Debris", ("debris", "dust")),
                  ("Sound", ("sound_material",))),
    "mesh_collider": (("Transform", ("position",)), ("Collision", ("friction", "hold"))),
    "metal_sheet": (("Transform", ("position", "size", "rotation")),
                    ("Metal", ("material", "thickness", "resolution", "velocity")),
                    ("Welds", ("welded", "weld_strength")), ("Sound", ("sound_material",))),
    "gas_domain": (("Domain", ("lo", "hi", "voxel_size")),
                   ("Air", ("ambient", "wind", "buoyancy", "smoke_weight", "vorticity", "dissipation", "cooling")),
                   ("Fire", ("ignition", "burn_rate", "heat", "max_temperature", "soot", "flame_lifetime",
                             "expansion")),
                   ("Detail", ("turbulence", "turbulence_size", "drag", "cfl", "max_steps"))),
    "gas_source": (("Emitter", ("center", "size", "shape", "attach_to", "start", "end")),
                   ("Emits", ("density", "temperature", "fuel", "velocity", "mode")),
                   ("Breakup", ("noise", "noise_size"))),
}
OBJECT_NODES = ("rigid_box", "fluid_block", "breakable")  # node types that make an object


class KeyButton(QWidget):
    """The keyframe button beside a number field: a filled diamond on a key, a hollow one (with a dot when
    animated) otherwise, an f for an expression. Painted directly, so no stylesheet can shrink it."""

    clicked = Signal()

    def __init__(self, state: str, colour: str):
        super().__init__()
        self.setObjectName("keyButton")
        self.state, self.colour = state, QColor(colour)
        self.setFixedSize(22, 22)
        self.setCursor(Qt.PointingHandCursor)
        self._hover = False

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()

    def paintEvent(self, _):
        from PySide6.QtCore import QPointF as _P
        from PySide6.QtGui import QPainter, QPen, QPolygonF

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self._hover:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(TOKENS["bg.hover"]))
            p.drawRoundedRect(self.rect(), 4, 4)
        c = QColor(TOKENS["text.hi"]) if self._hover and self.state == "none" else self.colour
        cx, cy, r = self.width() / 2, self.height() / 2, 6.5
        if self.state == "expression":
            f = p.font()
            f.setPixelSize(15)
            f.setItalic(True)
            f.setBold(True)
            p.setFont(f)
            p.setPen(c)
            p.drawText(self.rect(), Qt.AlignCenter, "f")
        else:
            p.setPen(QPen(c, 1.6))
            p.setBrush(c if self.state == "keyed" else Qt.NoBrush)
            p.drawPolygon(QPolygonF([_P(cx, cy - r), _P(cx + r, cy), _P(cx, cy + r), _P(cx - r, cy)]))
            if self.state == "animated":
                p.setPen(Qt.NoPen)
                p.setBrush(c)
                p.drawEllipse(_P(cx, cy), 2.0, 2.0)
        p.end()


def badge(text: str, colour: str) -> QLabel:
    b = QLabel(text)
    b.setObjectName("badge")
    c = QColor(colour)
    b.setStyleSheet(f"background: rgba({c.red()},{c.green()},{c.blue()},40); color: {colour};")
    return b


class ScrubSpinBox(QDoubleSpinBox):
    """Number field you can drag left/right to scrub, like studio apps.

    Click to type; drag horizontally to change the value by one step per 4 px
    (Shift for fine steps). Releasing after a drag commits like Enter does.
    """

    def __init__(self):
        super().__init__()
        self._press = None
        self.dragging = False
        self.lineEdit().installEventFilter(self)
        self.lineEdit().setCursor(QCursor(Qt.SizeHorCursor))

    def eventFilter(self, obj, e):
        et = e.type()
        if et == QEvent.MouseButtonPress and e.button() == Qt.LeftButton:
            self._press = (e.position().x(), self.value())
            self.dragging = False
        elif et == QEvent.MouseMove and self._press is not None:
            dx = e.position().x() - self._press[0]
            if self.dragging or abs(dx) > 3:
                self.dragging = True
                fine = 0.1 if e.modifiers() & Qt.ShiftModifier else 1.0
                self.setValue(self._press[1] + round(dx / 4) * self.singleStep() * fine)
                return True
        elif et == QEvent.MouseButtonRelease and self._press is not None:
            was = self.dragging
            self._press, self.dragging = None, False
            if was:
                self.editingFinished.emit()
                return True
        return super().eventFilter(obj, e)


def badge(text: str, colour: str) -> QLabel:
    b = QLabel(text)
    b.setObjectName("badge")
    c = QColor(colour)
    b.setStyleSheet(f"background: rgba({c.red()},{c.green()},{c.blue()},40); color: {colour};")
    return b


class MainWindow(QMainWindow):
    command = Signal(str, dict)  # to the worker thread
    agentCommand = Signal(str, object, object)  # an agent's command and the Future its answer goes to

    def __init__(self, engine: Engine | None = None, end_frame: int = 240, preset_spacing: float = 0.05,
                 settings: QSettings | None = None):
        """settings: where workspace layouts are kept between sessions (the app passes the user's;
        None keeps them for this window only, as tests want)."""
        super().__init__()
        self.setWindowTitle("orrun-fx")
        self.resize(1600, 960)
        self.setStyleSheet(stylesheet())
        self.setContentsMargins(4, 0, 4, 0)
        self.setDockOptions(QMainWindow.AnimatedDocks | QMainWindow.AllowTabbedDocks)
        self.engine = engine or Engine()
        self.end_frame = end_frame
        self.frames: dict[int, Snapshot] = {}
        self.pending = 0  # commands sent to the worker and not yet answered
        self.selected: str | None = None
        self.preset_spacing = preset_spacing
        self.preset: str | None = None
        self.workspace = "Layout"
        self._workspace_states: dict[str, object] = {}
        self.settings = settings
        self.start_screen = None
        self._fitting = False
        self.character_show = "mesh"  # how characters show in the viewport: mesh, surfels or compare
        self.character_info: dict[str, dict] = {}  # what import_character told us, by character name
        # character creation (W3) needs the creation commands of the shared character core
        self.can_create = all(hasattr(self.engine, c) for c in CREATE_COMMANDS)
        self.create_name: str | None = None  # the character the Create area shapes
        self._live_values: dict[str, float] = {}  # slider moves not yet sent (one send per frame while dragging)
        self._batch: list[dict] = []
        self._slider_sends: list[bool] = []  # final flag of each set_character_sliders not yet answered
        self.cook_id = 0
        self.cooking: dict | None = None  # {"id", "target"} while a cook runs
        self.prop_tab = "object"
        self._play_times: list[float] = []

        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(30)
        self._live_timer.timeout.connect(self._flush_live)

        self.thread = QThread(self)
        self.worker = SimWorker(self.engine)
        self.worker.moveToThread(self.thread)
        self.command.connect(self.worker.run_command)
        self.worker.frameReady.connect(self._on_frame)
        self.worker.commandDone.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.agentCommand.connect(self.worker.run_agent)
        self.worker.agentDone.connect(self._on_agent_done)
        # a MainWindow slot, so Qt queues it onto the UI thread (a bare lambda would run in the worker)
        self.worker.agentProgress.connect(self._on_agent_progress)
        self.thread.start()
        # agents (Claude, Hermes) share this scene over the live link; start_agent_link opens it
        self.agent_link = AgentLink(self)
        self.agent_link.request.connect(self._agent_request)

        self.play_timer = QTimer(self)
        self.play_timer.setInterval(0)
        self.play_timer.timeout.connect(self._tick)

        self.viewport = make_viewport()
        self._build_status()
        self._build_actions()
        self._build_topbar()
        self._build_docks()
        central = QWidget()
        central.setObjectName("central")
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.setSpacing(4)
        lay.addWidget(self._build_viewport_area(), 1)
        lay.addWidget(self._build_timeline())
        self.setCentralWidget(central)
        self.palette = CommandPalette(self, self.palette_entries)
        self._update_undo_buttons()
        self._show_pipeline()
        self._fill_create()
        self._build_shelf()
        self._hint_areas = {self.viewport: "viewport", self.node_view.viewport(): "nodes", self.slider: "timeline",
                            self.outliner.viewport(): "outliner"}
        for w in self._hint_areas:
            w.installEventFilter(self)
        self.show_mouse_hints("viewport")
        self._base_state = self.saveState(LAYOUT_VERSION)  # every workspace's default starts from this
        self._restore_settings()

    # -- actions (menus, shortcuts and the palette share them) ------------------------------
    def _act(self, text, slot, shortcut=None, icon_name=None, checkable=False, checked=False, tip="") -> QAction:
        a = QAction(text, self)
        if shortcut is not None:
            a.setShortcut(QKeySequence(shortcut))
        if icon_name:
            a.setIcon(icon(icon_name))
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
            a.toggled.connect(slot)
        else:
            a.triggered.connect(slot)
        if tip:
            a.setToolTip(tip)
        self.addAction(a)
        return a

    def _build_actions(self):
        A = self._act
        self.act_new = A("New Scene", self.new_scene, "Ctrl+N", "file_new")
        self.act_open = A("Open Scene…", self.open_scene, "Ctrl+O", "file_folder")
        self.act_save = A("Save Scene As…", self.save_scene, "Ctrl+Shift+S", "export")
        self.act_quit = A("Quit", self.close, "Ctrl+Q")
        self.act_undo = A("Undo", self.undo, QKeySequence.Undo, "loop_back")
        self.act_redo = A("Redo", self.redo, "Ctrl+Shift+Z", "loop_forwards")
        A("Redo", self.redo, "Ctrl+Y")
        self.act_search = A("Search…", self.open_palette, "Ctrl+K", "viewzoom")
        self.act_play = A("Play / Pause", self.toggle_play, Qt.Key_Space, "play")
        self.act_next = A("Next Frame", lambda: self.step(1), ".", "frame_next")
        self.act_prev = A("Previous Frame", self.prev_frame, ",", "frame_prev")
        self.act_start = A("Jump to Start", self.jump_start, "Shift+Left", "rew")
        self.act_end = A("Jump to Last Cooked Frame", self.jump_end, "Shift+Right", "ff")
        self.act_reset = A("Reset Simulation", self.reset, "Home", "file_refresh")
        self.act_cook = A("Cook to End", lambda: self.cook_to(self.slider.range_out), None, "render_animation")
        self.act_cancel = A("Cancel Cook", self.cancel_cook, None, "cancel")
        A("Escape", self.escape, Qt.Key_Escape)
        self.act_marker = A("Add Marker", lambda: self.add_marker(), "M", "marker_hlt")
        self.act_rename_marker = A("Rename Marker…", lambda: self.edit_marker(self.slider.value()), None, "marker")
        self.act_remove_marker = A("Remove Marker", self.remove_marker, None, "x")
        self.loop_btn = A("Loop Playback", lambda _: None, "L", "loop_forwards", checkable=True, checked=True)
        self.realtime_btn = A("Real-time Playback", lambda _: self._update_play_interval(), None, "time",
                              checkable=True, checked=False,
                              tip="On: play at the scene frame rate. Off: show every frame as fast as it cooks.")
        self.act_frame = A("Frame All", self.frame_all, None, "zoom_all")
        self.act_max = A("Toggle Maximize Area", lambda: self.toggle_maximize(self.area_under_cursor() or "viewport"),
                         "Ctrl+Space", "fullscreen_enter")  # fmt: skip
        self.act_about = A("About orrun-fx", self.about)
        self.act_start_screen = A("Start Screen", lambda: self.show_start_screen(), None, "file_new",
                           tip="New scene, templates, recent scenes and checks of this PC")
        self.act_components = A("Components…", self.show_components, None, "file_refresh",
                                tip="Download and check the outside tools and models orrun-fx uses")
        self.act_shading = A("Viewport Shading…", lambda: self.shading_menu().popup(QCursor.pos()), "Z",
                             "shading_rendered", tip="Solid, Lit or Debug")
        A("Select Tool", lambda: self.set_tool("select"), "W")
        A("Move Tool", lambda: self.set_tool("move"), "G")
        A("Add Box Tool", lambda: self.set_tool("add"), "Shift+A")
        A("Delete", self.delete_selected, "X")
        A("Delete", self.delete_selected, QKeySequence.Delete)
        self.act_import_character = A("Import Character…", self.import_character, "Ctrl+I", "import",
                                      tip="Import a character package: both its outputs come from the same body")
        self.act_new_character = A("New Character…", self.new_character, "Ctrl+Shift+N", "outliner_ob_armature",
                                   tip="Make a character from the base body: shape it, then use it as Poly or Splat")
        self.act_new_character.setEnabled(self.can_create)
        A("Next Workspace", lambda: self.set_workspace(WS.neighbour(self.workspace, 1)), "Ctrl+PgDown")
        A("Previous Workspace", lambda: self.set_workspace(WS.neighbour(self.workspace, -1)), "Ctrl+PgUp")
        for w in WS.enabled():
            if w.shortcut:
                A(f"{w.name} Workspace", lambda _=False, n=w.name: self.set_workspace(n), w.shortcut)

    def _build_scene_menus(self, menu) -> None:
        """Add, Object, Select, View, Simulate and Render: every scene command, with its shortcut (Blender's order)."""
        A = self._act
        self.act_add_box = A("Rigid Box", lambda: self.add_object("rigid_box"), None, "mesh_cube",
                             tip="A rigid box in the tank, ready to simulate")
        self.act_add_fluid = A("Fluid Block", lambda: self.add_object("fluid_block"), None, "matfluid",
                               tip="A block of fluid in the tank")
        self.add_node_menu = QMenu("Node")
        self.add_node_menu.setIcon(icon("nodetree"))
        self.add_node_menu.aboutToShow.connect(self._fill_add_node_menu)
        self.add_menu = menu("Add", [self.act_add_box, self.act_add_fluid, None, self.add_node_menu, None,
                                     self.act_import_character, self.act_marker])
        self.act_move = A("Move", lambda: self.set_tool("move"), None, "empty_arrows", tip="Move tool  (G)")
        self.act_delete = A("Delete", self.delete_selected, None, "trash", tip="Delete the selection  (X)")
        self.act_hide = A("Hide / Show", self.toggle_selected_hidden, "H", "hide_off",
                          tip="Hide the selected object in the viewport, or show it again")
        self.act_show_all = A("Show All", self.show_all, "Alt+H", "hide_off")
        self.act_props = A("Properties", lambda: (self.params_dock.show(), self.show_props("object")), None,
                           "properties", tip="Open the selected object's properties")
        self.object_menu = menu("Object", [self.act_move, self.act_delete, None, self.act_hide, self.act_show_all,
                                           None, self.act_props])
        self.act_select_tool = A("Select Tool", lambda: self.set_tool("select"), None, "select_set",
                                 tip="Select tool  (W)")
        self.act_select_none = A("Select None", self.deselect, "Alt+A", "x")
        self.act_select_next = A("Next Object", lambda: self.select_step(1), None, "frame_next")
        self.act_select_prev = A("Previous Object", lambda: self.select_step(-1), None, "frame_prev")
        self.select_objects_menu = QMenu("Objects")
        self.select_objects_menu.aboutToShow.connect(self._fill_select_menu)
        self.select_menu = menu("Select", [self.act_select_tool, self.act_select_none, None, self.act_select_next,
                                           self.act_select_prev, None, self.select_objects_menu])
        self.view_menu = menu("View", [])
        self.view_menu.aboutToShow.connect(self._fill_view_menu)
        self.act_autocook = A("Auto-cook", lambda on: self.autocook_btn.setChecked(on), None, "file_refresh",
                              checkable=True, checked=True, tip="Re-simulate after each edit")
        self.simulate_menu = menu("Simulate", [self.act_play, self.act_next, self.act_prev, self.act_start,
                                               self.act_end, None, self.act_reset, self.act_cook, self.act_cancel,
                                               None, self.act_autocook, self.loop_btn, self.realtime_btn])
        self.act_save_image = A("Save Viewport Image…", self.save_viewport_image, "F12", "render_animation",
                                tip="Save the viewport as it looks now as a PNG")
        self.act_flipbook = A("Render Flipbook…", self.render_flipbook, "Ctrl+F12", "render_animation",
                              tip="Save every cooked frame of the play range as a PNG sequence, as the viewport shows it")
        self.render_menu = menu("Render", [self.act_save_image, self.act_flipbook])

    def _fill_add_node_menu(self) -> None:
        m = self.add_node_menu
        m.clear()
        for a in self.node_view.add_menu().actions():
            m.addAction(a) if not a.isSeparator() else m.addSection(a.text())

    def _fill_select_menu(self) -> None:
        m = self.select_objects_menu
        m.clear()
        names = self.engine.scene.object_names()
        for n in names:
            a = m.addAction(n, lambda n=n: self.select(n))
            a.setCheckable(True)
            a.setChecked(n == self.selected)
        if not names:
            m.addAction("No objects").setEnabled(False)

    def _fill_view_menu(self) -> None:
        m = self.view_menu
        m.clear()
        for key, icon_name, label in VIEWS:
            m.addAction(icon(icon_name), f"{label} View", lambda k=key: self.set_view(k))
        m.addAction(icon("zoom_all"), "Frame All", self.frame_all).setShortcut(QKeySequence("F"))
        m.addSeparator()
        sh = m.addMenu(icon("shading_rendered"), "Shading")
        for key, icon_name, label, tip in SHADINGS:
            a = sh.addAction(icon(icon_name), label, lambda k=key: self.set_shading(k))
            a.setCheckable(True)
            a.setChecked(self.viewport.shading == key)
            a.setToolTip(tip)
        ov = m.addMenu(icon("overlay"), "Overlays")
        for key, icon_name, label in DISPLAY:
            a = ov.addAction(icon(icon_name), label)
            a.setCheckable(True)
            a.setChecked(self.display_buttons[key].isChecked())
            a.toggled.connect(lambda on, k=key: self.set_display(k, on))
        m.addSeparator()
        a = m.addAction(icon("tool_settings"), "Shelf", lambda: self.set_shelf_visible(not self.shelf_visible()))
        a.setCheckable(True)
        a.setChecked(self.shelf_visible())
        m.addAction(self.act_max)
        m.addAction(self.act_search)
        m.addAction(self.act_start_screen)

    def _build_topbar(self):
        bar = QFrame()
        bar.setObjectName("topbar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 4, 8, 0)
        h.setSpacing(2)
        logo = QLabel("orrun<span style='color:%s'>·</span>fx" % TOKENS["active"])
        logo.setObjectName("title")
        h.addWidget(logo)
        h.addSpacing(10)
        self.header = bar  # kept for tests and screenshots

        def menu(title, items):
            b = QToolButton()
            b.setObjectName("menu")
            b.setText(title)
            b.setPopupMode(QToolButton.InstantPopup)
            m = QMenu(title, b)
            for it in items:
                if it is None:
                    m.addSeparator()
                elif isinstance(it, QMenu):
                    m.addMenu(it)
                else:
                    m.addAction(it)
            m.setTearOffEnabled(True)  # every menu can be torn off into a floating palette (dashed line on top)
            m.setToolTipsVisible(True)
            b.setMenu(m)
            h.addWidget(b)
            self.top_menus.append(b)
            return m

        self.top_menus: list[QToolButton] = []
        # narrow windows fold every menu into one button (Blender's collapsed menus)
        self.menus_btn = QToolButton()
        self.menus_btn.setObjectName("menu")
        self.menus_btn.setText("☰")
        self.menus_btn.setToolTip("Menus")
        self.menus_btn.setAccessibleName("Menus")
        self.menus_btn.setPopupMode(QToolButton.InstantPopup)
        self.menus_btn.setMenu(QMenu(self.menus_btn))
        self.menus_btn.menu().aboutToShow.connect(self._fill_menus_btn)
        self.menus_btn.hide()
        h.addWidget(self.menus_btn)
        self.file_menu = menu("File", [self.act_new, self.act_open, self.act_save, None, self.act_new_character,
                                       self.act_import_character, None, self.act_quit])
        menu("Edit", [self.act_undo, self.act_redo, None, self.act_search])
        self._build_scene_menus(menu)
        self.preset_actions: dict[str, QAction] = {}
        group = QActionGroup(self)
        group.setExclusive(True)
        for name, preset in PRESETS.items():
            a = QAction(icon("preset"), preset.label, self)
            a.setCheckable(True)
            a.setToolTip(preset.description)
            a.setStatusTip(preset.description)
            a.triggered.connect(lambda _=False, n=name: self.load_preset(n, spacing=self.preset_spacing))
            group.addAction(a)
            self.preset_actions[name] = a
        soon = []
        for label, tip in (("Cloth Drape", "phase 2: cloth"), ("Pod Crash", "phase 3: destruction, fire and smoke")):
            a = QAction(f"{label}  (coming in {tip})", self)
            a.setEnabled(False)
            soon.append(a)
        # templates live under File > New from Template, as in Blender (one less menu in the top bar)
        self.presets_menu = QMenu("New from Template", self)
        self.presets_menu.setIcon(icon("preset"))
        self.presets_menu.setToolTipsVisible(True)
        for a in [*self.preset_actions.values(), None, *soon]:
            self.presets_menu.addSeparator() if a is None else self.presets_menu.addAction(a)
        self.file_menu.insertMenu(self.file_menu.actions()[1], self.presets_menu)
        self.window_menu = menu("Window", [self.act_max])
        menu("Help", [self.act_start_screen, self.act_components, None, self.act_about])
        h.addSpacing(16)

        # workspace tabs
        self.workspace_buttons: dict[str, QToolButton] = {}
        tabs = QButtonGroup(self)
        tabs.setExclusive(True)
        group = None
        for ws in WS.WORKSPACES:
            if group is not None and ws.group != group:  # a thin rule between groups of tabs
                rule = QFrame()
                rule.setObjectName("tabGroup")
                rule.setFixedHeight(22)
                h.addWidget(rule, 0, Qt.AlignBottom)
            group = ws.group
            name = ws.name
            b = QToolButton()
            b.setText(name)
            b.setObjectName("tab")
            b.setCheckable(True)
            if ws.pipeline:  # character workspaces wear their pipeline's colour
                b.setProperty("pipeline", ws.pipeline)
                b.setIcon(icon(ws.icon, WS.PIPELINES[ws.pipeline]["token"], WS.PIPELINES[ws.pipeline]["token"]))
                b.setIconSize(QSize(14, 14))
                b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            keys = f"  ({ws.shortcut})" if ws.shortcut else ""
            b.setToolTip(f"{name} workspace{keys}: {ws.hint}" if ws.enabled else ws.hint)
            b.setEnabled(ws.enabled)
            b.clicked.connect(lambda _=False, n=name: self.set_workspace(n))
            tabs.addButton(b)
            h.addWidget(b, 0, Qt.AlignBottom)
            self.workspace_buttons[name] = b
        self.workspace_buttons["Layout"].setChecked(True)
        self.tab_rules = [w for w in self.header.findChildren(QFrame) if w.objectName() == "tabGroup"]
        # when the window is too narrow for the tabs, one button lists the workspaces instead
        self.ws_menu_btn = QToolButton()
        self.ws_menu_btn.setObjectName("tab")
        self.ws_menu_btn.setPopupMode(QToolButton.InstantPopup)
        self.ws_menu_btn.setToolTip("Workspace  (Ctrl+PgUp / Ctrl+PgDn)")
        m = QMenu(self.ws_menu_btn)
        for ws in WS.WORKSPACES:
            a = m.addAction(icon(ws.icon), ws.name, lambda n=ws.name: self.set_workspace(n))
            a.setEnabled(ws.enabled)
        self.ws_menu_btn.setMenu(m)
        self.ws_menu_btn.setText("Layout")
        self.ws_menu_btn.hide()
        h.addWidget(self.ws_menu_btn, 0, Qt.AlignBottom)
        self.topbar_layout = h
        h.addStretch(1)
        self.palette_button = QToolButton()
        self.palette_button.setObjectName("palette")
        self.palette_button.setIcon(icon("viewzoom", "text.faint"))
        self.palette_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._fit_topbar()
        self.palette_button.setToolTip("Search  (Ctrl+K)")
        self.palette_button.clicked.connect(self.open_palette)
        h.addWidget(self.palette_button)
        h.addSpacing(12)
        self.undo_btn = icon_button("loop_back", "Undo  (Ctrl+Z)", self.undo)
        self.redo_btn = icon_button("loop_forwards", "Redo  (Ctrl+Shift+Z)", self.redo)
        h.addWidget(self.undo_btn)
        h.addWidget(self.redo_btn)
        h.addSpacing(12)
        self.scene_label = QLabel("untitled")
        self.scene_label.setObjectName("dim")
        h.addWidget(self.scene_label)
        h.addSpacing(10)
        self.repeat_badge = QToolButton()
        self.repeat_badge.setObjectName("badge")
        self.repeat_badge.setCursor(Qt.PointingHandCursor)
        self.repeat_badge.clicked.connect(self.toggle_repeatable)
        self._show_repeatable(False)
        self.device_badge = badge("CPU", TOKENS["text.dim"])
        h.addWidget(self.repeat_badge)
        h.addSpacing(4)
        h.addWidget(self.device_badge)
        bar.setFixedHeight(34)
        self.setMenuWidget(bar)
        self._fit_topbar()

    # -- areas -----------------------------------------------------------------------------------
    def _dock(self, name: str, icon_name: str, body: QWidget, area) -> QDockWidget:
        d = QDockWidget(name, self)
        d.setObjectName(name)
        header = AreaHeader(icon_name, name)
        header.stretch()
        d.setTitleBarWidget(header)
        d.header = header
        # every area can fill the window (Ctrl+Space over it, or this button) and stay put across workspaces
        d.pin_btn = header.add(icon_button("unpinned", f"Pin {name}: keep it open in every workspace", checkable=True))
        d.pin_btn.toggled.connect(lambda on, dock=d: self._set_pinned(dock, on))
        d.max_btn = header.add(icon_button("fullscreen_enter", f"Maximize {name}  (Ctrl+Space)",
                                           lambda dock=d: self.toggle_maximize(dock)))  # fmt: skip
        frame = QFrame()
        frame.setObjectName("area")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(body)
        d.setWidget(frame)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(area, d)
        self.window_menu.addAction(d.toggleViewAction())
        return d

    def _build_docks(self):
        self.window_menu.addSeparator()
        # outliner: objects by solver, with a visibility eye per object
        self.outliner = QTreeWidget()
        self.outliner.setColumnCount(2)
        self.outliner.setHeaderHidden(True)
        self.outliner.setIndentation(14)
        self.outliner.setIconSize(QSize(16, 16))
        self.outliner.header().setStretchLastSection(False)
        self.outliner.header().setSectionResizeMode(0, self.outliner.header().ResizeMode.Stretch)
        self.outliner.setColumnWidth(1, 28)
        self.outliner.itemSelectionChanged.connect(self._on_select)
        self.outliner.itemClicked.connect(self._on_outliner_click)
        self.outliner_dock = self._dock("Outliner", "outliner", self.outliner, Qt.RightDockWidgetArea)
        self.outliner_dock.setMinimumHeight(150)

        # properties: vertical tabs (Scene, Object) and collapsible panels
        props = QWidget()
        props.setObjectName("panel")
        pl = QHBoxLayout(props)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)
        tabs = QFrame()
        tabs.setObjectName("panel")
        tabs.setStyleSheet(f"QFrame#panel {{ background: {TOKENS['bg.tab']}; }}")
        tl = QVBoxLayout(tabs)
        tl.setContentsMargins(3, 6, 3, 6)
        tl.setSpacing(2)
        self.prop_tabs: dict[str, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for key, icon_name, tip in (("scene", "scene_data", "Scene"), ("object", "object_data", "Object")):
            b = icon_button(icon_name, f"{tip} properties", checkable=True, object_name="propTab")
            b.clicked.connect(lambda _=False, k=key: self.show_props(k))
            group.addButton(b)
            tl.addWidget(b)
            self.prop_tabs[key] = b
        self.prop_tabs["object"].setChecked(True)
        tl.addStretch(1)
        pl.addWidget(tabs)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.params = QWidget()
        self.params.setObjectName("panel")
        self.params_layout = QVBoxLayout(self.params)
        self.params_layout.setContentsMargins(8, 8, 8, 8)
        self.params_layout.setSpacing(6)
        scroll.setWidget(self.params)
        pl.addWidget(scroll, 1)
        self.params_dock = self._dock("Properties", "properties", props, Qt.RightDockWidgetArea)
        self.params_dock.setMinimumWidth(320)
        self.params_dock.setMaximumWidth(460)
        self.splitDockWidget(self.outliner_dock, self.params_dock, Qt.Vertical)

        # character: one character, its two outputs (Poly and Splat workspaces share it)
        self.character_panel = CharacterPanel()
        self.character_panel.importRequested.connect(self.import_character)
        self.character_panel.characterPicked.connect(self._on_character_picked)
        self.character_panel.finalOutputChanged.connect(self.set_final_output)
        self.character_dock = self._dock("Character", "outliner_ob_armature", self.character_panel,
                                         Qt.RightDockWidgetArea)
        self.splitDockWidget(self.outliner_dock, self.character_dock, Qt.Vertical)
        self.character_dock.hide()  # the Layout workspace does not show it

        # create: shape a character's body and face, its tier, background batches (Character workspace)
        self.create_panel = CreatePanel()
        self.create_panel.newRequested.connect(lambda: self.new_character() if self.can_create
                                               else self.import_character())
        self.create_panel.slidersEdited.connect(self.edit_sliders)
        self.create_panel.presetApplied.connect(
            lambda n, pid, amount: self._send_create("apply_character_preset", name=n, preset=pid, amount=amount))
        self.create_panel.tierPicked.connect(lambda n, t: self._send_create("set_character_outputs", name=n, tier=t))
        self.create_panel.batchRequested.connect(lambda args: self.make_batch(**args))
        self.create_panel.rerollRequested.connect(lambda n: self._send_create("reroll_character", name=n))
        self.create_panel.promoteRequested.connect(lambda n: self._send_create("promote_character", name=n))
        self.create_panel.publishRequested.connect(lambda n: self._send_create("publish_character", name=n))
        self.create_dock = self._dock("Create", "sculptmode_hlt", self.create_panel, Qt.LeftDockWidgetArea)
        self.create_dock.setMinimumWidth(340)
        self.create_dock.hide()

        # activity: every command from the UI and agents (Blender's Info editor)
        self.log = QListWidget()
        self.log.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.log.setTextElideMode(Qt.ElideRight)
        self.log_dock = self._dock("Activity", "info", self.log, Qt.RightDockWidgetArea)
        self.tabifyDockWidget(self.outliner_dock, self.log_dock)
        # agent: the live link's state, every agent call, pause, and setup for Claude and Hermes
        self.agent_panel = AgentPanel(self.agent_link)
        self.agent_panel.undoRequested.connect(self.undo)
        self.agent_dock = self._dock("Agent", "console", self.agent_panel, Qt.RightDockWidgetArea)
        self.tabifyDockWidget(self.outliner_dock, self.agent_dock)
        self.outliner_dock.raise_()
        # node editor: the scene as a graph, along the bottom (Blender's Geometry Nodes workspace)
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        self.node_view = NodeView()
        self.node_view.objectSelected.connect(self._on_node_select)
        self.node_view.nodesMoved.connect(lambda pos: self.send("set_node_layout", positions=pos))
        self.node_view.nodeSelected.connect(self._on_graph_node)
        self.node_view.linkAdded.connect(self.add_link)
        self.node_view.addRequested.connect(self.add_node)
        self.node_view.flagToggled.connect(self.toggle_flag)
        self.node_view.node_types = self.engine.describe_node_types()
        self.selected_node: str | None = None  # a node that is not an object (Array, a solver…)
        self.anim_node: str | None = None  # the node whose keys the Curves editor and timeline show
        self._reserved: set[str] = set()  # names given to queued create commands
        self.node_view.message.connect(lambda m: self.notice(m, 5000))
        self.node_dock = self._dock("Node Editor", "nodetree", self.node_view, Qt.BottomDockWidgetArea)
        self.node_dock.header.add(icon_button("zoom_all", "Frame all nodes  (Home)", self.node_view.frame_all))
        self.node_dock.header.add(icon_button("add", "Add a node  (Tab or Shift+A in the editor)",
                                              lambda: self.node_view.add_menu().popup(QCursor.pos())))
        # spreadsheet: attribute values of the selected node's geometry, tabbed with the node editor (Houdini)
        self.spreadsheet = Spreadsheet(self.engine)
        self.spreadsheet_dock = self._dock("Spreadsheet", "grid", self.spreadsheet, Qt.BottomDockWidgetArea)
        self.tabifyDockWidget(self.node_dock, self.spreadsheet_dock)
        # curves: keyframed and expression channels of the selected node (Blender's Graph Editor)
        self.curves = CurveEditor()
        self.curves.keysEdited.connect(lambda n, c, keys: self._anim_edit("set_keyframes", n, c, keys=keys))
        self.curves.keyAdded.connect(lambda n, c, f, v: self._anim_edit("set_keyframe", n, c, frame=f, value=v))
        self.curves.keyDeleted.connect(lambda n, c, f: self._anim_edit("delete_keyframe", n, c, frame=f))
        self.curves.frameRequested.connect(self.go_to)
        self.curves.message.connect(lambda m: self.notice(m, 5000))
        self.curves_dock = self._dock("Curves", "keyframe_hlt", self.curves, Qt.BottomDockWidgetArea)
        self.curves_dock.header.add(icon_button("zoom_all", "Frame all keys  (Home)", lambda: self.curves.frame_all()))
        norm = self.curves_dock.header.add(icon_button("view_ortho", "Normalize: scale each curve to fit  (N)",
                                                       checkable=True))
        norm.setChecked(True)
        norm.toggled.connect(self.curves.set_normalize)
        self.tabifyDockWidget(self.node_dock, self.curves_dock)
        self.node_dock.raise_()
        self.coupling_list = QListWidget()  # shown in Scene properties
        self.coupling_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.coupling_list.setTextElideMode(Qt.ElideRight)

    def _build_viewport_area(self) -> QWidget:
        area = Area("view3d", "Viewport")
        area.setObjectName("viewportFrame")
        self.viewport_area = area
        hd = area.header
        # the header never forces the window wide: its groups fold instead (see _fit_headers)
        hd.setSizePolicy(QSizePolicy.Ignored, hd.sizePolicy().verticalPolicy())
        self.view_buttons: dict[str, QToolButton] = {}
        views = QButtonGroup(self)
        views.setExclusive(True)
        buttons = []
        for key, icon_name, label in VIEWS:
            b = icon_button(icon_name, f"{label} view", checkable=True)
            b.clicked.connect(lambda _=False, k=key: self.set_view(k))
            views.addButton(b)
            buttons.append(b)
            self.view_buttons[key] = b
        self.view_buttons["persp"].setChecked(True)
        self.view_row = hd.add(join(buttons))
        hd.add(icon_button("zoom_all", "Frame all  (F)", self.frame_all))
        hd.lay.addSpacing(10)
        # character workspaces: which pipeline you are in, and how characters show
        self.pipe_chip = QLabel("")
        self.pipe_chip.setObjectName("pipeChip")
        hd.add(self.pipe_chip)
        self.show_buttons: dict[str, QToolButton] = {}
        shows = QButtonGroup(self)
        shows.setExclusive(True)
        buttons = []
        for key, icon_name, label, tip in WS.SHOW_MODES:
            b = icon_button(icon_name, tip, checkable=True, text=label)
            b.clicked.connect(lambda _=False, k=key: self.set_character_show(k))
            shows.addButton(b)
            buttons.append(b)
            self.show_buttons[key] = b
        self.show_buttons["mesh"].setChecked(True)
        self.show_row = hd.add(join(buttons))
        hd.stretch()
        self.display_buttons: dict[str, QToolButton] = {}
        buttons = []
        for key, icon_name, label in DISPLAY:
            b = icon_button(icon_name, f"Show {label.lower()}", checkable=True)
            b.setChecked(True)
            b.toggled.connect(lambda on, k=key: self.set_display(k, on))
            buttons.append(b)
            self.display_buttons[key] = b
        self.display_row = hd.add(join(buttons))
        hd.lay.addSpacing(6)
        self.shading_buttons: dict[str, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        buttons = []
        for key, icon_name, label, tip in SHADINGS:
            b = icon_button(icon_name, f"{label} shading  (Z): {tip}", checkable=True)
            b.clicked.connect(lambda _=False, k=key: self.set_shading(k))
            group.addButton(b)
            buttons.append(b)
            self.shading_buttons[key] = b
        self.shading_buttons[self.viewport.shading].setChecked(True)
        self.shading_row = hd.add(join(buttons))
        hd.lay.addSpacing(6)
        self.view_more = self._overflow_button(hd, "More viewport options", self._viewport_more_menu)
        self.max_btn = icon_button("fullscreen_enter", "Maximize the viewport  (Ctrl+Space)", self.toggle_maximize)
        hd.add(self.max_btn)
        body = QFrame()
        body.setObjectName("panel")
        bl = QHBoxLayout(body)
        bl.setContentsMargins(1, 0, 1, 1)
        bl.setSpacing(0)
        bl.addWidget(self._build_toolbar())
        bl.addWidget(self.viewport, 1)
        area.body_layout.addWidget(body, 1)
        self.viewport_hint = self._build_viewport_hint(self.viewport)
        self.viewport.on_pick = self._on_pick
        self.viewport.on_move = self._on_move
        self.viewport.on_add = self._on_add
        return area

    def _build_toolbar(self) -> QWidget:
        """Blender's tool shelf: the active tool decides what the left mouse button does."""
        bar = QFrame()
        bar.setObjectName("panel")
        lay = QVBoxLayout(bar)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(2)
        self.tool_buttons: dict[str, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for key, icon_name, tip in TOOLS:
            b = icon_button(icon_name, tip, checkable=True, object_name="tool", size=20)
            b.clicked.connect(lambda _=False, k=key: self.set_tool(k))
            group.addButton(b)
            lay.addWidget(b)
            self.tool_buttons[key] = b
        self.tool_buttons["select"].setChecked(True)
        lay.addSpacing(10)
        self.delete_btn = icon_button("trash", "Delete the selected object  (X)", self.delete_selected,
                                      object_name="tool", size=20)
        lay.addWidget(self.delete_btn)
        lay.addStretch(1)
        return bar

    def set_tool(self, tool: str) -> None:
        self.viewport.tool = tool
        self.tool_buttons[tool].setChecked(True)
        hints = {"select": "Click an object to select it", "move": "Drag an object to move its start position "
                 "(Shift: up and down). The simulation re-cooks", "add": "Click the floor to drop a new box there"}
        self.notice(hints[tool], 4000)

    def _on_pick(self, name: str | None) -> None:
        if name:
            self.select(name)
        else:
            self.deselect()

    def deselect(self) -> None:
        self.node_view.select_object(None)
        self.selected = None
        self.viewport.selected = None
        self.viewport.update()
        self.outliner.blockSignals(True)
        self.outliner.clearSelection()
        self.outliner.blockSignals(False)
        self._fill_props()

    def _on_move(self, name: str, offset: list[float]) -> None:
        target = self.slider.value()
        self.cancel_cook()
        self.stop()
        self.send("translate_object", name=name, offset=offset)
        self._scene_changed(target)

    def _new_name(self, base: str) -> str:
        """A free object name. Names handed to commands still in the queue count as taken, so fast
        repeated adds never collide."""
        taken = set(self.engine.scene.object_names()) | set(self.engine.scene.graph["nodes"]) | self._reserved
        n = 1
        while f"{base}{n}" in taken:
            n += 1
        self._reserved.add(f"{base}{n}")
        return f"{base}{n}"

    def _on_add(self, position: list[float]) -> None:
        name = self._new_name("box")
        target = self.slider.value()
        self.cancel_cook()
        self.stop()
        self.send("create_object", kind="rigid_box", name=name, position=position, half_extents=[0.06, 0.06, 0.06],
                  density=800.0)
        if self.engine.scene.fluids and not any(r["source"] == "rigid" for r in self.engine.scene.coupling):
            self.send("set_coupling", source="rigid", target="fluid", mode="lagged")
        self._select_after = name
        self._scene_changed(target)

    def add_pyro(self, preset: str, scale: float = 1.0, detail: float = 1.0) -> None:
        """Drop a ready-made smoke or fire effect at the middle of the floor (one gas domain per scene)."""
        if self.engine.scene.gas_domains:
            self.notice("The scene already has smoke and fire; add sources to its domain instead")
            return
        name = self._new_name(preset.split("_")[0])
        target = self.slider.value()
        self.cancel_cook()
        self.stop()
        self.send("create_pyro", preset=preset, name=name, scale=scale, detail=detail)
        if self.engine.scene.rigid_boxes and not any(r["target"] == "gas" for r in self.engine.scene.coupling):
            self.send("set_coupling", source="rigid", target="gas", mode="lagged")
        self._select_after = name
        self._scene_changed(target)

    def add_coupling(self, source: str, target: str) -> None:
        target_frame = self.slider.value()
        self.cancel_cook()
        self.stop()
        self.send("set_coupling", source=source, target=target, mode="lagged")
        self._scene_changed(target_frame)

    def remove_coupling(self, source: str, target: str) -> None:
        target_frame = self.slider.value()
        self.cancel_cook()
        self.stop()
        self.send("remove_coupling", source=source, target=target)
        self._scene_changed(target_frame)

    def _graph_edit(self, command: str, **args) -> None:
        target_frame = self.slider.value()
        self.cancel_cook()
        self.stop()
        self.send(command, **args)
        self._scene_changed(target_frame)

    def add_link(self, source: str, output: str, target: str, input: str) -> None:
        self._graph_edit("connect", source=source, output=output, target=target, input=input)

    def add_node(self, node_type: str, pos: list | None = None) -> None:
        """Objects arrive wired to their solver and ready to simulate; other nodes arrive loose."""
        if node_type in OBJECT_NODES:
            self.add_object(node_type)
        else:
            self._graph_edit("create_node", type=node_type, pos=pos)

    def _on_graph_node(self, node_id) -> None:
        self.spreadsheet.show_node(node_id)
        self.anim_node = node_id if node_id in self.engine.scene.graph["nodes"] else None
        self._refresh_anim()
        nodes = self.engine.scene.graph["nodes"]
        is_object = node_id in nodes and nodes[node_id]["type"] in OBJECT_NODES
        had = self.selected_node
        self.selected_node = node_id if node_id in nodes and not is_object else None
        if had and not self.selected_node and not is_object:
            self._fill_props()
        if self.selected_node:
            self.selected = None
            self.viewport.selected = None
            self.viewport.update()
            self.show_props("object")

    def add_object(self, kind: str) -> None:
        if kind == "rigid_box":
            tank = self.engine.scene.tank
            if tank is not None:
                c = [(a + b) / 2 for a, b in zip(tank.lo, tank.hi, strict=True)]
                self._on_add([c[0], c[1], tank.lo[2] + 0.85 * (tank.hi[2] - tank.lo[2])])
            else:
                self._on_add([0.0, 0.0, 1.0])
            return
        if kind == "metal_sheet":
            name = self._new_name("plate")
            tank = self.engine.scene.tank
            floor = tank.lo[2] if tank is not None else 0.0
            c = [(a + b) / 2 for a, b in zip(tank.lo, tank.hi, strict=True)] if tank is not None else [0.0, 0.0, 0.0]
            target = self.slider.value()
            self.cancel_cook()
            self.stop()
            self.send("create_object", kind="metal_sheet", name=name, position=[c[0], c[1], floor + 0.6],
                      size=[1.0, 1.0], resolution=0.1)  # a quick preview; a finer resolution folds sharper
            self._select_after = name
            self._scene_changed(target)
            return
        if kind == "breakable":
            name = self._new_name("wall")
            tank = self.engine.scene.tank
            floor = tank.lo[2] if tank is not None else 0.0
            c = [(a + b) / 2 for a, b in zip(tank.lo, tank.hi, strict=True)] if tank is not None else [0.0, 0.0, 0.0]
            target = self.slider.value()
            self.cancel_cook()
            self.stop()
            self.send("create_object", kind="breakable", name=name, position=[c[0], c[1], floor + 0.5],
                      half_extents=[0.5, 0.1, 0.5])
            self._select_after = name
            self._scene_changed(target)
            return
        name = self._new_name("fluid")
        tank = self.engine.scene.tank
        lo = list(tank.lo) if tank is not None else [0.0, 0.0, 0.0]
        spacing = self.engine.scene.fluids[0].spacing if self.engine.scene.fluids else self.preset_spacing
        target = self.slider.value()
        self.cancel_cook()
        self.stop()
        self.send("create_object", kind="fluid_block", name=name, lo=lo,
                  hi=[lo[0] + 0.3, lo[1] + 0.3, lo[2] + 0.3], spacing=spacing)
        self._select_after = name
        self._scene_changed(target)

    def _on_node_select(self, name) -> None:
        if name:
            self.select(name)
        elif self.node_view.selected_link() is None and not self.node_view.selected_nodes():
            self.deselect()

    def delete_selected(self) -> None:
        link = self.node_view.selected_link()
        if link is not None:
            self._graph_edit("disconnect", source=link["from"], output=link["out"], target=link["to"], input=link["in"])
            return
        if self.selected_node and not self.selected:
            node, self.selected_node = self.selected_node, None
            self._graph_edit("delete_node", name=node)
            return
        if not self.selected:
            self.notice("Nothing selected to delete")
            return
        target = self.slider.value()
        self.cancel_cook()
        self.stop()
        self.send("delete_object", name=self.selected)
        self._scene_changed(target)

    # -- headers that narrow: groups fold into a "more" menu instead of forcing the window wide ---------
    def _overflow_button(self, hd, tip, build) -> QToolButton:
        b = icon_button("tria_down", tip)
        b.setObjectName("icon")
        b.setPopupMode(QToolButton.InstantPopup)
        m = QMenu(b)
        m.aboutToShow.connect(lambda: build(m))
        b.setMenu(m)
        b.hide()
        hd.add(b)
        return b

    def _viewport_more_menu(self, m: QMenu) -> None:
        m.clear()
        if self.view_row.isHidden():
            for key, icon_name, label in VIEWS:
                m.addAction(icon(icon_name), f"{label} view", lambda k=key: self.set_view(k))
            m.addSeparator()
        if self.display_row.isHidden():
            for key, icon_name, label in DISPLAY:
                a = m.addAction(icon(icon_name), f"Show {label.lower()}")
                a.setCheckable(True)
                a.setChecked(self.display_buttons[key].isChecked())
                a.toggled.connect(lambda on, k=key: self.set_display(k, on))
            m.addSeparator()
        if self.shading_row.isHidden():
            for key, icon_name, label, _tip in SHADINGS:
                a = m.addAction(icon(icon_name), f"{label} shading", lambda k=key: self.set_shading(k))
                a.setCheckable(True)
                a.setChecked(self.viewport.shading == key)

    def _timeline_more_menu(self, m: QMenu) -> None:
        m.clear()
        if self.timeline_menus[0].isHidden():
            for b in self.timeline_menus:
                sub = m.addMenu(b.text())
                for a in b.menu().actions():
                    sub.addAction(a)
        m.addAction(f"Frame rate: {self.rate_label.text()}").setEnabled(False)

    # groups that fold, most optional first
    def _fold_rules(self):
        return {
            "viewport": ("show_text", self.display_row, self.shading_row, self.view_row),
            "timeline": (self.rate_label, self.time_label, "autocook_text", self.timeline_menus, self.range_labels),
        }

    def _set_folded(self, what, hide: bool) -> None:
        if what == "show_text":
            for b in self.show_buttons.values():
                b.setToolButtonStyle(Qt.ToolButtonIconOnly if hide else Qt.ToolButtonTextBesideIcon)
        elif what == "autocook_text":
            self.autocook_btn.setToolButtonStyle(Qt.ToolButtonIconOnly if hide else Qt.ToolButtonTextBesideIcon)
        else:
            for wdg in what if isinstance(what, list) else [what]:
                wdg.setVisible(not hide)

    def _fit_headers(self) -> None:
        """Fold header groups that do not fit, most optional first, so areas can get narrow (Cloth's pattern
        column, half-screen windows). Folded actions stay reachable from the area's "more" menu."""
        if not hasattr(self, "timeline_more") or self._fitting:
            return
        self._fitting = True
        try:
            for area, rules in self._fold_rules().items():
                hd = (self.viewport_area if area == "viewport" else self.timeline).header
                more = self.view_more if area == "viewport" else self.timeline_more
                for what in rules:
                    self._set_folded(what, False)
                more.setVisible(False)
                avail = hd.width()
                for what in rules:
                    if hd.lay.minimumSize().width() <= avail:
                        break
                    self._set_folded(what, True)
                    if not isinstance(what, str):
                        more.setVisible(True)
        finally:
            self._fitting = False

    def _build_timeline(self) -> QWidget:
        area = Area("time", "Timeline")
        self.timeline = area
        hd = area.header
        hd.setSizePolicy(QSizePolicy.Ignored, hd.sizePolicy().verticalPolicy())

        def menu_button(title, actions):
            b = QToolButton()
            b.setObjectName("menu")
            b.setText(title)
            b.setPopupMode(QToolButton.InstantPopup)
            m = QMenu(b)
            for a in actions:
                m.addSeparator() if a is None else m.addAction(a)
            b.setMenu(m)
            hd.add(b)
            self.timeline_menus.append(b)
            return m

        self.timeline_menus: list[QToolButton] = []
        menu_button("Playback", [self.loop_btn, self.realtime_btn, None, self.act_cook, self.act_cancel,
                                 self.act_reset])
        self.marker_menu = menu_button("Marker", [self.act_marker, self.act_rename_marker, self.act_remove_marker])
        hd.lay.addSpacing(6)
        self.autocook_btn = icon_button(
            "file_refresh", "On: after an edit, re-simulate up to the frame you were looking at.\n"
            "Off: edits only rebuild frame 0; press Play to cook.", checkable=True, object_name="toggle",
            text="Auto-cook")
        self.autocook_btn.setChecked(True)
        self.autocook_btn.toggled.connect(lambda on: self.act_autocook.setChecked(on))
        hd.add(self.autocook_btn)
        hd.stretch()
        self.play_btn = icon_button("play", "Play / pause  (Space)", self.toggle_play)
        transport = [
            icon_button("rew", "Jump to start of range  (Shift+Left)", self.jump_start),
            icon_button("frame_prev", "Previous frame  (,)", self.prev_frame),
            self.play_btn,
            icon_button("frame_next", "Next frame, cooking it if needed  (.)", lambda: self.step(1)),
            icon_button("ff", "Jump to the last cooked frame  (Shift+Right)", self.jump_end),
        ]
        hd.add(join(transport))
        hd.stretch()
        self.frame_label = QLabel("F 000")
        self.frame_label.setObjectName("frame")
        self.frame_label.setMinimumWidth(52)
        hd.add(self.frame_label)
        self.time_label = QLabel("0.00 s")
        self.time_label.setObjectName("mono")
        self.time_label.setMinimumWidth(56)
        hd.add(self.time_label)
        self.rate_label = QLabel("24 fps")
        self.rate_label.setObjectName("faint")
        self.rate_label.setMinimumWidth(100)
        self.rate_label.setToolTip("Scene frame rate, and the actual playback rate while playing")
        hd.add(self.rate_label)
        self.range_labels: list[QLabel] = []
        for label, attr, tip, value in (("Start", "in_spin", "Playback start frame", 0),
                                        ("End", "out_spin", "Playback end frame (past the end extends the timeline)",
                                         self.end_frame)):
            lab = QLabel(label)
            lab.setObjectName("fieldLabel")
            hd.add(lab)
            s = QSpinBox()
            s.setRange(0, 100000)
            s.setValue(value)
            s.setButtonSymbols(QSpinBox.NoButtons)
            s.setAlignment(Qt.AlignCenter)
            s.setFixedWidth(56)
            s.setToolTip(tip)
            s.editingFinished.connect(self._on_range_typed)
            setattr(self, attr, s)
            hd.add(s)
            self.range_labels.append(lab)

        self.timeline_more = self._overflow_button(hd, "More timeline options", self._timeline_more_menu)
        self.slider = TimelineWidget()
        self.slider.setRange(0, self.end_frame)
        self.slider.set_play_range(0, self.end_frame)
        self.slider.valueChanged.connect(self._scrub)
        self.slider.valueChanged.connect(self._time_changed)
        self.slider.rangeChanged.connect(self._on_range_dragged)
        self.slider.markerActivated.connect(self.edit_marker)
        body = QFrame()
        body.setObjectName("panel")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(6, 4, 6, 6)
        bl.addWidget(self.slider)
        area.body_layout.addWidget(body)
        return area

    def _build_status(self):
        sb = self.statusBar()
        self.status_left = QLabel("Ready")
        self.status_right = QLabel("")
        # short-lived feedback ("Undid …", "Cook cancelled …") that frame stats don't overwrite
        self.notice_label = QLabel("")
        self.notice_label.setStyleSheet(f"color: {TOKENS['text']};")
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(lambda: self.notice_label.setText(""))
        # cook progress lives in the status bar, as Blender shows job progress
        self.cook_label = QLabel("")
        self.cook_bar = QProgressBar()
        self.cook_bar.setObjectName("cook")
        self.cook_bar.setTextVisible(False)
        self.cook_bar.setFixedWidth(140)
        self.cancel_btn = icon_button("cancel", "Stop cooking  (Esc). Frames already cooked are kept",
                                      self.cancel_cook, size=14)
        self.hint_label = QLabel("")
        self.hint_label.setObjectName("hints")
        self.hint_area = None
        sb.addWidget(self.hint_label)
        sb.addWidget(self.status_left, 1)
        for w in (self.cook_label, self.cook_bar, self.cancel_btn):
            w.setVisible(False)
            sb.addPermanentWidget(w)
        sb.addPermanentWidget(self.notice_label)
        sb.addPermanentWidget(self.status_right)
        ver = QLabel(f"orrun-fx {__version__}  ")
        sb.addPermanentWidget(ver)

    def notice(self, text: str, ms: int = 5000) -> None:
        self.notice_label.setText(text + "   ")
        self._notice_timer.start(ms)

    # -- commands ----------------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.pending > 0

    def send(self, command: str, /, *, origin: str = "UI", **args) -> None:
        """Queue a command for the worker. origin labels the Activity log (UI or agent);
        every other keyword is the command's own argument (coupling commands take source=)."""
        self.pending += 1
        self._log(origin, command, args)
        self.command.emit(command, args)

    # -- agents on the live link -------------------------------------------------------------
    def start_agent_link(self, port: int = 0, path=None):
        """Let agents work on this scene: ``orrunfx-mcp`` finds the app and its tools run here."""
        if self.agent_link.server is None:
            self.agent_link.start(port=port, path=path, extra={
                "capture_view": lambda width=1024, path=None: self.agent_link.on_ui(
                    lambda: self.capture_view(width, path))})
            self.agent_link.server.progress = lambda: self.worker.agent_progress
            self.agent_panel.refresh()
        return self.agent_link.server

    def stop_agent_link(self) -> None:
        self.agent_link.stop()
        self.agent_panel.refresh()

    def capture_view(self, width: int = 1024, path=None) -> dict:
        """The artist's viewport as they see it (their camera, their timeline frame), as a PNG for an agent."""
        from ..render import preview

        w, _ = preview.clamp_size(width, None)
        img = self.viewport.grab().toImage()
        if img.width() > w:
            img = img.scaledToWidth(w, Qt.SmoothTransformation)
        shown = self.slider.value()
        sim_frame = self.engine.sim.frame if self.engine.sim is not None else 0
        parts = [f"the artist's viewport, frame {shown} on their timeline", f"{self.workspace} workspace"]
        if self.selected:
            parts.append(f"{self.selected} selected")
        if sim_frame != shown:
            parts.append(f"the simulation itself is at frame {sim_frame}")
        hidden = sorted(getattr(self.viewport, "hidden", set()))
        if hidden:
            parts.append("hidden: " + ", ".join(hidden))
        return preview.save(img, preview.out_path(path, "view"), " · ".join(parts), frame=shown,
                            source="app viewport", selected=self.selected, workspace=self.workspace)

    @Slot(str, object, object)
    def _agent_request(self, name: str, args: dict, reply) -> None:
        """An agent's command reaches the UI thread: log it and queue it behind the artist's own."""
        if changes_scene(name):
            self.stop()
            self.cancel_cook()
            self._clear_cache()
        self.pending += 1
        self._log("agent", name, args)
        self.agentCommand.emit(name, args, reply)

    @Slot(str, object, str)
    @Slot(int, int, str)
    def _on_agent_progress(self, done: int, total: int, message: str) -> None:
        self.agent_panel.set_progress(done, total, message)

    def _on_agent_done(self, name: str, result, error: str) -> None:
        self.agent_panel.set_progress(0, 0, "")
        if error:
            self._on_failed(error)
        else:
            self._on_done(name, result, origin="agent")
            if changes_scene(name):
                self._refresh_scene()
                self._refresh_markers()
                self._update_undo_buttons()

    def load_preset(self, preset: str, **options) -> None:
        self.stop()
        self.cancel_cook()
        self.preset = preset
        if preset in self.preset_actions:
            self.preset_actions[preset].setChecked(True)
        self._clear_cache()
        self.send("new_scene", preset=preset, **options)
        self.send("build")

    def new_scene(self) -> None:
        self.stop()
        self.cancel_cook()
        self.preset = None
        for a in self.preset_actions.values():
            a.setChecked(False)
        self._clear_cache()
        self.send("new_scene")

    def open_scene(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Scene", "", SCENE_FILTER)
        if path:
            self.open_path(path)

    def open_path(self, path: str) -> None:
        """Open a scene file (from the menu, the command line or a double-clicked .orrun file)."""
        SS.add_recent(self.settings, path)
        self.stop()
        self.cancel_cook()
        self.preset = None
        self._clear_cache()
        self.send("load_scene", path=path)
        self.send("build")

    def save_scene(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Scene As", "scene.orrun", SCENE_FILTER)
        if path:
            self.send("save_scene", path=path)
            SS.add_recent(self.settings, path, self.view_thumbnail())

    def view_thumbnail(self):
        """A picture of the viewport as it is now (for the start screen's recent scenes)."""
        v = self.viewport
        return v.grabFramebuffer() if hasattr(v, "grabFramebuffer") else v.grab()

    # -- start screen ------------------------------------------------------------------------------
    def pc_checks(self) -> list:
        """What the start screen says about this PC. Never raises: a check that fails says so."""
        out = []
        try:
            import warp as wp

            if wp.get_cuda_device_count() > 0:
                out.append(SS.Check("ok", f"GPU: {wp.get_cuda_device(0).name}"))
            else:
                out.append(SS.Check("warn", "No CUDA GPU found: simulations run on the CPU, slower"))
        except Exception:  # noqa: BLE001
            out.append(SS.Check("warn", "Could not check the GPU"))
        try:
            from ..components import missing_required

            missing = missing_required()
            if missing:
                n = len(missing)
                out.append(SS.Check("warn", f"{n} required tool{'s' if n > 1 else ''} not downloaded yet", "Set up…",
                                    self.show_components))
            else:
                out.append(SS.Check("ok", "Required tools installed"))
        except Exception:  # noqa: BLE001
            out.append(SS.Check("warn", "Could not check the downloaded tools", "Open…", self.show_components))
        return out

    def show_start_screen(self, checks: list | None = None):
        """Open the start screen over the window (Help > Start Screen, and at startup unless turned off)."""
        if self.start_screen is not None:
            self.start_screen.deleteLater()
        s = self.settings
        focus = s.value("start/focus") if s is not None else None
        show = str(s.value("start/show", "true")).lower() != "false" if s is not None else True
        presets = [(k, p.label, p.description) for k, p in PRESETS.items()]
        scr = SS.StartScreen(self, presets, SS.recent_scenes(s), self.pc_checks() if checks is None else checks,
                             focus, show, __version__, self._backdrop())
        scr.setStyleSheet(SS.stylesheet())
        scr.newScene.connect(self.new_scene)
        scr.presetPicked.connect(lambda k: self.load_preset(k, spacing=self.preset_spacing))
        scr.openRequested.connect(self.open_scene)
        scr.recentPicked.connect(self.open_path)
        scr.importCharacter.connect(lambda: self.import_character())
        scr.focusPicked.connect(self.set_focus)
        scr.closed.connect(self._start_closed)
        scr.resize(self.size())
        scr.show()
        scr.raise_()
        scr.setFocus()
        self.start_screen = scr
        return scr

    def _backdrop(self):
        """The window as it looks now, viewport included (a plain grab leaves a GPU viewport black)."""
        from PySide6.QtGui import QPainter

        pm = self.grab()
        if hasattr(self.viewport, "grabFramebuffer") and self.viewport.isVisible():
            p = QPainter(pm)
            p.drawImage(self.viewport.mapTo(self, self.viewport.rect().topLeft()), self.viewport.grabFramebuffer()
                        .scaled(self.viewport.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation))
            p.end()
        return pm

    def set_focus(self, key: str) -> None:
        """"I mostly work with…": remember it and open its workspace."""
        ws = {k: w for k, _, w, _ in SS.FOCUS}[key]
        if self.settings is not None:
            self.settings.setValue("start/focus", key)
        self.set_workspace(ws)

    def _start_closed(self) -> None:
        scr = self.start_screen
        if scr is not None and self.settings is not None:
            self.settings.setValue("start/show", "true" if scr.show_at_start.isChecked() else "false")

    def maybe_show_start_screen(self):
        """At startup: the start screen unless the user turned it off."""
        if self.settings is None or str(self.settings.value("start/show", "true")).lower() != "false":
            return self.show_start_screen()
        return None

    def show_components(self, first_run: bool = False):
        """The setup window (downloads with a progress bar per tool). Not modal: the app stays usable."""
        from .components_dialog import ComponentsDialog

        d = getattr(self, "components_dialog", None)
        if d is None or not d.isVisible():
            d = ComponentsDialog(self, first_run=first_run)
            self.components_dialog = d
        d.show()
        d.raise_()
        d.activateWindow()
        return d

    def about(self) -> None:
        QMessageBox.about(
            self, "About orrun-fx",
            f"<b>orrun-fx {__version__}</b><br>Node-based simulation for film. GPL-3.0-or-later.<br><br>"
            "The look follows Blender's default theme, and the icons are Blender's icon set "
            "(GPL-2.0-or-later, Blender Authors). orrun-fx is not affiliated with the Blender Foundation.",
        )

    def undo(self) -> None:
        if self.engine.get_history()["undo"]:
            self.stop()
            self.cancel_cook()
            self.send("undo")

    def redo(self) -> None:
        if self.engine.get_history()["redo"]:
            self.stop()
            self.cancel_cook()
            self.send("redo")

    def _update_undo_buttons(self) -> None:
        h = self.engine.get_history()
        for btn, act, stack, verb, keys in ((self.undo_btn, self.act_undo, h["undo"], "Undo", "Ctrl+Z"),
                                            (self.redo_btn, self.act_redo, h["redo"], "Redo", "Ctrl+Shift+Z")):
            btn.setEnabled(bool(stack))
            btn.setToolTip(f"{verb} {stack[-1]}  ({keys})" if stack else f"Nothing to {verb.lower()}")
            act.setText(f"{verb} {stack[-1]}" if stack else verb)
        self.agent_panel.set_last_undo(h["undo"][-1] if h["undo"] else None)

    def _clear_cache(self) -> None:
        self.frames.clear()
        self.slider.cached_to = 0
        self.slider.has_cache = False
        self.slider.update()

    # -- cooking ------------------------------------------------------------------------------
    @property
    def auto_cook(self) -> bool:
        return self.autocook_btn.isChecked()

    def cook_to(self, frame: int) -> None:
        """Simulate from the last cooked frame up to frame, with progress and cancel.

        Uses the UI's own frame cache, never the engine (which belongs to the worker).
        """
        frame = min(frame, self.end_frame)
        start = self.last_cooked
        if frame <= start:
            return
        self.cook_id += 1
        self.cooking = {"id": self.cook_id, "target": frame}
        self.slider.cooking_to = frame
        self.slider.update()
        self.cook_bar.setRange(0, frame)
        self.cook_bar.setValue(start)
        self.cook_label.setText(f"Cooking {start} / {frame}")
        for w in (self.cook_label, self.cook_bar, self.cancel_btn):
            w.setVisible(True)
        self._show_cook_badge(f"Live preview · cooking {start} / {frame}")
        self.send("step", frames=frame - start, cook=self.cook_id)

    def cancel_cook(self) -> None:
        if self.cooking is None:
            return
        self.worker.cancel_through(self.cooking["id"])
        done = self.last_cooked
        self._end_cook(f"Cook cancelled at frame {done}. Frames 0–{done} are kept")

    def _end_cook(self, message: str | None = None) -> None:
        self.cooking = None
        self.slider.cooking_to = None
        self.slider.update()
        for w in (self.cook_label, self.cook_bar, self.cancel_btn):
            w.setVisible(False)
        self._show_cook_badge(None)
        if message:
            self.notice(message)

    def escape(self) -> None:
        if self.start_screen is not None and self.start_screen.isVisible():
            self.start_screen.close_screen()
        elif self.palette.isVisible():
            self.palette.hide()
        elif self.cooking is not None:
            self.cancel_cook()
        else:
            self.stop()

    def _scene_changed(self, target: int) -> None:
        """The scene was edited: rebuild, then re-cook up to target if auto-cook is on."""
        self._clear_cache()
        self.send("build")
        if self.auto_cook and target > 0:
            self.cook_to(target)

    # -- view controls ------------------------------------------------------------------------
    def toggle_repeatable(self) -> None:
        """Fast (quick on the GPU while working) or repeatable (bit-identical re-runs, for caches and renders)."""
        on = not self.engine.scene.settings.repeatable
        target = self.slider.value()
        self.cancel_cook()
        self.stop()
        self.send("set_settings", repeatable=on)
        self.notice("Repeatable: re-runs give bit-identical results (slower on the GPU)" if on
                    else "Fast: quicker on the GPU; re-runs can differ in the last digits", 5000)
        self._scene_changed(target)

    def _show_repeatable(self, on: bool) -> None:
        colour = TOKENS["state.cached"] if on else TOKENS["text.dim"]
        c = QColor(colour)
        self.repeat_badge.setText("REPEATABLE" if on else "FAST")
        self.repeat_badge.setStyleSheet(f"QToolButton#badge {{ background: rgba({c.red()},{c.green()},{c.blue()},40);"
                                        f" color: {colour}; border: none; }}")
        self.repeat_badge.setToolTip(
            ("Repeatable: re-runs give bit-identical results. Use it for caches and renders." if on else
             "Fast: several times quicker on the GPU; re-runs can differ slightly.") + "\nClick to switch.")

    def set_view(self, name: str) -> None:
        self.viewport.set_view(name)
        self.view_buttons[name].setChecked(True)

    def frame_all(self) -> None:
        self.viewport.frame_all()

    def set_shading(self, mode: str) -> None:
        """Solid, Lit or Debug, for the viewport (kept between sessions)."""
        self.viewport.set_shading(mode)
        mode = self.viewport.shading  # Lit falls back to Solid on GPUs without float targets
        self.shading_buttons[mode].setChecked(True)
        if self.settings is not None:
            self.settings.setValue("viewport/shading", mode)
        self.notice(f"{dict((k, l) for k, _, l, _ in SHADINGS)[mode]} shading", 2000)

    def shading_menu(self) -> QMenu:
        """Z over the viewport: the shading choice at the mouse, as Blender's pie offers it."""
        m = QMenu(self)
        for key, icon_name, label, tip in SHADINGS:
            a = m.addAction(icon(icon_name), label)
            a.setCheckable(True)
            a.setChecked(self.viewport.shading == key)
            a.setToolTip(tip)
            a.triggered.connect(lambda _=False, k=key: self.set_shading(k))
        return m

    def set_display(self, what: str, on: bool) -> None:
        self.viewport.set_display(what, on)
        b = self.display_buttons[what]
        if b.isChecked() != on:
            b.setChecked(on)

    def docks(self) -> tuple:
        return (self.outliner_dock, self.params_dock, self.log_dock, self.node_dock, self.character_dock,
                self.create_dock, self.spreadsheet_dock, self.agent_dock, self.curves_dock)

    def area_under_cursor(self):
        """The dock the mouse is over, or None (the viewport, timeline or outside the window)."""
        w = QApplication.widgetAt(QCursor.pos())
        while w is not None:
            if w in self.docks():
                return w
            w = w.parentWidget()
        return None

    @property
    def maximized(self):
        """None, "viewport" or the maximized dock."""
        return getattr(self, "_max_area", None)

    def toggle_maximize(self, area=None) -> None:
        """The area fills the window (and back), like Blender's maximize area. Ctrl+Space picks the area
        under the mouse; each area's header has a button; with no area given, the viewport."""
        if getattr(self, "_max_state", None) is not None:
            self.restoreState(self._max_state)
            self._max_state = None
            self._max_area = None
            self.centralWidget().show()
            self.timeline.show()
            self.max_btn.setIcon(icon("fullscreen_enter"))
            for d in self.docks():
                d.max_btn.setIcon(icon("fullscreen_enter"))
            return
        if area in (None, False):
            area = "viewport"
        self._max_state = self.saveState()
        self._max_area = area
        for d in self.docks():
            if d is not area:
                d.hide()
        self.timeline.hide()
        if area == "viewport":
            self.max_btn.setIcon(icon("fullscreen_exit"))
        else:
            area.show()
            area.setFloating(False)
            self.centralWidget().hide()  # the dock takes the whole window
            area.max_btn.setIcon(icon("fullscreen_exit"))

    def _set_pinned(self, dock, on: bool) -> None:
        dock.pinned = bool(on)
        dock.pin_btn.setIcon(icon("pinned" if on else "unpinned"))
        if on:
            dock.show()

    def pinned_docks(self) -> list:
        return [d for d in self.docks() if getattr(d, "pinned", False)]

    def set_workspace(self, name: str) -> None:
        """Switch to a workspace: its saved layout (or its default areas), its pipeline and how
        characters show. The scene, selection, camera and frame stay as they are."""
        if name not in WORKSPACE_DOCKS:
            return
        if self.maximized is not None:  # leave the maximized area first, so its layout is the one saved
            self.toggle_maximize()
        if name != self.workspace:
            self._workspace_states[self.workspace] = self.saveState(LAYOUT_VERSION)
        self.workspace = name
        # the parameter pane may grow in FX, where it shares the right column with the network
        self.params_dock.setMaximumWidth(16777215 if name == "FX" else 460)
        self.workspace_buttons[name].setChecked(True)
        if hasattr(self, "ws_menu_btn"):
            self.ws_menu_btn.setText(name)
        saved = self._workspace_states.get(name)
        if saved is None or not self.restoreState(saved, LAYOUT_VERSION):
            base = getattr(self, "_base_state", None)
            if base is not None:  # docks back to their home areas before this workspace's own arrangement
                self.restoreState(base, LAYOUT_VERSION)
            for dock in self.docks():
                dock.setVisible(dock.objectName() in WORKSPACE_DOCKS[name])
            self._arrange_workspace(name)
            if "Character" in WORKSPACE_DOCKS[name]:  # outliner, character and properties share the column
                self.resizeDocks([self.outliner_dock, self.character_dock, self.params_dock], [230, 330, 300],
                                 Qt.Vertical)
            if "Create" in WORKSPACE_DOCKS[name]:
                self.resizeDocks([self.create_dock], [380], Qt.Horizontal)
        for dock in self.pinned_docks():  # pinned areas stay open in every workspace
            dock.show()
        if hasattr(self, "shelf"):
            self.shelf.setVisible(self._shelf_wanted(name))
            if name in self.SHELF_TAB:
                self.shelf.set_tab(self.SHELF_TAB[name])
        if name == "Review":  # watching: the film look, looping in real time
            self.set_shading("lit")
            self.loop_btn.setChecked(True)
            self.realtime_btn.setChecked(True)
        ws = WS.BY_NAME[name]
        if ws.show:
            self.set_character_show(ws.show)
        self._show_pipeline()
        self.status_left.setText(ws.hint)

    def _arrange_workspace(self, name: str) -> None:
        """A workspace's own first layout, beyond which areas are open (kept once the user changes it)."""
        if name == "FX":  # Houdini's split: viewport left, parameters over the network on the right,
            # the spreadsheet under the viewport
            self.addDockWidget(Qt.RightDockWidgetArea, self.node_dock)
            self.splitDockWidget(self.params_dock, self.node_dock, Qt.Vertical)
            self.node_dock.show()
            self.params_dock.show()
            self.spreadsheet_dock.raise_()
            QTimer.singleShot(0, self._size_fx)  # sizes stick only once the docks have moved

    def _size_fx(self) -> None:
        if self.workspace != "FX" or self.dockWidgetArea(self.node_dock) != Qt.RightDockWidgetArea:
            return
        self.resizeDocks([self.node_dock], [max(420, self.width() // 2)], Qt.Horizontal)  # Houdini: half and half
        self.resizeDocks([self.params_dock, self.node_dock], [280, 520], Qt.Vertical)
        self.resizeDocks([self.spreadsheet_dock], [max(200, self.height() // 4)], Qt.Vertical)
        QTimer.singleShot(50, self.node_view.frame_all)

    @property
    def pipeline(self) -> str | None:
        """"poly" or "splat" in a character workspace, otherwise None."""
        return WS.BY_NAME[self.workspace].pipeline

    def _show_pipeline(self) -> None:
        p = self.pipeline
        if p:
            info = WS.PIPELINES[p]
            self.pipe_chip.setText(info["label"].upper())
            self.pipe_chip.setToolTip(f"{info['label']} workspace: characters as their {info['output'].lower()}, "
                                      f"for {info['uses']}")
            self.pipe_chip.setProperty("pipeline", p)
            self.pipe_chip.style().unpolish(self.pipe_chip)
            self.pipe_chip.style().polish(self.pipe_chip)
        self.pipe_chip.setVisible(bool(p))
        self.show_row.setVisible(bool(p) or bool(self.characters()))
        self._fit_headers()
        self.character_panel.set_pipeline(p)
        self._mark_outliner_outputs()
        self._place_viewport_hint()

    def set_character_show(self, mode: str) -> None:
        """How characters show in the viewport: "mesh", "surfels" or "compare" (side by side, one camera)."""
        if mode not in self.show_buttons:
            return
        self.character_show = mode
        self.show_buttons[mode].setChecked(True)
        self.viewport.character_show = mode
        self.viewport.update_compare_labels()
        self.viewport.update()
        self._mark_outliner_outputs()

    # -- characters --------------------------------------------------------------------------------
    def characters(self) -> list[dict]:
        """Characters in the scene, as the Character area and the outliner list them. Today a character
        is a body imported from a character package; the shared character core adds its own object."""
        out = []
        for c in getattr(self.engine.scene, "characters", []) or []:  # the shared character core
            out.append({"name": c.name, "source": getattr(c, "package", ""), "core": True,
                        "output": getattr(c, "output", "mesh"), "tier": getattr(c, "tier", "")})  # fmt: skip
        for m in self.engine.scene.mesh_colliders:
            if not m.source:
                continue
            info = self.character_info.get(m.name, {})
            out.append({"name": m.name, "source": m.source, **{k: info[k] for k in
                        ("triangles", "frames", "version", "skinned", "surfels") if k in info}})  # fmt: skip
        snap = getattr(self.viewport, "snapshot", None)
        drawn = getattr(snap, "characters", None) or {}
        for c in out:  # what the latest frame actually carries wins
            g = drawn.get(c["name"]) or {}
            if g.get("mesh"):
                c["triangles"] = len(g["mesh"]["triangles"])
            if g.get("surfels"):
                c["surfels"] = len(g["surfels"]["centres"])
        return out

    def set_final_output(self, name: str, output: str) -> None:
        """Which output a character renders for finals: "mesh" or "surfels" (a core character's setting)."""
        self.send("set_param", name=name, param="output", value=output)

    def import_character(self, path: str | None = None) -> None:
        """Import a character package (asks for it when path is None)."""
        if not path:
            path = QFileDialog.getExistingDirectory(self, "Import Character: pick the package folder")
            if not path:
                return
        self.send("import_character", path=path)

    def _on_character_picked(self, name: str) -> None:
        if name in self.engine.scene.object_names() and name != self.selected:
            self.select(name)
        self._fill_create(name)

    # -- character creation (W3) -----------------------------------------------------------------
    def _core_names(self) -> list[str]:
        return [c.name for c in getattr(self.engine.scene, "characters", []) or []]

    def _fill_create(self, name: str | None = None) -> None:
        """Point the Create area at a core character (the picked one, else the first), or its empty state."""
        cores = self._core_names() if self.can_create else []
        name = name if name in cores else self.create_name if self.create_name in cores else (cores or [None])[0]
        self.create_name = name
        if name is None:
            self.create_panel.set_character(None, {}, [], {})
        else:
            try:
                data = self.engine.character_sliders(name)
                presets = self.engine.character_presets().get("presets", [])
                tiers = self.engine.character_tiers(name)
            except Exception as e:  # never let a read take the window down
                self.status_left.setText(f"⚠ character_sliders: {e}")
                data, presets, tiers = {}, [], {}
            self.create_panel.set_character(name, data, presets, tiers)
        if not self.can_create:  # until then the way in is a character package
            self.create_panel.new_btn.setText("Import character…   Ctrl I")
            self.create_panel.empty_text.setText(
                "Character creation arrives with the shared character core. Until then, import a character "
                "package (Ctrl+I); it shows in the Poly and Splat workspaces.")

    def _send_create(self, command: str, **args) -> None:
        if self.can_create:
            self.send(command, **args)

    def new_character(self, name: str | None = None, **options) -> None:
        """Make a character from the base body (asks for name, tier, start point and output when name is None)."""
        if not self.can_create:
            self.notice("Character creation arrives with the shared character core")
            return
        if name is None:
            taken = set(self.engine.scene.object_names())
            n = 1
            while f"character{n}" in taken:
                n += 1
            try:
                presets = self.engine.character_presets().get("presets", [])
            except Exception:
                presets = []
            dlg = NewCharacterDialog(self, f"character{n}", presets, taken)
            if dlg.exec() != NewCharacterDialog.Accepted:
                return
            name, options = dlg.values()
        self.send("new_character", name=name, **options)

    def edit_sliders(self, name: str, values: dict, final: bool) -> None:
        """Slider moves from the Create area. While dragging, moves are sent at most once a frame with
        final=False (the solver shows the shape, no undo step); the release sends final=True (one undo step)."""
        if not final:
            self._live_values.update(values)
            if not self._live_timer.isActive():
                self._live_timer.start()
            return
        self._live_timer.stop()
        values = {**self._live_values, **values}
        self._live_values.clear()
        if self.can_create:
            self._slider_sends.append(True)
        self._send_create("set_character_sliders", name=name, values=values, final=True)

    def _flush_live(self) -> None:
        if self._live_values and self.create_name:
            if self.pending > 2:  # the worker is behind: wait, so drags never queue up
                self._live_timer.start()
                return
            values, self._live_values = dict(self._live_values), {}
            self._slider_sends.append(False)
            self._send_create("set_character_sliders", name=self.create_name, values=values, final=False)

    def make_batch(self, **args) -> None:
        """Background characters drawn from slider ranges (create_character_batch), one undo step."""
        self._send_create("create_character_batch", **args)

    def _mark_outliner_outputs(self) -> None:
        """In the outliner, each character lists both outputs; the one you are looking at is lit."""
        if not hasattr(self, "outliner"):
            return
        lit = {"mesh": {"poly"}, "surfels": {"splat"}, "compare": {"poly", "splat"}}[self.character_show]
        for i in range(self.outliner.topLevelItemCount()):
            g = self.outliner.topLevelItem(i)
            for k in range(g.childCount()):
                ch = g.child(k)
                for j in range(ch.childCount()):
                    out = ch.child(j)
                    p = out.data(0, Qt.UserRole + 1)
                    if p:
                        on = p in lit
                        ready = out.data(0, Qt.UserRole + 2)
                        colour = WS.PIPELINES[p]["token"] if on and ready else "text.faint" if ready else "text.disabled"
                        out.setIcon(0, icon(WS.PIPELINES[p]["icon"], colour))
                        out.setForeground(0, QColor(TOKENS["text" if on and ready else "text.faint"]))

    def _build_viewport_hint(self, parent: QWidget) -> QFrame:
        """A card over the viewport in a character workspace with no character yet."""
        card = QFrame(parent)
        card.setObjectName("viewportHint")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(6)
        self.viewport_hint_title = QLabel("")
        self.viewport_hint_title.setObjectName("title")
        lay.addWidget(self.viewport_hint_title)
        self.viewport_hint_text = QLabel("")
        self.viewport_hint_text.setObjectName("dim")
        self.viewport_hint_text.setWordWrap(True)
        lay.addWidget(self.viewport_hint_text)
        row = QHBoxLayout()
        b = QToolButton()
        b.setObjectName("primary")
        b.setText("Import character…   Ctrl I")
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(lambda: self.import_character())
        row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        card.setFixedWidth(380)
        card.hide()
        parent.installEventFilter(self)
        return card

    def _place_viewport_hint(self) -> None:
        card = getattr(self, "viewport_hint", None)
        if card is None:
            return
        p = self.pipeline
        show = bool(p) and not self.characters()
        if show:
            info = WS.PIPELINES[p]
            self.viewport_hint_title.setText(f"{info['label']}: no character yet")
            self.viewport_hint_text.setText(
                f"The {info['label']} workspace shows characters as their {info['output'].lower()}, for "
                f"{info['uses']}. Import a character package; the same body feeds both the Poly and Splat "
                "workspaces, so you never import it twice.")
            card.adjustSize()
            vp = self.viewport
            card.move(max(8, (vp.width() - card.width()) // 2), 24)  # top centre: the scene stays in view
            card.raise_()
        card.setVisible(show)

    def eventFilter(self, obj, e):
        if obj is self.viewport and e.type() == QEvent.Resize:
            self._place_viewport_hint()
            self._fit_headers()
        if e.type() == QEvent.Enter and obj in self._hint_areas:
            self.show_mouse_hints(self._hint_areas[obj])
        return super().eventFilter(obj, e)

    # What the mouse and the main keys do in each area, shown at the left of the status bar (as Blender does).
    MOUSE_HINTS = {
        "viewport": (("Left", "select / use tool"), ("Middle", "orbit"), ("Shift Middle", "pan"), ("Wheel", "zoom"),
                     ("Z", "shading"), ("F", "frame all")),
        "nodes": (("Left", "select / drag"), ("Middle", "pan"), ("Wheel", "zoom"), ("Tab", "add node"),
                  ("X", "delete")),
        "timeline": (("Left", "scrub"), ("Space", "play"), ("M", "marker"), ("Shift ← →", "start / end")),
        "outliner": (("Left", "select"), ("Eye", "show / hide"), ("Ctrl K", "search")),
    }

    def show_mouse_hints(self, area: str) -> None:
        dim, key = TOKENS["text.faint"], TOKENS["text"]
        parts = [f"<span style='color:{key}; font-weight:600'>{k}</span> <span style='color:{dim}'>{what}</span>"
                 for k, what in self.MOUSE_HINTS[area]]
        self.hint_label.setText("&nbsp;&nbsp;&nbsp;".join(parts) + f"&nbsp;&nbsp;<span style='color:{TOKENS['border.strong']}'>│</span>&nbsp;")
        self.hint_area = area

    # -- settings ----------------------------------------------------------------------------------
    def _restore_settings(self) -> None:
        """Workspace layouts and the last workspace, from the previous session."""
        s = self.settings
        if s is not None and s.value("viewport/shading") in ("solid", "lit", "debug"):
            self.set_shading(s.value("viewport/shading"))
        if s is None or int(s.value("layout_version", 0) or 0) != LAYOUT_VERSION:
            return
        for name in WORKSPACE_DOCKS:
            state = s.value(f"workspaces/{name}")
            if state is not None:
                self._workspace_states[name] = state
        last = s.value("workspace", "Layout")
        self.workspace = last if last in WORKSPACE_DOCKS else "Layout"
        self.set_workspace(self.workspace)  # same name: nothing is saved over the restored layouts

    def save_settings(self) -> None:
        s = self.settings
        if s is None:
            return
        if self.maximized is not None:
            self.toggle_maximize()
        self._workspace_states[self.workspace] = self.saveState(LAYOUT_VERSION)
        s.setValue("layout_version", LAYOUT_VERSION)
        s.setValue("workspace", self.workspace)
        for name, state in self._workspace_states.items():
            s.setValue(f"workspaces/{name}", state)
        s.sync()

    # -- command palette ----------------------------------------------------------------------
    def open_palette(self) -> None:
        self.palette.open()

    def palette_entries(self) -> list[Entry]:
        h = self.engine.get_history()
        playing = self.play_timer.isActive()
        e = [
            Entry("Pause" if playing else "Play", "Action", self.toggle_play, "Space"),
            Entry("Step one frame", "Action", lambda: self.step(1), "."),
            Entry("Previous frame", "Action", self.prev_frame, ","),
            Entry("Jump to start", "Action", self.jump_start, "Shift ←"),
            Entry("Reset simulation", "Action", self.reset, "Home"),
            Entry(f"Undo {h['undo'][-1]}" if h["undo"] else "Undo", "Action", self.undo, "Ctrl+Z", enabled=bool(h["undo"])),
            Entry(f"Redo {h['redo'][-1]}" if h["redo"] else "Redo", "Action", self.redo, "Ctrl+Shift+Z",
                  enabled=bool(h["redo"])),
            Entry(f"Turn auto-cook {'off' if self.auto_cook else 'on'}", "Action", self.autocook_btn.toggle),
            Entry(f"Cook to frame {self.slider.range_out}", "Action", lambda: self.cook_to(self.slider.range_out)),
            Entry("Cancel cook", "Action", self.cancel_cook, "Esc", enabled=self.cooking is not None),
            Entry("New scene", "File", self.new_scene, "Ctrl+N"),
            Entry("Open scene…", "File", self.open_scene, "Ctrl+O"),
            Entry("Save scene as…", "File", self.save_scene, "Ctrl+Shift+S"),
            Entry("Frame everything", "View", self.frame_all, "F"),
            Entry("Select tool", "Tool", lambda: self.set_tool("select"), "W"),
            Entry("Add rigid box node", "Node", lambda: self.add_object("rigid_box"), "Tab"),
            Entry("Add fluid block node", "Node", lambda: self.add_object("fluid_block"), "Tab"),
            Entry("Add breakable wall node", "Node", lambda: self.add_object("breakable"), "Tab"),
            Entry("Add metal sheet", "Object", lambda: self.add_object("metal_sheet")),
            Entry("Frame all nodes", "Node", self.node_view.frame_all, "Home"),
            *[Entry(f"Add {p.replace('_', ' ')} (smoke and fire)", "Add", lambda p=p: self.add_pyro(p),
                    hint=PYRO_PRESETS[p].help) for p in PYRO_PRESETS],
            Entry("Move tool", "Tool", lambda: self.set_tool("move"), "G"),
            Entry("Add box tool", "Tool", lambda: self.set_tool("add"), "Shift+A"),
            Entry("Delete selected", "Action", self.delete_selected, "X", enabled=self.selected is not None),
            Entry("Maximize viewport", "View", self.toggle_maximize, "Ctrl+Space"),
            Entry(f"Switch to {'fast' if self.engine.scene.settings.repeatable else 'repeatable'} runs", "Simulation",
                  self.toggle_repeatable, hint="Fast is quicker on the GPU; repeatable re-runs are bit-identical"),
            Entry("Add marker at this frame", "Timeline", self.add_marker, "M"),
            Entry(f"Turn loop {'off' if self.loop_btn.isChecked() else 'on'}", "Timeline", self.loop_btn.toggle, "L"),
            Entry(f"{'Every-frame' if self.realtime_btn.isChecked() else 'Real-time'} playback", "Timeline",
                  self.realtime_btn.toggle),
        ]
        e += [Entry(f"Go to marker {m['name'] or m['frame']} (frame {m['frame']})", "Timeline",
                    lambda f=m["frame"]: self.go_to(f), hint=m.get("note", "")) for m in self.engine.scene.markers]
        e += [Entry(f"{label} view", "View", lambda k=key: self.set_view(k)) for key, _, label in VIEWS]
        e += [Entry(f"{label} shading", "View", lambda k=key: self.set_shading(k), "Z", hint=tip)
              for key, _, label, tip in SHADINGS if key != self.viewport.shading]
        for key, _, label in DISPLAY:
            on = self.display_buttons[key].isChecked()
            e.append(Entry(f"{'Hide' if on else 'Show'} {label.lower()}", "View",
                           lambda k=key, v=not on: self.set_display(k, v)))
        e += [Entry(f"{w.name} workspace", "Workspace", lambda n=w.name: self.set_workspace(n), w.shortcut,
                    enabled=w.enabled, hint=w.hint) for w in WS.WORKSPACES]
        e += [Entry(f"Show characters as {label.lower()}", "View", lambda k=key: self.set_character_show(k),
                    hint=tip) for key, _, label, tip in WS.SHOW_MODES if key != self.character_show]
        e.append(Entry("Import character…", "File", self.import_character, "Ctrl+I",
                       hint="A character package: both the Poly and the Splat output come from its body"))
        e.append(Entry("New character…", "File", lambda: self.new_character(), "Ctrl+Shift+N", enabled=self.can_create,
                       hint="Make a character from the base body and shape it in the Character workspace"
                       if self.can_create else "Arrives with the shared character core"))
        e += [Entry(f"Load preset: {p.label}", "Preset", lambda n=n: self.load_preset(n, spacing=self.preset_spacing),
                    hint=p.description) for n, p in PRESETS.items()]
        e += [Entry(f"Select {n}", "Object", lambda n=n: self.select(n)) for n in self.engine.scene.object_names()]
        return e

    # -- playback -------------------------------------------------------------------------------
    @property
    def last_cooked(self) -> int:
        return max(self.frames) if self.frames else 0

    def step(self, frames: int = 1) -> None:
        """Move the playhead forward, cooking any frames that are not cached yet."""
        target = min(self.slider.value() + frames, self.end_frame)
        if target <= self.slider.value():
            self.stop()
            return
        if target in self.frames:
            self.slider.setValue(target)
        elif not self.busy or frames > 1:
            self.send("step", frames=target - self.last_cooked)

    def prev_frame(self) -> None:
        self.stop()
        self.slider.setValue(self.slider.value() - 1)

    def jump_start(self) -> None:
        self.stop()
        self.slider.setValue(min(self.slider.range_in, self.last_cooked))

    def jump_end(self) -> None:
        self.stop()
        self.slider.setValue(self.last_cooked)

    def reset(self) -> None:
        self.stop()
        self.cancel_cook()
        self._clear_cache()
        self.send("reset")

    def _update_play_interval(self) -> None:
        fps = self.engine.scene.settings.fps or 24.0
        self.play_timer.setInterval(round(1000 / fps) if self.realtime_btn.isChecked() else 0)

    def toggle_play(self) -> None:
        if self.play_timer.isActive():
            self.stop()
            return
        cur = self.slider.value()
        if not (self.slider.range_in <= cur < self.slider.range_out):
            self.slider.setValue(min(self.slider.range_in, self.last_cooked))
        self._update_play_interval()
        self._play_times = []
        self.play_timer.start()
        self.play_btn.setIcon(icon("pause"))
        self.play_btn.setChecked(False)

    def stop(self) -> None:
        self.play_timer.stop()
        self.play_btn.setIcon(icon("play"))
        self._show_rate()

    def _tick(self):
        cur = self.slider.value()
        nxt = cur + 1
        if nxt > self.slider.range_out:
            if self.loop_btn.isChecked():
                self.slider.setValue(min(self.slider.range_in, self.last_cooked))
            else:
                self.stop()
            return
        if nxt in self.frames:
            self.slider.setValue(nxt)
            self._count_played_frame()
        elif not self.busy and cur == self.last_cooked:
            self.send("step", frames=1)

    def _count_played_frame(self) -> None:
        now = time.perf_counter()
        self._play_times = [t for t in self._play_times if now - t < 1.0] + [now]
        self._show_rate()

    def _show_rate(self) -> None:
        fps = self.engine.scene.settings.fps
        times = self._play_times
        if self.play_timer.isActive() and len(times) > 2:
            actual = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
            self.rate_label.setText(f"{fps:g} fps · playing {actual:.1f}")
        else:
            self.rate_label.setText(f"{fps:g} fps")

    # -- playback range and markers ---------------------------------------------------------
    def set_play_range(self, start: int, end: int) -> None:
        if end > self.end_frame:
            self.end_frame = end
            self.slider.setRange(0, end)
        self.slider.set_play_range(start, end)
        self._on_range_dragged(self.slider.range_in, self.slider.range_out)

    def _on_range_typed(self) -> None:
        self.set_play_range(self.in_spin.value(), self.out_spin.value())

    def _on_range_dragged(self, a: int, b: int) -> None:
        for s, v in ((self.in_spin, a), (self.out_spin, b)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def add_marker(self, name: str | None = None, note: str = "") -> None:
        frame = self.slider.value()
        n = len(self.engine.scene.markers) + 1
        self.send("add_marker", frame=frame, name=name or f"M{n}", note=note)

    def remove_marker(self) -> None:
        frame = self.slider.value()
        if any(m["frame"] == frame for m in self.engine.scene.markers):
            self.send("remove_marker", frame=frame)
        else:
            self.notice(f"No marker at frame {frame}")

    def edit_marker(self, frame: int) -> None:
        """Double-click on the ruler: name (or rename) the marker at a frame."""
        existing = next((m for m in self.engine.scene.markers if m["frame"] == frame), None)
        name, ok = QInputDialog.getText(self, "Marker", f"Name for frame {frame}:",
                                        text=existing["name"] if existing else "")
        if ok:
            self.send("add_marker", frame=frame, name=name, note=existing["note"] if existing else "")

    def go_to(self, frame: int) -> None:
        self.stop()
        self.slider.setValue(frame)

    def _refresh_markers(self) -> None:
        self.slider.markers = self.engine.list_markers()
        self.slider.update()

    # -- worker results -----------------------------------------------------------------------
    def _on_done(self, name: str, result, origin: str = "UI") -> None:
        self.pending = max(0, self.pending - 1)
        if name in ("new_scene", "load_scene", "create_object", "delete_object", "set_param", "set_tank",
                    "set_coupling", "set_settings", "undo", "redo", "translate_object", "remove_coupling",
                    "create_node", "delete_node", "connect", "disconnect", "set_node_param", *ANIM_COMMANDS, "create_pyro"):
            self._refresh_scene()
        if name in ("new_scene", "load_scene", "add_marker", "remove_marker", "undo", "redo", "set_param",
                    "set_settings", "create_object", "delete_object", "set_coupling", "set_tank", "translate_object",
                    "remove_coupling", "set_node_layout", "create_node", "delete_node", "connect", "disconnect",
                    "set_node_param", *ANIM_COMMANDS, "create_pyro"):
            self._refresh_markers()
            self._update_undo_buttons()
        if name in ("undo", "redo"):
            label = result.get("undone") or result.get("redone")
            if result.get("resimulate", True):
                if origin == "UI":
                    self._scene_changed(self.slider.value())
                else:  # an agent steps the scene itself; re-cooking here would move frames under it
                    self._clear_cache()
            self.notice(f"{'Undid' if name == 'undo' else 'Redid'} {label}")
        if name == "save_scene":
            self.notice(f"Saved {result['saved']}")
        if name == "import_character":
            self.character_info[result["name"]] = result
            self._refresh_scene()
            self._scene_changed(self.slider.value())  # rebuild, so frames carry the posed character
            self._update_undo_buttons()
            frames = result["frames"]
            self.notice(f"Imported {result['name']}: {result['triangles']:,} triangles, "
                        + (f"{frames} frames" if frames > 1 else "rest pose"))
        if name in CREATE_EDITS:
            self._on_create_done(name, result)
        if name == "step" and self.cooking is not None and not (result or {}).get("cancelled"):
            self._end_cook()

    def _on_create_done(self, name: str, result) -> None:
        if name == "set_character_sliders" and self._slider_sends and not self._slider_sends.pop(0):
            return  # a live move: the worker already sent the reshaped frame
        character = result.get("name") if isinstance(result, dict) else None
        if name == "create_character_batch":
            self._batch = list((result or {}).get("summaries", []))
            self.create_panel.set_batch(self._batch)
            self.notice(f"Made {len(self._batch)} background characters")
        elif name == "new_character" and character:
            self.create_name = character
            self.notice(f"Made {character}: shape it in the Create area")
        elif name in ("promote_character", "publish_character") and isinstance(result, dict):
            self.notice(f"Published {character or ''} to {result.get('package', result.get('path', ''))}".strip())
        self._refresh_scene()
        self._refresh_markers()
        self._update_undo_buttons()
        if name != "publish_character":
            self._scene_changed(self.slider.value())  # rebuild, so cached frames carry the new shape
        self._fill_create(character or self.create_name)

    def _on_failed(self, message: str) -> None:
        self.pending = max(0, self.pending - 1)
        if message.startswith("set_character_sliders:") and self._slider_sends:
            self._slider_sends.pop(0)
        self.stop()
        if self.cooking is not None:
            self._end_cook()
        self.status_left.setText(f"⚠ {message}")
        self._log("error", message, {})
        self._refresh_scene()  # a refused command changes nothing, but never let the views drift from the engine

    def _on_frame(self, snap: Snapshot) -> None:
        self.frames[snap.frame] = snap
        self.slider.cached_to = max(self.frames)
        self.slider.has_cache = True
        if self.play_timer.isActive() and snap.frame > 0:
            self._count_played_frame()
        self.slider.blockSignals(True)
        self.slider.setValue(snap.frame)
        self.slider.blockSignals(False)
        self.slider.update()
        self._time_changed(snap.frame)
        if self.cooking is not None:
            self.cook_bar.setValue(snap.frame)
            self.cook_label.setText(f"Cooking {snap.frame} / {self.cooking['target']}")
            self._show_cook_badge(f"Live preview · cooking {snap.frame} / {self.cooking['target']}")
        self._show(snap)

    def _scrub(self, frame: int) -> None:
        # scrub through cached frames instantly; nothing is re-simulated
        cached = [f for f in self.frames if f <= frame]
        if cached:
            self._show(self.frames[max(cached)])

    def _show(self, snap: Snapshot) -> None:
        self.viewport.set_snapshot(snap)
        self.frame_label.setText(f"F {snap.frame:03d}")
        self.time_label.setText(f"{snap.time:.2f} s")
        st = snap.stats
        device = st.get("device", "cpu")
        self.device_badge.setText(device.upper().replace("CUDA:0", "RTX · CUDA"))
        fluid = st.get("fluid", {})
        n = len(self.engine.scene.rigid_boxes)
        parts = [f"{n} rigid {'body' if n == 1 else 'bodies'}"]
        brk = st.get("rigid", {}).get("breakables", {})
        if brk:
            pieces = sum(b["pieces"] for b in brk.values())
            broken = sum(b["broken"] for b in brk.values())
            bonds = sum(b["bonds"] for b in brk.values())
            parts.append(f"{pieces} pieces, {broken} of {bonds} glue bonds broken")
        sheets = st.get("metal", {}).get("sheets", {})
        if sheets:
            dented = sum(1 for d in sheets.values() if d["max_fold"] > 0)
            parts.append(f"{len(sheets)} metal {'sheet' if len(sheets) == 1 else 'sheets'}, {dented} dented")
        if fluid:
            parts.append(f"{fluid['particles']:,} particles")
            if fluid["mean_density"] > 0:  # not computed until the first step
                parts.append(f"mean density {fluid['mean_density']:.0f} kg/m³")
        if snap.step_ms:
            parts.append(f"{snap.step_ms:.0f} ms / frame")
        self.status_left.setText("   ·   ".join(parts))
        self.status_right.setText(f"cached 0–{self.last_cooked}   ")
        if self.selected and getattr(self, "live_label", None) is not None:
            self._fill_live(self.selected, snap)
        counts = tuple(sorted((n, bool(g.get("mesh")), bool(g.get("surfels")))
                              for n, g in (snap.characters or {}).items()))  # fmt: skip
        if counts != getattr(self, "_drawn_characters", ()):  # an output appeared or went: show it
            self._drawn_characters = counts
            self._refresh_scene()

    # -- outliner ----------------------------------------------------------------------------
    def _refresh_scene(self) -> None:
        scene = self.engine.scene
        self._show_repeatable(scene.settings.repeatable)
        if not self.pending:
            self._reserved.clear()
        self.viewport.set_scene(scene)
        self.scene_label.setText(PRESETS[self.preset].label if self.preset in PRESETS else "untitled")
        self.viewport.hidden &= set(scene.object_names())
        self.outliner.blockSignals(True)
        self.outliner.clear()

        def group(title, names, solver):
            g = QTreeWidgetItem([title, ""])
            g.setForeground(0, QColor(TOKENS["text.dim"]))
            g.setFlags(Qt.ItemIsEnabled)
            self.outliner.addTopLevelItem(g)
            for n in names:
                it = QTreeWidgetItem([n, ""])
                it.setData(0, Qt.UserRole, n)
                it.setIcon(0, icon(SOLVER_ICON[solver], f"solver.{solver}"))
                it.setToolTip(0, f"simulated by the {solver} solver")
                self._set_eye(it, n not in self.viewport.hidden)
                g.addChild(it)
                if n == self.selected:
                    it.setSelected(True)
            g.setExpanded(True)

        if scene.rigid_boxes:
            group("Rigid Bodies", [b.name for b in scene.rigid_boxes], "rigid")
        if scene.breakables:
            group("Breakables", [b.name for b in scene.breakables], "rigid")
        if scene.fluids:
            group("Fluids", [f.name for f in scene.fluids], "fluid")
        if scene.metal_sheets:
            group("Metal Sheets", [m.name for m in scene.metal_sheets], "metal")
        chars = self.characters()
        if chars:  # each character lists its two outputs, so one body visibly feeds both pipelines
            g = QTreeWidgetItem(["Characters", ""])
            g.setForeground(0, QColor(TOKENS["text.dim"]))
            g.setFlags(Qt.ItemIsEnabled)
            self.outliner.addTopLevelItem(g)
            for c in chars:
                it = QTreeWidgetItem([c["name"], ""])
                it.setData(0, Qt.UserRole, c["name"])
                it.setIcon(0, icon("outliner_ob_armature", "text"))
                it.setToolTip(0, f"character from {c['source']}")
                self._set_eye(it, c["name"] not in self.viewport.hidden)
                g.addChild(it)
                if c["name"] == self.selected:
                    it.setSelected(True)
                for p, ready in (("poly", True), ("splat", bool(c.get("surfels")))):
                    info = WS.PIPELINES[p]
                    out = QTreeWidgetItem([info["output"], ""])
                    out.setData(0, Qt.UserRole + 1, p)
                    out.setData(0, Qt.UserRole + 2, ready)
                    out.setFlags(Qt.ItemIsEnabled)
                    out.setToolTip(0, f"{info['label']} output, for {info['uses']}" if ready else
                                   f"{info['label']} output: arrives with the shared character core")
                    it.addChild(out)
                it.setExpanded(True)
            g.setExpanded(True)
        if scene.gas_domains or scene.gas_sources:
            group("Smoke and Fire", [g.name for g in scene.gas_domains] + [g.name for g in scene.gas_sources], "gas")
        if scene.tank:
            g = QTreeWidgetItem(["Colliders", ""])
            g.setForeground(0, QColor(TOKENS["text.dim"]))
            g.setFlags(Qt.ItemIsEnabled)
            self.outliner.addTopLevelItem(g)
            t = QTreeWidgetItem(["tank", ""])
            t.setIcon(0, icon("shading_bbox", "text.dim"))
            t.setFlags(Qt.ItemIsEnabled)
            t.setForeground(0, QColor(TOKENS["text.dim"]))
            g.addChild(t)
            g.setExpanded(True)
        self.outliner.blockSignals(False)
        self.node_view.set_graph(self.engine.describe_graph())
        self.node_view.select_object(self.selected)
        if self.selected_node in self.engine.scene.graph["nodes"]:
            self.node_view.select_node(self.selected_node)  # keep a selected node selected, so Q/W/R toggle back
        self.spreadsheet.refresh()
        self._refresh_anim()
        self._refresh_flags()
        self.slider.lanes = [(s, f"solver.{s}") for s, objs in (("rigid", [*scene.rigid_boxes, *scene.breakables]),
                                                                ("fluid", scene.fluids)) if objs]
        self.slider.fps = scene.settings.fps
        self.slider.update()
        self._show_rate()
        self.coupling_list.clear()
        modes = {"lagged": "lagged", "one_way": "one-way", "strong": "strong"}
        for r in scene.coupling:
            self.coupling_list.addItem(f"{r['source']}  ⇄  {r['target']}    {modes.get(r['mode'], r['mode'])}")
        pending = getattr(self, "_select_after", None)
        if pending and pending in scene.object_names():
            self._select_after = None
            self.selected = pending
            self.viewport.selected = pending
        if self.selected and self.selected not in scene.object_names():
            self.selected = None
            self.viewport.selected = None
        self.character_panel.set_characters(chars)
        self._fill_create(self.create_name)
        self._show_pipeline()
        self._fill_props()

    def _set_eye(self, item: QTreeWidgetItem, visible: bool) -> None:
        item.setIcon(1, icon("hide_off" if visible else "hide_on", "text" if visible else "text.disabled"))
        item.setToolTip(1, "Hide in viewport" if visible else "Show in viewport")

    def _on_outliner_click(self, item: QTreeWidgetItem, column: int) -> None:
        name = item.data(0, Qt.UserRole)
        if name and column == 1:
            self.set_hidden(name, name not in self.viewport.hidden)

    def toggle_selected_hidden(self) -> None:
        if self.selected:
            self.set_hidden(self.selected, self.selected not in self.viewport.hidden)
        else:
            self.notice("Select an object to hide it", 3000)

    def show_all(self) -> None:
        for name in list(self.viewport.hidden):
            self.set_hidden(name, False)

    def select_step(self, step: int) -> None:
        """Select the next (or previous) object in outliner order, wrapping around."""
        names = self.engine.scene.object_names()
        if not names:
            return
        i = names.index(self.selected) if self.selected in names else (-1 if step > 0 else 0)
        self.select(names[(i + step) % len(names)])

    # -- render menu: what the viewport shows, saved as pictures --------------------------------------
    def save_viewport_image(self, path: str | None = None) -> str | None:
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save Viewport Image", "viewport.png", "PNG image (*.png)")
        if not path:
            return None
        ok = self.view_thumbnail().save(path)
        self.notice(f"Saved {path}" if ok else f"Could not write {path}", 5000)
        return path if ok else None

    def render_flipbook(self, folder: str | None = None) -> list[str]:
        """Every cooked frame in the play range, as the viewport draws it, to folder/frame_0000.png...."""
        from pathlib import Path

        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Render Flipbook: pick a folder")
        if not folder:
            return []
        lo, hi = self.slider.range_in, self.slider.range_out
        frames = [f for f in sorted(self.frames) if lo <= f <= hi]
        if not frames:
            self.notice("Nothing cooked in the play range yet: press Play or Cook to End first", 6000)
            return []
        Path(folder).mkdir(parents=True, exist_ok=True)
        out, keep = [], self.slider.value()
        for f in frames:
            self._show(self.frames[f])
            QApplication.processEvents()
            p = str(Path(folder) / f"frame_{f:04d}.png")
            if self.view_thumbnail().save(p):
                out.append(p)
        self._scrub(keep)
        self.notice(f"Flipbook: {len(out)} frames in {folder}", 6000)
        return out

    # -- shelf ---------------------------------------------------------------------------------------------
    def _build_shelf(self) -> None:
        from . import shelf as SH

        self.shelf = SH.Shelf(self.viewport)
        self.shelf.setStyleSheet(SH.stylesheet())
        SH.apply_actions(self.shelf, {
            "box": lambda: self.add_object("rigid_box"), "fluid": lambda: self.add_object("fluid_block"),
            "character": lambda: self.import_character(), "marker": lambda: self.add_marker(),
            "play": self.toggle_play, "reset": self.reset, "cook": lambda: self.cook_to(self.slider.range_out),
            "cancel": self.cancel_cook, "solid": lambda: self.set_shading("solid"),
            "lit": lambda: self.set_shading("lit"), "debug": lambda: self.set_shading("debug"),
            "frame": self.frame_all,
        })  # fmt: skip
        self.shelf.hideRequested.connect(lambda: self.set_shelf_visible(False))
        self.shelf.floatToggled.connect(self.set_shelf_floating)
        self.shelf.move(10, 10)
        self.shelf.adjustSize()
        self.viewport.on_drop = self._on_tool_drop
        if self.settings is not None:
            for tab in SH.TABS:
                keys = self.settings.value(f"shelf/order/{tab}")
                if keys:
                    self.shelf.set_order(tab, [str(k) for k in (keys if isinstance(keys, list) else [keys])])
        self.shelf.orderChanged.connect(self._save_shelf_order)
        self.shelf.setVisible(self._shelf_wanted(getattr(self, "workspace", "Layout")))

    SHELF_TAB = {"Layout": "Create", "Character": "Create", "FX": "Simulate", "Review": "View"}
    SHELF_HIDDEN_IN = ("Review",)  # the shelf starts hidden here: Review is for watching

    def _shelf_wanted(self, workspace: str) -> bool:
        default = "false" if workspace in self.SHELF_HIDDEN_IN else "true"
        if self.settings is None:
            return default == "true"
        return str(self.settings.value(f"shelf/visible/{workspace}", default)).lower() != "false"

    def _save_shelf_order(self, tab: str, keys: list) -> None:
        if self.settings is not None:
            self.settings.setValue(f"shelf/order/{tab}", list(keys))

    def shelf_visible(self) -> bool:
        return not self.shelf.isHidden()

    def set_shelf_visible(self, on: bool) -> None:
        """Show or hide the shelf; remembered for each workspace."""
        self.shelf.setVisible(on)
        if on:
            self.shelf.raise_()
        if self.settings is not None:
            self.settings.setValue(f"shelf/visible/{self.workspace}", "true" if on else "false")

    def set_shelf_floating(self, on: bool) -> None:
        """Tear the shelf off into its own small window, or put it back over the viewport."""
        pos = self.shelf.mapToGlobal(self.shelf.rect().topLeft())
        if on:
            self.shelf.setParent(self, Qt.Tool | Qt.WindowStaysOnTopHint)
            self.shelf.setWindowTitle("Shelf")
            self.shelf.move(pos)
        else:
            self.shelf.setParent(self.viewport)
            self.shelf.move(10, 10)
        self.shelf.show()
        if self.shelf.float_btn.isChecked() != on:
            self.shelf.float_btn.setChecked(on)

    def _on_tool_drop(self, key: str, position) -> None:
        if key == "box" and position is not None:
            self._on_add(position)

    def _show_cook_badge(self, text: str | None) -> None:
        """The live preview badge over the viewport while a cook runs (frames show as they finish)."""
        b = getattr(self, "cook_badge", None)
        if b is None:
            b = self.cook_badge = QLabel(self.viewport)
            b.setObjectName("cookBadge")
            b.setAttribute(Qt.WA_TransparentForMouseEvents)
            b.setStyleSheet(f"QLabel#cookBadge {{ background: rgba(24,24,24,220); color: {TOKENS['text']};"
                            f" border: 1px solid {TOKENS['state.cooking']}; border-radius: 12px; padding: 5px 14px; }}")
        if not text:
            b.hide()
            return
        b.setText(f"<span style='color:{TOKENS['state.cooking']}'>●</span>&nbsp; {text}"
                  f"&nbsp;&nbsp;<span style='color:{TOKENS['text.faint']}'>Esc stops</span>")
        b.adjustSize()
        b.move((self.viewport.width() - b.width()) // 2, self.viewport.height() - b.height() - 14)
        b.show()
        b.raise_()

    def set_hidden(self, name: str, hidden: bool) -> None:
        (self.viewport.hidden.add if hidden else self.viewport.hidden.discard)(name)
        self.viewport.update()
        for i in range(self.outliner.topLevelItemCount()):
            g = self.outliner.topLevelItem(i)
            for k in range(g.childCount()):
                if g.child(k).data(0, Qt.UserRole) == name:
                    self._set_eye(g.child(k), not hidden)

    def _on_select(self) -> None:
        items = self.outliner.selectedItems()
        name = items[0].data(0, Qt.UserRole) if items else None
        if name:
            self.select(name)

    def select(self, name: str) -> None:
        if name not in self.engine.scene.object_names():  # a stale row or node: a queued command removed it
            self.deselect()
            return
        self.selected = name
        self.selected_node = None
        self.viewport.selected = name
        self.viewport.update()
        self.node_view.select_object(name)
        if name in self.engine.scene.graph["nodes"]:
            self.anim_node = name
            self._refresh_anim()
        self.show_props("object")
        for i in range(self.outliner.topLevelItemCount()):
            g = self.outliner.topLevelItem(i)
            for k in range(g.childCount()):
                if g.child(k).data(0, Qt.UserRole) == name and not g.child(k).isSelected():
                    self.outliner.blockSignals(True)
                    g.child(k).setSelected(True)
                    self.outliner.blockSignals(False)

    # -- properties ------------------------------------------------------------------------------
    def show_props(self, tab: str) -> None:
        self.prop_tab = tab
        self.prop_tabs[tab].setChecked(True)
        self._fill_props()

    def _clear_params(self) -> None:
        self.live_label = None
        self.coupling_list.setParent(None)
        while self.params_layout.count():
            it = self.params_layout.takeAt(0)
            if it.widget():
                it.widget().hide()
                it.widget().deleteLater()
            elif it.layout():
                _clear_layout(it.layout())

    def _fill_props(self) -> None:
        self._clear_params()
        if self.selected and self.selected not in self.engine.scene.object_names():
            self.selected = None  # removed by a command (undo, a node edit, a new scene)
            self.viewport.selected = None
        if self.prop_tab == "scene":
            self._fill_scene_props()
        elif self.selected:
            self._fill_params(self.selected)
        elif self.selected_node and self.selected_node in self.engine.scene.graph["nodes"]:
            self._fill_node_params(self.selected_node)
        else:
            hint = QLabel("Select an object or a node to see its properties.")
            hint.setObjectName("faint")
            hint.setWordWrap(True)
            self.params_layout.addWidget(hint)
            self.params_layout.addStretch(1)

    def _title_row(self, icon_name, colour, title, kind_text) -> None:
        head = QHBoxLayout()
        ic = QLabel()
        ic.setPixmap(icon(icon_name, colour).pixmap(16, 16))
        head.addWidget(ic)
        t = QLabel(title)
        t.setObjectName("title")
        head.addWidget(t)
        head.addStretch(1)
        if kind_text:
            head.addWidget(badge(kind_text, TOKENS[colour] if colour in TOKENS else colour))
        self.params_layout.addLayout(head)

    def _rows(self, panel: PropPanel, kind: str, owner: str, values: dict, keys, specs: dict | None = None) -> None:
        """Blender-style rows: right-aligned labels; vectors stack X, Y, Z under one label."""
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(1, 1)
        row = 0
        for key in keys:
            # No spec (an unknown key, or the node was just removed by the worker mid-refresh): show the value
            # as what it is. A text value in a number box crashed the window (ui-stress seed 7415, issue 96).
            spec = (specs or {}).get(key) or self._spec(kind, owner, key) or P.ParamSpec(
                FALLBACK_LABELS.get(key, key.replace("_", " ").capitalize()), vector=isinstance(values[key], list),
                text=isinstance(values[key], str), toggle=isinstance(values[key], bool),
                help=FALLBACK_HELP.get(key, ""))
            if spec.choices or spec.text or spec.toggle:
                lab = QLabel(spec.label)
                lab.setObjectName("fieldLabel")
                lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                lab.setToolTip(spec.help)
                grid.addWidget(lab, row, 0)
                field = (self._choice if spec.choices else self._line if spec.text else self._toggle)(
                    owner, key, values[key], spec)
                grid.addWidget(field, row, 1)
                row += 1
            elif spec.vector:
                for i, (axis, v) in enumerate(zip("XYZ", values[key], strict=False)):
                    lab = QLabel(f"{spec.label} {axis}" if i == 0 else axis)
                    lab.setObjectName("fieldLabel")
                    lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    lab.setToolTip(spec.help)
                    grid.addWidget(lab, row, 0)
                    spin = self._spin(owner, key, v, spec, axis.lower())
                    grid.addWidget(spin, row, 1)
                    self._anim_decor(grid, row, spin, owner, key, axis.lower())
                    row += 1
                grid.setRowMinimumHeight(row, 6)
                row += 1
            else:
                lab = QLabel(spec.label)
                lab.setObjectName("fieldLabel")
                lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                lab.setToolTip(spec.help)
                grid.addWidget(lab, row, 0)
                spin = self._spin(owner, key, values[key], spec)
                grid.addWidget(spin, row, 1)
                self._anim_decor(grid, row, spin, owner, key, None)
                row += 1
        panel.body_layout.addLayout(grid)

    def _spec(self, kind: str, owner: str, key: str) -> P.ParamSpec | None:
        if owner.startswith(NODE_OWNER):
            node = self.engine.scene.graph["nodes"].get(owner[len(NODE_OWNER):])
            return G.NODE_TYPES[node["type"]].params.get(key) if node else None
        return P.spec(kind, key)

    def _fill_node_params(self, node_id: str) -> None:
        node = self.engine.get_node(node_id)
        t = G.NODE_TYPES[node["type"]]
        self._title_row("nodetree", "text", node_id, t.label)
        about = QLabel(t.help)
        about.setObjectName("faint")
        about.setWordWrap(True)
        self.params_layout.addWidget(about)
        if node["params"]:
            panel = PropPanel("Parameters")
            values = self._values_now(node_id, node["params"])
            self._rows(panel, node["type"], NODE_OWNER + node_id, values, list(t.params), t.params)
            self.params_layout.addWidget(panel)
        self.params_layout.addStretch(1)

    def _fill_params(self, name: str) -> None:
        obj = self.engine.get_object(name)
        kind, solver = obj["kind"], obj["solver"]
        if kind == "mesh_collider" and obj.get("source"):
            self._title_row("outliner_ob_armature", "text", name, "character")
        else:
            self._title_row(SOLVER_ICON.get(solver, "mesh_cube"), f"solver.{solver}" if solver in SOLVER_ICON
                            else "text", name, kind.replace("_", " "))  # fmt: skip
        maker = self.engine.describe_graph().get("makers", {}).get(name, name)
        if maker != name:  # a copy made by a node: its values are the node's to change
            note = QLabel(f"Made by node “{maker}”. Select that node in the node editor to change it.")
            note.setObjectName("faint")
            note.setWordWrap(True)
            self.params_layout.addWidget(note)
        panels = PANELS.get(kind, (("Properties", [k for k in obj if k not in ("kind", "name", "solver")]),))
        node = self.engine.scene.graph["nodes"].get(name)
        if kind == "breakable":
            if node is not None and node["type"] == "breakable":
                obj = {**obj, **node["params"]}  # the node's own values (on/off, 0 = the material's)
            else:  # a modeled solid from a file: changed by command (set_param) for now
                panels = ()
                note = QLabel(f"A modeled {obj['material']} solid in {obj['pieces']} pieces. Change it with "
                              "set_param from the agent panel or a script.")
                note.setObjectName("faint")
                note.setWordWrap(True)
                self.params_layout.addWidget(note)
        for title, keys in panels:
            panel = PropPanel(title)
            if self._anim_node_of(name):  # an animated object shows its values on the current frame
                plain = self.engine.scene.graph["nodes"][name]["params"]
                obj = {**obj, **{k: v for k, v in self._values_now(name, plain).items() if k in obj}}
            self._rows(panel, kind, name, obj, keys)
            panel.body.setEnabled(maker == name)
            self.params_layout.addWidget(panel)
        live = PropPanel("Live")
        self.live_label = QLabel("–")
        self.live_label.setObjectName("mono")
        self.live_label.setTextFormat(Qt.RichText)
        live.body_layout.addWidget(self.live_label)
        self.params_layout.addWidget(live)
        self.params_layout.addStretch(1)
        tip = QLabel("Drag a value to scrub it (Shift for fine). With auto-cook on, edits re-simulate up to the "
                     "current frame.")
        tip.setObjectName("faint")
        tip.setWordWrap(True)
        self.params_layout.addWidget(tip)
        if self.viewport.snapshot is not None:
            self._fill_live(name, self.viewport.snapshot)

    def _fill_scene_props(self) -> None:
        s = self.engine.scene.settings
        self._title_row("scene_data", "text", self.scene_label.text(), "")
        sim = PropPanel("Simulation")
        self._rows(sim, "settings", "__settings__", {"fps": s.fps, "gravity": list(s.gravity)}, ("fps", "gravity"))
        dev = QLabel(f"Device: {s.device or 'best available (RTX if present)'}   ·   "
                     f"{'repeatable runs' if s.repeatable else 'fast runs'}")
        dev.setObjectName("faint")
        sim.body_layout.addWidget(dev)
        self.params_layout.addWidget(sim)
        cp = PropPanel("Coupling")
        self.coupling_list.setMaximumHeight(110)
        cp.body_layout.addWidget(self.coupling_list)
        self.params_layout.addWidget(cp)
        self.params_layout.addStretch(1)

    def _spin(self, name, key, value, spec: P.ParamSpec, axis=None) -> QDoubleSpinBox:
        s = ScrubSpinBox()
        s.setDecimals(spec.decimals)
        s.setRange(max(spec.min, -1e6), min(spec.max, 1e6))
        s.setSingleStep(spec.step)
        s.setValue(float(value))
        if spec.integer:
            s.setDecimals(0)
        limits = f"limits {P._fmt(spec.min)} to {P._fmt(spec.max)}"
        s.setToolTip(f"{spec.help}\nDrag to scrub (Shift = fine) · {limits} {spec.unit}".strip())
        s.setButtonSymbols(QDoubleSpinBox.NoButtons)
        s.setAlignment(Qt.AlignCenter)
        s.setMinimumWidth(60)
        if spec.unit:
            s.setSuffix(f" {spec.unit}")
        s.editingFinished.connect(lambda: self._edit(name, key, axis, s.value()))
        return s

    def _choice(self, name, key, value, spec: P.ParamSpec) -> QComboBox:
        c = QComboBox()
        c.addItems(list(spec.choices))
        c.setCurrentText(str(value))
        c.setToolTip(spec.help)
        c.currentTextChanged.connect(lambda text: self._edit(name, key, None, text))
        return c

    # -- node flags: display, bypass, template ------------------------------------------------------------
    def toggle_flag(self, node: str, flag: str) -> None:
        g = self.engine.scene.graph
        if node not in g["nodes"]:
            return
        on = g.get("display") != node if flag == "display" else not g["nodes"][node].get("flags", {}).get(flag)
        self._graph_edit("set_node_flag", node=node, flag=flag, on=on)

    def _refresh_flags(self) -> None:
        """Node badges, and the displayed and template nodes in the viewport, for the current frame."""
        from . import geo_overlay as O

        frame = float(self.slider.value())
        try:
            status = self.engine.node_status(frame)
        except Exception as e:  # noqa: BLE001 - badges must never take the window down
            self._log("error", f"node status: {e}", {})
            return
        self.node_view.set_status(status["nodes"])
        g = self.engine.scene.graph

        def mesh(node):
            st = status["nodes"].get(node, {})
            if st.get("error") or st.get("upstream_error"):
                return None
            try:
                return O.build(self.engine.geometry(node, frame=frame), node)
            except CommandError:
                return None

        disp = status["display"]
        self.viewport.overlay_display = mesh(disp) if disp else None
        self.viewport.overlay_templates = [m for m in (mesh(k) for k, n in g["nodes"].items()
                                                       if n.get("flags", {}).get("template") and k != disp) if m]
        self.viewport.update()

    # -- keyframes and expressions in the properties pane --------------------------------------------------
    def _anim_node_of(self, owner: str) -> str | None:
        """The graph node a property field animates: the node itself, or the source node of an object."""
        nodes = self.engine.scene.graph["nodes"]
        node = owner[len(NODE_OWNER):] if owner.startswith(NODE_OWNER) else owner
        if node in nodes and (owner.startswith(NODE_OWNER) or G.NODE_TYPES[nodes[node]["type"]].makes):
            return node
        return None

    def _chan_state(self, node: str, chan: str) -> str:
        """none, animated (keys, not on this frame), keyed (a key on this frame) or expression."""
        n = self.engine.scene.graph["nodes"].get(node, {})
        if chan in n.get("expr", {}):
            return "expression"
        keys = n.get("anim", {}).get(chan)
        if not keys:
            return "none"
        return "keyed" if any(k[0] == self.slider.value() for k in keys) else "animated"

    def _values_now(self, node: str, plain: dict) -> dict:
        """A node's parameter values at the current frame (keyframes and expressions applied)."""
        try:
            return G.Graph(self.engine.scene.graph).params_at(node, float(self.slider.value()),
                                                              self.engine.scene.settings.fps)
        except G.GraphError:
            return plain

    def _anim_decor(self, grid, row: int, spin, owner: str, key: str, axis) -> None:
        """A keyframe diamond beside a number field, a colour edge for keyed or expression fields, and a
        right-click menu: set or delete a key, add or edit an expression, clear the animation."""
        node = self._anim_node_of(owner)
        if node is None:
            return
        chan = A.channel_name(key, axis)
        state = self._chan_state(node, chan)
        colour = {"keyed": "#ffbe33", "animated": "#7bd88f", "expression": TOKENS["state.cached"],
                  "none": TOKENS["text.faint"]}[state]
        btn = KeyButton(state, colour)
        btn.setToolTip({"keyed": f"Delete the key on frame {self.slider.value()}",
                        "animated": f"Key {chan} on frame {self.slider.value()}",
                        "expression": "Driven by an expression (right-click the field to edit)",
                        "none": f"Key {chan} on frame {self.slider.value()}"}[state])
        btn.clicked.connect(lambda: self.toggle_key(node, chan, spin))
        grid.addWidget(btn, row, 2)
        edge = {"keyed": "#ffbe33", "animated": "#7bd88f", "expression": TOKENS["state.cached"]}.get(state)
        if edge:
            spin.setStyleSheet(f"QDoubleSpinBox {{ border-left: 3px solid {edge}; }}")
        if state == "expression":
            text = self.engine.scene.graph["nodes"][node]["expr"][chan]
            spin.setReadOnly(True)
            spin.setToolTip(f"= {text}\nRight-click to edit the expression")
        spin.setContextMenuPolicy(Qt.CustomContextMenu)
        spin.lineEdit().setContextMenuPolicy(Qt.CustomContextMenu)
        menu = lambda pos, w=spin: self.anim_menu(node, chan, spin).popup(w.mapToGlobal(pos))  # noqa: E731
        spin.customContextMenuRequested.connect(menu)
        spin.lineEdit().customContextMenuRequested.connect(lambda pos: self.anim_menu(node, chan, spin).popup(
            spin.lineEdit().mapToGlobal(pos)))

    def anim_menu(self, node: str, chan: str, spin=None) -> QMenu:
        m = QMenu(self)
        m.addSection(f"{node}.{chan}")
        state = self._chan_state(node, chan)
        frame = self.slider.value()
        m.addAction(f"Insert keyframe at {frame}", lambda: self._anim_edit(
            "set_keyframe", node, chan, frame=float(frame), value=spin.value() if spin is not None else None))
        if state == "keyed":
            m.addAction(f"Delete keyframe at {frame}", lambda: self._anim_edit("delete_keyframe", node, chan,
                                                                              frame=float(frame)))
        m.addAction("Edit expression…" if state == "expression" else "Add expression…",
                    lambda: self.edit_expression(node, chan))
        if state != "none":
            m.addAction("Clear animation", lambda: self._anim_edit("clear_animation", node, chan))
        m.addSeparator()
        m.addAction("Show in Curves", lambda: (self.curves_dock.show(), self.curves_dock.raise_(),
                                               self._on_graph_node(node)))
        return m

    def toggle_key(self, node: str, chan: str, spin=None) -> None:
        state = self._chan_state(node, chan)
        frame = float(self.slider.value())
        if state == "keyed":
            self._anim_edit("delete_keyframe", node, chan, frame=frame)
        elif state == "expression":
            self.edit_expression(node, chan)
        else:
            self._anim_edit("set_keyframe", node, chan, frame=frame, value=spin.value() if spin is not None else None)

    def edit_expression(self, node: str, chan: str, text: str | None = None) -> None:
        """Ask for an expression (empty removes it). ``text`` skips the dialog (tests, scripts). The dialog is
        window-modal but not blocking (open(), not exec()), so playback and cooking keep running behind it."""
        if text is not None:
            self._anim_edit("set_expression", node, chan, expression=text)
            return
        old = self.engine.scene.graph["nodes"].get(node, {}).get("expr", {}).get(chan, "")
        prev = getattr(self, "expression_dialog", None)
        if prev is not None:
            prev.close()
        dlg = QInputDialog(self)
        dlg.setWindowTitle(f"Expression for {node}.{chan}")
        dlg.setLabelText("F = frame, T = seconds, value = keyed value, ch(\"node.param\") reads another parameter.\n"
                         "Functions: sin cos sqrt abs min max clamp lerp fit smoothstep noise rand floor ceil round…\n"
                         "Leave empty to remove the expression.")
        dlg.setTextValue(old)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.textValueSelected.connect(lambda t: self._anim_edit("set_expression", node, chan, expression=t))
        self.expression_dialog = dlg
        dlg.destroyed.connect(lambda *_: setattr(self, "expression_dialog", None))
        dlg.open()

    def _anim_edit(self, command: str, node: str, chan: str, **args) -> None:
        param, comp = A.split_channel(chan)
        component = "xyz"[comp] if comp is not None else None
        self.anim_node = node
        self._graph_edit(command, node=node, param=param, component=component, **args)

    def _time_changed(self, frame: int) -> None:
        """The playhead moved: animated values in Properties, the Spreadsheet and Curves follow it."""
        if frame == getattr(self, "_anim_frame", None):
            return
        self._anim_frame = frame
        self.curves.set_frame(frame)
        g = self.engine.scene.graph
        shown = self.selected_node or (self.selected if self.selected in g["nodes"] else None)
        if shown and shown in g["nodes"] and (g["nodes"][shown].get("anim") or g["nodes"][shown].get("expr")):
            if not any(w.hasFocus() for w in self.params.findChildren(QWidget)):
                self._fill_props()
        sp = self.spreadsheet
        if sp.node and sp.node in g["nodes"]:
            sp.frame = frame
            if self._upstream_animated(sp.node):
                sp.refresh()
        shown = [k for k in (g.get("display"),) if k in g["nodes"]]
        shown += [k for k, n in g["nodes"].items() if n.get("flags", {}).get("template")]
        if any(self._upstream_animated(k) for k in shown):
            self._refresh_flags()

    def _upstream_animated(self, node: str) -> bool:
        g = G.Graph(self.engine.scene.graph)
        todo, seen = [node], set()
        while todo:
            k = todo.pop()
            if k in seen or k not in g.nodes:
                continue
            seen.add(k)
            if g.time_dependent(k):
                return True
            todo += [e["from"] for e in g.links if e["to"] == k]
        return False

    def _refresh_anim(self) -> None:
        """Curves and timeline keys for the node being looked at."""
        g = G.Graph(self.engine.scene.graph)
        node = getattr(self, "anim_node", None)
        if node not in g.nodes:
            node = self.selected if self.selected in g.nodes else None
        self.anim_node = node
        lo, hi = self.slider._min, self.slider.maximum()
        channels, frames = {}, set()
        if node:
            n = g.nodes[node]
            step = max(0.25, (hi - lo) / 300.0)
            fps = self.engine.scene.settings.fps
            for chan in sorted(set(n.get("anim", {})) | set(n.get("expr", {}))):
                keys = [list(k) for k in n.get("anim", {}).get(chan, [])]
                frames |= {k[0] for k in keys}
                lo2 = min([lo, *(k[0] for k in keys)])
                hi2 = max([hi, *(k[0] for k in keys)])
                samples, f = [], float(lo2)
                try:
                    while f <= hi2 + 1e-9:
                        samples.append((f, g.channel_value(node, chan, f, fps)))
                        f += step
                except G.GraphError:
                    pass
                channels[chan] = {"keys": keys, "expression": n.get("expr", {}).get(chan), "samples": samples}
        self.curves.set_channels(node, channels, (lo, hi))
        self.slider.keyframes = sorted(frames)
        self.slider.update()

    def _line(self, name, key, value, spec: P.ParamSpec) -> QLineEdit:
        e = QLineEdit(str(value))
        e.setMaxLength(spec.max_len)
        e.setToolTip(spec.help)
        e.editingFinished.connect(lambda: self._edit(name, key, None, e.text()))
        return e

    def _toggle(self, name, key, value, spec: P.ParamSpec) -> QCheckBox:
        c = QCheckBox()
        c.setChecked(bool(value))
        c.setToolTip(spec.help)
        c.toggled.connect(lambda on: self._edit(name, key, None, bool(on)))
        return c

    def _edit(self, name, key, axis, value) -> None:
        settings = name == "__settings__"
        node = name[len(NODE_OWNER):] if name.startswith(NODE_OWNER) else None
        try:  # the field may belong to an object or node that a queued command (undo, delete) just removed
            if node:
                current = self.engine.get_node(node)["params"][key]
                if self._spec("", name, key).integer:
                    value = int(round(value))
            else:
                current = getattr(self.engine.scene.settings, key) if settings else self.engine.get_object(name)[key]
        except (CommandError, KeyError):
            self.notice(f"{node or name} no longer exists")
            return
        if axis:
            new = list(current) if current is not None else [0.0, 0.0, 0.0]  # an unset point (an impact) starts at 0
            if "xyz".index(axis) >= len(new):  # a 2-vector (a sheet's size) has no Z
                return
            new["xyz".index(axis)] = value
        else:
            new = value
        if (list(new) if axis else new) == (list(current) if axis and current is not None else current):
            return
        anim_node = node or (name if not settings and self._anim_node_of(name) else None)
        if anim_node and not isinstance(value, (str, bool)):
            chan = A.channel_name(key, axis)
            state = self._chan_state(anim_node, chan)
            if state == "expression":
                self.notice(f"{anim_node}.{chan} is driven by an expression; right-click the field to edit it")
                self._fill_props()
                return
            if state in ("keyed", "animated"):  # animated: an edit keys the current frame (Blender's autokey)
                self._anim_edit("set_keyframe", anim_node, chan, frame=float(self.slider.value()), value=value)
                return
        target = self.slider.value()
        self.cancel_cook()
        self.stop()
        if settings:
            self.send("set_settings", **{key: new})
        elif node:
            self.send("set_node_param", name=node, param=key, value=new)
        else:
            self.send("set_param", name=name, param=key, value=new)
        self._scene_changed(target)

    def _fill_live(self, name: str, snap: Snapshot) -> None:
        bodies = snap.stats.get("rigid", {}).get("bodies", {})
        if name in bodies:
            p = bodies[name]["position"]
            self.live_label.setText(
                f"<span style='color:{TOKENS['text.faint']}'>position</span>&nbsp;&nbsp;"
                f"{p[0]:+.3f}&nbsp;&nbsp;{p[1]:+.3f}&nbsp;&nbsp;{p[2]:+.3f}&nbsp;m"
            )
        elif name in snap.stats.get("rigid", {}).get("breakables", {}):
            b = snap.stats["rigid"]["breakables"][name]
            self.live_label.setText(
                f"<span style='color:{TOKENS['text.faint']}'>pieces</span>&nbsp;&nbsp;{b['pieces']}<br>"
                f"<span style='color:{TOKENS['text.faint']}'>glue</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
                f"{b['broken']} of {b['bonds']} bonds broken"
            )
        elif name in snap.stats.get("metal", {}).get("sheets", {}):
            d = snap.stats["metal"]["sheets"][name]
            self.live_label.setText(
                f"<span style='color:{TOKENS['text.faint']}'>dent</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
                f"{d['out_of_plane'] * 1000:.0f} mm<br>"
                f"<span style='color:{TOKENS['text.faint']}'>folds</span>&nbsp;&nbsp;&nbsp;&nbsp;"
                f"{d['max_fold']:.2f} rad sharpest, {d['bend_energy']:.0f} J into bending"
            )
        elif name in [f.name for f in self.engine.scene.fluids] and snap.stats.get("fluid"):
            f = snap.stats["fluid"]
            self.live_label.setText(
                f"<span style='color:{TOKENS['text.faint']}'>particles</span>&nbsp;&nbsp;{f['particles']:,}<br>"
                f"<span style='color:{TOKENS['text.faint']}'>surface</span>&nbsp;&nbsp;&nbsp;&nbsp;{f['surface_height']:.3f} m"
            )

    # -- activity log -----------------------------------------------------------------------
    def _log(self, source: str, name: str, args: dict) -> None:
        if name == "step" and self.log.count() and self.log.item(self.log.count() - 1).data(Qt.UserRole) == "step":
            item = self.log.item(self.log.count() - 1)
            n = item.data(Qt.UserRole + 1) + args.get("frames", 1)
            item.setData(Qt.UserRole + 1, n)
            item.setText(f"{source:<6}  step × {n}")
            return
        short = ", ".join(f"{k}={v}" for k, v in args.items())
        item = QListWidgetItem(f"{source:<6}  {name}({short})" if short else f"{source:<6}  {name}")
        item.setData(Qt.UserRole, name)
        item.setData(Qt.UserRole + 1, args.get("frames", 1))
        colour = {"UI": TOKENS["text.dim"], "agent": TOKENS["active"], "error": TOKENS["state.error"]}.get(source)
        item.setForeground(QColor(colour or TOKENS["text.dim"]))
        self.log.addItem(item)
        self.log.scrollToBottom()

    def showEvent(self, e):
        super().showEvent(e)
        if not getattr(self, "_sized", False):
            self._sized = True
            # viewport first: the right column starts narrow, outliner short
            self.resizeDocks([self.params_dock], [360], Qt.Horizontal)
            self.resizeDocks([self.outliner_dock, self.params_dock], [220, 600], Qt.Vertical)
            self.resizeDocks([self.node_dock], [290], Qt.Vertical)
            QTimer.singleShot(0, self.node_view.frame_all)

    # The top bar narrows in steps so nothing ever overlaps or elides (1366 px laptops, half-screen windows).
    TOPBAR_SEARCH = ("Search actions, presets, objects…     Ctrl K", "Search…   Ctrl K", "")

    def _fill_menus_btn(self) -> None:
        m = self.menus_btn.menu()
        m.clear()
        for b in self.top_menus:
            m.addMenu(b.menu())

    def _topbar_folds(self):
        tabs = list(self.workspace_buttons.values()) + self.tab_rules
        return [("search", 1), ("scene", None), ("menus", None), ("search", 2), ("tabs", tabs),
                ("badge", self.repeat_badge)]

    def _fit_topbar(self) -> None:
        b = getattr(self, "palette_button", None)
        if b is None or not hasattr(self, "topbar_layout") or not hasattr(self, "repeat_badge"):
            return

        def search(level):
            text = self.TOPBAR_SEARCH[level]
            if b.text() != text:
                b.setText(text)
                b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if text else Qt.ToolButtonIconOnly)

        # unfold everything, then fold the most optional parts until the bar fits the window
        search(0)
        self.scene_label.show()
        for wdg in dict(self._topbar_folds())["tabs"]:
            wdg.show()
        for mb in self.top_menus:
            mb.show()
        self.menus_btn.hide()
        self.ws_menu_btn.hide()
        self.repeat_badge.show()

        def fits():  # measured fresh after each fold
            b.updateGeometry()
            self.topbar_layout.invalidate()
            m = self.contentsMargins()  # the menu widget sits inside the window's own side margins
            return self.topbar_layout.minimumSize().width() + 2 <= self.width() - m.left() - m.right()

        for kind, what in self._topbar_folds():
            if fits():
                break
            if kind == "search":
                search(what)
            elif kind == "scene":
                self.scene_label.hide()
            elif kind == "menus":
                for mb in self.top_menus:
                    mb.hide()
                self.menus_btn.show()
            elif kind == "tabs":
                for wdg in what:
                    wdg.hide()
                self.ws_menu_btn.show()
            elif kind == "badge":
                what.hide()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.start_screen is not None:
            self.start_screen.resize(self.size())
        self._fit_topbar()
        self._fit_headers()

    def closeEvent(self, e):
        self.save_settings()
        self.stop_agent_link()
        self.stop()
        self.thread.quit()
        self.thread.wait(5000)
        super().closeEvent(e)


def _clear_layout(layout) -> None:
    while layout.count():
        it = layout.takeAt(0)
        if it.widget():
            it.widget().hide()
            it.widget().deleteLater()
        elif it.layout():
            _clear_layout(it.layout())
