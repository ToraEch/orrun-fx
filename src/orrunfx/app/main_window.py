# SPDX-License-Identifier: GPL-3.0-or-later
"""The orrun-fx main window: outliner, viewport, parameters, agent log, timeline.

Every edit goes through the command API on the worker thread; the window
only draws snapshots and sends commands.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QEvent, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QCursor, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QInputDialog,
    QProgressBar,
    QSpinBox,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core import params as P
from ..core.commands import PRESETS, Engine
from .palette import CommandPalette, Entry
from .theme import TOKENS, stylesheet
from .timeline import TimelineWidget
from .viewport import Viewport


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
from .worker import SimWorker, Snapshot

WORKSPACES = ("Layout", "Cloth", "FX", "Review")
# Docks each workspace shows until the user rearranges it (then their layout is kept).
WORKSPACE_DOCKS = {"Layout": ("Scene", "Parameters", "Activity"), "FX": ("Scene", "Parameters"), "Review": ()}
VIEWS = (("persp", "Persp", "Perspective"), ("front", "Front", "Front"), ("side", "Side", "Side"), ("top", "Top", "Top"))
DISPLAY = (("grid", "Grid", "Grid"), ("tank", "Tank", "Tank"), ("particles", "Points", "Particles"),
           ("bodies", "Bodies", "Bodies"))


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

    def __init__(self, engine: Engine | None = None, end_frame: int = 240, preset_spacing: float = 0.05):
        super().__init__()
        self.setWindowTitle("orrun-fx")
        self.resize(1600, 960)
        self.setStyleSheet(stylesheet())
        self.setContentsMargins(6, 0, 6, 0)
        self.engine = engine or Engine()
        self.end_frame = end_frame
        self.frames: dict[int, Snapshot] = {}
        self.pending = 0  # commands sent to the worker and not yet answered
        self.selected: str | None = None
        self._log_t0 = time.time()
        self.preset_spacing = preset_spacing
        self.preset: str | None = None
        self.workspace = "Layout"
        self._workspace_states: dict[str, object] = {}
        self.cook_id = 0
        self.cooking: dict | None = None  # {"id", "target"} while a cook runs

        self.thread = QThread(self)
        self.worker = SimWorker(self.engine)
        self.worker.moveToThread(self.thread)
        self.command.connect(self.worker.run_command)
        self.worker.frameReady.connect(self._on_frame)
        self.worker.commandDone.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.thread.start()

        self.viewport = make_viewport()
        self._build_header()
        self._build_docks()
        self._build_timeline()
        central = QWidget()
        central.setObjectName("central")
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 6, 0, 6)
        lay.setSpacing(6)
        lay.addWidget(self.header)
        lay.addWidget(self._build_viewport_frame(), 1)
        lay.addWidget(self.timeline)
        self.setCentralWidget(central)
        self._build_status()
        self._build_actions()
        self.palette = CommandPalette(self, self.palette_entries)
        self._update_undo_buttons()

        self.play_timer = QTimer(self)
        self.play_timer.setInterval(0)
        self.play_timer.timeout.connect(self._tick)

    # -- layout ------------------------------------------------------------------------
    def _build_header(self):
        self.header = QFrame()
        self.header.setObjectName("header")
        h = QHBoxLayout(self.header)
        h.setContentsMargins(14, 8, 14, 8)
        logo = QLabel("orrun<span style='color:%s'>·</span>fx" % TOKENS["accent"])
        logo.setObjectName("title")
        self.scene_label = QLabel("untitled")
        self.scene_label.setObjectName("dim")
        h.setContentsMargins(14, 0, 14, 0)
        h.addWidget(logo)
        h.addSpacing(16)
        h.addWidget(self.scene_label)
        h.addSpacing(20)
        # workspaces: saved panel layouts per kind of work
        self.workspace_buttons: dict[str, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for name in WORKSPACES:
            b = QToolButton()
            b.setText(name)
            b.setObjectName("tab")
            b.setCheckable(True)
            if name == "Cloth":
                b.setEnabled(False)
                b.setToolTip("Cloth workspace arrives with the cloth solver (phase 2)")
            else:
                b.setToolTip(f"{name} workspace: switch to its saved panel layout")
            b.clicked.connect(lambda _=False, n=name: self.set_workspace(n))
            group.addButton(b)
            h.addWidget(b)
            self.workspace_buttons[name] = b
        self.workspace_buttons["Layout"].setChecked(True)
        h.addStretch(1)
        self.palette_button = QToolButton()
        self.palette_button.setObjectName("palette")
        self.palette_button.setText("Search actions, presets, objects…          Ctrl K")
        self.palette_button.setMinimumWidth(320)
        self.palette_button.setToolTip("Command palette  (Ctrl+K)")
        self.palette_button.clicked.connect(self.open_palette)
        h.addWidget(self.palette_button)
        h.addStretch(1)
        self.undo_btn = self._ghost(h, "↶", "Undo  (Ctrl+Z)", self.undo)
        self.redo_btn = self._ghost(h, "↷", "Redo  (Ctrl+Shift+Z)", self.redo)
        h.addSpacing(10)
        self.device_badge = badge("CPU", TOKENS["text.dim"])
        self.repeat_badge = badge("REPEATABLE", TOKENS["state.cached"])
        self.repeat_badge.setToolTip("Re-runs give bit-identical results")
        h.addWidget(self.repeat_badge)
        h.addSpacing(6)
        h.addWidget(self.device_badge)

    def _ghost(self, layout, text, tip, slot) -> QToolButton:
        b = QToolButton()
        b.setText(text)
        b.setToolTip(tip)
        b.setObjectName("ghost")
        b.clicked.connect(slot)
        layout.addWidget(b)
        return b

    def _build_viewport_frame(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("viewportFrame")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(1, 1, 1, 1)
        fl.setSpacing(0)

        # preset strip (the shelf): one click loads a ready-made shot
        strip = QFrame()
        strip.setObjectName("strip")
        sl = QHBoxLayout(strip)
        sl.setContentsMargins(10, 6, 10, 6)
        sl.setSpacing(6)
        lab = QLabel("PRESETS")
        lab.setObjectName("section")
        sl.addWidget(lab)
        sl.addSpacing(4)
        self.preset_buttons: dict[str, QToolButton] = {}
        chips = QButtonGroup(self)
        chips.setExclusive(True)
        for name, preset in PRESETS.items():
            b = QToolButton()
            b.setObjectName("chip")
            b.setText(preset.label)
            b.setCheckable(True)
            b.setToolTip(preset.description)
            b.clicked.connect(lambda _=False, n=name: self.load_preset(n, spacing=self.preset_spacing))
            chips.addButton(b)
            sl.addWidget(b)
            self.preset_buttons[name] = b
        for label, tip in (("Cloth drape", "Phase 2: cloth"), ("Pod crash", "Phase 3: destruction, fire and smoke")):
            b = QToolButton()
            b.setObjectName("chip")
            b.setText(label)
            b.setEnabled(False)
            b.setToolTip(f"Coming in {tip}")
            sl.addWidget(b)
        sl.addStretch(1)
        fl.addWidget(strip)

        body = QHBoxLayout()
        body.setSpacing(0)
        # left rail: camera views
        left = QFrame()
        left.setObjectName("railLeft")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(5, 8, 5, 8)
        ll.setSpacing(4)
        self.view_buttons: dict[str, QToolButton] = {}
        views = QButtonGroup(self)
        views.setExclusive(True)
        for key, short, label in VIEWS:
            b = self._rail_button(ll, short, f"{label} view")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: self.set_view(k))
            views.addButton(b)
            self.view_buttons[key] = b
        self.view_buttons["persp"].setChecked(True)
        ll.addSpacing(8)
        self._rail_button(ll, "Frame", "Frame everything  (F)").clicked.connect(self.frame_all)
        ll.addStretch(1)
        body.addWidget(left)
        body.addWidget(self.viewport, 1)
        # right rail: what the viewport draws
        right = QFrame()
        right.setObjectName("railRight")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(5, 8, 5, 8)
        rl.setSpacing(4)
        self.display_buttons: dict[str, QToolButton] = {}
        for key, short, label in DISPLAY:
            b = self._rail_button(rl, short, f"Show {label.lower()}")
            b.setCheckable(True)
            b.setChecked(True)
            b.toggled.connect(lambda on, k=key: self.set_display(k, on))
            self.display_buttons[key] = b
        rl.addStretch(1)
        body.addWidget(right)
        fl.addLayout(body, 1)
        return frame

    def _rail_button(self, layout, text, tip) -> QToolButton:
        b = QToolButton()
        b.setObjectName("rail")
        b.setText(text)
        b.setToolTip(tip)
        b.setAccessibleName(tip)
        layout.addWidget(b)
        return b

    def _dock(self, title: str, widget: QWidget, area) -> QDockWidget:
        d = QDockWidget(title, self)
        d.setObjectName(title)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self.addDockWidget(area, d)
        return d

    def _build_docks(self):
        # outliner
        out = QFrame()
        out.setObjectName("panel")
        ol = QVBoxLayout(out)
        ol.setContentsMargins(0, 0, 0, 8)
        self.outliner = QTreeWidget()
        self.outliner.setHeaderHidden(True)
        self.outliner.setIndentation(14)
        self.outliner.itemSelectionChanged.connect(self._on_select)
        ol.addWidget(self.outliner, 1)
        cl = QLabel("   COUPLING")
        cl.setObjectName("section")
        ol.addWidget(cl)
        self.coupling_list = QListWidget()
        self.coupling_list.setMaximumHeight(90)
        self.coupling_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.coupling_list.setTextElideMode(Qt.ElideRight)
        ol.addWidget(self.coupling_list)
        self.outliner_dock = self._dock("Scene", out, Qt.LeftDockWidgetArea)
        self.outliner_dock.setMinimumWidth(220)

        # parameters
        self.params = QFrame()
        self.params.setObjectName("panel")
        self.params_layout = QVBoxLayout(self.params)
        self.params_layout.setContentsMargins(14, 12, 14, 12)
        self.params_dock = self._dock("Parameters", self.params, Qt.RightDockWidgetArea)
        self.params_dock.setMinimumWidth(320)
        self.params_dock.setMaximumWidth(400)

        # agent / command log
        self.log = QListWidget()
        self.log.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.log.setTextElideMode(Qt.ElideRight)
        self.log_dock = self._dock("Activity", self.log, Qt.RightDockWidgetArea)
        self.splitDockWidget(self.params_dock, self.log_dock, Qt.Vertical)
        self.resizeDocks([self.params_dock, self.log_dock], [600, 260], Qt.Vertical)

    def _build_timeline(self):
        self.timeline = QFrame()
        self.timeline.setObjectName("timeline")
        outer = QVBoxLayout(self.timeline)
        outer.setContentsMargins(12, 8, 14, 8)
        outer.setSpacing(6)

        # row 1: start | ruler with cache lanes, markers and playhead | end
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        self.in_spin = self._frame_spin("Playback start frame", 0)
        self.out_spin = self._frame_spin("Playback end frame (type past the end to extend the timeline)", self.end_frame)
        self.slider = TimelineWidget()
        self.slider.setRange(0, self.end_frame)
        self.slider.set_play_range(0, self.end_frame)
        self.slider.valueChanged.connect(self._scrub)
        self.slider.rangeChanged.connect(self._on_range_dragged)
        self.slider.markerActivated.connect(self.edit_marker)
        self.in_spin.editingFinished.connect(self._on_range_typed)
        self.out_spin.editingFinished.connect(self._on_range_typed)
        r1.addWidget(self.in_spin)
        r1.addWidget(self.slider, 1)
        r1.addWidget(self.out_spin)
        outer.addLayout(r1)

        # row 2: transport, time readout, playback options, cooking
        t = QHBoxLayout()
        t.setSpacing(6)
        outer.addLayout(t)

        def button(text, tip, slot, name="ghost"):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.setObjectName(name)
            b.clicked.connect(slot)
            t.addWidget(b)
            return b

        button("⏮", "Reset to frame 0  (Home)", self.reset)
        button("◀", "Previous frame  (,)", self.prev_frame)
        self.play_btn = button("▶  Play", "Play / pause  (Space)", self.toggle_play, "primary")
        self.play_btn.setMinimumWidth(92)
        button("▶|", "Next frame, cooking it if needed  (.)", lambda: self.step(1))
        t.addSpacing(10)
        self.frame_label = QLabel("F 000")
        self.frame_label.setObjectName("frame")
        self.frame_label.setMinimumWidth(70)
        t.addWidget(self.frame_label)
        self.time_label = QLabel("0.00 s")
        self.time_label.setObjectName("mono")
        self.time_label.setMinimumWidth(64)
        t.addWidget(self.time_label)
        self.rate_label = QLabel("24 fps")
        self.rate_label.setObjectName("faint")
        self.rate_label.setMinimumWidth(110)
        self.rate_label.setToolTip("Scene frame rate, and the actual playback rate while playing")
        t.addWidget(self.rate_label)
        t.addStretch(1)
        self.loop_btn = self._toggle(t, "Loop", "Loop playback between start and end  (L)", True)
        self.realtime_btn = self._toggle(
            t, "Real-time", "On: play at the scene frame rate.\nOff: show every frame as fast as it cooks.", False
        )
        self.realtime_btn.toggled.connect(self._update_play_interval)
        self._ghost(t, "＋ Marker", "Add a marker at the current frame  (M). Double-click a marker to name it",
                    self.add_marker)
        t.addSpacing(10)
        # cook progress: visible only while a cook runs
        self.cook_bar = QProgressBar()
        self.cook_bar.setObjectName("cook")
        self.cook_bar.setTextVisible(False)
        self.cook_bar.setFixedWidth(110)
        self.cook_label = QLabel("")
        self.cook_label.setObjectName("faint")
        self.cancel_btn = QToolButton()
        self.cancel_btn.setText("Cancel")
        self.cancel_btn.setObjectName("ghost")
        self.cancel_btn.setToolTip("Stop cooking  (Esc). Frames already cooked are kept")
        self.cancel_btn.clicked.connect(self.cancel_cook)
        for w in (self.cook_label, self.cook_bar, self.cancel_btn):
            w.setVisible(False)
            t.addWidget(w)
        self.autocook_btn = self._toggle(
            t, "Auto-cook",
            "On: after an edit, re-simulate up to the frame you were looking at.\n"
            "Off: edits only rebuild frame 0; press Play to cook.", True,
        )

    def _toggle(self, layout, text, tip, on) -> QToolButton:
        b = QToolButton()
        b.setObjectName("toggle")
        b.setText(text)
        b.setCheckable(True)
        b.setChecked(on)
        b.setToolTip(tip)
        layout.addWidget(b)
        return b

    def _frame_spin(self, tip, value) -> QSpinBox:
        s = QSpinBox()
        s.setRange(0, 100000)
        s.setValue(value)
        s.setButtonSymbols(QSpinBox.NoButtons)
        s.setAlignment(Qt.AlignCenter)
        s.setFixedWidth(56)
        s.setToolTip(tip)
        return s

    def _build_status(self):
        sb = self.statusBar()
        self.status_left = QLabel("Ready")
        self.status_right = QLabel("")
        # short-lived feedback ("Undid …", "Cook cancelled …") that frame stats don't overwrite
        self.notice_label = QLabel("")
        self.notice_label.setStyleSheet(f"color: {TOKENS['accent']};")
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(lambda: self.notice_label.setText(""))
        sb.addWidget(self.status_left, 1)
        sb.addPermanentWidget(self.notice_label)
        sb.addPermanentWidget(self.status_right)

    def notice(self, text: str, ms: int = 5000) -> None:
        self.notice_label.setText(text + "   ")
        self._notice_timer.start(ms)

    def _build_actions(self):
        keys = (
            (QKeySequence(Qt.Key_Space), self.toggle_play),
            (QKeySequence("."), lambda: self.step(1)),
            (QKeySequence(","), self.prev_frame),
            (QKeySequence("M"), self.add_marker),
            (QKeySequence("L"), self.loop_btn.toggle),
            (QKeySequence("Home"), self.reset),
            (QKeySequence("Ctrl+K"), self.open_palette),
            (QKeySequence.Undo, self.undo),
            (QKeySequence("Ctrl+Shift+Z"), self.redo),
            (QKeySequence("Ctrl+Y"), self.redo),
            (QKeySequence(Qt.Key_Escape), self.escape),
        )
        for seq, slot in keys:
            a = QAction(self)
            a.setShortcut(seq)
            a.triggered.connect(slot)
            self.addAction(a)

    # -- commands ----------------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.pending > 0

    def send(self, command: str, source: str = "UI", **args) -> None:
        self.pending += 1
        self._log(source, command, args)
        self.command.emit(command, args)

    def load_preset(self, preset: str, **options) -> None:
        self.stop()
        self.cancel_cook()
        self.preset = preset
        if preset in self.preset_buttons:
            self.preset_buttons[preset].setChecked(True)
        self.frames.clear()
        self.slider.cached_to = 0
        self.slider.has_cache = False
        self.send("new_scene", preset=preset, **options)
        self.send("build")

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
        self.undo_btn.setEnabled(bool(h["undo"]))
        self.redo_btn.setEnabled(bool(h["redo"]))
        self.undo_btn.setToolTip(f"Undo {h['undo'][-1]}  (Ctrl+Z)" if h["undo"] else "Nothing to undo")
        self.redo_btn.setToolTip(f"Redo {h['redo'][-1]}  (Ctrl+Shift+Z)" if h["redo"] else "Nothing to redo")

    # -- cooking ------------------------------------------------------------------------------
    @property
    def auto_cook(self) -> bool:
        return self.autocook_btn.isChecked()

    def cook_to(self, frame: int) -> None:
        """Simulate from the last cooked frame up to frame, with progress and cancel.

        Uses the UI's own frame cache, never the engine (which belongs to the worker).
        """
        frame = min(frame, self.end_frame)
        start = max(self.frames) if self.frames else 0
        if frame <= start:
            return
        self.cook_id += 1
        self.cooking = {"id": self.cook_id, "target": frame, "start": 0}
        self.slider.cooking_to = frame
        self.slider.update()
        self.cook_bar.setRange(0, frame)
        self.cook_bar.setValue(0)
        self.cook_label.setText(f"Cooking 0 / {frame}")
        for w in (self.cook_label, self.cook_bar, self.cancel_btn):
            w.setVisible(True)
        self.send("step", frames=frame - start, cook=self.cook_id)

    def cancel_cook(self) -> None:
        if self.cooking is None:
            return
        self.worker.cancel_through(self.cooking["id"])
        done = max(self.frames) if self.frames else 0
        self._end_cook(f"Cook cancelled at frame {done}. Frames 0–{done} are kept")

    def _end_cook(self, message: str | None = None) -> None:
        self.cooking = None
        self.slider.cooking_to = None
        self.slider.update()
        for w in (self.cook_label, self.cook_bar, self.cancel_btn):
            w.setVisible(False)
        if message:
            self.notice(message)

    def escape(self) -> None:
        if self.palette.isVisible():
            self.palette.hide()
        elif self.cooking is not None:
            self.cancel_cook()
        else:
            self.stop()

    def _scene_changed(self, target: int) -> None:
        """The scene was edited: rebuild, then re-cook up to target if auto-cook is on."""
        self.frames.clear()
        self.slider.cached_to = 0
        self.slider.has_cache = False
        self.slider.update()
        self.send("build")
        if self.auto_cook and target > 0:
            self.cook_to(target)

    # -- view controls ------------------------------------------------------------------------
    def set_view(self, name: str) -> None:
        self.viewport.set_view(name)
        self.view_buttons[name].setChecked(True)

    def frame_all(self) -> None:
        self.viewport.frame_all()

    def set_display(self, what: str, on: bool) -> None:
        self.viewport.set_display(what, on)
        b = self.display_buttons[what]
        if b.isChecked() != on:
            b.setChecked(on)

    def set_workspace(self, name: str) -> None:
        if name not in WORKSPACE_DOCKS:
            return
        self._workspace_states[self.workspace] = self.saveState()
        self.workspace = name
        self.workspace_buttons[name].setChecked(True)
        saved = self._workspace_states.get(name)
        if saved is not None:
            self.restoreState(saved)
            return
        for dock in (self.outliner_dock, self.params_dock, self.log_dock):
            dock.setVisible(dock.objectName() in WORKSPACE_DOCKS[name])

    # -- command palette ----------------------------------------------------------------------
    def open_palette(self) -> None:
        self.palette.open()

    def palette_entries(self) -> list[Entry]:
        h = self.engine.get_history()
        playing = self.play_timer.isActive()
        e = [
            Entry("Pause" if playing else "Play", "Action", self.toggle_play, "Space"),
            Entry("Step one frame", "Action", lambda: self.step(1), "."),
            Entry("Reset to frame 0", "Action", self.reset, "Home"),
            Entry(f"Undo {h['undo'][-1]}" if h["undo"] else "Undo", "Action", self.undo, "Ctrl+Z", enabled=bool(h["undo"])),
            Entry(f"Redo {h['redo'][-1]}" if h["redo"] else "Redo", "Action", self.redo, "Ctrl+Shift+Z",
                  enabled=bool(h["redo"])),
            Entry(f"Turn auto-cook {'off' if self.auto_cook else 'on'}", "Action", self.autocook_btn.toggle),
            Entry(f"Cook to frame {self.end_frame}", "Action", lambda: self.cook_to(self.end_frame)),
            Entry("Cancel cook", "Action", self.cancel_cook, "Esc", enabled=self.cooking is not None),
            Entry("Frame everything", "View", self.frame_all, "F"),
            Entry("Previous frame", "Action", self.prev_frame, ","),
            Entry("Add marker at this frame", "Timeline", self.add_marker, "M"),
            Entry(f"Turn loop {'off' if self.loop_btn.isChecked() else 'on'}", "Timeline", self.loop_btn.toggle, "L"),
            Entry(f"{'Every-frame' if self.realtime_btn.isChecked() else 'Real-time'} playback", "Timeline",
                  self.realtime_btn.toggle),
        ]
        e += [Entry(f"Go to marker {m['name'] or m['frame']} (frame {m['frame']})", "Timeline",
                    lambda f=m["frame"]: self.go_to(f), hint=m.get("note", "")) for m in self.engine.scene.markers]
        e += [Entry(f"{label} view", "View", lambda k=key: self.set_view(k)) for key, _, label in VIEWS]
        for key, _, label in DISPLAY:
            on = self.display_buttons[key].isChecked()
            e.append(Entry(f"{'Hide' if on else 'Show'} {label.lower()}", "View",
                           lambda k=key, v=not on: self.set_display(k, v)))
        e += [Entry(f"{n} workspace", "Workspace", lambda n=n: self.set_workspace(n), enabled=n in WORKSPACE_DOCKS)
              for n in WORKSPACES]
        e += [Entry(f"Load preset: {p.label}", "Preset", lambda n=n: self.load_preset(n, spacing=self.preset_spacing),
                    hint=p.description) for n, p in PRESETS.items()]
        e += [Entry(f"Select {n}", "Object", lambda n=n: self.select(n)) for n in self.engine.scene.object_names()]
        return e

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

    def _update_play_interval(self) -> None:
        fps = self.engine.scene.settings.fps or 24.0
        self.play_timer.setInterval(round(1000 / fps) if self.realtime_btn.isChecked() else 0)

    def reset(self) -> None:
        self.stop()
        self.cancel_cook()
        self.frames.clear()
        self.slider.cached_to = 0
        self.slider.has_cache = False
        self.send("reset")

    def toggle_play(self) -> None:
        if self.play_timer.isActive():
            self.stop()
            return
        cur = self.slider.value()
        if not (self.slider.range_in <= cur < self.slider.range_out):
            self.slider.setValue(min(self.slider.range_in, self.last_cooked))
        self._update_play_interval()
        self._play_times: list[float] = []
        self.play_timer.start()
        self.play_btn.setText("❚❚  Pause")

    def stop(self) -> None:
        self.play_timer.stop()
        self.play_btn.setText("▶  Play")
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
        self._play_times = [t for t in getattr(self, "_play_times", []) if now - t < 1.0] + [now]
        self._show_rate()

    def _show_rate(self) -> None:
        fps = self.engine.scene.settings.fps
        times = getattr(self, "_play_times", [])
        if self.play_timer.isActive() and len(times) > 2:
            actual = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
            self.rate_label.setText(f"{fps:g} fps  ·  playing {actual:.1f}")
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
    def _on_done(self, name: str, result) -> None:
        self.pending = max(0, self.pending - 1)
        if name in ("new_scene", "load_scene", "create_object", "delete_object", "set_param", "set_tank",
                    "set_coupling", "set_settings", "undo", "redo"):
            self._refresh_scene()
            self._update_undo_buttons()
        if name in ("new_scene", "load_scene", "add_marker", "remove_marker", "undo", "redo"):
            self._refresh_markers()
            self._update_undo_buttons()
        if name in ("undo", "redo"):
            label = result.get("undone") or result.get("redone")
            if result.get("resimulate", True):
                self._scene_changed(self.slider.value())
            self.notice(f"{'Undid' if name == 'undo' else 'Redid'} {label}")
        if name == "step" and self.cooking is not None and not (result or {}).get("cancelled"):
            self._end_cook()

    def _on_failed(self, message: str) -> None:
        self.pending = max(0, self.pending - 1)
        self.stop()
        if self.cooking is not None:
            self._end_cook()
        self.status_left.setText(f"⚠ {message}")
        self._log("error", message, {})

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
        if self.cooking is not None:
            self.cook_bar.setValue(snap.frame)
            self.cook_label.setText(f"Cooking {snap.frame} / {self.cooking['target']}")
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
        if fluid:
            parts.append(f"{fluid['particles']:,} particles")
            if fluid["mean_density"] > 0:  # not computed until the first step
                parts.append(f"mean density {fluid['mean_density']:.0f} kg/m³")
        if snap.step_ms:
            parts.append(f"{snap.step_ms:.0f} ms / frame")
        self.status_left.setText("   ·   ".join(parts))
        self.status_right.setText(f"cached 0–{max(self.frames) if self.frames else 0}  ")
        if self.selected:
            self._fill_live(self.selected, snap)

    # -- outliner and parameters ------------------------------------------------------------
    def _refresh_scene(self) -> None:
        scene = self.engine.scene
        self.viewport.set_scene(scene)
        self.scene_label.setText(PRESETS[self.preset].label if self.preset in PRESETS else "untitled")
        self.outliner.clear()

        def group(title, colour, names, solver):
            g = QTreeWidgetItem([title])
            g.setForeground(0, QColor(TOKENS["text.faint"]))
            g.setFlags(Qt.ItemIsEnabled)
            self.outliner.addTopLevelItem(g)
            for n in names:
                it = QTreeWidgetItem([f"●  {n}"])
                it.setData(0, Qt.UserRole, n)
                it.setForeground(0, QColor(TOKENS["text"]))
                it.setToolTip(0, f"owned by the {solver} solver")
                g.addChild(it)
                lab = QLabel(solver)
                lab.setStyleSheet(f"color: {colour}; font-size: 11px; padding-right: 8px;")
                lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.outliner.setItemWidget(it, 0, None)
            g.setExpanded(True)

        group("RIGID BODIES", TOKENS["solver.rigid"], [b.name for b in scene.rigid_boxes], "rigid")
        group("FLUIDS", TOKENS["solver.fluid"], [f.name for f in scene.fluids], "fluid")
        if scene.tank:
            g = QTreeWidgetItem(["COLLIDERS"])
            g.setForeground(0, QColor(TOKENS["text.faint"]))
            g.setFlags(Qt.ItemIsEnabled)
            self.outliner.addTopLevelItem(g)
            t = QTreeWidgetItem(["▢  tank"])
            t.setFlags(Qt.ItemIsEnabled)
            t.setForeground(0, QColor(TOKENS["text.dim"]))
            g.addChild(t)
            g.setExpanded(True)
        self.slider.lanes = [(s, f"solver.{s}") for s, objs in (("rigid", scene.rigid_boxes), ("fluid", scene.fluids)) if objs]
        self.slider.fps = scene.settings.fps
        self.slider.update()
        self.coupling_list.clear()
        modes = {"lagged": "lagged", "one_way": "one-way", "strong": "strong"}
        for r in scene.coupling:
            self.coupling_list.addItem(f"{r['source']}  ⇄  {r['target']}    {modes.get(r['mode'], r['mode'])}")
        if self.selected and self.selected in scene.object_names():
            self._fill_params(self.selected)

    def _on_select(self) -> None:
        items = self.outliner.selectedItems()
        name = items[0].data(0, Qt.UserRole) if items else None
        if name:
            self.select(name)

    def select(self, name: str) -> None:
        self.selected = name
        self.viewport.selected = name
        self.viewport.update()
        self._fill_params(name)
        for i in range(self.outliner.topLevelItemCount()):
            g = self.outliner.topLevelItem(i)
            for k in range(g.childCount()):
                if g.child(k).data(0, Qt.UserRole) == name and not g.child(k).isSelected():
                    self.outliner.blockSignals(True)
                    g.child(k).setSelected(True)
                    self.outliner.blockSignals(False)

    def _clear_params(self) -> None:
        while self.params_layout.count():
            it = self.params_layout.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
            elif it.layout():
                _clear_layout(it.layout())

    def _fill_params(self, name: str) -> None:
        self._clear_params()
        obj = self.engine.get_object(name)
        head = QHBoxLayout()
        title = QLabel(name)
        title.setObjectName("title")
        head.addWidget(title)
        head.addStretch(1)
        solver = obj["solver"]
        head.addWidget(badge(obj["kind"].replace("_", " "), TOKENS[f"solver.{solver}"]))
        self.params_layout.addLayout(head)
        sub = QLabel(f"simulated by the {solver} solver")
        sub.setObjectName("faint")
        self.params_layout.addWidget(sub)

        sec = QLabel("PHYSICAL")
        sec.setObjectName("section")
        self.params_layout.addWidget(sec)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)
        kind = obj["kind"]
        for key, value in obj.items():
            if key in ("kind", "name", "solver"):
                continue
            spec = P.spec(kind, key) or P.ParamSpec(key, vector=isinstance(value, list))
            lab = QLabel(spec.label + (f"  ({spec.unit})" if spec.unit and spec.vector else ""))
            lab.setObjectName("dim")
            lab.setMinimumWidth(78)
            lab.setToolTip(spec.help)
            if spec.vector:
                # label on its own line so x, y and z each get a third of the panel
                row = QHBoxLayout()
                row.setSpacing(4)
                for axis, v in zip("xyz", value, strict=False):
                    row.addWidget(self._spin(name, key, v, spec, axis))
                form.addRow(lab)
                form.addRow(row)
            else:
                form.addRow(lab, self._spin(name, key, value, spec))
        self.params_layout.addLayout(form)

        live = QLabel("LIVE")
        live.setObjectName("section")
        self.params_layout.addWidget(live)
        self.live_label = QLabel("–")
        self.live_label.setObjectName("mono")
        self.live_label.setTextFormat(Qt.RichText)
        self.params_layout.addWidget(self.live_label)
        self.params_layout.addStretch(1)
        tip = QLabel("Drag a value to scrub it (Shift for fine). With auto-cook on, edits re-simulate up to the current frame.")
        tip.setObjectName("faint")
        tip.setWordWrap(True)
        self.params_layout.addWidget(tip)
        if self.viewport.snapshot is not None:
            self._fill_live(name, self.viewport.snapshot)

    def _spin(self, name, key, value, spec: P.ParamSpec, axis=None) -> QDoubleSpinBox:
        s = ScrubSpinBox()
        s.setDecimals(spec.decimals)
        s.setRange(max(spec.min, -1e6), min(spec.max, 1e6))
        s.setSingleStep(spec.step)
        s.setValue(float(value))
        limits = f"limits {P._fmt(spec.min)} to {P._fmt(spec.max)}"
        s.setToolTip(f"{spec.help}\nDrag to scrub (Shift = fine) · {limits} {spec.unit}".strip())
        s.setButtonSymbols(QDoubleSpinBox.NoButtons)
        s.setAlignment(Qt.AlignRight)
        s.setMinimumWidth(60)
        if axis:
            s.setPrefix(f"{axis}  ")
        elif spec.unit:
            s.setSuffix(f"  {spec.unit}")
        s.editingFinished.connect(lambda: self._edit(name, key, axis, s.value()))
        return s

    def _edit(self, name, key, axis, value) -> None:
        current = self.engine.get_object(name)[key]
        if axis:
            current = list(current)
            current["xyz".index(axis)] = value
            new = current
        else:
            new = value
        if new == self.engine.get_object(name)[key]:
            return
        target = self.slider.value()
        self.cancel_cook()
        self.stop()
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
        colour = {"UI": TOKENS["text.dim"], "agent": TOKENS["accent"], "error": TOKENS["state.error"]}.get(source)
        item.setForeground(QColor(colour or TOKENS["text.dim"]))
        self.log.addItem(item)
        self.log.scrollToBottom()

    def showEvent(self, e):
        super().showEvent(e)
        if not getattr(self, "_sized", False):
            self._sized = True
            # viewport first: side panels start narrow
            self.resizeDocks([self.outliner_dock, self.params_dock], [240, 340], Qt.Horizontal)

    def closeEvent(self, e):
        self.stop()
        self.thread.quit()
        self.thread.wait(5000)
        super().closeEvent(e)


def _clear_layout(layout) -> None:
    while layout.count():
        it = layout.takeAt(0)
        if it.widget():
            it.widget().deleteLater()
        elif it.layout():
            _clear_layout(it.layout())
