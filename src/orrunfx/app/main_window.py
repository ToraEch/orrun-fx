# SPDX-License-Identifier: GPL-3.0-or-later
"""The orrun-fx main window: outliner, viewport, parameters, agent log, timeline.

Every edit goes through the command API on the worker thread; the window
only draws snapshots and sends commands.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QSlider,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.commands import Engine
from .theme import TOKENS, stylesheet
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

VEC_PARAMS = {"position", "half_extents", "velocity", "lo", "hi"}
LABELS = {
    "position": "Position", "half_extents": "Half size", "velocity": "Velocity", "density": "Density",
    "lo": "Min corner", "hi": "Max corner", "spacing": "Particle spacing", "viscosity": "Viscosity",
}  # fmt: skip
UNITS = {"position": "m", "half_extents": "m", "velocity": "m/s", "density": "kg/m³", "lo": "m", "hi": "m",
         "spacing": "m", "viscosity": ""}  # fmt: skip


def badge(text: str, colour: str) -> QLabel:
    b = QLabel(text)
    b.setObjectName("badge")
    c = QColor(colour)
    b.setStyleSheet(f"background: rgba({c.red()},{c.green()},{c.blue()},40); color: {colour};")
    return b


class CacheSlider(QSlider):
    """Timeline slider that paints the cached frame range under the handle."""

    def __init__(self):
        super().__init__(Qt.Horizontal)
        self.cached_to = 0
        self.setStyleSheet(
            f"QSlider::groove:horizontal {{ height: 6px; background: {TOKENS['bg.input']}; border-radius: 3px; }}"
            f"QSlider::handle:horizontal {{ width: 3px; margin: -7px 0; background: {TOKENS['accent']}; border-radius: 1px; }}"
        )

    def paintEvent(self, e):
        if self.maximum() > 0 and self.cached_to > 0:
            p = QPainter(self)
            frac = min(1.0, self.cached_to / self.maximum())
            r = QRectF(0, self.height() / 2 - 3, (self.width() - 3) * frac + 1.5, 6)
            c = QColor(TOKENS["state.cached"])
            c.setAlpha(110)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(r, 3, 3)
            p.end()
        super().paintEvent(e)


class MainWindow(QMainWindow):
    command = Signal(str, dict)  # to the worker thread

    def __init__(self, engine: Engine | None = None, end_frame: int = 240):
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
        frame = QFrame()
        frame.setObjectName("viewportFrame")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(1, 1, 1, 1)
        fl.addWidget(self.viewport)
        lay.addWidget(frame, 1)
        lay.addWidget(self.timeline)
        self.setCentralWidget(central)
        self._build_status()
        self._build_actions()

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
        h.addWidget(logo)
        h.addSpacing(16)
        h.addWidget(self.scene_label)
        h.addStretch(1)
        palette = QFrame()
        palette.setObjectName("palette")
        palette.setFixedWidth(380)
        pl = QHBoxLayout(palette)
        pl.setContentsMargins(10, 5, 8, 5)
        hint = QLabel("Search commands and nodes…")
        hint.setObjectName("faint")
        key = QLabel("Ctrl K")
        key.setObjectName("faint")
        pl.addWidget(hint)
        pl.addStretch(1)
        pl.addWidget(key)
        h.addWidget(palette)
        h.addStretch(1)
        self.device_badge = badge("CPU", TOKENS["text.dim"])
        self.repeat_badge = badge("REPEATABLE", TOKENS["state.cached"])
        self.repeat_badge.setToolTip("Re-runs give bit-identical results")
        h.addWidget(self.repeat_badge)
        h.addSpacing(6)
        h.addWidget(self.device_badge)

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
        t = QHBoxLayout(self.timeline)
        t.setContentsMargins(12, 8, 14, 8)
        t.setSpacing(6)

        def button(text, tip, slot, name="ghost"):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setObjectName(name)
            b.clicked.connect(slot)
            t.addWidget(b)
            return b

        button("⏮", "Reset to frame 0  (Home)", self.reset)
        self.play_btn = button("▶  Play", "Play / pause  (Space)", self.toggle_play, "primary")
        self.play_btn.setMinimumWidth(92)
        button("⏭", "Step one frame  (.)", lambda: self.step(1))
        t.addSpacing(10)
        self.frame_label = QLabel("F 000")
        self.frame_label.setObjectName("frame")
        self.frame_label.setMinimumWidth(70)
        t.addWidget(self.frame_label)
        self.slider = CacheSlider()
        self.slider.setRange(0, self.end_frame)
        self.slider.valueChanged.connect(self._scrub)
        t.addWidget(self.slider, 1)
        self.time_label = QLabel("0.00 s")
        self.time_label.setObjectName("mono")
        self.time_label.setMinimumWidth(64)
        self.time_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        t.addWidget(self.time_label)
        end = QLabel(f"/ {self.end_frame}  ·  24 fps")
        end.setObjectName("faint")
        t.addWidget(end)

    def _build_status(self):
        sb = self.statusBar()
        self.status_left = QLabel("Ready")
        self.status_right = QLabel("")
        sb.addWidget(self.status_left, 1)
        sb.addPermanentWidget(self.status_right)

    def _build_actions(self):
        for keys, slot in ((" ", self.toggle_play), (".", lambda: self.step(1)), ("Home", self.reset)):
            a = QAction(self)
            a.setShortcut(QKeySequence(keys) if keys != " " else QKeySequence(Qt.Key_Space))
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
        self.send("new_scene", preset=preset, **options)
        self.send("build")

    def step(self, frames: int = 1) -> None:
        if self.engine.sim is not None and self.engine.sim.frame >= self.end_frame:
            self.stop()
            return
        self.send("step", frames=frames)

    def reset(self) -> None:
        self.stop()
        self.frames.clear()
        self.slider.cached_to = 0
        self.send("reset")

    def toggle_play(self) -> None:
        if self.play_timer.isActive():
            self.stop()
        else:
            self.play_timer.start()
            self.play_btn.setText("❚❚  Pause")

    def stop(self) -> None:
        self.play_timer.stop()
        self.play_btn.setText("▶  Play")

    def _tick(self):
        if not self.busy:
            self.step(1)

    # -- worker results -----------------------------------------------------------------------
    def _on_done(self, name: str, result) -> None:
        self.pending = max(0, self.pending - 1)
        if name in ("new_scene", "load_scene", "create_object", "delete_object", "set_param", "set_tank"):
            self._refresh_scene()

    def _on_failed(self, message: str) -> None:
        self.pending = max(0, self.pending - 1)
        self.stop()
        self.status_left.setText(f"⚠ {message}")
        self._log("error", message, {})

    def _on_frame(self, snap: Snapshot) -> None:
        self.frames[snap.frame] = snap
        self.slider.cached_to = max(self.frames)
        self.slider.blockSignals(True)
        self.slider.setValue(snap.frame)
        self.slider.blockSignals(False)
        self.slider.update()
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
        parts = [f"{len(self.engine.scene.rigid_boxes)} rigid bodies"]
        if fluid:
            parts.append(f"{fluid['particles']:,} particles")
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
        self.scene_label.setText("fluid_tank_gate.json" if scene.fluids else "untitled")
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
        self.coupling_list.clear()
        modes = {"lagged": "two-way (lagged)", "one_way": "one-way", "strong": "two-way (strong)"}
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
        for key, value in obj.items():
            if key in ("kind", "name", "solver"):
                continue
            lab = QLabel(LABELS.get(key, key))
            lab.setObjectName("dim")
            lab.setMinimumWidth(78)
            if key in VEC_PARAMS:
                row = QHBoxLayout()
                row.setSpacing(4)
                for axis, v in zip("xyz", value, strict=False):
                    row.addWidget(self._spin(name, key, v, axis))
                form.addRow(lab, row)
            else:
                form.addRow(lab, self._spin(name, key, value))
        self.params_layout.addLayout(form)

        live = QLabel("LIVE")
        live.setObjectName("section")
        self.params_layout.addWidget(live)
        self.live_label = QLabel("–")
        self.live_label.setObjectName("mono")
        self.live_label.setTextFormat(Qt.RichText)
        self.params_layout.addWidget(self.live_label)
        self.params_layout.addStretch(1)
        tip = QLabel("Drag a value to scrub it. Changes rebuild the sim from frame 0.")
        tip.setObjectName("faint")
        tip.setWordWrap(True)
        self.params_layout.addWidget(tip)
        if self.viewport.snapshot is not None:
            self._fill_live(name, self.viewport.snapshot)

    def _spin(self, name, key, value, axis=None) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setDecimals(3)
        s.setRange(-1e6, 1e6)
        s.setSingleStep(0.01 if key not in ("density",) else 10)
        s.setValue(float(value))
        s.setButtonSymbols(QDoubleSpinBox.NoButtons)
        s.setAlignment(Qt.AlignRight)
        s.setMinimumWidth(60)
        if axis:
            s.setPrefix(f"{axis}  ")
        elif UNITS.get(key):
            s.setSuffix(f"  {UNITS[key]}")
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
        self.frames.clear()
        self.send("set_param", name=name, param=key, value=new)
        self.send("build")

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
