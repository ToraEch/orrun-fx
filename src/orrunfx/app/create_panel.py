# SPDX-License-Identifier: GPL-3.0-or-later
"""The Create area of the Character workspace: shape a character's body and face, pick its tier,
make background batches.

The panel only shows data and emits intent; the window turns intent into engine commands
(``set_character_sliders``, ``apply_character_preset``, ``set_character_outputs``,
``create_character_batch``, ``reroll_character``, ``promote_character``), so an agent can do over MCP
exactly what a person does here. Sliders are in population sigmas (0 = average, -3..3); while one is
dragged the panel emits live edits (no undo step), and one final edit on release.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .icons import pixmap
from .widgets import PropPanel

STEPS = 100  # slider ticks per sigma
TIER_LABELS = {"hero": "Hero", "background": "Background", "crowd": "Crowd", "far": "Far"}


def _label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


def _button(text: str, slot, primary: bool = False, tip: str = "") -> QToolButton:
    b = QToolButton()
    b.setText(text)
    b.setCursor(Qt.PointingHandCursor)
    if primary:
        b.setObjectName("primary")
    if tip:
        b.setToolTip(tip)
    b.clicked.connect(slot)
    return b


class SliderRow:
    """One shape slider: label, track, and the reading in centimetres."""

    def __init__(self, panel: CreatePanel, grid: QGridLayout, row: int, spec: dict):
        self.panel = panel
        self.spec = spec
        self.id = spec["id"]
        self.label = _label(spec["label"], "fieldLabel")
        self.label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setObjectName("shape")
        self.slider.setRange(round(spec.get("min", -3.0) * STEPS), round(spec.get("max", 3.0) * STEPS))
        self.slider.setValue(round(spec.get("value", 0.0) * STEPS))
        self.slider.setToolTip(f"{spec['label']}: 0 is average, each step of 1 is one standard deviation of "
                               "the population. Double-click to reset")  # fmt: skip
        self.slider.setAccessibleName(spec["label"])
        self.reading = _label("", "mono")
        self.reading.setMinimumWidth(64)
        self.reading.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        grid.addWidget(self.label, row, 0)
        grid.addWidget(self.slider, row, 1)
        grid.addWidget(self.reading, row, 2)
        self.slider.valueChanged.connect(self._moved)
        self.slider.sliderReleased.connect(self._released)
        self.slider.mouseDoubleClickEvent = lambda _e: self.reset()
        self._show()

    @property
    def value(self) -> float:
        return self.slider.value() / STEPS

    def _show(self) -> None:
        s = self.spec
        cm = s.get("cm")
        if cm is not None:
            cm = cm + (self.value - s.get("value", 0.0)) * s.get("cm_per_unit", 0.0)
            self.reading.setText(f"{cm:.1f} cm")
        else:
            self.reading.setText(f"{self.value:+.2f} σ")

    def _moved(self, _v: int) -> None:
        self._show()
        if self.panel.updating:
            return
        if self.slider.isSliderDown():
            self.panel.slidersEdited.emit(self.panel.name, {self.id: self.value}, False)
        else:  # keyboard, wheel or a click on the track: one final edit
            self.panel.slidersEdited.emit(self.panel.name, {self.id: self.value}, True)

    def _released(self) -> None:
        self.panel.slidersEdited.emit(self.panel.name, {self.id: self.value}, True)

    def reset(self) -> None:
        self.slider.setValue(round(self.spec.get("default", 0.0) * STEPS))


class CreatePanel(QWidget):
    """Body, Face, Tier and Batch pages for the character picked in the Character area."""

    newRequested = Signal()
    slidersEdited = Signal(str, dict, bool)  # character, {slider id: sigmas}, final
    presetApplied = Signal(str, str, float)  # character, preset id, amount
    tierPicked = Signal(str, str)  # character, tier
    batchRequested = Signal(dict)  # create_character_batch arguments
    rerollRequested = Signal(str)
    promoteRequested = Signal(str)
    publishRequested = Signal(str)

    PAGES = ("Body", "Face", "Tier", "Batch")

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.name: str | None = None
        self.data: dict = {}
        self.presets: list[dict] = []
        self.tiers: dict = {}
        self.updating = False
        self.rows: dict[str, SliderRow] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        for p in self.PAGES:
            self.tabs.addTab(p)
        self.tabs.currentChanged.connect(self._page)
        lay.addWidget(self.tabs)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        lay.addWidget(self.scroll, 1)
        self.pages: dict[str, QWidget] = {}
        holder = QWidget()
        holder.setObjectName("panel")
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(8, 8, 8, 8)
        hl.setSpacing(8)

        # empty state: no core character to shape
        self.empty = QFrame()
        self.empty.setObjectName("emptyState")
        el = QVBoxLayout(self.empty)
        el.setContentsMargins(12, 16, 12, 16)
        el.setSpacing(6)
        ic = QLabel()
        ic.setPixmap(pixmap("outliner_ob_armature", "text.faint", 32))
        ic.setAlignment(Qt.AlignHCenter)
        el.addWidget(ic)
        t = _label("Make a character", "title")
        t.setAlignment(Qt.AlignHCenter)
        el.addWidget(t)
        self.empty_text = _label("Start from the base body, shape it here, and both the Poly and Splat outputs "
                                 "follow. A character package imported as a body cannot be reshaped.",
                                 "faint", wrap=True)  # fmt: skip
        self.empty_text.setAlignment(Qt.AlignHCenter)
        el.addWidget(self.empty_text)
        row = QHBoxLayout()
        row.addStretch(1)
        self.new_btn = _button("New character…   Ctrl Shift N", self.newRequested.emit, primary=True)
        row.addWidget(self.new_btn)
        row.addStretch(1)
        el.addLayout(row)
        hl.addWidget(self.empty)

        for p in ("Body", "Face"):
            self.pages[p] = self._shape_page(p.lower())
            hl.addWidget(self.pages[p])
        self.pages["Tier"] = self._tier_page()
        hl.addWidget(self.pages["Tier"])
        self.pages["Batch"] = self._batch_page()
        hl.addWidget(self.pages["Batch"])
        hl.addStretch(1)
        self.scroll.setWidget(holder)
        self.set_character(None, {}, [], {})

    # -- pages ------------------------------------------------------------------------------
    def _shape_page(self, panel: str) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        presets = PropPanel("Presets")
        row = QHBoxLayout()
        row.setSpacing(4)
        combo = QComboBox()
        combo.setToolTip("Start points for this panel's sliders")
        row.addWidget(combo, 1)
        amount = QSpinBox()
        amount.setRange(0, 100)
        amount.setValue(100)
        amount.setSuffix(" %")
        amount.setToolTip("How much of the preset to blend in")
        row.addWidget(amount)
        apply = _button("Apply", lambda: self._apply_preset(panel))
        row.addWidget(apply)
        presets.body_layout.addLayout(row)
        v.addWidget(presets)
        sliders = PropPanel("Shape" if panel == "body" else "Face shape")
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        sliders.body_layout.addLayout(grid)
        v.addWidget(sliders)
        page.combo, page.amount, page.grid = combo, amount, grid
        return page

    def _tier_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        box = PropPanel("Tier")
        row = QHBoxLayout()
        row.setSpacing(0)
        self.tier_buttons: dict[str, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for i, tier in enumerate(("hero", "background")):
            b = QToolButton()
            b.setText(TIER_LABELS[tier])
            b.setCheckable(True)
            b.setObjectName("seg")
            b.setProperty("seg", "first" if i == 0 else "last")
            b.clicked.connect(lambda _=False, t=tier: self._tier(t))
            group.addButton(b)
            row.addWidget(b, 1)
            self.tier_buttons[tier] = b
        box.body_layout.addLayout(row)
        self.tier_note = _label("", "faint", wrap=True)
        box.body_layout.addWidget(self.tier_note)
        v.addWidget(box)
        table = PropPanel("What each tier gives")
        self.tier_grid = QGridLayout()
        self.tier_grid.setHorizontalSpacing(10)
        self.tier_grid.setVerticalSpacing(3)
        table.body_layout.addLayout(self.tier_grid)
        v.addWidget(table)
        pub = QHBoxLayout()
        self.promote_btn = _button("Promote to hero", lambda: self.name and self.promoteRequested.emit(self.name),
                                   tip="Give this character the hero tier and publish it at hero settings")
        self.publish_btn = _button("Publish", lambda: self.name and self.publishRequested.emit(self.name),
                                   primary=True, tip="Write the character package at its tier's settings")
        pub.addWidget(self.promote_btn)
        pub.addStretch(1)
        pub.addWidget(self.publish_btn)
        v.addLayout(pub)
        return page

    def _batch_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)
        box = PropPanel("Make background characters")
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(4)
        g.setColumnStretch(1, 1)

        def field(r, text, w):
            lab = _label(text, "fieldLabel")
            lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            g.addWidget(lab, r, 0)
            g.addWidget(w, r, 1, 1, 3)

        self.batch_count = QSpinBox()
        self.batch_count.setRange(1, 500)
        self.batch_count.setValue(12)
        field(0, "How many", self.batch_count)
        self.batch_seed = QSpinBox()
        self.batch_seed.setRange(0, 1_000_000)
        field(1, "Seed", self.batch_seed)
        self.batch_prefix = QLineEdit("bg")
        self.batch_prefix.setToolTip("Names are this prefix plus a number")
        field(2, "Name prefix", self.batch_prefix)
        self.batch_ranges: dict[str, tuple[QDoubleSpinBox, QDoubleSpinBox]] = {}
        for r, (sid, label, lo, hi) in enumerate((("height", "Height", -1.5, 1.5), ("waist", "Waist", -1.0, 1.5),
                                                  ("shoulder_width", "Shoulders", -1.0, 1.0)), start=3):  # fmt: skip
            a, b = QDoubleSpinBox(), QDoubleSpinBox()
            for s, val in ((a, lo), (b, hi)):
                s.setRange(-3.0, 3.0)
                s.setDecimals(2)
                s.setSingleStep(0.1)
                s.setValue(val)
                s.setSuffix(" σ")
                s.setToolTip("Range in standard deviations of the population; 0 is average")
            lab = _label(label, "fieldLabel")
            lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            g.addWidget(lab, r, 0)
            g.addWidget(a, r, 1)
            g.addWidget(_label("to", "faint"), r, 2)
            g.addWidget(b, r, 3)
            self.batch_ranges[sid] = (a, b)
        box.body_layout.addLayout(g)
        self.batch_btn = _button("Make batch", self._batch, primary=True,
                                 tip="Background characters with shapes drawn from these ranges; one undo step")
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.batch_btn)
        box.body_layout.addLayout(row)
        v.addWidget(box)
        sheet = PropPanel("Contact sheet")
        self.batch_list = QListWidget()
        self.batch_list.setMinimumHeight(140)
        self.batch_list.setToolTip("The last batch. Pick one to reroll it or promote it to hero")
        sheet.body_layout.addWidget(self.batch_list)
        act = QHBoxLayout()
        self.reroll_btn = _button("Reroll", lambda: self._on_member(self.rerollRequested),
                                  tip="Replace the picked character with a new draw from the same ranges")
        self.member_promote_btn = _button("Promote to hero", lambda: self._on_member(self.promoteRequested))
        act.addWidget(self.reroll_btn)
        act.addWidget(self.member_promote_btn)
        act.addStretch(1)
        sheet.body_layout.addLayout(act)
        v.addWidget(sheet)
        return page

    # -- data ------------------------------------------------------------------------------
    def set_character(self, name: str | None, data: dict, presets: list[dict], tiers: dict) -> None:
        """data: character_sliders(name); presets: character_presets()["presets"]; tiers: character_tiers(name).
        name None: no core character picked (the empty state shows)."""
        self.updating = True
        try:
            self.name, self.data, self.presets, self.tiers = name, data or {}, presets or [], tiers or {}
            for panel in ("body", "face"):
                page = self.pages[panel.capitalize()]
                grid = page.grid
                while grid.count():
                    w = grid.takeAt(0).widget()
                    if w is not None:
                        w.deleteLater()
                specs = [s for s in self.data.get("sliders", []) if s.get("panel") == panel]
                for i, spec in enumerate(specs):
                    self.rows[spec["id"]] = SliderRow(self, grid, i, spec)
                page.combo.clear()
                for p in self.presets:
                    if p.get("panel", panel) == panel:
                        page.combo.addItem(p.get("label", p["id"]), p["id"])
            self.rows = {k: r for k, r in self.rows.items() if k in {s["id"] for s in self.data.get("sliders", [])}}
            tier = self.data.get("tier") or self.tiers.get("character", {}).get("tier", "hero")
            for t, b in self.tier_buttons.items():
                b.setChecked(t == tier)
            self._fill_tiers(tier)
        finally:
            self.updating = False
        self._page(self.tabs.currentIndex())

    def update_values(self, values: dict[str, float]) -> None:
        """Move sliders to new values (after a preset, reroll or undo) without emitting edits."""
        self.updating = True
        try:
            for sid, v in values.items():
                if sid in self.rows and not self.rows[sid].slider.isSliderDown():
                    self.rows[sid].slider.setValue(round(v * STEPS))
        finally:
            self.updating = False

    def set_batch(self, summaries: list[dict]) -> None:
        self.batch_list.clear()
        for s in summaries:
            h = s.get("height_cm")
            it = QListWidgetItem(f"{s['name']}    {h:.0f} cm    seed {s.get('seed', '')}" if h else s["name"])
            it.setData(Qt.UserRole, s["name"])
            self.batch_list.addItem(it)

    def _fill_tiers(self, current: str) -> None:
        g = self.tier_grid
        while g.count():
            w = g.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        head = ("", "Mesh LOD", "Surfels", "Binding", "Skin sim")
        for c, h in enumerate(head):
            g.addWidget(_label(h, "section"), 0, c)
        rows = [t for t in self.tiers.get("tiers", []) if t.get("tier") in TIER_LABELS]
        for r, t in enumerate(rows, start=1):
            name = _label(t.get("label") or TIER_LABELS[t["tier"]], "title" if t["tier"] == current else "dim")
            name.setToolTip(t.get("note", ""))
            g.addWidget(name, r, 0)
            surfels = t.get("surfels")
            for c, val in enumerate((t.get("mesh_lod"), f"{surfels:,}" if isinstance(surfels, int) else surfels,
                                     t.get("binding"), t.get("sim")), start=1):  # fmt: skip
                g.addWidget(_label("" if val is None else str(val), "" if t["tier"] == current else "faint"), r, c)
        note = next((t.get("note", "") for t in rows if t.get("tier") == current), "")
        self.tier_note.setText(note)
        self.tier_note.setVisible(bool(note))
        self.promote_btn.setVisible(current != "hero")

    # -- intent -------------------------------------------------------------------------------
    def _page(self, index: int) -> None:
        has = self.name is not None
        self.empty.setVisible(not has)
        page = self.PAGES[max(0, index)]
        for p, w in self.pages.items():
            w.setVisible((has or p == "Batch") and p == page)
        if not has and page != "Batch":
            self.empty.show()
        elif page == "Batch":
            self.empty.setVisible(False)

    def show_page(self, page: str) -> None:
        self.tabs.setCurrentIndex(self.PAGES.index(page))

    def _apply_preset(self, panel: str) -> None:
        page = self.pages[panel.capitalize()]
        pid = page.combo.currentData()
        if self.name and pid:
            self.presetApplied.emit(self.name, pid, page.amount.value() / 100.0)

    def _tier(self, tier: str) -> None:
        if self.name:
            self.tierPicked.emit(self.name, tier)

    def _batch(self) -> None:
        ranges = {sid: [round(a.value(), 2), round(b.value(), 2)] for sid, (a, b) in self.batch_ranges.items()}
        for r in ranges.values():
            r.sort()
        self.batchRequested.emit({"count": self.batch_count.value(), "seed": self.batch_seed.value(),
                                  "prefix": self.batch_prefix.text().strip() or "bg", "ranges": ranges,
                                  "tier": "background"})  # fmt: skip

    def _on_member(self, signal) -> None:
        it = self.batch_list.currentItem()
        if it is not None:
            signal.emit(it.data(Qt.UserRole))


class NewCharacterDialog(QDialog):
    """New Character: a name, hero or background, where the shape starts, and the final output."""

    STARTS = (("base", "Base body", "The average body: shape it with the sliders"),
              ("random", "Random", "A random body from the population; the seed repeats it"),
              ("preset", "Preset", "Start from a saved body preset"))  # fmt: skip

    def __init__(self, parent, name: str, presets: list[dict], taken: set[str]):
        super().__init__(parent)
        self.setWindowTitle("New Character")
        self.setObjectName("panel")
        self.taken = taken
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(10)
        v.addWidget(_label("New character", "title"))
        v.addWidget(_label("One body feeds both outputs: the posed mesh (Poly) and the posed surfels (Splat).",
                           "faint", wrap=True))
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(6)
        g.setColumnStretch(1, 1)

        def field(r, text, w):
            lab = _label(text, "fieldLabel")
            lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            g.addWidget(lab, r, 0)
            g.addWidget(w, r, 1)

        self.name_edit = QLineEdit(name)
        field(0, "Name", self.name_edit)
        self.tier = self._segments((("hero", "Hero"), ("background", "Background")), "hero")
        field(1, "Tier", self.tier.box)
        self.start = self._segments(tuple((k, lab) for k, lab, _ in self.STARTS), "base")
        field(2, "Start from", self.start.box)
        self.preset = QComboBox()
        for p in presets:
            if p.get("panel", "body") == "body":
                self.preset.addItem(p.get("label", p["id"]), p["id"])
        field(3, "Preset", self.preset)
        self.seed = QSpinBox()
        self.seed.setRange(0, 1_000_000)
        self.seed.setValue(1)
        field(4, "Seed", self.seed)
        self.output = self._segments((("mesh", "Posed mesh"), ("surfels", "Posed surfels")), "mesh")
        field(5, "Final render", self.output.box)
        v.addLayout(g)
        self.error = _label("", "faint")
        v.addWidget(self.error)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(_button("Cancel", self.reject))
        self.ok = _button("Create", self._accept, primary=True)
        row.addWidget(self.ok)
        v.addLayout(row)
        self.name_edit.textChanged.connect(self._check)
        for b in self.start.buttons.values():
            b.toggled.connect(self._check)
        self._check()
        self.setMinimumWidth(420)

    def _segments(self, items, current):
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        group = QButtonGroup(box)
        buttons = {}
        for i, (key, text) in enumerate(items):
            b = QToolButton()
            b.setText(text)
            b.setCheckable(True)
            b.setChecked(key == current)
            b.setObjectName("seg")
            b.setProperty("seg", "first" if i == 0 else "last" if i == len(items) - 1 else "mid")
            group.addButton(b)
            h.addWidget(b, 1)
            buttons[key] = b
        box.buttons = buttons
        seg = type("Seg", (), {})()
        seg.box, seg.buttons = box, buttons
        seg.value = lambda: next(k for k, b in buttons.items() if b.isChecked())
        return seg

    def _check(self, *_):
        start = self.start.value()
        self.preset.setEnabled(start == "preset")
        self.seed.setEnabled(start == "random")
        name = self.name_edit.text().strip()
        problem = ("Give it a name" if not name else "That name is taken" if name in self.taken else
                   "No body presets yet" if start == "preset" and not self.preset.count() else "")  # fmt: skip
        self.error.setText(problem)
        self.ok.setEnabled(not problem)

    def _accept(self):
        if self.ok.isEnabled():
            self.accept()

    def values(self) -> tuple[str, dict]:
        start = self.start.value()
        opts = {"tier": self.tier.value(), "output": self.output.value()}
        if start == "random":
            opts["seed"] = self.seed.value()
        if start == "preset" and self.preset.currentData():
            opts["preset"] = self.preset.currentData()
        return self.name_edit.text().strip(), opts
