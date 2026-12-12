# SPDX-License-Identifier: GPL-3.0-or-later
"""The Character area: one character, two outputs.

The same area opens in the Poly and the Splat workspace, because the body (anatomy, shape, pose,
skin and fat sim) is shared. Only the output card of the workspace you are in is lit; the other one
stays readable, so you always see whether both outputs of a character are ready.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from .icons import pixmap
from .theme import TOKENS
from .widgets import icon_button
from .workspaces import PIPELINES


def _label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


class OutputCard(QFrame):
    """One output of a character (posed mesh or posed surfels): its state and what it feeds."""

    def __init__(self, pipeline: str):
        super().__init__()
        self.pipeline = pipeline
        p = PIPELINES[pipeline]
        self.setObjectName("outputCard")
        self.setProperty("pipeline", pipeline)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(2)
        head = QHBoxLayout()
        head.setSpacing(6)
        self.icon = QLabel()
        self.icon.setPixmap(pixmap(p["icon"], p["token"], 16))
        head.addWidget(self.icon)
        self.title = _label(p["output"], "cardTitle")
        head.addWidget(self.title)
        head.addStretch(1)
        self.state = _label("", "cardState")
        head.addWidget(self.state)
        lay.addLayout(head)
        self.detail = _label("", "faint", wrap=True)
        lay.addWidget(self.detail)
        self.uses = _label(f"For {p['uses']}", "faint", wrap=True)
        lay.addWidget(self.uses)
        self.set_state("none", "")
        self.set_lit(False)

    def set_state(self, state: str, detail: str) -> None:
        """state: "ready", "waiting" (needs work that has not landed) or "none" (no character)."""
        self.state_key = state
        text, colour = {"ready": ("READY", "state.cached"), "waiting": ("NOT YET", "state.warning"),
                        "none": ("", "text.faint")}[state]  # fmt: skip
        self.state.setText(text)
        self.state.setStyleSheet(f"color: {TOKENS[colour]}; font-size: {TOKENS['size.xs']}px; font-weight: 600;")
        self.state.setToolTip(detail)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))

    def set_lit(self, on: bool) -> None:
        """Lit: this is the output of the workspace you are in."""
        self.lit = on
        self.setProperty("lit", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)


class CharacterPanel(QWidget):
    """Pick a character, see both of its outputs, import one when the scene has none."""

    importRequested = Signal()
    characterPicked = Signal(str)
    finalOutputChanged = Signal(str, str)  # character, "mesh" or "surfels"

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.characters: list[dict] = []
        self.pipeline: str | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        # character picker and import
        row = QHBoxLayout()
        row.setSpacing(4)
        self.picker = QComboBox()
        self.picker.setToolTip("The character the Poly and Splat workspaces work on")
        self.picker.currentTextChanged.connect(self._picked)
        row.addWidget(self.picker, 1)
        self.import_btn = icon_button("import", "Import a character package  (Ctrl+I)", self.importRequested.emit)
        row.addWidget(self.import_btn)
        lay.addLayout(row)

        # empty state
        self.empty = QFrame()
        self.empty.setObjectName("emptyState")
        el = QVBoxLayout(self.empty)
        el.setContentsMargins(12, 16, 12, 16)
        el.setSpacing(6)
        ic = QLabel()
        ic.setPixmap(pixmap("outliner_ob_armature", "text.faint", 32))
        ic.setAlignment(Qt.AlignHCenter)
        el.addWidget(ic)
        t = _label("No character in this scene", "title")
        t.setAlignment(Qt.AlignHCenter)
        el.addWidget(t)
        msg = _label("Import a character package once. Its body feeds both the posed mesh and the "
                     "posed surfels.", "faint", wrap=True)
        msg.setToolTip("A package folder (its newest version is used), its root .usda, or a shot .usda that "
                       "animates it")
        msg.setAlignment(Qt.AlignHCenter)
        el.addWidget(msg)
        self.empty_btn = QToolButton()
        self.empty_btn.setObjectName("primary")
        self.empty_btn.setText("Import character…")
        self.empty_btn.setCursor(Qt.PointingHandCursor)
        self.empty_btn.clicked.connect(self.importRequested.emit)
        b = QHBoxLayout()
        b.addStretch(1)
        b.addWidget(self.empty_btn)
        b.addStretch(1)
        el.addLayout(b)
        lay.addWidget(self.empty)

        # the two outputs
        self.outputs_label = _label("OUTPUTS", "section")
        lay.addWidget(self.outputs_label)
        self.cards = {p: OutputCard(p) for p in PIPELINES}
        for c in self.cards.values():
            lay.addWidget(c)

        # the shared core
        self.core_label = _label("SHARED BODY", "section")
        self.core_label.setToolTip("The same in the Poly and the Splat workspace")
        lay.addWidget(self.core_label)
        self.core = QWidget()
        self.core_grid = QGridLayout(self.core)
        self.core_grid.setContentsMargins(0, 0, 0, 0)
        self.core_grid.setHorizontalSpacing(8)
        self.core_grid.setVerticalSpacing(3)
        self.core_grid.setColumnStretch(1, 1)
        lay.addWidget(self.core)

        # which output renders for finals (a core character's setting; a package body only has its mesh)
        self.final_label = _label("FINAL RENDER", "section")
        lay.addWidget(self.final_label)
        row = QHBoxLayout()
        row.setSpacing(0)
        self.final_buttons: dict[str, QToolButton] = {}
        for i, (key, p) in enumerate(PIPELINES.items()):
            b = QToolButton()
            b.setText(p["output"])
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setObjectName("seg")
            b.setProperty("seg", "first" if i == 0 else "last")
            b.setToolTip(f"Render this character as its {p['output'].lower()} for finals ({p['uses']})")
            out = "mesh" if key == "poly" else "surfels"
            b.clicked.connect(lambda _=False, o=out: self._final(o))
            row.addWidget(b, 1)
            self.final_buttons[out] = b
        self.final_row = QWidget()
        self.final_row.setLayout(row)
        lay.addWidget(self.final_row)
        self.final_note = _label("", "faint", wrap=True)
        lay.addWidget(self.final_note)
        lay.addStretch(1)
        self.set_characters([])

    # -- data ----------------------------------------------------------------------------------
    @property
    def current(self) -> dict | None:
        name = self.picker.currentText()
        return next((c for c in self.characters if c["name"] == name), None)

    def set_characters(self, characters: list[dict]) -> None:
        """characters: [{name, source, triangles?, frames?, version?, skinned?, surfels?}] in scene order."""
        self.characters = list(characters)
        keep = self.picker.currentText()
        self.picker.blockSignals(True)
        self.picker.clear()
        self.picker.addItems([c["name"] for c in self.characters])
        names = [c["name"] for c in self.characters]
        self.picker.setCurrentIndex(names.index(keep) if keep in names else 0 if names else -1)
        self.picker.blockSignals(False)
        has = bool(self.characters)
        self.picker.setEnabled(has)
        self.picker.setPlaceholderText("No character")
        self.empty.setVisible(not has)
        for w in (self.outputs_label, self.core_label, self.core, self.final_label, self.final_row,
                  self.final_note, *self.cards.values()):
            w.setVisible(has)
        self._show_current()

    def set_pipeline(self, pipeline: str | None) -> None:
        self.pipeline = pipeline
        for p, card in self.cards.items():
            card.set_lit(p == pipeline)

    def _picked(self, name: str) -> None:
        self._show_current()
        if name:
            self.characterPicked.emit(name)

    def _show_current(self) -> None:
        c = self.current
        if c is None:
            for card in self.cards.values():
                card.set_state("none", "")
            self._core_rows([])
            return
        out = c.get("output", "mesh")
        self.final_buttons[out].setChecked(True)
        core = bool(c.get("core"))
        self.final_buttons["surfels"].setEnabled(core)
        self.final_note.setText("" if core else "A character package imported as a body renders as its mesh.")
        self.final_note.setVisible(not core)
        tris, frames = c.get("triangles"), c.get("frames")
        if tris:
            detail = f"{tris:,} triangles" + (f", {frames} frames" if frames and frames > 1 else
                                              "" if c.get("core") else ", rest pose")
            self.cards["poly"].set_state("ready", detail)
        elif c.get("core"):
            self.cards["poly"].set_state("waiting", "The mesh from the skin sheet arrives with the polygon track (P1)")
        else:
            self.cards["poly"].set_state("ready", "Posed from the package at each frame")
        if c.get("surfels"):
            self.cards["splat"].set_state("ready", f"{c['surfels']:,} surfels")
        else:
            self.cards["splat"].set_state("waiting", "No surfels posed yet" if c.get("core") else
                                          "Arrives with the shared character core")
        src = c.get("source", "")
        name = Path(src).name or ("not published yet" if c.get("core") else "inline mesh")
        rows = [("Package", name, src)]
        if c.get("tier"):
            rows.append(("Tier", c["tier"].capitalize(), ""))
        if c.get("version"):
            rows.append(("Version", str(c["version"]), ""))
        rows.append(("Motion", "skinned through the shot" if c.get("skinned") else "rest pose", ""))
        self._core_rows(rows)

    def _final(self, output: str) -> None:
        c = self.current
        if c is not None and c.get("output", "mesh") != output:
            self.finalOutputChanged.emit(c["name"], output)

    def _core_rows(self, rows) -> None:
        while self.core_grid.count():
            w = self.core_grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for i, (k, v, tip) in enumerate(rows):
            lab = _label(k, "fieldLabel")
            lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.core_grid.addWidget(lab, i, 0)
            val = _label(v)
            val.setToolTip(tip or v)
            self.core_grid.addWidget(val, i, 1)
