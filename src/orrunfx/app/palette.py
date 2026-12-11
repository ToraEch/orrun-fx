# SPDX-License-Identifier: GPL-3.0-or-later
"""Ctrl+K command palette: one fuzzy search over actions, presets and objects."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from .theme import TOKENS


@dataclass
class Entry:
    title: str
    category: str  # Action, Preset, Object, Workspace, View
    run: Callable[[], None]
    shortcut: str = ""
    hint: str = ""
    enabled: bool = True


def fuzzy_score(query: str, text: str) -> float | None:
    """Score how well query matches text as an in-order subsequence (None = no match).

    Higher is better. Matches at word starts and runs of consecutive letters
    score more, and shorter texts win ties, the way editor palettes behave.
    """
    q, t = query.lower().strip(), text.lower()
    if not q:
        return 0.0
    score, ti, prev = 0.0, 0, -2
    for ch in q:
        if ch == " ":
            continue
        idx = t.find(ch, ti)
        if idx < 0:
            return None
        bonus = 1.0
        if idx == 0 or not t[idx - 1].isalnum():
            bonus += 2.0  # word start
        if idx == prev + 1:
            bonus += 1.5  # consecutive
        score += bonus - 0.01 * (idx - ti)  # small penalty for gaps
        prev, ti = idx, idx + 1
    if t.startswith(q):
        score += 3.0
    return score - 0.005 * len(t)


def rank(query: str, entries: list[Entry], limit: int = 12) -> list[Entry]:
    scored = []
    for i, e in enumerate(entries):
        s = fuzzy_score(query, f"{e.title} {e.category}")
        if s is not None:
            scored.append((-s, i, e))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [e for _, _, e in scored[:limit]]


class CommandPalette(QFrame):
    """Floating search box. Type, arrow keys to choose, Enter to run, Esc to close."""

    ran = Signal(str)

    def __init__(self, parent: QWidget, entries: Callable[[], list[Entry]]):
        super().__init__(parent)
        self.setObjectName("palettePopup")
        self.entries = entries
        self._shown: list[Entry] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        self.input = QLineEdit()
        self.input.setPlaceholderText("Search actions, presets and objects…")
        self.input.textChanged.connect(self.refresh)
        self.input.installEventFilter(self)
        lay.addWidget(self.input)
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.itemActivated.connect(lambda _: self.run_current())
        self.list.itemClicked.connect(lambda _: self.run_current())
        lay.addWidget(self.list)
        self.empty = QLabel("No matches")
        self.empty.setObjectName("faint")
        self.empty.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.empty)
        self.hide()

    def open(self) -> None:
        p = self.parentWidget()
        w = min(560, p.width() - 40)
        self.setGeometry((p.width() - w) // 2, 64, w, 380)
        self.input.clear()
        self.refresh("")
        self.show()
        self.raise_()
        self.input.setFocus()

    def refresh(self, text: str | None = None) -> None:
        text = self.input.text() if text is None else text
        self._shown = rank(text, self.entries())
        self.list.clear()
        for e in self._shown:
            item = QListWidgetItem()
            item.setToolTip(e.hint or e.title)
            item.setData(Qt.UserRole, e.category)
            self.list.addItem(item)
            row = QWidget()
            row.setAttribute(Qt.WA_TransparentForMouseEvents)
            h = QHBoxLayout(row)
            h.setContentsMargins(8, 0, 8, 0)
            title = QLabel(e.title)
            title.setStyleSheet(f"color: {TOKENS['text'] if e.enabled else TOKENS['text.faint']}; background: transparent;")
            h.addWidget(title, 1)
            for text, colour in ((e.shortcut, TOKENS["text.dim"]), (e.category, TOKENS["text.faint"])):
                if text:
                    lab = QLabel(text)
                    lab.setStyleSheet(f"color: {colour}; font-size: {TOKENS['size.xs']}px; background: transparent;")
                    h.addWidget(lab)
            item.setSizeHint(row.sizeHint().expandedTo(QSize(0, 30)))
            self.list.setItemWidget(item, row)
        self.empty.setVisible(not self._shown)
        if self._shown:
            self.list.setCurrentRow(0)

    def run_current(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self._shown) and self._shown[row].enabled:
            e = self._shown[row]
            self.hide()
            e.run()
            self.ran.emit(e.title)

    def eventFilter(self, obj, ev):
        if obj is self.input and ev.type() == ev.Type.KeyPress:
            k = ev.key()
            if k in (Qt.Key_Down, Qt.Key_Up):
                n = self.list.count()
                if n:
                    self.list.setCurrentRow((self.list.currentRow() + (1 if k == Qt.Key_Down else -1)) % n)
                return True
            if k in (Qt.Key_Return, Qt.Key_Enter):
                self.run_current()
                return True
            if k == Qt.Key_Escape:
                self.hide()
                return True
        return super().eventFilter(obj, ev)
