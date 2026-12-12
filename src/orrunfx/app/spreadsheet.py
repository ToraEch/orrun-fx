# SPDX-License-Identifier: GPL-3.0-or-later
"""The Spreadsheet: every attribute value of a node's geometry, as a table (Houdini's Geometry Spreadsheet,
Blender's Spreadsheet editor).

It shows the node selected in the node editor, or a pinned one. Tabs switch between points, vertices,
primitives and detail; the group field filters rows (a group name, numbers like 0-99:2, !name for the
rest). The table only formats the rows on screen, so millions of points scroll freely.

Agents read the same table with the ``get_geometry`` and ``describe_geometry`` commands.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.geometry import CLASS_LABELS, CLASSES, Geometry, GeometryError
from .icons import icon
from .theme import TOKENS


class GeometryModel(QAbstractTableModel):
    """One element class of a Geometry, filtered by a group. Cells are formatted when drawn."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.geo: Geometry | None = None
        self.cls = "point"
        self.rows_idx = np.zeros(0, dtype=np.int64)
        self.cols: list[tuple[str, str, int]] = []
        self.group_cols: list[str] = []

    def set_geometry(self, geo: Geometry | None, cls: str, group: str = "") -> str | None:
        """Show ``geo``; returns an error message when the group filter does not work."""
        self.beginResetModel()
        err = None
        self.geo, self.cls = geo, cls
        if geo is None:
            self.rows_idx, self.cols, self.group_cols = np.zeros(0, dtype=np.int64), [], []
        else:
            try:
                mask = geo.select(cls, group) if cls != "detail" else np.ones(1, dtype=bool)
            except GeometryError as e:
                err = str(e)
                mask = np.ones(geo.count(cls), dtype=bool)
            self.rows_idx = np.nonzero(mask)[0]
            self.cols = geo.column_names(cls)
            self.group_cols = sorted(geo.groups.get(cls, {}))
        self.endResetModel()
        return err

    def rowCount(self, parent=QModelIndex()):  # noqa: B008
        return 0 if parent.isValid() else len(self.rows_idx)

    def columnCount(self, parent=QModelIndex()):  # noqa: B008
        return 0 if parent.isValid() else len(self.cols) + len(self.group_cols)

    def cell(self, row: int, col: int) -> str:
        i = int(self.rows_idx[row])
        if col < len(self.cols):
            _, name, comp = self.cols[col]
            return self.geo.value_text(self.cls, name, i, comp)
        g = self.group_cols[col - len(self.cols)]
        return "●" if self.geo.groups[self.cls][g][i] else ""

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or self.geo is None:
            return None
        if role == Qt.DisplayRole:
            return self.cell(index.row(), index.column())
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter) if index.column() < len(self.cols) else int(Qt.AlignCenter)
        if role == Qt.ForegroundRole and index.column() >= len(self.cols):
            return QColor(TOKENS["accent"]) if "accent" in TOKENS else QColor("#4772b3")
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Vertical:
            return str(int(self.rows_idx[section])) if section < len(self.rows_idx) else None
        if section < len(self.cols):
            return self.cols[section][0]
        return f"group: {self.group_cols[section - len(self.cols)]}"


class Spreadsheet(QWidget):
    """Node picker label, element tabs, group filter and the table."""

    pinChanged = Signal(object)  # pinned node id or None

    def __init__(self, engine=None, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.engine = engine
        self.node: str | None = None  # the node shown
        self.pinned: str | None = None
        self.cls = "point"
        self.frame = 0  # the timeline frame: animated nodes are shown as they are on it
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.pin_btn = QToolButton()
        self.pin_btn.setCheckable(True)
        self.pin_btn.setIcon(icon("unpinned", "text"))
        self.pin_btn.setToolTip("Pin: keep showing this node when another is selected")
        self.pin_btn.toggled.connect(self._toggle_pin)
        bar.addWidget(self.pin_btn)
        self.node_label = QLabel("No node selected")
        self.node_label.setObjectName("title")
        bar.addWidget(self.node_label)
        bar.addSpacing(10)
        self.tabs: dict[str, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for cls in CLASSES:
            b = QToolButton()
            b.setText(CLASS_LABELS[cls])
            b.setCheckable(True)
            b.setObjectName("segment")
            b.setToolTip(f"Show {CLASS_LABELS[cls].lower()} and their attributes")
            b.clicked.connect(lambda _=False, c=cls: self.set_class(c))
            group.addButton(b)
            bar.addWidget(b)
            self.tabs[cls] = b
        self.tabs["point"].setChecked(True)
        bar.addSpacing(10)
        self.group_edit = QLineEdit()
        self.group_edit.setPlaceholderText("Group filter: name, 0-99:2, !name")
        self.group_edit.setClearButtonEnabled(True)
        self.group_edit.setMaximumWidth(240)
        self.group_edit.editingFinished.connect(self.refresh)
        bar.addWidget(self.group_edit)
        bar.addStretch(1)
        self.count_label = QLabel("")
        self.count_label.setObjectName("faint")
        bar.addWidget(self.count_label)
        lay.addLayout(bar)
        self.model = GeometryModel(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setWordWrap(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setDefaultSectionSize(84)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        f = QFont(self.table.font())
        f.setStyleHint(QFont.Monospace)
        f.setFamilies(["JetBrains Mono", "DejaVu Sans Mono", "Consolas", "monospace"])
        self.table.setFont(f)
        t = TOKENS
        self.table.setStyleSheet(
            f"QTableView {{ background: {t['bg.input']}; alternate-background-color: {t['bg.tool']}; "
            f"color: {t['text']}; gridline-color: {t['border']}; border: none; "
            f"selection-background-color: {t['accent.soft']}; selection-color: {t['text.hi']}; }}"
            f"QHeaderView::section {{ background: {t['bg.tab.active']}; color: {t['text.dim']}; border: none; "
            f"border-right: 1px solid {t['border']}; border-bottom: 1px solid {t['border']}; padding: 2px 6px; }}"
            f"QTableCornerButton::section {{ background: {t['bg.tab.active']}; border: none; }}"
            f"QHeaderView {{ background: {t['bg.tab.active']}; }}")
        lay.addWidget(self.table, 1)
        self.message = QLabel("")
        self.message.setObjectName("faint")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)

    # -- what is shown --------------------------------------------------------------------------
    def show_node(self, node_id: str | None) -> None:
        """The node selected in the node editor (ignored while another node is pinned)."""
        if self.pinned:
            return
        self.node = node_id
        self.refresh()

    def set_class(self, cls: str) -> None:
        self.cls = cls
        self.tabs[cls].setChecked(True)
        self.group_edit.setEnabled(cls != "detail")
        self.refresh()

    def set_group(self, text: str) -> None:
        self.group_edit.setText(text)
        self.refresh()

    def _toggle_pin(self, on: bool) -> None:
        self.pinned = self.node if on and self.node else None
        if on and not self.node:
            self.pin_btn.setChecked(False)
        self.pin_btn.setIcon(icon("pinned" if self.pinned else "unpinned", "text"))
        self.pinChanged.emit(self.pinned)
        if self.node:
            self.node_label.setText(self.node + ("  (pinned)" if self.pinned else ""))

    def refresh(self) -> None:
        """Re-read the node's geometry (after any scene change)."""
        node = self.node
        if self.engine is None or not node or node not in self.engine.scene.graph["nodes"]:
            if self.pinned and node and self.engine is not None and node not in self.engine.scene.graph["nodes"]:
                self.pin_btn.setChecked(False)
            self.node = None if (node and self.engine and node not in self.engine.scene.graph["nodes"]) else node
            self.node_label.setText("No node selected")
            self.count_label.setText("")
            self.model.set_geometry(None, self.cls)
            self.message.setText("Select a node in the node editor to see its points, primitives and attributes.")
            return
        from ..core.commands import CommandError

        try:
            geo = self.engine.geometry(node, frame=float(self.frame))
        except CommandError as e:
            self.model.set_geometry(None, self.cls)
            self.node_label.setText(node)
            self.count_label.setText("")
            self.message.setText(str(e))
            return
        err = self.model.set_geometry(geo, self.cls, self.group_edit.text().strip())
        self.node_label.setText(node + ("  (pinned)" if self.pinned else ""))
        c = geo.counts()
        shown = len(self.model.rows_idx)
        total = c[self.cls]
        self.count_label.setText("   ".join(f"{CLASS_LABELS[k]} {c[k]:,}" for k in ("point", "vertex", "prim"))
                                 + (f"   ·   showing {shown:,} of {total:,}" if shown != total else ""))
        for k, b in self.tabs.items():
            b.setText(f"{CLASS_LABELS[k]}" if k == "detail" else f"{CLASS_LABELS[k]} {c[k]:,}")
        self.message.setText(err or "")
