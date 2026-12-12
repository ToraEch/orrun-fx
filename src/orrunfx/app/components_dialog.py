# SPDX-License-Identifier: GPL-3.0-or-later
"""The setup window: every outside tool and model, its licence, and a progress bar for each download.

Opens on first run when a required component is missing, from Help > Components, and on its own as
``orrunfx.exe --components`` (the installer's last page offers that). Downloads run on a worker thread,
three at a time; each row shows percent, speed and time left, and the footer shows the total. Closing
or Stop keeps partial files, so the next try resumes. See docs/COMPONENTS.md.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..components import store
from ..components.manifest import Component, Manifest, load
from .theme import TOKENS

T = TOKENS


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def eta(seconds: float) -> str:
    if seconds < 60:
        return f"{max(1, int(seconds))} s left"
    if seconds < 3600:
        return f"{int(seconds // 60)} min left"
    return f"{seconds / 3600:.1f} h left"


STYLE = f"""
QDialog#components {{ background: {T["bg.panel"]}; }}
QScrollArea#list, QWidget#listBody {{ background: {T["bg.panel"]}; border: none; }}
QLabel#heading {{ color: {T["text.hi"]}; font-size: 18px; font-weight: 600; }}
QLabel#sub, QLabel#purpose, QLabel#meta {{ color: {T["text.dim"]}; }}
QLabel#group {{ color: {T["text.faint"]}; font-size: {T["size.sm"]}px; font-weight: 600; letter-spacing: 1px;
               padding-top: 8px; }}
QFrame#row {{ background: {T["bg.raised"]}; border: 1px solid {T["border.strong"]}; border-radius: 6px; }}
QLabel#name {{ color: {T["text.hi"]}; font-weight: 600; }}
QLabel#size {{ color: {T["text.dim"]}; }}
QLabel#state {{ color: {T["text.dim"]}; }}
QLabel#state[kind="done"] {{ color: {T["state.cached"]}; }}
QLabel#state[kind="failed"] {{ color: {T["state.error"]}; }}
QLabel#state[kind="busy"] {{ color: {T["state.cooking"]}; }}
QProgressBar {{ background: {T["bg.input"]}; border: none; border-radius: 4px; max-height: 8px; min-height: 8px; }}
QProgressBar::chunk {{ background: {T["state.cooking"]}; border-radius: 4px; }}
QProgressBar[kind="done"]::chunk {{ background: {T["state.cached"]}; }}
QProgressBar[kind="failed"]::chunk {{ background: {T["state.error"]}; }}
QProgressBar#total {{ max-height: 12px; min-height: 12px; border-radius: 6px; }}
QProgressBar#total::chunk {{ border-radius: 6px; }}
QPushButton#primary {{ background: {T["accent"]}; color: {T["text.hi"]}; font-weight: 600; padding: 6px 16px; }}
QPushButton#primary:disabled {{ background: {T["bg.button"]}; color: {T["text.disabled"]}; }}
"""


def _repolish(w: QWidget, kind: str) -> None:
    w.setProperty("kind", kind)
    w.style().unpolish(w)
    w.style().polish(w)


class Row(QFrame):
    """One component: tick box, name, purpose, licence, size, state and its progress bar."""

    def __init__(self, c: Component, st: store.Status, parent=None):
        super().__init__(parent)
        self.c, self.status = c, st
        self.setObjectName("row")
        self.setFrameShape(QFrame.NoFrame)
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 8, 12, 10)
        v.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.check = QCheckBox()
        self.check.setAccessibleName(f"Download {c.name}")
        top.addWidget(self.check)
        name = QLabel(c.name + (f"  <span style='color:{T['text.faint']}'>{c.version}</span>" if c.version else ""))
        name.setObjectName("name")
        top.addWidget(name, 1)
        self.size = QLabel(("about " if c.source == "github-release" else "") + human(c.size))
        self.size.setObjectName("size")
        top.addWidget(self.size)
        self.state = QLabel()
        self.state.setObjectName("state")
        self.state.setMinimumWidth(200)
        self.state.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(self.state)
        v.addLayout(top)
        purpose = QLabel(c.purpose)
        purpose.setObjectName("purpose")
        purpose.setWordWrap(True)
        purpose.setContentsMargins(26, 0, 0, 0)
        v.addWidget(purpose)
        meta = QHBoxLayout()
        meta.setContentsMargins(26, 0, 0, 0)
        how = "ships inside the installer" if c.bundle else "downloaded by setup"
        lic = QLabel(f"Licence: <a style='color:{T['state.cooking']}' href='{c.licence_url}'>{c.licence}</a>"
                     f" · {'required' if c.required else 'optional'} · {how}")
        lic.setObjectName("meta")
        lic.setTextInteractionFlags(Qt.TextBrowserInteraction)
        lic.setOpenExternalLinks(False)
        lic.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        meta.addWidget(lic, 1)
        self.manual_box = QHBoxLayout()
        self.manual_box.setContentsMargins(26, 0, 0, 0)
        self.manual_label = QLabel()
        self.manual_label.setObjectName("meta")
        self.manual_label.setWordWrap(True)
        self.manual_label.setOpenExternalLinks(False)
        self.manual_label.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        self.manual_box.addWidget(self.manual_label, 1)
        self.add_file = QPushButton("Add file…")
        self.add_file.setToolTip("Pick the file you downloaded; setup copies it into place")
        self.add_file.clicked.connect(self.pick_manual)
        self.manual_box.addWidget(self.add_file)
        self.accept = None
        if c.accept_licence:
            self.accept = QCheckBox("I accept this licence")
            self.accept.setToolTip(f"{c.name} is under {c.licence}, which sets rules on how it may be used. Read it first.")
            meta.addWidget(self.accept)
        v.addLayout(meta)
        v.addLayout(self.manual_box)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName(f"{c.name} download progress")
        bar_row = QHBoxLayout()
        bar_row.setContentsMargins(26, 2, 0, 0)
        bar_row.addWidget(self.bar)
        v.addLayout(bar_row)
        self.done = 0
        self.total = c.size
        self.show_status(st)

    def _show_manual(self, st: store.Status) -> None:
        need = [m for m in self.c.manual if m["name"] in st.needs]
        show = bool(need) and bool(st.dest)
        self.manual_label.setVisible(show)
        self.add_file.setVisible(show)
        if show:
            m = need[0]
            self.manual_label.setText(
                f"One more file: <b>{m['name']}</b>. {m.get('why', '')} "
                f"<a style='color:{T['state.cooking']}' href='{m['url']}'>Download it</a>, then add it here.")

    def pick_manual(self) -> None:
        need = [m for m in self.c.manual if m["name"] in self.status.needs]
        if not need:
            return
        f, _ = QFileDialog.getOpenFileName(self, f"Pick {need[0]['name']}", str(Path.home() / "Downloads"))
        if f:
            self.add_manual(need[0]["name"], f)

    def add_manual(self, name: str, path: str) -> None:
        from ..components import python_tool

        python_tool.add_manual(self.c, Path(self.status.dest), name, Path(path))
        self.show_status(store.status(self.c))

    def show_status(self, st: store.Status) -> None:
        self.status = st
        self._show_manual(st)
        self.bar.setRange(0, 1000)
        if not self.c.supported():
            self.check.setChecked(False)
            self.check.setEnabled(False)
            self.set_state("not available on this system", "")
            self.bar.setValue(0)
            return
        if st.installed:
            self.check.setChecked(False)
            self.check.setEnabled(False)
            where = {"bundled": "in the installer", "system": "found on this PC"}.get(st.where or "", "installed")
            self.set_state(f"✓ {where} {st.version}".strip(), "done")
            if st.where == "system":
                self.state.setToolTip(f"Using the copy in {st.dest}")
            self.bar.setValue(1000)
            _repolish(self.bar, "done")
            self.done = self.total
        elif st.needs:
            self.check.setChecked(False)
            self.check.setEnabled(False)
            self.set_state(f"needs {', '.join(st.needs)}", "busy")
            self.bar.setValue(1000)
        else:
            self.check.setEnabled(True)
            self.check.setChecked(self.c.required)
            self.set_state("not installed", "")
            self.bar.setValue(0)

    def show_update(self, version: str) -> None:
        """A newer version than the installed one: offer it (ticked) without losing the installed one."""
        self.update_to = version
        self.check.setEnabled(True)
        self.check.setChecked(True)
        self.check.setAccessibleName(f"Update {self.c.name}")
        self.set_state(f"update: {self.status.version} → {version}", "busy")
        self.bar.setValue(0)
        self.done = 0

    def set_state(self, text: str, kind: str) -> None:
        self.state.setText(text)
        self.state.setToolTip(text)
        _repolish(self.state, kind)

    @property
    def wanted(self) -> bool:
        return self.check.isEnabled() and self.check.isChecked()

    @property
    def accepted(self) -> bool:
        return self.accept is None or self.accept.isChecked()

    def on_event(self, e: store.Event) -> None:
        if e.total:
            self.total = e.total
            self.size.setText(human(e.total))
        if e.state == "queued":
            self.set_state("waiting", "busy")
            _repolish(self.bar, "")
            self.bar.setValue(0)
        elif e.state == "resolving":
            self.set_state("finding the download…", "busy")
        elif e.state == "installing":
            self.bar.setRange(0, 0)  # no byte count while packages install: a moving bar
            self.set_state(e.message or "installing…", "busy")
        elif e.state == "downloading":
            self.bar.setRange(0, 1000)
            self.done = e.done
            self.bar.setValue(int(e.fraction * 1000))
            text = f"{int(e.fraction * 100)}%"
            if e.speed > 0:
                text += f" · {human(e.speed)}/s · {eta((e.total - e.done) / e.speed)}"
            self.set_state(text, "busy")
        elif e.state == "unpacking":
            self.done = self.total
            self.bar.setValue(1000)
            self.set_state("unpacking…", "busy")
        elif e.state == "done":
            self.done = self.total
            self.show_status(store.status(self.c))
        elif e.state == "failed":
            self.bar.setRange(0, 1000)
            self.set_state("failed: " + e.message, "failed")
            _repolish(self.bar, "failed")
        elif e.state == "cancelled":
            self.set_state("stopped (resumes next time)", "")


class Worker(QObject):
    event = Signal(object)
    finished = Signal(object)

    def __init__(self, comps: list[Component], cancel: threading.Event):
        super().__init__()
        self.comps, self.cancel = comps, cancel

    def run(self) -> None:
        res = store.install_many(self.comps, self.event.emit, self.cancel)
        self.finished.emit(res)


class UpdateWorker(QObject):
    finished = Signal(object)

    def __init__(self, manifest: Manifest):
        super().__init__()
        self.manifest = manifest

    def run(self) -> None:
        try:
            found = store.check_updates(self.manifest)
        except Exception:  # noqa: BLE001 - a check must never take the window down
            found = {}
        self.finished.emit(found)


class ComponentsDialog(QDialog):
    """The setup window. ``install_done`` fires with {id: error or None} after each run."""

    install_done = Signal(object)

    def __init__(self, parent=None, manifest: Manifest | None = None, first_run: bool = False):
        super().__init__(parent)
        self.setObjectName("components")
        self.setWindowTitle("orrun-fx · Components")
        self.setStyleSheet(STYLE)
        self.resize(880, 680)
        self.manifest = manifest or load()
        self.cancel = threading.Event()
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self.started = 0.0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 16)
        outer.setSpacing(8)
        head = QLabel("Finish setting up orrun-fx" if first_run else "Components")
        head.setObjectName("heading")
        outer.addWidget(head)
        sub = QLabel("These free tools and models plug into orrun-fx and InsideOut. Pick what you want and "
                     "setup fetches it, checks it and puts it in place. Each one keeps its own licence.")
        sub.setObjectName("sub")
        sub.setWordWrap(True)
        outer.addWidget(sub)
        where = QHBoxLayout()
        self.home_label = QLabel(f"Downloads go to <b>{store.components_home()}</b>")
        self.home_label.setObjectName("sub")
        self.home_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        where.addWidget(self.home_label, 1)
        outer.addLayout(where)

        scroll = QScrollArea()
        scroll.setObjectName("list")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        body.setObjectName("listBody")
        self.list = QVBoxLayout(body)
        self.list.setContentsMargins(0, 0, 8, 0)
        self.list.setSpacing(6)
        self.rows: dict[str, Row] = {}
        groups: dict[str, list[Component]] = {}
        for c in self.manifest:
            groups.setdefault(c.group, []).append(c)
        self.comfy_label: QLabel | None = None
        for g, comps in groups.items():
            label = QLabel(g.upper())
            label.setObjectName("group")
            self.list.addWidget(label)
            if any(c.uses_comfyui for c in comps):
                self.list.addLayout(self._comfy_row())
            if any(h.get("gated") for c in comps for h in c.hf):
                self.list.addLayout(self._token_row())
            for c in comps:
                r = Row(c, store.status(c))
                r.check.toggled.connect(self.refresh)
                if r.accept is not None:
                    r.accept.toggled.connect(self.refresh)
                self.rows[c.id] = r
                self.list.addWidget(r)
        self.list.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        self.total_bar = QProgressBar()
        self.total_bar.setObjectName("total")
        self.total_bar.setRange(0, 1000)
        self.total_bar.setTextVisible(False)
        self.total_bar.setAccessibleName("Total download progress")
        outer.addWidget(self.total_bar)
        foot = QHBoxLayout()
        self.total_label = QLabel()
        self.total_label.setObjectName("sub")
        foot.addWidget(self.total_label, 1)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("Stop downloading; what has arrived is kept and the next run resumes from there")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setVisible(False)
        foot.addWidget(self.stop_button)
        self.updates_button = QPushButton("Check for updates")
        self.updates_button.setToolTip("Look for newer versions of the tools setup installed")
        self.updates_button.clicked.connect(self.check_updates)
        foot.addWidget(self.updates_button)
        self.update_thread: QThread | None = None
        self.close_button = QPushButton("Later" if first_run else "Close")

        self.close_button.clicked.connect(self.close)
        foot.addWidget(self.close_button)
        self.go = QPushButton()
        self.go.setObjectName("primary")
        self.go.setDefault(True)
        self.go.clicked.connect(self.start)
        foot.addWidget(self.go)
        outer.addLayout(foot)
        self.refresh()

    def check_updates(self) -> None:
        """Look up newer versions on a worker thread; rows with one get ticked."""
        if self.busy or self.update_thread is not None:
            return
        self.updates_button.setEnabled(False)
        self.total_label.setText("Checking for updates…")
        self.update_thread = QThread(self)
        self.update_worker = UpdateWorker(self.manifest)
        self.update_worker.moveToThread(self.update_thread)
        self.update_thread.started.connect(self.update_worker.run)
        self.update_worker.finished.connect(self.on_updates)
        self.update_worker.finished.connect(self.update_thread.quit, Qt.DirectConnection)  # quit from the worker
        self.update_thread.start()

    def on_updates(self, found: dict) -> None:
        self.update_thread = None
        self.updates_button.setEnabled(True)
        for cid, version in found.items():
            if cid in self.rows:
                self.rows[cid].show_update(version)
        self.refresh()
        self.total_label.setText(f"{len(found)} update{'s' if len(found) != 1 else ''} ready to download"
                                 if found else "Everything is up to date")

    def _token_row(self) -> QHBoxLayout:
        from PySide6.QtWidgets import QLineEdit

        from ..components import hf

        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 4)
        label = QLabel("Some models are gated: accept the licence on the model's Hugging Face page, then paste "
                       "a read token here.")
        label.setObjectName("sub")
        label.setWordWrap(True)
        h.addWidget(label, 1)
        self.token_edit = QLineEdit()
        self.token_edit.setEchoMode(QLineEdit.Password)
        self.token_edit.setPlaceholderText("hf_… (Hugging Face read token)")
        self.token_edit.setAccessibleName("Hugging Face token")
        self.token_edit.setMinimumWidth(220)
        if hf.token(store.read_settings()):
            self.token_edit.setPlaceholderText("token found ✓ (paste to replace)")
        self.token_edit.editingFinished.connect(
            lambda: self.token_edit.text().strip() and store.write_settings({"hf_token": self.token_edit.text().strip()}))
        h.addWidget(self.token_edit)
        return h

    def _comfy_row(self) -> QHBoxLayout:
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 4)
        self.comfy_label = QLabel()
        self.comfy_label.setObjectName("sub")
        self.comfy_label.setWordWrap(True)
        h.addWidget(self.comfy_label, 1)
        b = QPushButton("Change…")
        b.setToolTip("The ComfyUI folder InsideOut paints with; models go into its models folder")
        b.clicked.connect(self.pick_comfyui)
        h.addWidget(b)
        self.comfy_start = QPushButton("Start ComfyUI")
        self.comfy_start.setToolTip("Opens ComfyUI in its own window; InsideOut's painting talks to it")
        self.comfy_start.clicked.connect(self.start_comfyui)
        h.addWidget(self.comfy_start)
        self._show_comfy()
        return h

    def _show_comfy(self) -> None:
        if self.comfy_label is not None:
            d = store.comfyui_dir()
            note = "" if d.is_dir() else " (not found yet: pick your ComfyUI folder)"
            self.comfy_label.setText(f"ComfyUI folder: <b>{d}</b>{note}")
            self.comfy_start.setEnabled(store.comfyui_command(d) is not None)

    def start_comfyui(self, popen=None) -> bool:
        ok = store.start_comfyui(popen=popen)
        self.comfy_label.setText(self.comfy_label.text().split("<br>")[0]
                                 + ("<br>ComfyUI is starting in its own window." if ok
                                    else "<br>Could not find ComfyUI's Python in that folder."))
        return ok

    def pick_comfyui(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Your ComfyUI folder", str(store.comfyui_dir()))
        if d:
            self.set_comfyui(d)

    def set_comfyui(self, d: str) -> None:
        store.write_settings({"comfyui": str(Path(d))})
        self._show_comfy()
        for r in self.rows.values():
            if r.c.uses_comfyui:
                r.show_status(store.status(r.c))
        self.refresh()

    # -- state ----------------------------------------------------------------------------------------
    def selected(self) -> list[Row]:
        return [r for r in self.rows.values() if r.wanted]

    @property
    def busy(self) -> bool:
        return self.thread is not None

    def refresh(self) -> None:
        sel = self.selected()
        need_accept = [r for r in sel if not r.accepted]
        size = sum(r.c.size for r in sel)
        if self.busy:
            self.go.setEnabled(False)
        elif not sel:
            self.go.setText("Nothing to download")
            self.go.setEnabled(False)
        else:
            self.go.setText(f"Download {len(sel)} ({human(size)})")
            self.go.setEnabled(not need_accept)
        if need_accept and not self.busy:
            self.go.setToolTip("Tick “I accept this licence” for: " + ", ".join(r.c.name for r in need_accept))
        else:
            self.go.setToolTip("")
        if not self.busy:
            installed = sum(1 for r in self.rows.values() if r.status.installed)
            self.total_label.setText(f"{installed} of {len(self.rows)} installed")
            self.total_bar.setValue(0)

    def start(self) -> None:
        rows = [r for r in self.selected() if r.accepted]
        if not rows or self.busy:
            return
        self.cancel = threading.Event()
        self.running = {r.c.id: r for r in rows}
        for r in self.rows.values():
            r.check.setEnabled(False)
        self.worker = Worker([r.c for r in rows], self.cancel)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.event.connect(self.on_event)
        self.worker.finished.connect(self.on_finished)
        self.started = time.monotonic()
        self.stop_button.setVisible(True)
        self.go.setEnabled(False)
        self.go.setText("Downloading…")
        self.thread.start()

    def stop(self) -> None:
        self.cancel.set()
        self.stop_button.setEnabled(False)
        self.stop_button.setText("Stopping…")

    def on_event(self, e: store.Event) -> None:
        r = self.rows.get(e.id)
        if r is not None:
            r.on_event(e)
        self._update_total()

    def _update_total(self) -> None:
        rows = list(self.running.values())
        total = sum(r.total for r in rows) or 1
        done = sum(min(r.done, r.total) for r in rows)
        finished = sum(1 for r in rows if r.status.installed)
        self.total_bar.setValue(int(1000 * done / total))
        elapsed = time.monotonic() - self.started
        rate = done / elapsed if elapsed > 1 else 0
        left = f" · {eta((total - done) / rate)}" if rate > 0 and done < total else ""
        self.total_label.setText(f"{human(done)} of {human(total)} · {finished} of {len(rows)} done{left}")

    def on_finished(self, result: dict) -> None:
        if self.thread is not None:
            self.thread.quit()
            self.thread.wait()
        self.thread = None
        self.worker = None
        self.stop_button.setVisible(False)
        self.stop_button.setEnabled(True)
        self.stop_button.setText("Stop")
        store.activate(self.manifest)
        for r in self.rows.values():
            r.show_status(store.status(r.c))
            if r.c.id in result and result[r.c.id]:
                r.check.setChecked(True)  # failed or stopped: ready to try again
                kind = "failed" if result[r.c.id] != "cancelled" else ""
                msg = "stopped (resumes next time)" if result[r.c.id] == "cancelled" else "failed: " + result[r.c.id]
                r.set_state(msg, kind)
        failed = [k for k, v in result.items() if v and v != "cancelled"]
        self.refresh()
        self.total_label.setText(
            f"{len(result) - len([v for v in result.values() if v])} of {len(result)} installed"
            + (f" · {len(failed)} failed: hover the row for why" if failed else ""))
        self.install_done.emit(result)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.busy:
            self.cancel.set()
            if self.thread is not None:
                self.thread.quit()
                self.thread.wait(15000)
        if self.update_thread is not None:  # a lookup is a few small requests; let it finish
            self.update_thread.wait(30000)
        super().closeEvent(event)


__all__ = ["ComponentsDialog", "Row"]
