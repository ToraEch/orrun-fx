# SPDX-License-Identifier: GPL-3.0-or-later
"""Python tools in their own environments (Qwen3-TTS, MeanVC, Stable Audio 3...).

These tools pin their own PyTorch and library versions, often ones that clash with each other and with
Orrun FX, so each gets a private environment made by ``uv`` (Astral, MIT/Apache-2.0; itself a component
that ships inside the installer). Orrun FX then runs the tool's Python as a subprocess (the code reads
``ORRUNFX_TTS_PYTHON``, ``ORRUNFX_MEANVC_PYTHON`` ...), so nothing of theirs is imported into the app.

A ``python-tool`` component can have, in this order:

* ``tree``: a source checkout pinned to a commit (MeanVC runs from its repo), unpacked to ``<dest>/src``;
* ``python`` + ``packages`` (+ the tree's ``requirements``): the environment, at ``<dest>/.venv``, with
  ``torch_backend`` choosing the PyTorch wheels (``cu128``...);
* ``hf``: Hugging Face repos fetched ahead of time (see :mod:`hf`), into the shared cache or into the tree;
* ``manual``: files nobody may fetch for the user (behind a sign-in or a click-through); the setup window
  links to each and has an "Add file…" button.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from . import fetch, hf
from .manifest import Component


class ToolError(fetch.DownloadError):
    pass


def venv_python(dest: Path) -> Path:
    return dest / ".venv" / ("Scripts/python.exe" if sys.platform.startswith("win") else "bin/python")


def hf_home(home: Path) -> Path:
    env = os.environ.get("HF_HOME")
    return Path(env) if env else home / "huggingface"


def uv_executable(home: Path) -> str:
    """uv from the components (bundled or downloaded), else one on PATH."""
    from .manifest import load
    from .store import _found, status

    name = "uv.exe" if sys.platform.startswith("win") else "uv"
    try:
        st = status(load().get("uv"), home)
        if st.installed:
            hit = _found(Path(st.dest), name)
            if hit is not None:
                return str(hit / name)
    except KeyError:
        pass
    found = shutil.which("uv")
    if found:
        return found
    raise ToolError("uv is not installed: install the 'uv' component first (it ships with the installer)")


def _run(cmd: list[str], env: dict, say: Callable[[str], None], cancel: threading.Event | None,
         cwd: Path | None = None) -> None:
    """Run a command, passing its output lines on as status, stopping it on cancel."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console window flashing up from the windowed app
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                         env=env, cwd=cwd, creationflags=flags)
    tail: list[str] = []

    def watch():
        while p.poll() is None:
            if cancel is not None and cancel.wait(0.5):
                p.kill()
                return

    w = threading.Thread(target=watch, daemon=True)
    w.start()
    assert p.stdout is not None
    for line in p.stdout:
        line = line.strip()
        if line:
            tail = (tail + [line])[-30:]
            say(line[:160])
    p.wait()
    if cancel is not None and cancel.is_set():
        raise fetch.Cancelled(cmd[0])
    if p.returncode != 0:
        raise ToolError(f"{Path(cmd[0]).name} {cmd[1] if len(cmd) > 1 else ''} failed (exit {p.returncode}):\n"
                        + "\n".join(tail[-12:]))


def setup(c: Component, dest: Path, home: Path, emit, cancel: threading.Event | None, settings: dict) -> list[str]:
    """Build the environment and fetch the models. Returns marker file names (relative to ``dest``)."""
    from .store import Event

    names: list[str] = []
    dest.mkdir(parents=True, exist_ok=True)
    # models first: a model repo may carry the requirements its environment needs (hf "requirements")
    tok = hf.token(settings)
    jobs = [(r, hf.plan(r["repo"], r.get("revision", "main"), r.get("allow"), tok)) for r in c.hf]
    total = sum(f.size for _, (_, files) in jobs for f in files)
    done = 0
    for r, (commit, files) in jobs:
        into = dest / r["into"] if r.get("into") else None

        def progress(d, t, base=done):
            emit(Event(c.id, "downloading", base + d, total, f"{r['repo']}"))

        hf.fetch_repo(r["repo"], hf_home(home), revision=commit, allow=[f.path for f in files], tok=tok, into=into,
                      progress=progress, cancel=cancel)
        if r.get("revision", "main") != commit and into is None:
            refs = hf.repo_dir(hf_home(home), r["repo"]) / "refs"
            (refs / r.get("revision", "main")).write_text(commit, encoding="utf-8")
        done += sum(f.size for f in files)
        if into is not None:
            names += [(Path(r["into"]) / f.path).as_posix() for f in files]
    if c.python or c.packages or c.packages_no_deps:
        uv = uv_executable(home)
        env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(home / "python"), "UV_CACHE_DIR": str(home / ".cache" / "uv"),
               "VIRTUAL_ENV": ""}

        def say(line: str) -> None:
            emit(Event(c.id, "installing", 0, 0, line))

        say("making its Python environment…")
        _run([uv, "venv", str(dest / ".venv"), "--python", c.python or "3.12", "--python-preference",
              "only-managed", "--allow-existing"], env, say, cancel)
        py = str(venv_python(dest))
        req = []
        if c.tree and c.tree.get("requirements"):
            req = ["-r", str(dest / "src" / c.tree["requirements"])]
        for r in c.hf:
            if r.get("requirements"):
                req += ["-r", str(dest / r["into"] / r["requirements"])]
        torch = ["--torch-backend", c.torch_backend] if c.torch_backend else []
        if c.packages or req:
            say("installing its packages (PyTorch is large: this can take a while)…")
            _run([uv, "pip", "install", "--python", py, *torch, *c.packages, *req], env, say, cancel)
        if c.packages_no_deps:  # parts whose own pins would fight the ones above
            _run([uv, "pip", "install", "--python", py, "--no-deps", *c.packages_no_deps], env, say, cancel)
        names.append(venv_python(dest).relative_to(dest).as_posix())
    return names


def missing_manual(c: Component, dest: Path) -> list[dict]:
    """Manual files not yet in place."""
    return [m for m in c.manual if not (dest / m["into"] / m["name"]).is_file()]


def add_manual(c: Component, dest: Path, name: str, source: Path) -> Path:
    for m in c.manual:
        if m["name"] == name:
            out = dest / m["into"] / m["name"]
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, out)
            return out
    raise KeyError(name)


__all__ = ["ToolError", "add_manual", "hf_home", "missing_manual", "setup", "uv_executable", "venv_python"]
