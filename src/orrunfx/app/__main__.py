# SPDX-License-Identifier: GPL-3.0-or-later
"""Start the orrun-fx app:  python -m orrunfx.app [scene.orrun]

The packaged Windows app (orrunfx.exe) runs this too. Options:

  scene               open a scene file (double-clicking a .orrun file passes it here)
  --self-test PATH    build and step the gate scene, open and close the window, write a JSON
                      report to PATH and exit; CI runs this on the installed app
  --version           print the version and exit
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

from .. import __version__

SCENE_SUFFIX = ".orrun"


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="orrunfx", description="orrun-fx simulation and VFX app")
    p.add_argument("scene", nargs="?", help="scene file to open")
    p.add_argument("--self-test", metavar="PATH", help="run a quick check, write a JSON report and exit")
    p.add_argument("--version", action="store_true", help="print the version and exit")
    return p.parse_args(argv)


def self_test(report_path: str) -> int:
    """Everything a broken package would trip over: imports, Warp kernels on CPU, Newton, the solvers,
    Qt widgets, icons and the theme. Writes what it found; the exit code says whether it passed."""
    report: dict = {"version": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
                    "frozen": bool(getattr(sys, "frozen", False)), "checks": {}}
    ok = True

    def check(name, fn):
        nonlocal ok
        t = time.perf_counter()
        try:
            report["checks"][name] = {"ok": True, "result": fn(), "seconds": round(time.perf_counter() - t, 2)}
        except Exception:
            ok = False
            report["checks"][name] = {"ok": False, "error": traceback.format_exc()}

    def warp():
        import warp as wp

        wp.config.quiet = True
        wp.init()
        return {"warp": wp.__version__, "cuda": bool(wp.is_cuda_available()),
                "gpu": str(wp.get_cuda_device()) if wp.is_cuda_available() else None}

    def simulate():
        from ..core.commands import Engine

        e = Engine()
        e.new_scene(preset="fluid_tank_gate", spacing=0.1, device="cpu")
        stats = e.step(2)
        return {"frame": stats["frame"], "objects": len(e.scene.object_names())}

    def window():
        from PySide6.QtWidgets import QApplication

        from .main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        w = MainWindow()
        w.show()
        app.processEvents()
        n = len(w.node_view.items_by_id)
        w.close()
        app.processEvents()
        return {"window": True, "nodes": n}

    def simulate_gpu():
        """The same two frames on the GPU, when there is one (the CPU check above always runs)."""
        import warp as wp

        from ..core.commands import Engine

        if not wp.is_cuda_available():
            return {"skipped": "no CUDA device"}
        e = Engine()
        e.new_scene(preset="fluid_tank_gate", spacing=0.1, device="cuda:0")
        stats = e.step(2)
        return {"frame": stats["frame"], "device": str(e.sim.device)}

    check("warp", warp)
    check("simulate", simulate)
    check("simulate_gpu", simulate_gpu)
    check("window", window)
    report["ok"] = ok
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if ok else 1


def log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".local", "state")
    return Path(base) / "orrun-fx"


def ensure_streams() -> None:
    """A windowed .exe starts with no stdout or stderr (they are None), and Warp, Newton and Python's
    own warnings write to them. Send both to a log file the user can find and attach to a bug report."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        d = log_dir()
        d.mkdir(parents=True, exist_ok=True)
        stream = open(d / "orrunfx.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    except OSError:
        stream = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


def main(argv: list[str] | None = None) -> int:
    ensure_streams()
    args = parse(argv)
    if args.version:
        print(f"orrun-fx {__version__}")
        return 0
    if args.self_test:
        return self_test(args.self_test)

    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("orrun-fx")
    w = MainWindow()
    if args.scene:
        w.open_path(args.scene)
    else:
        w.load_preset("fluid_tank_gate", spacing=0.05)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
