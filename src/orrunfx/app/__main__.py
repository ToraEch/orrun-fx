# SPDX-License-Identifier: GPL-3.0-or-later
"""Start the orrun-fx app:  python -m orrunfx.app [scene.orrun]

The packaged Windows app (orrunfx.exe) runs this too. Options:

  scene               open a scene file (double-clicking a .orrun file passes it here)
  --self-test PATH    build and step the gate scene, open and close the window, write a JSON
                      report to PATH and exit; CI runs this on the installed app
  --version           print the version and exit
  --components        open the setup window (downloads with a progress bar per tool) on its own;
                      with --then-start the app opens too, setup window on top (the installer's last page)
  --install-components IDS
                      download components without a window ("required", "all" or ids joined by
                      commas) and write a JSON report to --report; CI and silent installs use it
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
    p.add_argument("--components", action="store_true", help="open the components setup window")
    p.add_argument("--no-agents", action="store_true",
                   help="do not let agents (orrunfx-mcp) work on this app's scene; they get a private one")
    p.add_argument("--then-start", action="store_true", help="with --components: open the app too, setup on top")
    p.add_argument("--install-components", metavar="IDS", help='"required", "all" or ids joined by commas')
    p.add_argument("--report", metavar="PATH", help="where --install-components writes its JSON report")
    p.add_argument("--zozo-check", metavar="PATH", help=argparse.SUPPRESS)
    return p.parse_args(argv)


ZOZO_LOAD_TIMEOUT = 180.0  # seconds


def zozo_loads(timeout: float = ZOZO_LOAD_TIMEOUT) -> str:
    """Load the installed ZOZO in a child process, so a hang is killed and shows its stack instead of
    freezing this one (a stuck import would hold Python's import lock for every later check)."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "zozo.json"
        cmd = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "orrunfx.app"]
        cmd += ["--zozo-check", str(out)]
        try:
            subprocess.run(cmd, timeout=timeout + 30, capture_output=True, check=False)
        except subprocess.TimeoutExpired:
            pass
        stack = Path(str(out) + ".stack")
        if out.exists():
            r = json.loads(out.read_text(encoding="utf-8"))
            if r.get("ok"):
                return r["why"]
            raise RuntimeError(r.get("why") or r.get("error"))
        where = stack.read_text(encoding="utf-8", errors="replace") if stack.exists() else "(no stack written)"
        raise RuntimeError(f"loading ZOZO did not finish in {timeout:.0f} s; it was stuck here:\n{where}")


def zozo_check(report_path: str, timeout: float = ZOZO_LOAD_TIMEOUT) -> int:
    """Child side of zozo_loads: try to load ZOZO; if it hangs, dump every thread's stack and exit."""
    import faulthandler

    stack = open(report_path + ".stack", "w", encoding="utf-8")  # noqa: SIM115 - faulthandler keeps it
    faulthandler.dump_traceback_later(timeout, exit=True, file=stack)
    try:
        from ..solvers import cloth_zozo

        ok, why = cloth_zozo.available()
        report = {"ok": ok, "why": why}
    except BaseException:  # noqa: BLE001 - the parent reports it
        report = {"ok": False, "error": traceback.format_exc()}
    faulthandler.cancel_dump_traceback_later()
    Path(report_path).write_text(json.dumps(report), encoding="utf-8")
    return 0 if report["ok"] else 1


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

    def character():
        """The character core (packages/splatchar) builds the stub arm and steps its skin and fat sim
        two frames on the CPU. Skipped when the core is not installed (the app starts needing it in M2)."""
        import importlib.util

        if importlib.util.find_spec("splatchar") is None:
            return {"skipped": "splatchar is not installed"}
        import numpy as np
        from splatchar.flesh.solver import FleshSettings, FleshSolver
        from splatchar.stub import stub_arm

        ch = stub_arm(splats=False)
        sol = FleshSolver(FleshSettings())
        sol.build(ch, "cpu")
        for _ in range(2):
            sol.set_pose(ch.skeleton.bind)
            sol.step_frame()
        drift = float(np.abs(sol.points() - ch.body.points).max())
        if not drift < 1e-4:
            raise RuntimeError(f"the stub arm drifted {drift} m at rest")
        return {"points": len(ch.body.points), "frames": 2, "rest_drift_m": drift}

    def components():
        """The manifest loads, the installer shipped every bundled component, and installed ones load."""
        from ..components import load, status

        m = load()
        out = {c.id: vars(status(c)) for c in m.for_platform()}
        if getattr(sys, "frozen", False):
            missing = [c.id for c in m.for_platform() if c.bundle and out[c.id]["where"] != "bundled"]
            if missing:
                raise RuntimeError(f"the installer should have shipped {missing}")
        if out.get("zozo", {}).get("installed"):
            out["zozo"]["loads"] = zozo_loads()
        if out.get("steam-audio", {}).get("installed"):
            out["steam-audio"]["env"] = os.environ.get("ORRUNFX_STEAMAUDIO_HOME")
        return out

    check("components", components)
    check("warp", warp)
    check("simulate", simulate)
    check("simulate_gpu", simulate_gpu)
    check("character", character)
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


def offer_first_run(window) -> None:
    """Open the setup window once, on the first start with a required component missing."""
    from ..components import missing_required
    from ..components.store import read_settings, write_settings

    try:
        if read_settings().get("first_run_offered") or not missing_required():
            return
        write_settings({"first_run_offered": True})
    except Exception:  # noqa: BLE001 - never block start-up on this
        return
    window.show_components(first_run=True)


def install_components(which: str, report_path: str | None) -> int:
    """Download components with no window; the report says what happened to each."""
    from ..components import load
    from ..components.store import install_many

    m = load()
    if which == "all":
        comps = m.for_platform()
    elif which == "required":
        comps = [c for c in m.for_platform() if c.required]
    else:
        comps = [m.get(i.strip()) for i in which.split(",") if i.strip()]
    events: list[dict] = []
    last = [0.0]

    def note(e) -> None:
        # the report is rewritten as things happen, so a run that hangs still shows how far it got
        if e.state == "downloading":
            if time.monotonic() - last[0] < 5:
                return
            last[0] = time.monotonic()
        events.append(e.as_dict())
        if report_path:
            Path(report_path).write_text(json.dumps({"ok": None, "events": events}, indent=2), encoding="utf-8")

    res = install_many(comps, note)
    report = {"ok": not any(res.values()), "results": res, "events": events}
    text = json.dumps(report, indent=2)
    if report_path:
        Path(report_path).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    ensure_streams()
    args = parse(argv)
    if args.version:
        print(f"orrun-fx {__version__}")
        return 0
    from ..components import activate

    activate()  # point the solvers at installed and bundled components (ZOZO, Steam Audio...)
    if args.zozo_check:
        return zozo_check(args.zozo_check)
    if args.install_components:
        return install_components(args.install_components, args.report)
    if args.self_test:
        return self_test(args.self_test)

    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("orrun-fx")
    if args.components:
        from ..components.store import write_settings

        write_settings({"first_run_offered": True})
        if not args.then_start:
            from .components_dialog import ComponentsDialog

            ComponentsDialog(first_run=True).exec()
            return 0
    from PySide6.QtCore import QSettings

    # layouts, shading, recent scenes and the start screen choice are kept between sessions
    w = MainWindow(settings=QSettings("orrun-fx", "orrun-fx"))
    if args.scene:
        w.open_path(args.scene)
    else:
        w.load_preset("fluid_tank_gate", spacing=0.05)
    if not args.no_agents:
        try:
            w.start_agent_link()  # Claude or Hermes, through orrunfx-mcp, now edit what the artist sees
        except OSError as e:  # no local socket: the app still works, agents get a headless scene
            print(f"agent link not started: {e}", file=sys.stderr)
    w.show()
    if not args.scene and not args.components:
        w.maybe_show_start_screen()
    if args.components:
        w.show_components(first_run=True)  # from the installer: downloads run while the app is open
    else:
        offer_first_run(w)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
