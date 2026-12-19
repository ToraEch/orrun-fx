# SPDX-License-Identifier: GPL-3.0-or-later
"""A real-app look shot of MPM on a hardware GPU (slang-render.yml target=runpod,
cmd=src/orrunfx/app/mpm_shot_gpu.py; app side, as it opens the main window): installs the app and Qt's system libraries on the pod, opens the app offscreen, adds an MPM Domain with a fine
cell and a body, cooks it and grabs the viewport in Lit and Solid, near and far. The pictures go to the log as
base64 JPEG lines ("MPM_SHOT <name> <part>/<parts> <data>": artifact downloads are blocked where the threads read
the result). ``ORRUNFX_SHOT`` = "material,cell,frames[;...]" (default: sand, snow, then mud, at 1 cm, about 500k
particles each, then "newton": Newton's implicit MPM sand with its own render grains, the same block and time,
drawn by this app's viewport in place of ours, for a side-by-side of the method)."""

from __future__ import annotations

import base64
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LINE = 60_000  # base64 characters per log line


def _install() -> None:
    if sys.platform.startswith("linux"):  # a pod's image lacks Qt's system libraries; Windows (Obelisk) has them
        _apt()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)


def _apt() -> None:
    sudo = [] if os.geteuid() == 0 else (["sudo", "-n"] if shutil.which("sudo") else [])
    libs = ["libegl1", "libgl1", "libxkbcommon0", "libxkbcommon-x11-0", "libfontconfig1", "libdbus-1-3",
            "libglib2.0-0"]
    subprocess.run([*sudo, "apt-get", "-o", "Acquire::Retries=3", "install", "-y", "-qq", "--no-install-recommends",
                    *libs], check=False)


def _wait(app, seconds: float, until=None) -> None:
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.processEvents()
        if until is not None and until():
            return
        time.sleep(0.02)


DEFAULT = "powder_snow,0.01,72;packed_snow,0.01,24"  # (powder: 3 s, settled)


def newton_grains(frames: int, cell: float, fps: float = 24.0):
    """Newton's mpm_grain_rendering example on the add-menu block (0.4 m cube, its foot 0.3 m up), particles as far
    apart as ours (half a cell: its voxel 1.5 cells, 3 particles a side), run for the same time: its render grains
    (G, 3) and their radius (its own: voxel / 24)."""
    from types import SimpleNamespace

    import numpy as np
    import warp as wp
    from newton.examples.mpm.example_mpm_grain_rendering import Example
    from newton.viewer import ViewerNull

    voxel = 1.5 * cell
    lo, hi = np.array([-0.2, -0.2, 0.3]), np.array([0.2, 0.2, 0.7])

    def emit(builder, args):
        res = np.array(np.ceil(3 * (hi - lo) / args.voxel_size), dtype=int)
        Example._spawn_particles(builder, res, lo, hi, density=1600)

    setattr(Example, "emit_particles", staticmethod(emit))  # noqa: B010 (typed; its own block is 1 x 1 x 2 m)
    ex = Example(ViewerNull(), SimpleNamespace(voxel_size=voxel, points_per_particle=8))
    for _ in range(int(round(frames / fps * ex.fps))):
        ex.step()
    wp.synchronize()
    grains = np.asarray(getattr(ex.grains, "numpy")(), np.float32)  # noqa: B009 (array2d is typed without numpy)
    return grains.reshape(-1, 3), voxel / (3 * 8)


def shot() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import numpy as np
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    material, cell, frames = os.environ["ORRUNFX_SHOT_ONE"].split(",")
    newton = material == "newton"
    if newton:
        material = "sand"
    cell_f, frames_i = float(cell), int(frames)
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=max(frames_i, 2))
    w.resize(1400, 900)
    w.show()
    failures: list = []
    w.worker.failed.connect(failures.append)
    _wait(app, 5.0)
    w.send("create_object", kind="mpm_domain", name="mpm_domain1", lo=[-1.0, -1.0, 0.0], hi=[1.0, 1.0, 1.5],
           cell=cell_f)
    _wait(app, 3.0)
    w.add_mpm(material)
    look = os.environ.get("ORRUNFX_SHOT_LOOK") or ("snow_day" if "snow" in material else "studio")
    from orrunfx.look import LOOKS

    if hasattr(w.viewport, "set_look"):  # (the Vulkan viewport)
        w.viewport.set_look(LOOKS[look]())
    _wait(app, 5.0)
    t0 = time.time()
    if newton:
        frames_i = 1  # (a frame of ours for the colours; Newton's grains are drawn in place of ours below)
    w.cook_to(frames_i)
    _wait(app, 3600.0, lambda: w.cooking is None)
    print(f"cooked to {w.last_cooked} in {time.time() - t0:.1f} s", flush=True)
    w.slider.setValue(frames_i)
    _wait(app, 20.0)
    snap = w.viewport.snapshot
    if newton and snap is not None:
        t1 = time.time()
        g, radius = newton_grains(int(frames), cell_f)
        print(f"newton: {len(g)} grains in {time.time() - t1:.1f} s", flush=True)
        shade = np.random.default_rng(0).random(len(g)).astype(np.float32)
        snap.mpm_surfaces = {}
        snap.mpm = {k: (np.zeros((0, 3), np.float32), *rec[1:]) for k, rec in snap.mpm.items()}  # (ours: not drawn)
        snap.mpm_grains = {k: (g, shade, radius) for k in snap.mpm}
        w.viewport.update()
        _wait(app, 3.0)
    surf = getattr(snap, "mpm_surfaces", {}) if snap is not None else {}
    print("surfaces", {k: [len(lv) for lv in s.levels] for k, s in surf.items()}, flush=True)
    print("stats", getattr(snap, "stats", {}).get("mpm") if snap is not None else None, flush=True)
    cam = w.viewport.camera
    tag = "newton" if newton else material
    for view, dist in (("far", None), ("near", 0.9)):
        if dist is not None:
            cam.target = np.array([0.0, 0.0, 0.08])
            cam.distance, cam.pitch = dist, math.radians(28.0)
        for mode in ("lit", "solid"):
            w.set_shading(mode)
            _wait(app, 8.0)
            img = w.viewport.grab()
            name = f"{tag}_{view}_{mode}"
            buf = QBuffer()
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            img.save(buf, "JPG", 88)
            if os.environ.get("ORRUNFX_SHOT_DIR"):  # (a local run: the pictures as files too)
                img.save(os.path.join(os.environ["ORRUNFX_SHOT_DIR"], f"mpm_{name}.jpg"), "JPG", 92)
            data = base64.b64encode(bytes(buf.data().data())).decode()
            parts = [data[i:i + LINE] for i in range(0, len(data), LINE)]
            for k, part in enumerate(parts):
                print(f"MPM_SHOT {name} {k + 1}/{len(parts)} {part}", flush=True)
    print("failures", failures, flush=True)
    w.stop()
    w.cancel_cook()
    w.close()
    return 1 if any("Traceback" in f for f in failures) else 0


def main() -> int:
    if "--shot" in sys.argv:
        return shot()
    if not os.environ.get("ORRUNFX_SHOT_LOCAL"):
        _install()
    worst = 0
    for one in (os.environ.get("ORRUNFX_SHOT") or DEFAULT).split(";"):  # a fresh app per scene
        env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "ORRUNFX_SHOT_ONE": one}
        worst = max(worst, subprocess.run([sys.executable, __file__, "--shot"], env=env, check=False).returncode)
    return worst


if __name__ == "__main__":
    sys.exit(main())
