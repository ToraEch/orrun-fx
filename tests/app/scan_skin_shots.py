# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan Skin Import in the app on a PC GPU (not collected by pytest): slang-render.yml with
cmd=tests/app/scan_skin_shots.py, target obelisk (gpu 4090; the owner's Marcus and 3D Scan Store copies are there),
app=true. Env SCAN_ASSET = comma list of lee | marcus | scanstore (default: tests/app/scan_skin_shots.assets), SCAN_SPP, SCAN_CELL (mm,
default 0.2).

The app's own commands build each scene (``field_import_scan``, ``field_skin_adjust``: the same calls File > Import
Scanned Skin and an agent make), and the final render path (``render.orrun``: shot_from_engine, build_scene,
render_scene, film mode) draws it: the scan as imported, then tanned, flushed and aged. Scan files come from the
head check's readers (``tools/slang/head_check.py``: Lee fetched with a checksum, the others from the owner's folders).

Prints ``SCAN_SKIN {json}`` (what the import found: UV check, hair and thin-epidermis shares, times) and the review
sheet as ``VK_SHOT`` (the log's picture channel). Exit 1 when a render fails.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "experimental" / "orrun-render" / "tools" / "slang"))

VARIANTS = (("as imported", {}), ("tan +0.7", {"tan": 0.7}), ("flush +0.8", {"flush": 0.8}),
            ("aged 0.8", {"age": 0.8, "gloss": -0.3}), ("shaved", {"hair": 0.0}))


def step(what: str) -> None:
    print(f"SCAN_STEP {time.strftime('%H:%M:%S')} {what}", flush=True)


def scan_file(asset: str) -> tuple[Path, float]:
    """(a glTF the head check's readers made, metres per file unit)."""
    os.environ["HEAD_ASSET"] = asset  # head_check reads it on import
    import head_check as HC

    if asset == "lee":
        return HC.fetch(HC.WORK / "lee"), 0.05
    if asset == "scanstore":
        own = Path(os.environ.get("HEAD_SCANSTORE_DIR", "C:/Users/torae/Cgen/head-scans/scanstore"))
        return HC.scanstore_gltf(own, HC.WORK / "scanstore"), 1.0
    return HC.marcus_gltf(HC.fetch_marcus(HC.WORK / "marcus_src"), HC.WORK / "marcus"), 1.0


def render(e, node: str, out: Path, name: str, spp: int, size: int = 1000) -> np.ndarray:
    from PySide6.QtGui import QImage

    from orrunfx.look import studio_look
    from orrunfx.render import orrun as O

    from textures_shots import _rgb

    from orrunfx.core.import_nodes import store_instances, store_of

    st = store_instances(store_of(e.field(node)))[0][0]
    lo, hi = (np.asarray(v, np.float64) for v in st.bounds())
    ctr = 0.5 * (lo + hi)
    info = getattr(st, "scan_info", {}) or {}
    if info.get("eye_c"):  # frame the face: eyes to chin, from the front (the face looks toward -Y)
        ctr = np.asarray(info["eye_c"]) + np.array([0.0, 0.0, -0.045])
    dist = 0.5 / np.tan(np.radians(14.0))
    cam = O.ShotCamera(eye=tuple(ctr + np.array([0.0, -dist * 0.5, 0.0])), target=tuple(ctr), fov=np.radians(28.0))
    look = studio_look()
    shot = O.shot_from_engine(e, camera=cam, look=look)
    rs = replace(e.scene.render, spp=spp, width=size, height=size)
    scene, notes = O.build_scene(shot, rs.width, rs.height)
    if notes:
        print("SCAN_NOTES", json.dumps(notes), flush=True)
    png = out / f"{name}.png"
    O.render_scene(scene, O.Settings.of(rs.__dict__), None, png, exposure=float(look.exposure))
    return _rgb(QImage(str(png)))


def one_asset(asset: str, out: Path, spp: int) -> int:
    from orrunfx.core.commands import Engine
    from orrunfx.core.import_nodes import store_of

    from textures_shots import _log_shot, _save

    rep: dict = {"asset": asset}
    gltf, scale = scan_file(asset)
    step(f"{asset}: scan file {gltf}")
    e = Engine()
    t0 = time.perf_counter()
    r = e.field_import_scan(str(gltf), scale=scale, cell=float(os.environ.get("SCAN_CELL", "0.2")), face=True)
    rep["import_s"] = round(time.perf_counter() - t0, 1)
    rep["import"] = r
    rep["scan_info"] = {k: v for k, v in (getattr(store_of(e.field(r["node"])), "scan_info", {}) or {}).items()
                        if k != "eye_c"}
    step(f"{asset}: imported in {rep['import_s']} s: {json.dumps(rep['scan_info'])}")
    panels, failed = [], 0
    for label, kw in VARIANTS:
        node = r["node"]
        if kw:
            node = e.field_skin_adjust(node, **kw)["node"]
        step(f"{asset}: render {label}")
        try:
            t1 = time.perf_counter()
            img = render(e, node, out, f"{asset}_{label.split()[0]}", spp)
            rep.setdefault("render_s", {})[label] = round(time.perf_counter() - t1, 1)
            panels.append((label, img))
            one = out / f"{asset}_{label.split()[0]}.jpg"  # each picture as soon as it exists (a later hang keeps it)
            _save(one, img)
            _log_shot(f"scan_skin_{asset}_{label.split()[0]}", one)
        except Exception as ex:  # noqa: BLE001 - a failed render is reported, the others still run
            failed += 1
            print(f"SCAN_FAIL {asset} {label}: {type(ex).__name__}: {ex}", flush=True)
        if kw:
            e.undo()
    if panels:
        h = min(p[1].shape[0] for p in panels) // 2
        strip = np.concatenate([p[1][::2, ::2][:h] for p in panels], 1)
        path = out / f"{asset}_sheet.jpg"
        _save(path, strip)
        _log_shot(f"scan_skin_{asset}", path)
    print("SCAN_SKIN " + json.dumps(rep, default=str), flush=True)
    return 1 if failed or not panels else 0


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    spp = int(os.environ.get("SCAN_SPP", "256"))
    code = 0
    # the heads to render: env SCAN_ASSET, else the line in scan_skin_shots.assets (a dispatched cmd takes no arguments)
    assets = os.environ.get("SCAN_ASSET") or (HERE / "scan_skin_shots.assets").read_text().strip()
    for asset in assets.split(","):
        try:
            code |= one_asset(asset.strip(), out, spp)
        except Exception as ex:  # noqa: BLE001 - one scan failing (file missing here) must not hide the others
            import traceback

            traceback.print_exc(file=sys.stdout)
            print(f"SCAN_FAIL {asset}: {type(ex).__name__}: {ex}", flush=True)
            code = 1
    return code


if __name__ == "__main__":
    import faulthandler
    import traceback

    faulthandler.enable(file=sys.stdout, all_threads=True)
    faulthandler.dump_traceback_later(900, repeat=True, file=sys.stdout)  # a hang says where, every 15 minutes
    try:
        code = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("scan-skin-out"))
    except BaseException:  # noqa: BLE001
        traceback.print_exc(file=sys.stdout)
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    faulthandler.disable()
    os._exit(code)
