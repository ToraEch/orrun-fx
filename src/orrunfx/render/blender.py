# SPDX-License-Identifier: GPL-3.0-or-later
"""Render an orrun-fx cache in Blender Cycles from the command line.

    orrunfx-blender shot.usda --out renders/shot_#### --frames 1-48 --samples 256
    orrunfx-blender shot.usda --blend shot.blend --no-render     # build the scene to light by hand
    orrunfx-blender out/gas --out renders/fire_####               # smoke and fire (export_gas_sequence folder)

Finds Blender (``--blender``, env ``ORRUNFX_BLENDER``, PATH, then the usual install folders), and runs
``blender_scene.py`` inside it in the background. Cycles uses the GPU when Blender finds one.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCENE_SCRIPT = Path(__file__).with_name("blender_scene.py")
PYRO_SCRIPT = Path(__file__).with_name("blender_pyro.py")


def _version_key(path: str) -> tuple:
    digits = "".join(c if c.isdigit() or c == "." else " " for c in path).split()
    return tuple(int(p) for d in digits for p in d.split(".") if p) or (0,)


def candidates(env: dict | None = None, platform: str | None = None) -> list[str]:
    """Places Blender usually lives, best first (newest version first within a folder)."""
    env = os.environ if env is None else env
    platform = platform or sys.platform
    out: list[str] = []
    if env.get("ORRUNFX_BLENDER"):
        out.append(env["ORRUNFX_BLENDER"])
    found = shutil.which("blender")
    if found:
        out.append(found)
    if platform.startswith("win"):
        roots = [env.get("ProgramFiles", r"C:\Program Files"), env.get("LOCALAPPDATA", "")]
        pats = [os.path.join(r, "Blender Foundation", "Blender*", "blender.exe") for r in roots if r]
        pats.append(os.path.join(env.get("LOCALAPPDATA", ""), "Programs", "Blender*", "blender.exe"))
        pats.append(os.path.join(env.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                                 "Steam", "steamapps", "common", "Blender", "blender.exe"))  # fmt: skip
    elif platform == "darwin":
        pats = ["/Applications/Blender*.app/Contents/MacOS/Blender"]
    else:
        pats = ["/opt/blender*/blender", os.path.expanduser("~/blender*/blender"), "/snap/bin/blender"]
    for pat in pats:
        out += sorted(glob.glob(pat), key=_version_key, reverse=True)
    return list(dict.fromkeys(out))


def installed(env: dict | None = None, platform: str | None = None) -> str | None:
    """The user's own Blender (not the copy Orrun FX setup downloads), or None. The Components window
    shows it as found, so setup only offers to download Blender when there is none."""
    from ..components.store import bundled_home, components_home

    ours = [h.resolve() for h in (components_home(), bundled_home()) if h is not None]
    for c in candidates(env, platform):
        p = Path(c)
        if p.is_file() and not any(h in p.resolve().parents for h in ours):
            return c
    return None


def find_blender(explicit: str | None = None, env: dict | None = None, platform: str | None = None) -> str:
    if explicit:
        if not Path(explicit).is_file():
            raise FileNotFoundError(f"Blender not found at {explicit}")
        return explicit
    for c in candidates(env, platform):
        if Path(c).is_file():
            return c
    raise FileNotFoundError("Blender not found: install Blender 4.2 or newer, or pass --blender / set ORRUNFX_BLENDER")


def command(blender: str, cache: str, *, out: str, frames: str = "all", samples: int = 256,
            res: str = "1920x1080", device: str = "AUTO", blend: str = "", no_render: bool = False) -> list[str]:  # fmt: skip
    pyro = Path(cache).is_dir()  # a smoke and fire folder (pyro.json + gas_####.vdb)
    cmd = [blender, "--background", "--factory-startup", "--python", str(PYRO_SCRIPT if pyro else SCENE_SCRIPT), "--",
           "--dir" if pyro else "--cache", str(Path(cache).resolve()), "--out", out, "--frames", frames,
           "--samples", str(samples), "--res", res, "--device", device]  # fmt: skip
    if blend:
        cmd += ["--blend", str(Path(blend).resolve())]
    if no_render:
        cmd.append("--no-render")
    return cmd


def main(argv: list[str] | None = None, run=subprocess.run) -> int:
    p = argparse.ArgumentParser(prog="orrunfx-blender", description="Render an orrun-fx cache in Blender Cycles.")
    p.add_argument("cache", help="a .usda cache from export_cache, or a smoke and fire folder from export_gas_sequence")
    p.add_argument("--out", default="", help="output images; #### is the frame (default: renders/<cache>_####)")
    p.add_argument("--frames", default="all", help='"all", "12", "1-48", "1-48x2" or "3 4 8"')
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--res", default="1920x1080")
    p.add_argument("--device", default="AUTO", choices=["AUTO", "GPU", "CPU"])
    p.add_argument("--blend", default="", help="also save the built scene as a .blend")
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--blender", default=None, help="path to blender(.exe)")
    a = p.parse_args(argv)
    if Path(a.cache).is_dir():
        if not (Path(a.cache) / "pyro.json").is_file():
            p.error(f"{a.cache} has no pyro.json (write it with export_gas_sequence)")
    elif not Path(a.cache).is_file():
        p.error(f"no cache at {a.cache}")
    if a.no_render and not a.blend:
        p.error("--no-render needs --blend (otherwise nothing is written)")
    out = a.out or str(Path("renders") / f"{Path(a.cache).stem}_####")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    try:
        blender = find_blender(a.blender)
    except FileNotFoundError as exc:
        print(f"orrunfx-blender: {exc}", file=sys.stderr)
        return 2
    cmd = command(blender, a.cache, out=str(Path(out).resolve()), frames=a.frames, samples=a.samples, res=a.res,
                  device=a.device, blend=a.blend, no_render=a.no_render)  # fmt: skip
    return run(cmd).returncode


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
