#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the Splat Painter add-on: copy blender/splat_painter plus its bundled copy of
the paint engine (src/splatchar/paint, minus the USD-dependent commands) into a
folder and a zip that Blender installs (Edit > Preferences > Get Extensions >
Install from Disk, or Add-ons > Install for legacy installs).

    python scripts/build_blender_addon.py            # -> dist/splat_painter-<version>.zip
    python scripts/build_blender_addon.py --dir-only # -> dist/splat_painter/ (for tests)
"""

from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADDON = ROOT / "blender" / "splat_painter"
ENGINE = ROOT / "src" / "splatchar" / "paint"
SKIP = {
    "commands.py",
    "model_io.py",
    "view.py",
}  # need USD / scipy / the mesh rasterizer: reached through the CLI sidecar
APPEARANCE = ROOT / "src" / "splatchar" / "appearance"
SHARED = ("lighting.py", "shading.py", "color.py")  # numpy-only: the lit preview uses the shared model


def build(out_dir: Path, zip_it: bool = True) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "splat_painter"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ADDON, dst, ignore=shutil.ignore_patterns("__pycache__", "paint", "appearance"))
    (dst / "paint").mkdir()
    for f in sorted(ENGINE.glob("*.py")):
        if f.name not in SKIP:
            shutil.copy2(f, dst / "paint" / f.name)
    (dst / "appearance").mkdir()
    (dst / "appearance" / "__init__.py").write_text(
        "# SPDX-License-Identifier: GPL-3.0-or-later\n"
        '"""Bundled copy of splatchar.appearance lighting and shading (the shared skin model)."""\n'
    )
    for name in SHARED:
        shutil.copy2(APPEARANCE / name, dst / "appearance" / name)
    shutil.copy2(ROOT / "LICENSE", dst / "LICENSE")
    if not zip_it:
        return dst
    version = re.search(r'^version = "([^"]+)"', (ADDON / "blender_manifest.toml").read_text(), re.M).group(1)
    zpath = out_dir / f"splat_painter-{version}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dst.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f.relative_to(out_dir))
    return zpath


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(ROOT / "dist"))
    ap.add_argument("--dir-only", action="store_true")
    a = ap.parse_args()
    print(build(Path(a.out_dir), zip_it=not a.dir_only))


if __name__ == "__main__":
    main()
