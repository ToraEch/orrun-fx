# -*- mode: python -*-
# SPDX-License-Identifier: GPL-3.0-or-later
# PyInstaller recipe for orrunfx.exe (one folder, no console).  pyinstaller packaging/orrunfx.spec
import importlib.util
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

here = os.path.dirname(os.path.abspath(SPEC))  # noqa: F821
datas, binaries, hidden = [], [], []
# Warp ships its native runtime and kernel sources; Newton loads solver modules and data by name.
for pkg in ("warp", "newton"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h
datas += collect_data_files("orrunfx")  # icons, themes, components.toml
# Warp loads its runtime (warp.dll / warp-clang.dll, or .so on Linux) from warp/bin by path, so
# PyInstaller's import analysis never sees it: copy the folder as it is.
warp_bin = os.path.join(os.path.dirname(importlib.util.find_spec("warp").origin), "bin")
datas += [(warp_bin, os.path.join("warp", "bin"))]
# The ZOZO cloth solver (downloaded by the setup window, not frozen in) imports these from our Python,
# so they ship with the app when the build environment has them (pip install .[zozo]).
for pkg in ("cbor2", "tqdm", "psutil", "PIL", "yaml", "tomli", "IPython", "ipywidgets", "pythreejs", "traitlets"):
    if importlib.util.find_spec(pkg) is not None:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hidden += h
# Characters (packages/splatchar, the light core only: numpy, Warp, USD). Its kernels compile from
# source like Orrun FX's, so it ships as .py; its data JSON files and their licence notice go too.
# The extras (torch, gsplat) never go into the app: they run in a python-tool component.
if importlib.util.find_spec("splatchar") is not None:
    d, b, h = collect_all("pxr")  # USD: the character package format; its plugins load plugInfo.json by path
    datas += d
    binaries += b
    hidden += h
    datas += collect_data_files("splatchar", includes=["data/*.json", "data/NOTICE.md"])
    hidden += collect_submodules("splatchar", filter=lambda n: not n.startswith("splatchar.mcp_server"))
hidden += collect_submodules("orrunfx") + collect_submodules("mcp", filter=lambda n: not n.startswith("mcp.cli")) + ["OpenGL.platform.win32", "OpenGL.arrays.numpymodule", "manifold3d"]

icon = os.path.join(here, "build", "orrunfx.ico")

a = Analysis(  # noqa: F821
    [os.path.join(here, "launch.py")],
    pathex=[os.path.join(here, "..", "src")],
    datas=datas,
    binaries=binaries,
    hiddenimports=hidden,
    excludes=["tkinter", "matplotlib", "pytest"],
    # Warp compiles kernels from their Python source, so packages that define kernels ship as .py files
    module_collection_mode={"warp": "py", "newton": "py", "orrunfx": "py", "splatchar": "py"},
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="orrunfx",
    console=False,
    icon=icon if os.path.exists(icon) else None,
    version=os.path.join(here, "build", "version.txt") if os.path.exists(os.path.join(here, "build", "version.txt")) else None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="orrunfx")  # noqa: F821
