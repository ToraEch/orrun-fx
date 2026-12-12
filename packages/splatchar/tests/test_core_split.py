# SPDX-License-Identifier: GPL-3.0-or-later
"""The light core imports with torch, gsplat, scipy, mcp and Pillow missing, and never loads an extra.

Orrun FX freezes the core into its app, where none of the heavy packages exist. Each check runs in
a fresh interpreter with those packages blocked, so a module-level ``import torch`` anywhere fails here.
"""

from __future__ import annotations

import json
import pkgutil
import subprocess
import sys
import textwrap
from importlib import resources

import pytest

import splatchar
from splatchar.core import CORE_MODULES, EXTRAS, HEAVY_IMPORTS

BLOCKER = textwrap.dedent(
    """
    import importlib, json, sys
    BLOCK = set(sys.argv[1].split(","))

    class Blocked:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCK:
                raise ImportError(f"{name} is blocked (heavy import in the light core)")

    sys.meta_path.insert(0, Blocked())
    failed, loaded = {}, set()
    for m in sys.argv[2].split(","):
        try:
            importlib.import_module(m)
        except Exception as e:  # noqa: BLE001
            failed[m] = repr(e)
    loaded = sorted(n for n in sys.modules if n.split(".")[0] in BLOCK)
    print(json.dumps({"failed": failed, "heavy_loaded": loaded, "modules": sorted(sys.modules)}))
    """
)


def _run(modules: list[str]) -> dict:
    out = subprocess.run(
        [sys.executable, "-c", BLOCKER, ",".join(HEAVY_IMPORTS), ",".join(modules)],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def _all_modules() -> list[str]:
    return ["splatchar"] + [m.name for m in pkgutil.walk_packages(splatchar.__path__, "splatchar.")]


def test_core_imports_without_heavy_packages_or_extras():
    r = _run(list(CORE_MODULES))
    assert r["failed"] == {}
    assert r["heavy_loaded"] == []
    extras = [m for m in r["modules"] if any(m == e or m.startswith(e + ".") for e in EXTRAS)]
    assert extras == [], f"the core pulled in extras: {extras}"


def test_every_module_keeps_heavy_imports_lazy():
    r = _run(_all_modules())
    assert r["failed"] == {}
    assert r["heavy_loaded"] == []


@pytest.mark.parametrize(
    "name", sorted(p.name for p in resources.files("splatchar").joinpath("data").iterdir() if p.name.endswith(".json"))
)
def test_data_notice_names_each_file_and_its_licence(name):
    notice = resources.files("splatchar").joinpath("data").joinpath("NOTICE.md").read_text(encoding="utf-8")
    licence = json.loads(resources.files("splatchar").joinpath("data").joinpath(name).read_text(encoding="utf-8"))[
        "license"
    ]
    row = next((line for line in notice.splitlines() if line.startswith(f"| `{name}` |")), None)
    assert row is not None, f"{name} is missing from data/NOTICE.md"
    assert licence.split()[0] in row
