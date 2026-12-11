# SPDX-License-Identifier: GPL-3.0-or-later
"""Sound gate (phase 1): objects of five materials dropped on a concrete floor, rendered to stems.

``python -m orrunfx.audio.modal.gate --out DIR`` writes the stems, events and
a report. The numbers are checked by tests; whether it *sounds* right is
Tora's call, so the gate ends with a listening check.
"""

from __future__ import annotations

import argparse
import json
import sys

from ...scene.scene import RigidBox, Scene, Settings
from .render import SoundSettings, simulate_and_render

# name: (position, half extents, material); spaced so they never touch each other
OBJECTS = {
    "steel_bar": ((-0.6, 0.0, 0.30), (0.15, 0.015, 0.015), "steel"),
    "aluminium_plate": ((-0.1, 0.0, 0.45), (0.10, 0.10, 0.003), "aluminium"),
    "wood_plank": ((0.4, 0.0, 0.60), (0.20, 0.05, 0.01), "wood"),
    "glass_slab": ((0.9, 0.0, 0.25), (0.08, 0.05, 0.005), "glass"),
    "ceramic_tile": ((1.4, 0.0, 0.35), (0.075, 0.075, 0.004), "ceramic"),
}


def scene(device: str | None = None) -> Scene:
    from .materials import acoustic

    s = Scene(settings=Settings(fps=24.0, device=device))
    for name, (pos, he, mat) in OBJECTS.items():
        s.rigid_boxes.append(RigidBox(name, pos, he, density=acoustic(mat).density))
    return s


def materials() -> dict[str, str]:
    return {n: m for n, (_, _, m) in OBJECTS.items()}


def run(out: str, seconds: float = 2.0, device: str | None = None, bits: int | str = 24) -> dict:
    return simulate_and_render(scene(device), seconds, out, materials(), SoundSettings(bits=bits))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="sound_gate")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--device", default=None, help="cpu or cuda:0 (default: the GPU when there is one)")
    p.add_argument("--float", action="store_true", help="32-bit float stems in pascals instead of 24-bit")
    a = p.parse_args(argv)
    report = run(a.out, a.seconds, a.device, "float" if a.float else 24)
    json.dump({k: report[k] for k in ("events", "impacts", "device", "seconds", "modes", "peak_pa", "gain")}, sys.stdout,
              indent=1)  # fmt: skip
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
