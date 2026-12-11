# SPDX-License-Identifier: GPL-3.0-or-later
"""Sound gate: everyday-sized objects of six materials dropped one at a time, and one dragged.

``python -m orrunfx.audio.modal.gate --out DIR`` renders each object in its own
scene (its stems go in ``DIR/<object>/``), then lays the clips end to end in
``DIR/sequence.wav`` with ``DIR/sequence.csv`` saying what is heard when. The
numbers are checked by tests and against reference recordings; whether it
*sounds* right is judged by ear in the tuning phase.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ...scene.scene import RigidBox, Scene, Settings
from .. import wav
from .render import SoundSettings, simulate_and_render, spectral_centroid

# name: (position, half extents, material, initial velocity, floor material)
OBJECTS = {
    "steel_bar": ((0, 0, 0.5), (0.30, 0.015, 0.015), "steel", (0, 0, 0), "concrete"),
    "aluminium_sheet": ((0, 0, 0.5), (0.25, 0.25, 0.0015), "aluminium", (0, 0, 0), "concrete"),
    "wood_plank": ((0, 0, 0.5), (0.50, 0.075, 0.012), "wood", (0, 0, 0), "concrete"),
    "glass_pane": ((0, 0, 0.3), (0.20, 0.15, 0.003), "glass", (0, 0, 0), "concrete"),
    "ceramic_tile": ((0, 0, 0.4), (0.15, 0.15, 0.004), "ceramic", (0, 0, 0), "concrete"),
    "plastic_crate": ((0, 0, 0.5), (0.20, 0.15, 0.10), "plastic", (0, 0, 0), "concrete"),
    "wood_block_on_wood_floor": ((0, 0, 0.5), (0.10, 0.06, 0.04), "wood", (0, 0, 0), "wood"),
    "steel_plate_dragged": ((0, 0, 0.0105), (0.10, 0.10, 0.01), "steel", (2.5, 0, 0), "concrete"),
}
GAP = 0.4  # s of silence between clips


def scene(name: str, device: str | None = None) -> Scene:
    from .materials import acoustic

    pos, he, mat, vel, _ = OBJECTS[name]
    s = Scene(settings=Settings(fps=24.0, device=device))
    s.rigid_boxes.append(RigidBox(name, pos, he, density=acoustic(mat).density, velocity=vel))
    return s


def run(out: str, seconds: float = 1.5, device: str | None = None, bits: int | str = 24, room: str | None = "room",
        objects: list[str] | None = None, max_modes: int = 96, floor_cells: int = 14) -> dict:  # fmt: skip
    out_dir = Path(out)
    report: dict = {"objects": {}}
    clips = []
    for name in objects or list(OBJECTS):
        mat, floor = OBJECTS[name][2], OBJECTS[name][4]
        s = SoundSettings(bits="float", room=room, static_material=floor, max_modes=max_modes, floor_cells=floor_cells)
        r = simulate_and_render(scene(name, device), seconds, out_dir / name, {name: mat}, s)
        x, rate = wav.read(out_dir / name / ("mix_room.wav" if room else "mix.wav"))
        clips.append((name, x[:, 0]))
        report["objects"][name] = {k: r[k] for k in ("impacts", "slides", "rolls", "modes", "peak_pa", "brightness_hz", "seconds")}
        report["objects"][name]["mix_brightness_hz"] = spectral_centroid(x[:, 0], rate)
        report["device"] = r["device"]
    gap = np.zeros(int(GAP * 48_000))
    rows, t = [], 0.0
    parts = []
    for name, x in clips:
        rows.append((f"{t:.3f}", name, OBJECTS[name][2], OBJECTS[name][4]))
        parts += [x, gap]
        t += (len(x) + len(gap)) / 48_000
    seq = np.concatenate(parts) if parts else np.zeros(1)
    peak = float(np.abs(seq).max(initial=0.0))
    report["gain"] = 10 ** (-1 / 20) / peak if peak > 0 else 1.0
    wav.write(out_dir / "sequence.wav", seq * report["gain"], 48_000, bits)
    with open(out_dir / "sequence.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "object", "material", "floor"])
        w.writerows(rows)
    (out_dir / "gate_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="sound_gate")
    p.add_argument("--seconds", type=float, default=1.5)
    p.add_argument("--device", default=None, help="cpu or cuda:0 (default: the GPU when there is one)")
    p.add_argument("--dry", action="store_true", help="no room: the bare stems")
    p.add_argument("--objects", default="", help=f"comma-separated subset of: {', '.join(OBJECTS)}")
    a = p.parse_args(argv)
    names = [n for n in a.objects.split(",") if n] or None
    unknown = sorted(set(names or []) - set(OBJECTS))
    if unknown:
        p.error(f"unknown objects {unknown}")
    report = run(a.out, a.seconds, a.device, room=None if a.dry else "room", objects=names)
    json.dump(report, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
