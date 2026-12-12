# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulate pyro presets for the look test and write them as VDB folders for blender_pyro.py.

    python examples/pyro_look/pyro_sim.py --presets campfire explosion --detail 2 --end 72 --every 12 \
        --out out/pyro --device cuda:0

Each preset goes to out/pyro/<preset>/ (gas_####.vdb + pyro.json); render with
``orrunfx-blender out/pyro/<preset>`` or blender_pyro.py directly. A crate sits beside the fire, coupled
both ways, so the look test also shows smoke flowing around a solid.
"""

from __future__ import annotations

import argparse
import json
import time

from orrunfx.core.commands import Engine


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--presets", nargs="+", default=["campfire", "explosion", "smoke_column"])
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--detail", type=float, default=2.0)
    p.add_argument("--end", type=int, default=72)
    p.add_argument("--every", type=int, default=12)
    p.add_argument("--out", default="out/pyro")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no-crate", action="store_true")
    a = p.parse_args(argv)
    report = {}
    for preset in a.presets:
        e = Engine()
        e.new_scene()
        e.set_settings(device=a.device)
        made = e.create_pyro(preset=preset, name=preset.split("_")[0], scale=a.scale, detail=a.detail)
        if not a.no_crate:
            lo, hi = made["domain"]["lo"], made["domain"]["hi"]
            side = 0.06 * (hi[0] - lo[0])
            e.create_object(kind="rigid_box", name="crate", position=[0.28 * (hi[0] - lo[0]), 0.0, side],
                            half_extents=[side, side, side], density=400.0)
            e.set_coupling(source="rigid", target="gas", mode="lagged")
        t = time.time()
        r = e.export_gas_sequence(folder=f"{a.out}/{preset}", end=a.end, every=a.every)
        stats = e.get_scene_stats()
        report[preset] = {"seconds": round(time.time() - t, 1), "frames": r["frames"], "stats": stats}
        print(f"{preset}: {a.end} frames in {report[preset]['seconds']} s -> {r['folder']}", flush=True)
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
