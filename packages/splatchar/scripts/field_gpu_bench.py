# SPDX-License-Identifier: GPL-3.0-or-later
"""Experiment 5: field modeling speed, CPU (numpy, cutter culling) against GPU (Warp), on plates with
10, 100 and 400 cylindrical cutters. Measures one field evaluation of 1M points, a 512 px preview
(sphere tracing + shading) and the sampling half of a 1.5 mm mesh export. Writes JSON.

    python scripts/field_gpu_bench.py out.json [--counts 10 100 400] [--skip-cpu]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import numpy as np

from splatchar.model import view
from splatchar.model.contour import contour
from splatchar.model.gpu import GpuField, contour_gpu
from splatchar.model.recipe import Recipe


def plate(n: int) -> Recipe:
    r = Recipe()
    r.add("plate", {"kind": "box", "size": [0.3, 0.3, 0.02]})
    k = int(np.ceil(np.sqrt(n)))
    pitch = 0.28 / k
    kids = ["plate"]
    for i in range(n):
        x, y = -0.14 + pitch * (i % k + 0.5), -0.14 + pitch * (i // k + 0.5)
        node = {"kind": "cylinder", "radius": pitch * 0.3, "height": 0.05, "transform": {"translate": [x, y, 0]}}
        r.nodes[f"h{i}"] = node  # bulk build: skip per-edit checks
        kids.append(f"h{i}")
    r.add("cut", {"kind": "subtract", "children": kids, "blend": "chamfer", "radius": 0.001}, make_root=True)
    return r


def gpu_load() -> dict:
    """What else is on the GPU right now: utilisation, memory in use and every compute process, so a
    busy card (another job, a desktop, a second pod user) shows up next to the timings."""
    q = ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,clocks.sm,temperature.gpu",
         "--format=csv,noheader,nounits"]  # fmt: skip
    try:
        gpu = subprocess.run(q, capture_output=True, text=True, timeout=10).stdout.strip()
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e)}
    return {"gpu": gpu, "compute_apps": [a for a in apps.splitlines() if a], "own_pid": __import__("os").getpid()}


def timed(fn, repeat: int = 1):
    fn()  # warm up (kernel compile, caches)
    t = time.perf_counter()
    for _ in range(repeat):
        out = fn()
    return (time.perf_counter() - t) / repeat, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--counts", type=int, nargs="+", default=[10, 100, 400])
    ap.add_argument("--skip-cpu", action="store_true")
    a = ap.parse_args()
    pts = np.random.default_rng(1).uniform(-0.15, 0.15, (1_000_000, 3)) * [1, 1, 0.1]
    res = {"gpu_load_before": gpu_load()}
    for n in a.counts:
        r = plate(n)
        g = GpuField(r)
        row = {"cutters": n, "device": g.device, "gpu_load_at_start": gpu_load()}
        row["gpu_eval_1M_s"], dg = timed(lambda g=g: g.distance(pts), 3)
        row["gpu_preview_512_s"], _ = timed(lambda r=r: view.render(r, None, "three_quarter", 512, gpu=True), 3)
        lo, hi = r.bounds()
        row["gpu_sample_cpu_contour_1.5mm_s"], _ = timed(
            lambda g=g, lo=lo, hi=hi: contour(g.distance, g.gradient, lo, hi, 0.0015)
        )
        row["gpu_export_1.5mm_s"], (v, f) = timed(lambda g=g, lo=lo, hi=hi: contour_gpu(g, lo, hi, 0.0015), 3)
        row["tris"] = len(f)
        row["surface_err_max_m"] = float(np.abs(r.distance(v[:: max(1, len(v) // 20000)])).max())
        row["gpu_export_0.5mm_s"], (_, f5) = timed(lambda g=g, lo=lo, hi=hi: contour_gpu(g, lo, hi, 0.0005))
        row["tris_0.5mm"] = len(f5)
        if not a.skip_cpu:
            row["cpu_eval_1M_s"], dc = timed(lambda r=r: r.distance(pts))
            row["cpu_preview_512_s"], _ = timed(lambda r=r: view.render(r, None, "three_quarter", 512))
            row["cpu_export_1.5mm_s"], _ = timed(
                lambda r=r, lo=lo, hi=hi: contour(r.distance, r.gradient, lo, hi, 0.0015)
            )
            near = np.abs(dg) < 0.0015  # CPU culling clamps values deeper than 2 mm inside
            row["max_diff_near_surface_m"] = float(np.abs(dc[near] - dg[near]).max())
        row["gpu_load_at_end"] = gpu_load()
        res[n] = row
        print(json.dumps(row), flush=True)
    res["gpu_load_after"] = gpu_load()
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
