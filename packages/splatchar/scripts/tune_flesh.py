# SPDX-License-Identifier: GPL-3.0-or-later
"""Tune and time the fat and skin sim (phase 3). Run on a GPU pod by the gpu-tests workflow.

Prints the results as a few GitHub ``::notice::`` lines (GitHub keeps at most 10 per
step; they are readable from the check run's annotations) and writes every result to
``--out`` as JSON.

    python scripts/tune_flesh.py --device cuda:0 --out flesh_tuning.json
"""

from __future__ import annotations

import argparse
import itertools
import json

from splatchar.flesh.gate import run_gate
from splatchar.flesh.solver import FleshSettings

KEYS = ("stretch_ratio", "mean_slide_mm", "jiggle_mm", "settle_s", "jitter_mm", "max_anchor_dist_mm")


def summary(r: dict) -> dict:
    m = r["metrics"]
    return {
        "passed": r["passed"],
        "particles": r["particles"],
        "sim_ms": round(r["sim_ms_per_frame"], 3),
        **{k: round(m[k], 4) for k in KEYS},
    }


def full_body_timing(spacing: float, device: str | None, frames: int = 24) -> dict:
    """Wall time per frame on the full body: set_pose (rig + field rows on the host,
    skinning on the device) and the solver's substeps, separately."""
    import time

    import numpy as np
    import warp as wp

    from splatchar.flesh.solver import FleshSolver
    from splatchar.full_body import zanatomy_body
    from splatchar.sheet import seed_sheet
    from splatchar.skinning import axis_angle, rotate_about_joint, world_transforms

    ch = zanatomy_body()
    b = ch.body
    fc, fi = np.asarray(b.face_counts), np.asarray(b.face_indices)
    tris, o = [], 0
    for c in fc:
        f = fi[o : o + c]
        o += c
        tris += [[f[0], f[j], f[j + 1]] for j in range(1, c - 1)]
    sheet = seed_sheet(b.points, np.array(tris), spacing, b.joint_indices, b.joint_weights)
    t = time.perf_counter()
    sol = FleshSolver()
    sol.build(ch, device, sheet=sheet)
    build_s = time.perf_counter() - t
    sk = ch.skeleton
    joint = next(j for j in sk.joints if j in ("l_lowarm", "lowerarm01.L") or "forearm" in j.lower())
    pose_s = sim_s = 0.0
    for f in range(frames + 1):
        ang = np.radians(90.0) * min(f / 8, 1.0)
        world = world_transforms(sk, rotate_about_joint(sk, {joint: axis_angle([1.0, 0.0, 0.0], ang)}))
        t = time.perf_counter()
        sol.set_pose(world)
        wp.synchronize_device(sol.device)
        t2 = time.perf_counter()
        sol.step_frame()
        wp.synchronize_device(sol.device)
        if f > 1:
            pose_s += t2 - t
            sim_s += time.perf_counter() - t2
    n = frames - 1
    st = sol.stats()
    return {
        "label": f"full body {spacing * 1000:.0f} mm",
        "particles": len(sheet),
        "rows": st["primitives"],
        "rows_per_particle": round(st["field_rows_per_particle_mean"], 1),
        "edge_iterations": st["edge_iterations"],
        "build_s": round(build_s, 2),
        "set_pose_ms": round(pose_s / n * 1e3, 2),
        "sim_ms": round(sim_s / n * 1e3, 2),
        "finite": bool(np.isfinite(sol.points()).all()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="flesh_tuning.json")
    ap.add_argument("--quick", action="store_true", help="skip the sweep")
    a = ap.parse_args()
    results = []

    def go(label, settings=None, **kw):
        r = run_gate(settings or FleshSettings(), a.device, **kw)
        row = {"label": label, "settings": r["settings"], **summary(r)}
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "settings"}), flush=True)

    # the full Z-Anatomy body on MHR (about 11k field rows) on skin sheets
    for sp in (0.008, 0.004):
        try:
            row = full_body_timing(sp, a.device)
        except Exception as e:  # noqa: BLE001 (report, keep tuning)
            row = {"label": f"full body {sp * 1000:.0f} mm", "error": repr(e)[:200]}
        results.append(row)
        print(json.dumps(row), flush=True)
        print("::notice title=flesh full body::" + json.dumps(row))

    # scale: stub (464 points) up to a dense arm (~30k points)
    for rings, segs in ((29, 16), (117, 64), (233, 128)):
        go(f"scale {rings}x{segs}", rings=rings, segments=segs)
    go("scale 233x128 hold 4s", rings=233, segments=128, hold_s=4.0)
    for sp in (0.01, 0.006, 0.004):
        go(f"sheet {sp * 1000:.0f} mm", sheet_spacing=sp)
    for it in (16, 24):
        go(f"edge_it {it} 233x128", FleshSettings(edge_iterations=it), rings=233, segments=128)
    if not a.quick:
        grid = itertools.product((5.0, 7.0, 10.0), (0.12, 0.18, 0.3), (1.0, 1.5, 3.0))
        for nhz, zeta, shz in grid:
            go(f"n{nhz} z{zeta} s{shz}", FleshSettings(normal_hz=nhz, damping_ratio=zeta, slide_hz=shz))
        for sub in (8, 12, 24):
            go(f"substeps {sub}", FleshSettings(substeps=sub))
        for it in (4, 8, 12):
            go(f"edge_it {it} 117x64", FleshSettings(edge_iterations=it), rings=117, segments=64)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)
    cols = ("label", "passed", "particles", "sim_ms", *KEYS)
    rows = [[r[c] for c in cols] for r in results if "passed" in r]  # full-body rows have their own notice
    for i in range(0, len(rows), 8):
        print(f"::notice title=flesh tuning {i // 8 + 1}::" + json.dumps({"cols": cols, "rows": rows[i : i + 8]}))


if __name__ == "__main__":
    main()
