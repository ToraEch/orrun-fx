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


def full_body_timing(particles: int, level: str, device: str | None, frames: int = 24, **overrides) -> dict:
    """Wall time per frame on the full Z-Anatomy body walking (bench poses): the host's
    field rows, set_pose (rows upload, skinning, rest points, list refresh) and the
    solver's frame, separately. ``level`` is a FleshSettings preset."""
    import math
    import time

    import numpy as np
    import warp as wp

    from splatchar.bench import _poses, skin_triangles
    from splatchar.flesh import field as F
    from splatchar.flesh.solver import FleshSolver
    from splatchar.full_body import zanatomy_body
    from splatchar.sheet import seed_sheet
    from splatchar.surfels import triangle_areas

    detail = "background" if level in ("background", "crowd") else "full"
    if detail not in _BODY:
        try:
            _BODY[detail] = zanatomy_body(detail=detail) if detail != "full" else zanatomy_body()
        except TypeError:  # no reduced anatomy yet
            _BODY[detail] = _BODY.get("full") or zanatomy_body()
    ch = _BODY[detail]
    b = ch.body
    tris = skin_triangles(ch)
    spacing = math.sqrt(triangle_areas(b.points, tris).sum() / particles)
    sheet = seed_sheet(b.points, tris, spacing, b.joint_indices, b.joint_weights)
    t = time.perf_counter()
    sol = FleshSolver(FleshSettings.preset(level, **overrides))
    sol.build(ch, device, sheet=sheet)
    build_s = time.perf_counter() - t
    poses = _poses(ch, frames)
    rows_s = pose_s = sim_s = 0.0
    subs = []
    warm = 4
    for f in range(frames + warm):
        world = poses[f % frames]
        t0 = time.perf_counter()
        prims = F.posed_primitives(sol.muscle_field, world)
        t1 = time.perf_counter()
        sol.set_pose(world, prims=prims)
        wp.synchronize_device(sol.device)
        t2 = time.perf_counter()
        sol.step_frame()
        wp.synchronize_device(sol.device)
        t3 = time.perf_counter()
        if f >= warm:
            rows_s += t1 - t0
            pose_s += t2 - t1
            sim_s += t3 - t2
            subs.append(sol.last_substeps)
    # one more pass with per-stage timing (synchronised, so a little slower overall)
    sol.profile = {}
    for f in range(frames):
        sol.set_pose(poses[f % frames], prims=F.posed_primitives(sol.muscle_field, poses[f % frames]))
        sol.step_frame()
    stages = {k: round(float(np.sum(v)) / frames, 3) for k, v in sol.profile.items()}
    st = sol.stats()
    ms = lambda x: round(x / frames * 1e3, 2)  # noqa: E731
    return {
        "label": f"full body {level} {len(sheet) // 1000}k" + "".join(f" {k}={v}" for k, v in overrides.items()),
        "particles": len(sheet),
        "rows": st["primitives"],
        "region_rows": round(st["region_rows_per_particle_mean"], 1),
        "rows_per_particle": round(st["field_rows_per_particle_mean"], 1),
        "edge_iterations": st["edge_iterations"],
        "substeps_mean": round(float(np.mean(subs)), 2),
        "build_s": round(build_s, 2),
        "host_rows_ms": ms(rows_s),
        "set_pose_gpu_ms": ms(pose_s),
        "sim_ms": ms(sim_s),
        "finite": bool(np.isfinite(sol.points()).all()),
        "set_pose_stages_ms": stages,
    }


_BODY: dict = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="flesh_tuning.json")
    ap.add_argument("--quick", action="store_true", help="skip the sweep")
    a = ap.parse_args()
    results = []

    from splatchar.cloud.gpu_state import quiet, snapshot

    def go(label, settings=None, **kw):
        before = snapshot()
        r = run_gate(settings or FleshSettings(), a.device, **kw)
        row = {
            "label": label,
            "settings": r["settings"],
            **summary(r),
            "gpu_quiet": quiet(before, snapshot(), idle_check=False)["quiet"],
        }
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "settings"}), flush=True)

    # the full Z-Anatomy body on MHR (about 11k field rows): background (20k particles)
    # and hero (200k) sized skin sheets, at each level of detail
    cases = [
        (20_000, "background", {}),
        (20_000, "crowd", {}),
        (20_000, "hero", {}),
        (20_000, "far", {}),
        (200_000, "hero", {}),
        (200_000, "background", {}),
        (200_000, "crowd", {}),
    ]
    body_rows = []
    for n, level, kw in cases:
        before = snapshot("before")
        try:
            row = full_body_timing(n, level, a.device, **kw)
        except Exception as e:  # noqa: BLE001 (report, keep tuning)
            row = {"label": f"full body {level} {n // 1000}k {kw}", "error": repr(e)[:300]}
        q = quiet(before, snapshot("after"), idle_check=False)
        row["gpu_quiet"] = q["quiet"]
        if q["notes"]:
            row["gpu_notes"] = q["notes"]
        results.append(row)
        body_rows.append(row)
        print(json.dumps(row), flush=True)
    for i in range(0, len(body_rows), 3):
        print("::notice title=flesh full body::" + json.dumps(body_rows[i : i + 3]))
    for level in ("hero", "background", "crowd", "far"):
        go(f"gate {level} 117x64", FleshSettings.preset(level), rings=117, segments=64)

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
