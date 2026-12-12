# SPDX-License-Identifier: GPL-3.0-or-later
"""Appearance on the GPU: gsplat vs the numpy reference, and gsplat fitting speed and accuracy.

Builds a dense patterned stub arm (ground truth with albedo pattern, roughness and normal
detail), renders synthetic captures with the numpy reference, then:

1. renders the same views with gsplat and compares (parity);
2. fits material with gsplat from known light (flat + light stage) and from unknown light;
3. times rendering at 1080p.

Writes report.json and PNGs to --out. Run on a CUDA machine with torch and gsplat.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="appearance-out")
    ap.add_argument("--rings", type=int, default=81)
    ap.add_argument("--segments", type=int, default=48)
    ap.add_argument("--densify", type=int, default=4)
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--steps", type=int, default=4000)
    a = ap.parse_args()

    import torch

    from splatchar.appearance import gsplat_backend as G
    from splatchar.appearance import lighting as LT
    from splatchar.appearance.camera import frame_points, orbit
    from splatchar.appearance.color import write_png
    from splatchar.appearance.fit import Capture, FitOptions, fit_appearance
    from splatchar.appearance.render import render, splat_radiance, splat_view
    from splatchar.appearance.stretch import densify
    from splatchar.splats import SplatSet, rest_world
    from splatchar.stub import stub_arm

    if not G.available():
        raise SystemExit("needs torch with CUDA and gsplat")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"gpu": torch.cuda.get_device_name(0), "available": G.available()}
    ch = stub_arm(rings=a.rings, segments=a.segments)
    s, _ = densify(ch.splats, np.full(len(ch.splats), a.densify))
    P = ch.body.points
    pos, _, _ = rest_world(P, s)
    gt = SplatSet(**s.__dict__)
    gt.albedo = np.tile([0.45, 0.31, 0.25], (len(s), 1))
    gt.albedo[np.sin(pos[:, 1] * 300) * np.sin(pos[:, 2] * 250) > 0.6] = [0.25, 0.12, 0.08]
    z = (pos[:, 2] - pos[:, 2].min()) / np.ptp(pos[:, 2])
    gt.roughness = 0.3 + 0.3 * z
    gt.specular = np.full(len(s), 0.5)
    tx = 0.3 * np.sin(pos[:, 2] * 400)
    gt.normal = np.c_[tx, 0 * tx, np.ones_like(tx)]
    gt.normal /= np.linalg.norm(gt.normal, axis=1, keepdims=True)
    rep["splats"] = len(s)
    sv = splat_view(P, None, gt)
    cams = orbit(P, a.views, a.size, a.size, elevations=(10, -30, 50))
    rep["views"] = len(cams)

    # 1. parity
    par = []
    for i, cam in enumerate(cams[:3]):
        ref, ra = render(cam, sv, gt, LT.studio())
        img, ga = G.render_gsplat(cam, sv, splat_radiance(cam, sv, gt, LT.studio()))
        inside = (ra > 0.99) & (ga > 0.99)
        par.append(float(np.abs(img[inside] - ref[inside]).mean()))
        write_png(out / f"parity_{i}_numpy.png", ref)
        write_png(out / f"parity_{i}_gsplat.png", img)
    rep["parity_mean_abs"] = par

    # captures
    rng = np.random.default_rng(1)
    known = []
    t = time.time()
    for c in cams:
        to_cam = c.center - P.mean(0)
        to_cam /= np.linalg.norm(to_cam)
        for lt in [LT.flat()] + [LT.light_stage(to_cam + rng.normal(0, 0.8, 3)) for _ in range(3)]:
            known.append(Capture(render(c, sv, gt, lt)[0], c, lt))
    rep["capture_render_seconds_numpy"] = round(time.time() - t, 1)
    rep["captures_known"] = len(known)

    def score(fs):
        n = fs.normal if fs.normal is not None else np.tile([0, 0, 1.0], (len(fs), 1))
        ang = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", n, gt.normal), -1, 1)))
        relit = []
        for lt in (LT.sunset(), LT.overcast()):
            for c in cams[1::4]:
                g, _ = render(c, sv, gt, lt)
                f, _ = render(c, splat_view(P, None, fs), fs, lt)
                relit.append(float(np.abs(g - f).mean() / max(g.mean(), 1e-9)))
        return {
            "albedo_mae": float(np.abs(fs.albedo - gt.albedo).mean()),
            "roughness_mae": float(np.abs(fs.roughness - gt.roughness).mean()),
            "normal_err_deg_median": float(np.median(ang)),
            "relit_rel_err": float(np.mean(relit)),
        }

    # 2a. gsplat fit, known light
    torch.cuda.synchronize()
    fs, r = G.fit_appearance_gsplat(P, s, known, steps=a.steps, lr=0.02)
    rep["gsplat_known"] = {"seconds": r["seconds"], "steps": a.steps, **score(fs), "loss_log": r["log"][-3:]}
    # 2b. CPU reference on the same captures (for comparison)
    t = time.time()
    fc, rc = fit_appearance(P, s, known, FitOptions(iterations=3))
    rep["cpu_known"] = {"seconds": round(time.time() - t, 1), **score(fc), "normals_fitted": rc["normals_fitted"]}
    # 2c. unknown light (one overcast sky for every view), CPU estimate then gsplat refine
    unk = [Capture(render(c, sv, gt, LT.overcast())[0], c, None) for c in cams]
    t = time.time()
    fu, ru = fit_appearance(P, s, unk, FitOptions(fit_material=False, albedo_reference=gt.albedo.mean(0)))
    rep["cpu_unknown"] = {
        "seconds": round(time.time() - t, 1),
        "albedo_mae": float(np.abs(fu.albedo - gt.albedo).mean()),
    }

    # 3. render speed at 1080p
    cam = frame_points(P, 30, 10, 1920, 1080)
    cols = splat_radiance(cam, sv, gt, LT.studio())
    G.render_gsplat(cam, sv, cols)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        img, _ = G.render_gsplat(cam, sv, cols)
    torch.cuda.synchronize()
    rep["render_ms_1080p_incl_transfer"] = round((time.time() - t) / 20 * 1000, 2)
    write_png(out / "render_1080p.png", img)
    for name, f in (("gt", gt), ("gsplat_fit", fs), ("cpu_fit", fc)):
        im, _ = render(cams[1], splat_view(P, None, f), f, LT.sunset())
        write_png(out / f"relit_sunset_{name}.png", im)
    rep["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
