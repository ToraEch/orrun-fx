# SPDX-License-Identifier: GPL-3.0-or-later
"""Posed field-riding skin on the full body: the phase 4 gate and a posed appearance fit.

Builds the Z-Anatomy-on-MHR full body with a skin sheet and sheet-bound surfels carrying a
known albedo pattern, then:

1. poses the skin with the flesh solver (``pose_skin``) in the gate's extreme poses (elbow,
   shoulder, hip and knee) and times it;
2. runs the relight check (three lightings x poses x two views, plus close-ups of the bent
   elbow and knee): holes, shading leak and posed splat growth;
3. densifies the skin for stretch over those poses and runs the relight check again;
4. renders captures of the rest pose and two bent poses under flat light and fits albedo
   back from them (gsplat when it is there, else the numpy solver), against the truth.

Writes report.json, the contact sheet and PNGs to --out.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def build(n_splats: int, spacing: float):
    from splatchar.appearance.raster import triangulate
    from splatchar.full_body import zanatomy_body
    from splatchar.sheet import bind_to_sheet, seed_sheet
    from splatchar.splats import quat_to_matrix, rest_world
    from splatchar.surfels import seed_surfels

    ch = zanatomy_body()
    b = ch.body
    tris = triangulate(b.face_counts, b.face_indices)
    s = seed_surfels(b.points, tris, n_splats)
    ch.sheet = seed_sheet(b.points, tris, spacing, b.joint_indices, b.joint_weights)
    pos, quat, scale = rest_world(b.points, s)
    # a pattern with detail at several scales, so a smeared or misplaced fit shows
    alb = np.tile([0.42, 0.30, 0.24], (len(pos), 1))
    alb[np.sin(pos[:, 0] * 90) * np.sin(pos[:, 2] * 70) > 0.55] = [0.22, 0.11, 0.07]
    alb[np.sin(pos[:, 1] * 40 + pos[:, 2] * 25) > 0.92] = [0.55, 0.20, 0.18]
    ch.splats = bind_to_sheet(
        ch.sheet, pos, quat_to_matrix(quat)[:, :, 2], scale, s.opacity, alb, roughness=s.roughness, specular=s.specular
    )
    return ch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="appearance-full-body")
    ap.add_argument("--splats", type=int, default=150_000)
    ap.add_argument("--spacing", type=float, default=0.008)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--fit-views", type=int, default=8)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default=None, help="Warp device for the flesh solver (default: CUDA if present)")
    a = ap.parse_args()

    from splatchar.appearance import lighting as LT
    from splatchar.appearance.bindings import make_view_fn, posed_nodes
    from splatchar.appearance.camera import orbit
    from splatchar.appearance.color import write_png
    from splatchar.appearance.fit import Capture, FitOptions, fit_appearance
    from splatchar.appearance.gate import default_poses, relight_check
    from splatchar.appearance.render import render, splat_radiance
    from splatchar.appearance.stretch import densify_sheet_for_stretch

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {}
    t = time.perf_counter()
    ch = build(a.splats, a.spacing)
    rep["build_s"] = round(time.perf_counter() - t, 1)
    rep["splats"], rep["sheet_particles"] = len(ch.splats), len(ch.sheet)
    print(json.dumps(rep), flush=True)

    # 1+2. the gate, posed by the flesh solver
    t = time.perf_counter()
    try:
        from splatchar.appearance import gsplat_backend as G

        renderer = "gsplat" if G.available() else "numpy"
    except ImportError:
        renderer = "numpy"
    rep["renderer"] = renderer

    def gate(tag):
        t = time.perf_counter()
        g = relight_check(ch, out / tag, size=a.size, device=a.device, renderer=renderer)
        r = {k: v for k, v in g.items() if k != "renders"}
        r["seconds"] = round(time.perf_counter() - t, 1)
        worst = {}
        for x in g["renders"]:
            worst[x["pose"]] = max(worst.get(x["pose"], 0.0), x["holes"])
        r["worst_holes_by_pose"] = worst
        print(json.dumps({tag: r}), flush=True)
        return r

    rep["gate"] = gate("gate")
    t = time.perf_counter()
    ch.splats, dens = densify_sheet_for_stretch(ch, list(default_poses(ch).values()), device=a.device)
    dens.pop("parent")
    dens["seconds"] = round(time.perf_counter() - t, 1)
    rep["densify"] = dens
    print(json.dumps(dens), flush=True)
    rep["gate_densified"] = gate("gate_densified")

    # 4. posed captures (of the densified skin) -> fit -> compare with the truth
    truth = ch.splats
    view_fn = make_view_fn(None, ch.sheet, fitting=True)
    poses = {k: v for k, v in default_poses(ch).items() if k in ("rest", "elbow_flexed_120", "hip_90_knee_110")}
    caps = []
    t = time.perf_counter()
    for pname, spec in poses.items():
        posed, posed_n = posed_nodes(ch, spec, a.device)
        sv = view_fn(posed, posed_n, truth)
        pts = ch.sheet.rest if posed is None else posed
        for cam in orbit(pts, a.fit_views, a.size, a.size, elevations=(10, -25)):
            if renderer == "gsplat":
                img, _ = G.render_gsplat(cam, sv, splat_radiance(cam, sv, truth, LT.flat()))
            else:
                img, _ = render(cam, sv, truth, LT.flat())
            name = f"{pname}_{cam.name}"
            caps.append(Capture(img, cam, LT.flat(), posed_points=posed, posed_normals=posed_n, name=name))
    rep["captures"] = len(caps)
    rep["capture_render_s"] = round(time.perf_counter() - t, 1)
    write_png(out / "capture_bent.png", caps[len(caps) // 2].image)
    start = type(truth)(**{**truth.__dict__})
    start.albedo = np.tile([0.42, 0.30, 0.24], (len(truth), 1))
    t = time.perf_counter()
    rest = ch.sheet.rest
    if renderer == "gsplat":
        fitted, frep = G.fit_appearance_gsplat(rest, start, caps, steps=a.steps, view_fn=view_fn, sheet=ch.sheet)
    else:
        opts = FitOptions(fit_material=False, fit_normals=False)
        fitted, frep = fit_appearance(rest, start, caps, opts, sheet=ch.sheet)
    rep["fit_backend"] = renderer
    rep["fit_s"] = round(time.perf_counter() - t, 1)
    err = np.abs(fitted.albedo - truth.albedo).mean(1)
    rep["fit"] = {
        "albedo_mae": round(float(err.mean()), 4),
        "albedo_mae_median": round(float(np.median(err)), 4),
        "albedo_p95": round(float(np.percentile(err, 95)), 4),
        **{k: v for k, v in frep.items() if k in ("psnr_db", "splats_seen", "shading_leak", "final_loss")},
    }
    print(json.dumps(rep["fit"]), flush=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    print(json.dumps(rep, default=float))


if __name__ == "__main__":
    main()
