"""Benchmark Orrun Render against Cycles on the same scenes.

    orrunrender-bench --scenes cornell hybrid --res 256 --ref-spp 4096 --seconds 10 --device cuda --out bench/

For each scene it renders:
1. a converged Cycles image and a converged Orrun Render image (``--ref-spp`` each), and reports how far
   apart they are (mean FLIP, overall brightness and per-channel ratio): target 2;
2. both renderers for the same short wall time (``--seconds``), each scored by relMSE against the
   reference, the mean of the two converged images (their noise is independent, so the mean is twice as
   converged and favours neither renderer): target 3 ("less noise in the same time"). Keep the
   equal-time budget well under the converged runs' time, or the reference's own noise hides the
   difference (the first 4090 run used 10 s against 4096-spp references and was unreadable);
3. throughput (samples per pixel per second) for both.
The furnace scenes are scored against their exact answer: target 1.

Writes ``report.json``, ``report.md``, float images (.npy) and side-by-side PNGs to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from .. import metrics as M
from ..render import Renderer
from . import scenes as S

# target bars from the design page
FURNACE_MAX_ERR = 0.005
AGREE_MAX_FLIP = 0.03
NOISE_MAX_RATIO = 2.0 / 3.0


def furnace_case(kind: str, albedo: float, res: int, spp: int, device: str | None) -> dict:
    scene = S.furnace(kind, albedo, res, res)
    if kind == "surfel":
        scene.max_bounces = 256  # light trapped inside the surfel shell needs many bounces to come back out
    r = Renderer(scene, device=device)
    img = r.render(spp)
    if albedo == 1.0:
        err = M.furnace_error(img, 1.0)
    else:
        # a convex object shows exactly albedo * sky where it is hit; the same object rendered black
        # gives how much of each pixel sees the sky (1 - coverage), so the exact answer per pixel is
        # sky * (1 - coverage) + albedo * coverage. Error is relative to the object's own light.
        black = Renderer(S.furnace(kind, 0.0, res, res), device=device).render(spp, seed=1).mean(-1)
        cover = 1.0 - black
        expected = black + cover * albedo
        err = abs(float(img.mean(-1).sum() - expected.sum())) / max(float((cover * albedo).sum()), 1e-12)
    return {"scene": f"furnace_{kind}_{albedo}", "error": err, "pass": err <= FURNACE_MAX_ERR,
            "spp": spp, "seconds": r.stats.seconds}


def compare_case(name: str, res: int, ref_spp: int, seconds: float, device: str | None, cycles_device: str,
                 out: Path) -> dict:
    from . import cycles  # noqa: PLC0415  (needs bpy)

    scene = S.SCENES[name](width=res, height=res)
    ref = cycles.render(scene, spp=ref_spp, device=cycles_device, seed=1)
    r = Renderer(scene, device=device)
    r.render(1)  # compile and warm up outside the timings
    r.reset()
    ours = r.render(ref_spp, seed=1)
    ours_conv_s = r.stats.seconds
    row = {
        "scene": name, "res": res, "ref_spp": ref_spp,
        "cycles_device": ref.device, "orrun_device": r.stats.device,
        "cycles_ref_seconds": ref.seconds, "orrun_ref_seconds": ours_conv_s,
        "cycles_spp_per_s": ref_spp / ref.seconds, "orrun_spp_per_s": ref_spp / ours_conv_s,
        "flip": M.flip(ours, ref.image), "brightness_diff": M.mean_abs_rel(ours, ref.image),
        "channel_ratio": M.channel_ratio(ours, ref.image),
    }
    if seconds > 0:
        both = 0.5 * (ours + ref.image)
        eq_c = cycles.render(scene, spp=1 << 20, device=cycles_device, seed=2, time_limit=seconds)
        r.reset()
        eq_o = r.render_for(seconds, seed=2, chunk=max(1, min(16, int(row["orrun_spp_per_s"] * seconds / 8))))
        row.update(equal_time_seconds=seconds,
                   cycles_equal_time_relmse=M.relmse(eq_c.image, both),
                   orrun_equal_time_relmse=M.relmse(eq_o, both),
                   orrun_equal_time_spp=r.stats.samples,
                   cycles_equal_time_render_seconds=eq_c.seconds)
        row["noise_ratio"] = row["orrun_equal_time_relmse"] / max(row["cycles_equal_time_relmse"], 1e-30)
        np.save(out / f"{name}_equal_time_cycles.npy", eq_c.image)
        np.save(out / f"{name}_equal_time_orrun.npy", eq_o)
    row["agree_pass"] = row["flip"] is not None and row["flip"] <= AGREE_MAX_FLIP
    np.save(out / f"{name}_cycles.npy", ref.image)
    np.save(out / f"{name}_orrun.npy", ours)
    M.write_png(out / f"{name}_orrun_vs_cycles.png", M.to_srgb8(np.concatenate([ours, ref.image], axis=1)))
    return row


def report_md(report: dict) -> str:
    lines = ["# Orrun Render vs Cycles", "", f"Machine: {report['machine']}", ""]
    lines += ["| Scene | FLIP (target <= 0.03) | Brightness diff | Ours spp/s | Cycles spp/s | Equal-time noise, ours / Cycles (target <= 0.67) |",
              "| --- | --- | --- | --- | --- | --- |"]
    for r in report["compare"]:
        flip = "n/a" if r["flip"] is None else f"{r['flip']:.4f}"
        nr = f"{r['noise_ratio']:.2f}" if "noise_ratio" in r else "not run"
        lines.append(f"| {r['scene']} | {flip} | {100 * r['brightness_diff']:.2f}% | {r['orrun_spp_per_s']:.1f} | "
                     f"{r['cycles_spp_per_s']:.1f} | {nr} |")
    lines += ["", "| Furnace | Error (target <= 0.5%) |", "| --- | --- |"]
    for f in report["furnace"]:
        lines.append(f"| {f['scene']} | {100 * f['error']:.3f}% {'pass' if f['pass'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orrunrender-bench", description=__doc__.split("\n")[0])
    ap.add_argument("--scenes", nargs="*", default=["cornell", "hybrid"], choices=["cornell", "hybrid"])
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--ref-spp", type=int, default=16384)
    ap.add_argument("--seconds", type=float, default=1.0, help="equal-time budget per renderer (0 skips it)")
    ap.add_argument("--furnace-spp", type=int, default=256)
    ap.add_argument("--device", default=None, help="Warp device for Orrun Render (cpu, cuda:0); default: best")
    ap.add_argument("--cycles-device", default="GPU", help="GPU (OptiX first) or CPU")
    ap.add_argument("--no-cycles", action="store_true", help="only the furnace tests")
    ap.add_argument("--out", default="bench-out")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"machine": f"{platform.node()} {platform.platform()} py{sys.version.split()[0]}",
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "compare": [], "furnace": []}
    for kind, alb in (("mesh", 0.8), ("mesh", 1.0), ("gaussian", 0.8), ("gaussian", 1.0), ("surfel", 1.0)):
        report["furnace"].append(furnace_case(kind, alb, 64, a.furnace_spp, a.device))
        print(report["furnace"][-1], flush=True)
    if not a.no_cycles:
        for name in a.scenes:
            report["compare"].append(compare_case(name, a.res, a.ref_spp, a.seconds, a.device, a.cycles_device, out))
            print(report["compare"][-1], flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(report_md(report))
    print(report_md(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
