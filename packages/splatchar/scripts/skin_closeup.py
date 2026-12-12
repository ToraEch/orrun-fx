# SPDX-License-Identifier: GPL-3.0-or-later
"""S1 gate: is splat skin film-ready up close? Speckle, glassy skin and wet highlights,
before and after, against a Cycles path-traced reference.

The go/no-go (``hero_e2e.py``) mixed three things in one picture: the colour from AI views
(SD 1.5 painted a black blob for a moustache and no eyes), the geometry and the shading. This
test holds the colour fixed so it judges only what the splat renderer owns:

- **Colour**: one procedural skin albedo (a function of rest position: tone, mottling,
  redder cheeks and lips) shared exactly by every renderer. The AI painter is judged in its
  own thread.
- **Body**: MHR LOD 1 at rest, its skin sheet (6 mm particles) and ``--splats`` surfels
  bound to it, the way the hero builds it.
- **Renders** of a face shot and a beauty close-up (about 0.1 mm per pixel) under studio
  light and a low sunset sun (the case that read as wet):
  1. ``before``: the go/no-go film settings (sheet-smoothed normals, the old dual lobe,
     30 um wrinkles, no specular anti-aliasing);
  2. ``after``: the S1 settings (detail normals kept at binding, measured skin lobes,
     specular anti-aliasing, gentler wrinkles);
  3. ``poly``: the polygon twin with the same S1 shading (a mesh z-buffer, same colour);
  4. ``cycles``: Blender Cycles, random-walk skin SSS, the same dual-lobe specular and the
     same pore and wrinkle bump, so the reference has skin detail too.
- **Metrics** (``image_metrics``) on skin all renders cover: speckle, chroma noise, clipped
  highlights, PSNR and SSIM against Cycles, and from the light passes ``wet`` (fine-scale
  highlight energy over brightness), ``spec_share`` (how much of the skin's light is
  reflection: glassy skin is mostly sheen) and ``highlight_peak``.

Writes PNGs, side-by-side strips and report.json to --out. Runs on a CUDA GPU with gsplat
(``--renderer gsplat``) or on the CPU with the numpy rasterizer at low resolution.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np

BEFORE = dict(  # the go/no-go (PR 33) film settings
    dual_lobe=(0.75, 1.30, 0.85),
    skin_roughness=(0.42, 0.75),
    wrinkle_depth_m=0.00003,
    specular_aa=False,
    multi_bounce=False,
)
ROUGH_BEFORE, ROUGH_AFTER = 0.5, 0.6  # perceptual skin roughness (after: Weyrich et al. 2006, m 0.3-0.45)


def skin_albedo(rest: np.ndarray, head: np.ndarray) -> np.ndarray:
    """Linear ACEScg skin albedo at rest positions: a light-medium tone, low-frequency mottling
    (3 cm and 8 mm), redder cheeks, nose tip and lips. Smooth enough that a per-vertex copy on
    MHR LOD 1 (the Cycles twin) carries the same colour."""
    import torch

    from splatchar.appearance.film import value_noise

    p = torch.as_tensor(np.asarray(rest, np.float32))
    m1 = value_noise(p / 0.03, seed=21).numpy()
    m2 = value_noise(p / 0.008, seed=22).numpy()
    base = np.array([0.46, 0.31, 0.24])
    lum = 1 + 0.07 * m1 + 0.03 * m2
    # redness: in front of the face, below the eyes
    rel = rest - head
    front = np.clip((-rel[:, 1] - 0.05) / 0.04, 0, 1)
    cheek = np.exp(-(((np.abs(rel[:, 0]) - 0.045) / 0.025) ** 2 + ((rel[:, 2] + 0.03) / 0.025) ** 2))
    lips = np.exp(-((rel[:, 0] / 0.025) ** 2 + ((rel[:, 2] + 0.075) / 0.008) ** 2))
    red = front * (0.5 * cheek + 1.0 * lips) + 0.15 * np.clip(m1, 0, 1)
    tint = np.array([1.0, 0.78, 0.80])  # haemoglobin: less green and blue
    alb = base * lum[:, None] * (1 + red[:, None] * (tint - 1))
    return np.clip(alb, 0.02, 0.9)


def build(assets: str | None, splats: int, spacing: float, seed: int = 1, adaptive: bool = True):
    """MHR LOD 1, its skin sheet, and the surfels bound twice: with detail normals (S1) and
    flat on the sheet (the go/no-go)."""
    from splatchar.appearance.raster import triangulate, vertex_normals
    from splatchar.mhr import MHRModel
    from splatchar.sheet import bind_to_sheet, seed_sheet
    from splatchar.surfels import detail_density, sample_surface

    ch = MHRModel.load(assets, 1).character("MHR_LOD1")
    b = ch.body
    tris = triangulate(b.face_counts, b.face_indices)
    vn = vertex_normals(b.points, tris)
    sheet = seed_sheet(b.points, tris, spacing, b.joint_indices, b.joint_weights)
    tri_area = 0.5 * np.linalg.norm(np.cross(*(b.points[tris[:, k]] - b.points[tris[:, 0]] for k in (1, 2))), axis=1)
    sigma0 = 0.75 * np.sqrt(tri_area.sum() / splats)

    def bind(detail: bool):
        """S1: denser surfels where the skin curves tightly, discs facing the mesh normal.
        The go/no-go: even density, discs flat on the sheet."""
        rng = np.random.default_rng(seed)
        dens = detail_density(b.points, tris, vn, sigma0) if detail and adaptive else np.ones(len(tris))
        ti, bary = sample_surface(b.points, tris, splats, rng, density=dens)
        pos = np.einsum("nk,nki->ni", bary, b.points[tris[ti]])
        nrm = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        sigma = 0.75 * np.sqrt((tri_area * dens).sum() / splats / dens[ti])  # local share of area
        scale = np.c_[sigma, sigma, np.zeros(splats)]
        return bind_to_sheet(
            sheet, pos, nrm, scale, np.full(splats, 0.95), np.zeros((splats, 3)), detail_normals=detail
        )

    return ch, sheet, bind(True), bind(False), tris, vn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="closeup-out")
    ap.add_argument("--assets", default=None)
    ap.add_argument("--splats", type=int, default=600_000)
    ap.add_argument("--spacing", type=float, default=0.006)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--ssaa", type=int, default=2)
    ap.add_argument("--renderer", choices=["gsplat", "numpy"], default="gsplat")
    ap.add_argument("--device", default=None)
    ap.add_argument("--cycles-samples", type=int, default=256)
    ap.add_argument("--no-cycles", action="store_true")
    ap.add_argument("--shots", default="face_close:studio,face_close:sunset,face:studio")
    ap.add_argument("--even-density", action="store_true", help="no extra surfels where the skin curves tightly")
    ap.add_argument("--dump-buffers", action="store_true", help="save the film buffers of each render (.npz)")
    a = ap.parse_args()

    import torch
    from scipy.ndimage import binary_erosion

    from splatchar.appearance import film as FM
    from splatchar.appearance import image_metrics as IM
    from splatchar.appearance import lighting as LT
    from splatchar.appearance.bindings import sheet_view
    from splatchar.appearance.camera import look_at
    from splatchar.appearance.cycles_ref import export_shot
    from splatchar.appearance.cycles_ref import render as cycles_render

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"args": vars(a), "device": dev, "renders": []}

    def save():
        (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))

    t = time.perf_counter()
    ch, sheet, s_after, s_before, tris, vn = build(a.assets, a.splats, a.spacing, adaptive=not a.even_density)
    b = ch.body
    lo, hi = b.points.min(0), b.points.max(0)
    c = 0.5 * (lo + hi)
    head = np.array([c[0], c[1], hi[2] - 0.11])

    def rest_of(s):
        return np.einsum("nk,nki->ni", s.weights, sheet.rest[s.particles]) + s.rest_delta

    for s in (s_after, s_before):
        s.albedo = skin_albedo(rest_of(s), head)
    rep["build_s"] = round(time.perf_counter() - t, 1)
    rep["splats"], rep["sheet_particles"] = len(s_after), len(sheet.rest)
    face = np.linalg.norm(rest_of(s_after) - head, axis=1) < 0.12
    rep["face_surfels"] = {
        "after": int(face.sum()),
        "before": int((np.linalg.norm(rest_of(s_before) - head, axis=1) < 0.12).sum()),
    }
    sg = s_after.local_scale[face, 0]
    rep["face_sigma_mm"] = {
        q: round(float(np.percentile(sg, p)) * 1000, 3) for q, p in (("p5", 5), ("median", 50), ("p95", 95))
    }
    from splatchar.splats import quat_to_matrix

    za = quat_to_matrix(s_after.rest_orientation)[:, :, 2]
    zs = np.einsum("nk,nki->ni", s_after.weights, sheet.rest_normals[s_after.particles])
    zs /= np.linalg.norm(zs, axis=1, keepdims=True)
    tilt = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", za, zs), -1, 1)))
    rep["detail_normal_tilt_deg"] = {
        "median": round(float(np.median(tilt)), 2),
        "p95": round(float(np.percentile(tilt, 95)), 2),
    }
    print(
        json.dumps(
            {
                k: rep[k]
                for k in (
                    "build_s",
                    "splats",
                    "sheet_particles",
                    "face_surfels",
                    "face_sigma_mm",
                    "detail_normal_tilt_deg",
                )
            }
        ),
        flush=True,
    )

    # only the head matters for these shots: keep the surfels within 35 cm of it
    W, H = a.width, a.height
    cams = {
        "face": look_at(head + [-0.12, -0.62, 0.03], head, W, H, 30.0, name="face"),
        "face_close": look_at(head + [-0.09, -0.30, 0.01], head + [-0.01, -0.07, -0.01], W, H, 30.0, name="face_close"),
    }
    lights = {"studio": LT.studio(), "sunset": LT.sunset(), "overcast": LT.overcast()}
    st_after = FM.FilmSettings(ssaa=a.ssaa)
    st_before = dataclasses.replace(st_after, **BEFORE)
    rep["film_settings"] = {"before": BEFORE, "after": {k: getattr(st_after, k) for k in BEFORE}}
    rep["roughness"] = {"before": ROUGH_BEFORE, "after": ROUGH_AFTER}
    bg = np.array(st_after.background)

    def splat_inputs(s, rough):
        rest = rest_of(s)
        keep = np.linalg.norm(rest - head, axis=1) < 0.35
        alb = s.albedo
        sv = sheet_view(sheet, s, None, None, folds=True)
        sv = type(sv)(*(np.asarray(x)[keep] if np.ndim(x) and len(x) == len(s) else x for x in dataclasses.astuple(sv)))
        n = int(keep.sum())
        feat = FM.splat_features(sv, alb[keep], np.full(n, rough), np.full(n, FM.SKIN_F0), rest[keep], np.ones(n))
        return sv, feat

    variants = {"before": (s_before, ROUGH_BEFORE, st_before), "after": (s_after, ROUGH_AFTER, st_after)}
    prepared = {k: splat_inputs(s, r) for k, (s, r, _) in variants.items()}
    sv_a = prepared["after"][0]
    cen = 0.5 * (sv_a.means.min(0) + sv_a.means.max(0))
    rad = float(np.linalg.norm(sv_a.means - cen, axis=1).max())

    def gbuf(sv, feat, st):
        return FM.gsplat_gbuffer(sv, feat, st) if a.renderer == "gsplat" else FM.numpy_gbuffer(sv, feat, st)

    def depth_fn(sv):
        return FM.depth_fn_gsplat(sv) if a.renderer == "gsplat" else FM.depth_fn_numpy(sv)

    # polygon twin: same colour function at each pixel's rest position (rest pose: position = rest)
    def poly_mat(pos, tid):
        P = len(pos)
        return {
            "albedo": skin_albedo(pos, head),
            "roughness": np.full(P, ROUGH_AFTER),
            "f0": np.full(P, FM.SKIN_F0),
            "skin": np.ones(P),
            "rest": pos,
        }

    for spec in a.shots.split(","):
        cname, lname = spec.split(":")
        cam, lt = cams[cname], lights[lname]
        stem = f"{cname}_{lname}"
        entry: dict = {"shot": stem}
        imgs, bufs, alphas = {}, {}, {}
        for vname, (_s, _r, st) in variants.items():
            sv, feat = prepared[vname]
            t = time.perf_counter()
            shadows = FM.make_shadows(depth_fn(sv), lt, cen, rad, st, dev)
            img, al, bf = FM.render_film(cam, gbuf(sv, feat, st), lt, shadows, st, dev, keep_buffers=True)
            if dev == "cuda":
                torch.cuda.synchronize()
            entry[f"{vname}_s"] = round(time.perf_counter() - t, 2)
            imgs[vname], alphas[vname], bufs[vname] = FM.aces_filmic(img, st.exposure), al, bf
            FM.write_film_png(out / f"{vname}_{stem}.png", img, st.exposure)
            if a.dump_buffers:
                np.savez_compressed(out / f"{vname}_{stem}_buffers.npz", alpha=al, **bf)
        # polygon twin
        t = time.perf_counter()
        pshadows = FM.make_shadows(
            depth_fn(sv_a), lt, cen, rad, st_after, dev, sun_depth_fn=FM.depth_fn_mesh(b.points, tris)
        )
        pimg, pa, pb = FM.render_film(
            cam, FM.mesh_gbuffer(b.points, tris, vn, poly_mat), lt, pshadows, st_after, dev, keep_buffers=True
        )
        entry["poly_s"] = round(time.perf_counter() - t, 2)
        imgs["poly"], alphas["poly"], bufs["poly"] = FM.aces_filmic(pimg, st_after.exposure), pa, pb
        FM.write_film_png(out / f"poly_{stem}.png", pimg, st_after.exposure)
        # Cycles reference with the same skin detail and lobes
        ref = None
        if not a.no_cycles:
            npz = out / f"cycles_{stem}.npz"
            export_shot(
                npz,
                b.points,
                tris,
                skin_albedo(b.points, head),
                cam,
                lt,
                samples=a.cycles_samples,
                skin_detail=st_after,
                roughness=ROUGH_AFTER,
            )
            cr = cycles_render(npz, out / f"cycles_{stem}")
            npz.unlink(missing_ok=True)
            if "image" in cr:
                ca = cr["alpha"][..., None]
                cimg = cr["image"] * ca + (1 - ca) * bg
                ref = FM.aces_filmic(cimg, st_after.exposure)
                FM.write_film_png(out / f"cycles_{stem}.png", cimg, st_after.exposure)
                imgs["cycles"], alphas["cycles"] = ref, cr["alpha"]
                if "passes" in cr:
                    bufs["cycles"] = cr["passes"]
                    if a.dump_buffers:
                        np.savez_compressed(
                            out / f"cycles_{stem}_buffers.npz", alpha=cr["alpha"], image=cr["image"], **cr["passes"]
                        )
                entry["cycles"] = {"seconds": cr["seconds"], "log": cr["log"]}
            else:
                entry["cycles"] = {k: v for k, v in cr.items() if k != "image"}
        mask = np.ones((H, W), bool)
        for al in alphas.values():
            mask &= al > 0.99
        mask = binary_erosion(mask, iterations=3)
        entry["mask_px"] = int(mask.sum())
        if mask.sum() > 500:
            entry["metrics"] = {}
            for k, im in imgs.items():
                m = IM.compare(im, mask, ref if k != "cycles" else None)
                if k in bufs and "specular" in bufs[k]:
                    m.update(IM.light_metrics(bufs[k]["specular"], bufs[k]["diffuse"], mask))
                entry["metrics"][k] = m
        IM.side_by_side(
            out / f"compare_{stem}.png",
            [(k, imgs[k]) for k in ("before", "after", "poly", "cycles") if k in imgs],
        )
        rep["renders"].append(entry)
        print(json.dumps(entry, default=str), flush=True)
        save()
    rep["verdict"] = verdict(rep)
    save()
    print(json.dumps(rep["verdict"], indent=1))


def verdict(rep: dict) -> dict:
    """Per shot, which of before / after is closer to Cycles on each S1 row (lower distance wins)."""
    out = {}
    for e in rep["renders"]:
        m = e.get("metrics", {})
        if "cycles" not in m:
            continue
        ref = m["cycles"]
        rows = {}
        for key, row in (
            ("speckle", "speckle"),
            ("wet", "wet"),
            ("spec_share", "glassy"),
            ("highlight_peak", "wet_peak"),
        ):
            if key in ref and key in m.get("before", {}) and key in m.get("after", {}):
                db, da = abs(m["before"][key] - ref[key]), abs(m["after"][key] - ref[key])
                rows[row] = {
                    "before": m["before"][key],
                    "after": m["after"][key],
                    "cycles": ref[key],
                    "closer": "after" if da < db else "before",
                }
        for key in ("psnr_db", "ssim"):
            if key in m.get("after", {}):
                rows[key] = {k: m[k][key] for k in ("before", "after", "poly") if k in m}
        out[e["shot"]] = rows
    return out


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
