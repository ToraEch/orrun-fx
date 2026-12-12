# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end hero character, splats vs polygons: the go/no-go test.

One character, built the new way and shown next to the polygon way on the same body:

1. **Body**: the full Z-Anatomy field body on the MHR skeleton (``full_body.zanatomy_body``),
   its skin a sheet of particles riding the field (seeded on MHR LOD 1, 18k vertices) and
   ``--splats`` surfels bound to the sheet. A rigid **neck implant** (a metal data plug
   fixed to ``c_neck``) is part of the field, so skin and fat flow around it.
2. **Colour from AI images**: the concept kit (depth maps per view) drives an open image model
   (Stable Diffusion 1.5 + ControlNet depth, through diffusers, downloaded on the pod) to paint
   one image per view; ``fit_appearance_gsplat`` fits per-surfel albedo with the lighting
   unknown. If the model cannot be loaded, the run says so and falls back to a procedural
   "concept" rendered under unknown-but-real light (labelled ``fallback`` in the report).
3. **Pose and relight**: the flesh solver poses the skin (elbow, hip and knee, neck extension
   that presses the skin against the implant); gsplat renders 1080p under studio, sunset and
   overcast light.
4. **Polygon comparison**: the MHR LOD 1 mesh, linear blend skinned (what a polygon character
   without corrective shapes does), with the *same* fitted colour looked up per pixel and the
   same shading, and the implant as a rigid mesh parented to the bone.
5. **Implant clipping**: signed distance from every posed skin point near the plug to the
   plug, splats vs polygons.

GPU state (nvidia-smi) is recorded before and after the timed parts. Writes report.json and
PNGs to --out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

PROMPT = (
    "a high quality studio photograph of a fit adult man standing, {view}, short dark hair, light stubble, "
    "wearing plain black athletic briefs, plain grey background, soft even lighting, realistic detailed skin"
)
NEGATIVE = "cartoon, drawing, 3d render, deformed, extra limbs, text, watermark, clothes other than briefs"
SD_BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"  # CreativeML OpenRAIL-M
SD_DEPTH = "lllyasviel/control_v11f1p_sd15_depth"  # ControlNet 1.1 depth (OpenRAIL)


def gpu_state() -> dict:
    """nvidia-smi snapshot: other processes, utilisation, clocks, temperature (Tora: flag shared GPUs)."""
    q = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm,clocks.max.sm,power.draw"
    out: dict = {"time": time.strftime("%H:%M:%S")}
    try:
        g = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True)
        out["gpu"] = g.stdout.strip()
        p = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        out["compute_apps"] = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    except FileNotFoundError:
        out["gpu"] = "no nvidia-smi"
    return out


# ---------------------------------------------------------------- the character
def mhr_lod1_body(assets: str | None):
    from splatchar.mhr import MHRModel

    return MHRModel.load(assets, 1).character("MHR_LOD1")


def implant_geometry(ch, skin_points: np.ndarray, skin_normals: np.ndarray) -> dict:
    """A data plug on the back of the neck: a 22 mm round cylinder along the skin normal,
    12 mm under the skin to 6 mm out, fixed in c_neck's frame."""
    sk = ch.skeleton
    j = sk.index("c_neck")
    p = 0.5 * (sk.bind[j, :3, 3] + sk.bind[sk.index("c_head"), :3, 3])  # mid-neck, fixed to c_neck
    # the skin point straight behind the neck joint (+Y is the back)
    rel = skin_points - p
    along = rel[:, 1]
    off = np.linalg.norm(rel[:, [0, 2]], axis=1)
    cand = np.where((along > 0.02) & (off < 0.02))[0]
    i = cand[np.argmin(off[cand] - 0.01 * along[cand])] if len(cand) else int(np.argmax(along - 5 * off))
    s0, n0 = skin_points[i], skin_normals[i] / np.linalg.norm(skin_normals[i])
    a, b, r = s0 - 0.012 * n0, s0 + 0.006 * n0, 0.011
    inv = np.linalg.inv(sk.bind[j])
    return {"joint": "c_neck", "a": a, "b": b, "radius": r, "skin_point": s0, "normal": n0, "local": inv}


def add_implant(ch, imp: dict) -> None:
    from splatchar.anatomy import FatLayer, Organ

    loc = imp["local"]
    pts = np.array([(loc @ np.r_[imp["a"], 1.0])[:3], (loc @ np.r_[imp["b"], 1.0])[:3]])
    ch.organs.append(
        Organ(
            "implant_neck_plug",
            imp["joint"],
            pts,
            np.array([imp["radius"], imp["radius"]]),
            kind="other",
            density=7800.0,
            softness=0.0,
            blend_radius=0.003,
        )
    )
    fl = ch.fat_layer or FatLayer()
    fl.by_owner["organ:implant_neck_plug"] = 0.0015  # skin hugs the plug with a thin layer
    ch.fat_layer = fl


def implant_transform(ch, imp: dict, world: np.ndarray | None) -> np.ndarray:
    j = ch.skeleton.index(imp["joint"])
    if world is None:
        return np.eye(4)
    return world[j] @ np.linalg.inv(ch.skeleton.bind[j])


def implant_sdf(imp: dict, T: np.ndarray, x: np.ndarray) -> np.ndarray:
    from splatchar.muscles import round_cone_sdf

    a = (T @ np.r_[imp["a"], 1.0])[:3]
    b = (T @ np.r_[imp["b"], 1.0])[:3]
    return round_cone_sdf(np.asarray(x, np.float64), a, b, imp["radius"], imp["radius"])


def implant_surfels(imp: dict, n: int = 20000, seed: int = 3):
    """Metal surfels on the part of the plug outside the rest skin (rest space)."""
    rng = np.random.default_rng(seed)
    a, b, r, n0 = imp["a"], imp["b"], imp["radius"], imp["normal"]
    t1 = np.cross(n0, [1.0, 0, 0] if abs(n0[0]) < 0.9 else [0, 1.0, 0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n0, t1)
    L = np.linalg.norm(b - a)
    side_area, cap_area = 2 * np.pi * r * L, 2 * np.pi * r * r
    ns = int(n * side_area / (side_area + cap_area))
    th = rng.uniform(0, 2 * np.pi, ns)
    h = rng.uniform(0, L, ns)
    radial = np.cos(th)[:, None] * t1 + np.sin(th)[:, None] * t2
    pts_s = a + h[:, None] * n0 + r * radial
    # hemisphere cap at b
    nc = n - ns
    v = rng.normal(size=(nc, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v = np.where((v @ n0 < 0)[:, None], v - 2 * (v @ n0)[:, None] * n0, v)
    pts_c = b + r * v
    pos = np.vstack([pts_s, pts_c])
    nrm = np.vstack([radial, v])
    keep = (pos - imp["skin_point"]) @ n0 > -0.003
    pos, nrm = pos[keep], nrm[keep]
    sigma = 0.75 * np.sqrt((side_area + cap_area) / n)
    return pos, nrm, sigma


def build(splats: int, spacing: float, assets: str | None):
    from splatchar.appearance.raster import triangulate, vertex_normals
    from splatchar.full_body import zanatomy_body
    from splatchar.sheet import bind_to_sheet, seed_sheet
    from splatchar.surfels import sample_surface

    ch = zanatomy_body("HeroSplat")
    lod1 = mhr_lod1_body(assets)
    ch.body = lod1.body  # same MHR skeleton; LOD 1 skin (18k vertices) as the rest target surface
    b = ch.body
    tris = triangulate(b.face_counts, b.face_indices)
    vn = vertex_normals(b.points, tris)
    imp = implant_geometry(ch, b.points, vn)
    add_implant(ch, imp)
    ch.sheet = seed_sheet(b.points, tris, spacing, b.joint_indices, b.joint_weights)
    rng = np.random.default_rng(1)
    ti, bary = sample_surface(b.points, tris, splats, rng)
    pos = np.einsum("nk,nki->ni", bary, b.points[tris[ti]])
    nrm = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    area = float(
        np.linalg.norm(np.cross(*(b.points[tris[:, k]] - b.points[tris[:, 0]] for k in (1, 2))), axis=1).sum() / 2
    )
    sigma = 0.75 * np.sqrt(area / splats)
    scale = np.tile([sigma, sigma, 0.0], (splats, 1))
    alb = np.tile([0.42, 0.30, 0.24], (splats, 1))
    ch.splats = bind_to_sheet(
        ch.sheet,
        pos,
        nrm,
        scale,
        np.full(splats, 0.95),
        alb,
        roughness=np.full(splats, 0.45),
        specular=np.full(splats, 0.5),
    )
    return ch, imp, tris, vn


# ---------------------------------------------------------------- colour from AI images
def generate_views(kit: Path, size: int, steps: int) -> dict:
    """Paint one image per concept-kit view with SD 1.5 + ControlNet depth. Returns a report."""
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
    from PIL import Image

    doc = json.loads((kit / "captures.json").read_text())

    def load(cls, repo, **kw):
        try:
            return cls.from_pretrained(repo, torch_dtype=torch.float16, variant="fp16", **kw)
        except (OSError, ValueError):
            return cls.from_pretrained(repo, torch_dtype=torch.float16, **kw)

    cn = load(ControlNetModel, SD_DEPTH)
    pipe = load(StableDiffusionControlNetPipeline, SD_BASE, controlnet=cn)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    rep = {"model": SD_BASE, "controlnet": SD_DEPTH, "views": [], "nsfw_flagged": 0}
    n = len(doc["captures"])
    keep = []
    for i, c in enumerate(doc["captures"]):
        az = 360.0 * i / n
        view = (
            "front view"
            if az < 30 or az > 330
            else "back view"
            if 150 < az < 210
            else "three-quarter front view"
            if az < 90 or az > 270
            else "three-quarter back view"
        )
        depth = Image.open(kit / c["condition"]["depth"]).convert("RGB").resize((size, size))
        g = torch.Generator("cuda").manual_seed(1234)  # one seed for every view helps consistency
        t = time.perf_counter()
        out = pipe(
            PROMPT.format(view=view),
            image=depth,
            negative_prompt=NEGATIVE,
            num_inference_steps=steps,
            guidance_scale=7.0,
            generator=g,
            width=size,
            height=size,
        )
        img = out.images[0]
        flagged = bool(getattr(out, "nsfw_content_detected", [False])[0])
        rep["nsfw_flagged"] += int(flagged)
        W = doc["captures"][i]["camera"]["width"]
        img.resize((W, W)).save(kit / c["image"])
        rep["views"].append(
            {"name": c["name"], "view": view, "s": round(time.perf_counter() - t, 2), "flagged": flagged}
        )
        if not flagged:
            keep.append(c)
    doc["captures"] = keep
    (kit / "captures.json").write_text(json.dumps(doc, indent=1))
    del pipe
    torch.cuda.empty_cache()
    return rep


def procedural_views(ch, kit: Path) -> dict:
    """Fallback 'concept': a patterned skin rendered under a real (unknown to the fit) light."""
    from splatchar.appearance import gsplat_backend as G
    from splatchar.appearance import lighting as LT
    from splatchar.appearance.bindings import make_view_fn
    from splatchar.appearance.camera import Camera
    from splatchar.appearance.color import write_png
    from splatchar.appearance.render import splat_radiance

    doc = json.loads((kit / "captures.json").read_text())
    s = ch.splats
    p = ch.sheet.rest[s.particles[:, 0]]
    truth = type(s)(**{**s.__dict__})
    alb = np.tile([0.45, 0.31, 0.24], (len(s), 1))
    alb[np.sin(p[:, 0] * 60) * np.sin(p[:, 2] * 45) > 0.6] = [0.25, 0.13, 0.09]
    truth.albedo = alb
    sv = make_view_fn(None, ch.sheet, fitting=False)(None, None, truth)
    for c in doc["captures"]:
        cam = Camera.from_json(c["camera"])
        img, _ = G.render_gsplat(cam, sv, splat_radiance(cam, sv, truth, LT.overcast()))
        write_png(kit / c["image"], img)
    return {"model": "fallback: procedural pattern under overcast light", "truth_albedo": alb}


# ---------------------------------------------------------------- rendering
def merged_view(sv_skin, metal_pos, metal_rot, metal_scale):
    from splatchar.appearance.render import SplatView

    n = len(metal_pos)
    return SplatView(
        np.vstack([sv_skin.means, metal_pos]),
        np.concatenate([sv_skin.rotations, metal_rot]),
        np.vstack([sv_skin.scales, metal_scale]),
        np.r_[sv_skin.opacity, np.full(n, 0.98)],
        np.vstack([sv_skin.normals, metal_rot[:, :, 2]]),
        np.concatenate([sv_skin.tri_frames, metal_rot]),
        np.r_[sv_skin.stretch, np.ones(n)],
    )


def frame_rot(n: np.ndarray) -> np.ndarray:
    t = np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.stack([t, np.cross(n, t), n], -1)


def shade_splats(cam, sv, s, metal_n: int, lighting):
    from splatchar.appearance.render import view_dirs
    from splatchar.appearance.shading import shade

    n = sv.normals
    vd = view_dirs(cam, sv.means)
    n = np.where((np.einsum("ni,ni->n", n, vd) < 0)[:, None], -n, n)
    N = len(s)
    alb = np.vstack([s.albedo, np.tile([0.18, 0.19, 0.2], (metal_n, 1))])
    rough = np.r_[s.roughness if s.roughness is not None else np.full(N, 0.45), np.full(metal_n, 0.22)]
    spec = np.r_[s.specular if s.specular is not None else np.full(N, 0.5), np.full(metal_n, 1.0)]
    return shade(alb, n, vd, rough, spec, lighting)


def polygon_render(cam, mesh_rest, mesh_posed, tris, albedo_tree, s, imp_mesh, lighting):
    """The polygon character: LBS mesh, colour looked up per pixel from the fitted splats
    (a texture with no resolution limit, so only the deformation differs), same shading."""
    from splatchar.appearance.raster import rasterize_mesh, vertex_normals
    from splatchar.appearance.shading import shade

    V = len(mesh_posed)
    ipts, itris = imp_mesh
    pts = np.vstack([mesh_posed, ipts])
    all_tris = np.vstack([tris, itris + V])
    vn = vertex_normals(pts, all_tris)
    m = rasterize_mesh(cam, pts, all_tris, vn)
    H, W = m.depth.shape
    hit = m.triangle >= 0
    img = np.zeros((H, W, 3))
    tid = m.triangle[hit]
    skin = tid < len(tris)
    pos = m.position[hit]
    nrm = m.normal[hit]
    vd = cam.center - pos
    vd /= np.linalg.norm(vd, axis=1, keepdims=True)
    nrm = np.where((np.einsum("ni,ni->n", nrm, vd) < 0)[:, None], -nrm, nrm)
    alb = np.tile([0.18, 0.19, 0.2], (len(pos), 1))
    rough = np.full(len(pos), 0.22)
    spec = np.full(len(pos), 1.0)
    # rest position of skin pixels: barycentric in the posed triangle, applied to the rest one
    t = all_tris[tid[skin]]
    P0, P1, P2 = (pts[t[:, k]] for k in range(3))
    e1, e2, d = P1 - P0, P2 - P0, pos[skin] - P0
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    dd1, dd2 = (d * e1).sum(1), (d * e2).sum(1)
    den = np.maximum(d11 * d22 - d12 * d12, 1e-20)
    v = (d22 * dd1 - d12 * dd2) / den
    w = (d11 * dd2 - d12 * dd1) / den
    rest = mesh_rest[t[:, 0]] * (1 - v - w)[:, None] + mesh_rest[t[:, 1]] * v[:, None] + mesh_rest[t[:, 2]] * w[:, None]
    dist, idx = albedo_tree.query(rest, k=4)
    wt = 1.0 / np.maximum(dist, 1e-6)
    wt /= wt.sum(1, keepdims=True)
    alb[skin] = np.einsum("nk,nki->ni", wt, s.albedo[idx])
    rough[skin] = 0.45 if s.roughness is None else np.einsum("nk,nk->n", wt, s.roughness[idx])
    spec[skin] = 0.5 if s.specular is None else np.einsum("nk,nk->n", wt, s.specular[idx])
    img[hit] = shade(alb, nrm, vd, rough, spec, lighting)
    return img, hit.astype(float)


def implant_mesh(imp: dict, T: np.ndarray, segs: int = 32, rings: int = 8):
    """A closed round-ended cylinder mesh of the plug, posed rigidly by T."""
    a, b, r, n0 = imp["a"], imp["b"], imp["radius"], imp["normal"]
    t1 = np.cross(n0, [1.0, 0, 0] if abs(n0[0]) < 0.9 else [0, 1.0, 0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n0, t1)
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    ring = np.cos(th)[:, None] * t1 + np.sin(th)[:, None] * t2
    verts = [a + r * ring, b + r * ring]
    for k in range(1, rings):
        phi = np.pi / 2 * k / rings
        verts.append(b + r * (np.cos(phi) * ring + np.sin(phi) * n0))
    verts.append((b + r * n0)[None])
    V = np.vstack(verts)
    tris = []
    nring = len(verts) - 1
    for k in range(nring - 1):
        for i in range(segs):
            j = (i + 1) % segs
            p, q = k * segs, (k + 1) * segs
            tris += [[p + i, p + j, q + j], [p + i, q + j, q + i]]
    tip = len(V) - 1
    last = (nring - 1) * segs
    tris += [[last + i, last + (i + 1) % segs, tip] for i in range(segs)]
    Vp = (np.c_[V, np.ones(len(V))] @ T.T)[:, :3]
    return Vp, np.array(tris, np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hero-out")
    ap.add_argument("--splats", type=int, default=600_000)
    ap.add_argument("--spacing", type=float, default=0.006)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--kit-size", type=int, default=640)
    ap.add_argument("--gen-steps", type=int, default=30)
    ap.add_argument("--fit-steps", type=int, default=3000)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-generate", action="store_true", help="skip the image model (use the fallback)")
    a = ap.parse_args()

    from scipy.spatial import cKDTree

    from splatchar.appearance import gsplat_backend as G
    from splatchar.appearance import lighting as LT
    from splatchar.appearance.bindings import make_view_fn, posed_nodes
    from splatchar.appearance.camera import look_at
    from splatchar.appearance.color import write_png
    from splatchar.appearance.concept import make_concept_kit
    from splatchar.appearance.fit import load_captures
    from splatchar.appearance.gate import dof_euler
    from splatchar.flesh.pose import world_from_spec
    from splatchar.skinning import lbs

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"gpu_before": gpu_state()}

    def save():
        (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))

    t = time.perf_counter()
    ch, imp, tris, vn = build(a.splats, a.spacing, a.assets)
    rep["build_s"] = round(time.perf_counter() - t, 1)
    rep["splats"], rep["sheet_particles"], rep["field_rows_hint"] = len(ch.splats), len(ch.sheet), "~11k"
    print(json.dumps({k: rep[k] for k in ("build_s", "splats", "sheet_particles")}), flush=True)
    save()

    # 2. colour from AI images
    kit = out / "concept"
    b = ch.body
    make_concept_kit(b.points, b.face_counts, b.face_indices, kit, views=a.views, size=a.kit_size)
    truth = None
    gen: dict
    t = time.perf_counter()
    if a.no_generate:
        gen = {"error": "skipped (--no-generate)"}
    else:
        try:
            gen = generate_views(kit, 512, a.gen_steps)
        except Exception as e:  # noqa: BLE001 (any failure to fetch or run the model -> fallback, reported)
            gen = {"error": f"{type(e).__name__}: {e}"[:400]}
    if "error" in gen:
        fb = procedural_views(ch, kit)
        truth = fb.pop("truth_albedo")
        gen.update(fb)
    rep["generate"] = gen
    rep["generate_s"] = round(time.perf_counter() - t, 1)
    print(json.dumps(rep["generate"], default=str)[:600], flush=True)
    save()

    caps = load_captures(kit, ch)
    view_fn = make_view_fn(None, ch.sheet, fitting=True)
    s0 = ch.splats
    t = time.perf_counter()
    fitted, frep = G.fit_appearance_gsplat(ch.sheet.rest, s0, caps, steps=a.fit_steps, view_fn=view_fn, sheet=ch.sheet)
    rep["fit_s"] = round(time.perf_counter() - t, 1)
    rep["fit"] = {k: v for k, v in frep.items() if k in ("psnr_db", "splats_seen", "shading_leak", "final_loss")}
    if truth is not None:
        err = np.abs(fitted.albedo - truth).mean(1)
        rep["fit"]["albedo_mae_vs_truth"] = round(float(err.mean()), 4)
    ch.splats = fitted
    print(json.dumps(rep["fit"], default=str), flush=True)
    save()

    # 3. pose and relight
    neck_ext = {
        "c_neck": dof_euler(ch, "c_neck", {"flexion": -35}),
        "c_head": dof_euler(ch, "c_head", {"flexion": -20}),
    }
    action = {
        "l_lowarm": dof_euler(ch, "l_lowarm", {"flexion": 120}),
        "l_upleg": dof_euler(ch, "l_upleg", {"flexion": 90}),
        "l_lowleg": dof_euler(ch, "l_lowleg", {"flexion": 110})
        if any(js.joint == "l_lowleg" and js.dofs for js in ch.joint_specs)
        else [0, 0, 0],
        **neck_ext,
    }
    poses = {"rest": {}, "action": action, "neck_extension": neck_ext}
    rep["poses"] = poses
    rep["gpu_mid"] = gpu_state()
    posed = {}
    for name, spec in poses.items():
        t = time.perf_counter()
        x, nx = posed_nodes(ch, spec, a.device)
        posed[name] = (x, nx)
        rep.setdefault("pose_s", {})[name] = round(time.perf_counter() - t, 2)

    render_fn = make_view_fn(None, ch.sheet, fitting=False)
    metal_rest, metal_n_rest, msig = implant_surfels(imp)
    lod1_rest = b.points
    lod1_tree = cKDTree(ch.sheet.rest[ch.splats.particles[:, 0]] + ch.splats.rest_delta)
    pts_all = lod1_rest
    lo, hi = pts_all.min(0), pts_all.max(0)
    c = 0.5 * (lo + hi)
    head = np.array([c[0], c[1], hi[2] - 0.11])
    W, H = a.width, a.height
    cams = {
        "body": look_at(c + [-1.4, -4.0, 0.1], c, W, H, 30.0, name="body"),
        "face": look_at(head + [-0.12, -0.62, 0.03], head, W, H, 30.0, name="face"),
        "neck_back": look_at(imp["skin_point"] + [0.18, 0.42, 0.10], imp["skin_point"] + [0, 0, 0.02], W, H, 30.0),
    }
    lights = {"studio": LT.studio(), "sunset": LT.sunset(), "overcast": LT.overcast()}
    shots = [
        ("rest", "body", "studio"),
        ("rest", "face", "studio"),
        ("action", "body", "studio"),
        ("action", "body", "sunset"),
        ("action", "body", "overcast"),
        ("neck_extension", "neck_back", "studio"),
        ("rest", "neck_back", "studio"),
    ]
    rep["renders"] = []
    rep["implant"] = {}
    for pname, cname, lname in shots:
        x, nx = posed[pname]
        world = world_from_spec(ch, poses[pname]) if poses[pname] else None
        T = implant_transform(ch, imp, world)
        sv = render_fn(x, nx, ch.splats)
        mp = (np.c_[metal_rest, np.ones(len(metal_rest))] @ T.T)[:, :3]
        mn = metal_n_rest @ T[:3, :3].T
        mr = frame_rot(mn)
        msc = np.tile([msig, msig, 0.0], (len(mp), 1))
        full = merged_view(sv, mp, mr, msc)
        cam = cams[cname]
        if cname == "neck_back":  # follow the plug
            sp = (T @ np.r_[imp["skin_point"], 1.0])[:3]
            cam = look_at(sp + [0.18, 0.42, 0.10], sp + [0, 0, 0.02], W, H, 30.0, name="neck_back")
        lt = lights[lname]
        colors = shade_splats(cam, full, ch.splats, len(mp), lt)
        G.render_gsplat(cam, full, colors)  # warm-up
        import torch

        torch.cuda.synchronize()
        t = time.perf_counter()
        img, _ = G.render_gsplat(cam, full, colors, background=(0.05, 0.05, 0.055))
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1000
        stem = f"{pname}_{cname}_{lname}"
        write_png(out / f"splat_{stem}.png", img)
        # polygon twin
        mesh_posed = (
            lod1_rest if world is None else lbs(lod1_rest, ch.skeleton, b.joint_indices, b.joint_weights, world)
        )
        t = time.perf_counter()
        pimg, _ = polygon_render(cam, lod1_rest, mesh_posed, tris, lod1_tree, ch.splats, implant_mesh(imp, T), lt)
        pimg[pimg.sum(-1) == 0] = [0.05, 0.05, 0.055]
        write_png(out / f"poly_{stem}.png", pimg)
        rep["renders"].append(
            {"shot": stem, "splat_render_ms": round(ms, 2), "poly_cpu_s": round(time.perf_counter() - t, 1)}
        )
        print(json.dumps(rep["renders"][-1]), flush=True)
        if cname == "neck_back" and pname not in rep["implant"]:
            # the plug goes through the skin by design: score only skin that was outside the metal
            # at rest, and how far into the metal the pose pushes it (clipping)
            sheet_x = ch.sheet.rest if x is None else x
            rs, rp = implant_sdf(imp, np.eye(4), ch.sheet.rest), implant_sdf(imp, np.eye(4), lod1_rest)
            ds, dp = implant_sdf(imp, T, sheet_x), implant_sdf(imp, T, mesh_posed)
            near_s, near_p = (rs > 0) & (ds < 0.03), (rp > 0) & (dp < 0.03)
            rep["implant"][pname] = {
                "splat_skin_points_near": int(near_s.sum()),
                "splat_deepest_into_metal_mm": round(float(-min(ds[near_s].min(), 0.0) * 1000), 2),
                "splat_fraction_clipping": round(float((ds[near_s] < -0.0005).mean()), 4),
                "polygon_vertices_near": int(near_p.sum()),
                "polygon_deepest_into_metal_mm": round(float(-min(dp[near_p].min(), 0.0) * 1000), 2),
                "polygon_fraction_clipping": round(float((dp[near_p] < -0.0005).mean()), 4),
            }
            print(json.dumps(rep["implant"]), flush=True)
        save()
    rep["gpu_after"] = gpu_state()
    save()
    print(json.dumps(rep, default=str))


if __name__ == "__main__":
    main()
