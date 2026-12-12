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
import dataclasses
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
    from splatchar.surfels import detail_density, sample_surface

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
    # more, smaller surfels where the skin curves tightly (eyelids, lips, nostrils, ears): S1
    tri_area = 0.5 * np.linalg.norm(np.cross(*(b.points[tris[:, k]] - b.points[tris[:, 0]] for k in (1, 2))), axis=1)
    sigma0 = 0.75 * np.sqrt(tri_area.sum() / splats)
    dens = detail_density(b.points, tris, vn, sigma0)
    ti, bary = sample_surface(b.points, tris, splats, rng, density=dens)
    pos = np.einsum("nk,nki->ni", bary, b.points[tris[ti]])
    nrm = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    sigma = 0.75 * np.sqrt((tri_area * dens).sum() / splats / dens[ti])
    scale = np.c_[sigma, sigma, np.zeros(splats)]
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


# ---------------------------------------------------------------- film look (deferred, shadows, SSS)
METAL_ALBEDO, METAL_ROUGH, METAL_F0 = (0.0, 0.0, 0.0), 0.22, 0.56  # polished steel: no diffuse, F0 56 %
SKIN_ROUGH = 0.6  # perceptual; measured skin is broad (Weyrich et al. 2006), 0.5 read as wet


def erode_masks(kit: Path, px: int) -> int:
    """Shrink each view's silhouette mask so background and hair at the AI image's edges,
    which never line up exactly with the body, do not get fitted onto the skin."""
    from PIL import Image
    from scipy.ndimage import binary_erosion

    doc = json.loads((kit / "captures.json").read_text())
    n = 0
    for c in doc["captures"]:
        if not c.get("mask"):
            continue
        m = np.asarray(Image.open(kit / c["mask"]).convert("L")) > 127
        m = binary_erosion(m, iterations=px)
        Image.fromarray((m * 255).astype(np.uint8)).save(kit / c["mask"])
        n += 1
    return n


def splat_rest_positions(ch) -> np.ndarray:
    s = ch.splats
    return np.einsum("nk,nki->ni", s.weights, ch.sheet.rest[s.particles]) + s.rest_delta


def film_splat_features(full, s, skin_rest, metal_rest):
    from splatchar.appearance import film as FM

    N, M = len(s), len(metal_rest)
    alb = np.vstack([s.albedo, np.tile(METAL_ALBEDO, (M, 1))])
    rough = np.r_[np.full(N, SKIN_ROUGH), np.full(M, METAL_ROUGH)]
    f0 = np.r_[np.full(N, FM.SKIN_F0), np.full(M, METAL_F0)]
    skin = np.r_[np.ones(N), np.zeros(M)]
    return FM.splat_features(full, alb, rough, f0, np.vstack([skin_rest, metal_rest]), skin)


def mesh_surfels(points, tris, vn):
    """Shadow casters for the polygon twin: surfels on the posed mesh's vertices and triangle
    centres (shadows need the polygon's own posed shape, not the splat skin's)."""
    from types import SimpleNamespace

    cen = points[tris].mean(1)
    cn = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    area = np.linalg.norm(cn, axis=1)
    cn /= np.maximum(area[:, None], 1e-12)
    pos = np.vstack([points, cen])
    nrm = np.vstack([vn, cn])
    sig = 0.6 * np.sqrt(area.sum() / 2 / len(pos)) * 1.6
    # flat discs this large stick out of a curved surface; set them back along the normal so the
    # mesh does not shadow itself (shadow acne)
    pos = pos - 0.5 * sig * nrm
    return SimpleNamespace(
        means=pos, rotations=frame_rot(nrm), scales=np.tile([sig, sig, 0.0], (len(pos), 1)), opacity=np.ones(len(pos))
    )


def poly_material_fn(pts, all_tris, n_skin_tris, mesh_rest, albedo_tree, albedo):
    """Per-pixel material of the polygon twin: colour looked up from the cleaned splat albedo at
    each pixel's rest position (a texture with no resolution limit), steel for the implant."""
    from splatchar.appearance import film as FM

    def fn(pos, tid):
        P = len(pos)
        out = {
            "albedo": np.tile(METAL_ALBEDO, (P, 1)),
            "roughness": np.full(P, METAL_ROUGH),
            "f0": np.full(P, METAL_F0),
            "skin": np.zeros(P),
            "rest": np.zeros((P, 3)),
        }
        sk = tid < n_skin_tris
        t = all_tris[tid[sk]]
        P0, P1, P2 = (pts[t[:, k]] for k in range(3))
        e1, e2, d = P1 - P0, P2 - P0, pos[sk] - P0
        d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
        dd1, dd2 = (d * e1).sum(1), (d * e2).sum(1)
        den = np.maximum(d11 * d22 - d12 * d12, 1e-20)
        v = (d22 * dd1 - d12 * dd2) / den
        w = (d11 * dd2 - d12 * dd1) / den
        bary = np.stack([1 - v - w, v, w], 1)
        rest = np.einsum("nk,nki->ni", bary, mesh_rest[t])
        dist, idx = albedo_tree.query(rest, k=4)
        wt = 1.0 / np.maximum(dist, 1e-6)
        wt /= wt.sum(1, keepdims=True)
        out["albedo"][sk] = np.einsum("nk,nki->ni", wt, albedo[idx])
        out["roughness"][sk] = SKIN_ROUGH
        out["f0"][sk] = FM.SKIN_F0
        out["skin"][sk] = 1.0
        out["rest"][sk] = rest
        return out

    return fn


def leak_and_holes(cam, full, n_skin: int, legacy: bool, ssaa_settings=None) -> dict:
    """See-through, measured: the share of each skin pixel's colour that comes from surfels
    facing away from the camera (the far side of the body), and the share of pixels inside
    the body whose coverage is below 98 % (background showing through gaps)."""
    from splatchar.appearance import film as FM
    from splatchar.appearance import gsplat_backend as G

    vd = cam.center - full.means
    back = (np.einsum("ni,ni->n", full.normals, vd) < 0).astype(np.float64)
    back[n_skin:] = 0.0
    if legacy:
        img, a = G.render_gsplat(cam, full, np.repeat(back[:, None], 3, 1))
        inside = a > 0.5
        leak = img[..., 0][inside] / np.maximum(a[inside], 1e-6)
        return {"back_leak": round(float(leak.mean()), 4), "holes": round(float((a[inside] < 0.98).mean()), 4)}
    feat = np.zeros((len(full.means), FM.N_FEATURES), np.float32)
    feat[:, 0] = back
    feat[:, FM.CH_NORMAL] = full.normals
    feat[:n_skin, FM.CH_SKIN] = 1.0
    import torch

    with torch.no_grad():
        gb = FM.gsplat_gbuffer(full, feat, ssaa_settings)(cam, "cuda")
        inside = (gb.alpha > FM.HIT_ALPHA).cpu().numpy()
        leak = gb.feat[..., 0].cpu().numpy()[inside]
        a = FM.opaque_coverage(gb.alpha).cpu().numpy()[inside]
    return {"back_leak": round(float(leak.mean()), 4), "holes": round(float((a < 0.98).mean()), 4)}


def side_by_side(path: Path, panels: list[tuple[str, np.ndarray]], crop=None) -> None:
    """One image of labelled display-space panels (H, W, 3 in 0..1)."""
    from PIL import Image, ImageDraw

    ims = []
    for label, img in panels:
        im = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
        if crop is not None:
            im = im.crop(crop)
        ImageDraw.Draw(im).text((12, 10), label, fill=(235, 235, 235))
        ims.append(im)
    w, h = ims[0].size
    out = Image.new("RGB", (w * len(ims), h))
    for i, im in enumerate(ims):
        out.paste(im, (i * w, 0))
    out.save(path)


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
    ap.add_argument("--ssaa", type=int, default=2, help="film renders: supersampling per axis")
    ap.add_argument("--mask-erode", type=int, default=8, help="pixels to shrink AI-view masks by before fitting")
    ap.add_argument("--cycles-samples", type=int, default=256)
    ap.add_argument("--no-cycles", action="store_true", help="skip the Cycles reference renders")
    a = ap.parse_args()

    from scipy.spatial import cKDTree

    from splatchar.appearance import film as FM
    from splatchar.appearance import gsplat_backend as G
    from splatchar.appearance import image_metrics as IM
    from splatchar.appearance import lighting as LT
    from splatchar.appearance.bindings import make_view_fn, posed_nodes
    from splatchar.appearance.camera import look_at
    from splatchar.appearance.color import acescg_to_srgb, write_png
    from splatchar.appearance.concept import make_concept_kit
    from splatchar.appearance.cycles_ref import export_shot
    from splatchar.appearance.cycles_ref import render as cycles_render
    from splatchar.appearance.fit import load_captures
    from splatchar.appearance.gate import dof_euler
    from splatchar.appearance.raster import vertex_normals
    from splatchar.appearance.skin import clean_skin_albedo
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

    rep["masks_eroded"] = erode_masks(kit, a.mask_erode)
    caps = load_captures(kit, ch)
    view_fn = make_view_fn(None, ch.sheet, fitting=True)
    s0 = ch.splats
    t = time.perf_counter()
    # colour only: gloss stays at skin values (the AI views bake highlights in) and the shading
    # normal may tilt 5 degrees at most (more turns view disagreement into speckled highlights)
    fitted, frep = G.fit_appearance_gsplat(
        ch.sheet.rest,
        s0,
        caps,
        steps=a.fit_steps,
        view_fn=view_fn,
        sheet=ch.sheet,
        max_normal_tilt_deg=5.0,
        fit_material=False,
    )
    rep["fit_s"] = round(time.perf_counter() - t, 1)
    rep["fit"] = {k: v for k, v in frep.items() if k in ("final_loss", "seconds", "steps")}
    if truth is not None:
        err = np.abs(fitted.albedo - truth).mean(1)
        rep["fit"]["albedo_mae_vs_truth"] = round(float(err.mean()), 4)
    raw_albedo = fitted.albedo.copy()
    ch.splats = fitted
    skin_rest = splat_rest_positions(ch)
    t = time.perf_counter()
    clean, crep = clean_skin_albedo(raw_albedo, skin_rest)
    crep["seconds"] = round(time.perf_counter() - t, 1)
    crep["mean_albedo_before"] = [round(float(x), 4) for x in raw_albedo.mean(0)]
    crep["mean_albedo_after"] = [round(float(x), 4) for x in clean.mean(0)]
    rep["skin_colour_cleanup"] = crep
    ch.splats.albedo = clean
    print(json.dumps({"fit": rep["fit"], "cleanup": crep}, default=str), flush=True)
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
    lod1_tree = cKDTree(skin_rest)
    lo, hi = lod1_rest.min(0), lod1_rest.max(0)
    c = 0.5 * (lo + hi)
    head = np.array([c[0], c[1], hi[2] - 0.11])
    W, H = a.width, a.height
    cams = {
        "body": look_at(c + [-1.4, -4.0, 0.1], c, W, H, 30.0, name="body"),
        "face": look_at(head + [-0.12, -0.62, 0.03], head, W, H, 30.0, name="face"),
        # a beauty close-up: cheek, nose and eye fill the frame (about 0.1 mm per pixel)
        "face_close": look_at(head + [-0.09, -0.30, 0.01], head + [-0.01, -0.07, -0.01], W, H, 30.0, name="face_close"),
        "neck_back": look_at(imp["skin_point"] + [0.18, 0.42, 0.10], imp["skin_point"] + [0, 0, 0.02], W, H, 30.0),
    }
    lights = {"studio": LT.studio(), "sunset": LT.sunset(), "overcast": LT.overcast()}
    shots = [
        ("rest", "body", "studio"),
        ("rest", "face", "studio"),
        ("rest", "face_close", "studio"),
        ("rest", "face_close", "sunset"),
        ("action", "body", "studio"),
        ("action", "body", "sunset"),
        ("action", "body", "overcast"),
        ("neck_extension", "neck_back", "studio"),
        ("rest", "neck_back", "studio"),
    ]
    cycles_shots = {"rest_face_studio", "rest_face_close_studio", "action_body_studio"}
    st = FM.FilmSettings(ssaa=a.ssaa)
    bg = np.array(st.background)
    legacy_display = lambda img: np.clip(acescg_to_srgb(img), 0, 1)  # noqa: E731 (PR 30's clip, no tone curve)
    rep["renders"] = []
    rep["implant"] = {}
    rep["film_settings"] = {k: v for k, v in st.__dict__.items() if k != "extra"}
    import torch

    dev = a.device or "cuda"
    for pname, cname, lname in shots:
        stem = f"{pname}_{cname}_{lname}"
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
        entry: dict = {"shot": stem}

        # (a) the PR 30 renderer: shade per splat, alpha-blend (raw fitted colour) -- the "before"
        sl = dataclasses.replace(ch.splats)
        sl.albedo = raw_albedo
        colors = shade_splats(cam, full, sl, len(mp), lt)
        G.render_gsplat(cam, full, colors)  # warm-up
        torch.cuda.synchronize()
        t = time.perf_counter()
        limg, la = G.render_gsplat(cam, full, colors, background=tuple(bg))
        torch.cuda.synchronize()
        entry["legacy_render_ms"] = round((time.perf_counter() - t) * 1000, 1)
        legacy = legacy_display(limg)
        write_png(out / f"legacy_{stem}.png", limg)

        # (b) film splats: G-buffer, shadows from the splats, SSS, dual-lobe skin, SSAA, ACES
        feat = film_splat_features(full, ch.splats, skin_rest, metal_rest)
        means = full.means
        cen = 0.5 * (means.min(0) + means.max(0))
        rad = float(np.linalg.norm(means - cen, axis=1).max())
        entry["gpu_before_film"] = gpu_state()
        torch.cuda.synchronize()
        t = time.perf_counter()
        shadows = FM.make_shadows(FM.depth_fn_gsplat(full), lt, cen, rad, st, dev)
        torch.cuda.synchronize()
        entry["film_shadow_maps_ms"] = round((time.perf_counter() - t) * 1000, 1)
        gfn = FM.gsplat_gbuffer(full, feat, st)
        FM.render_film(cam, gfn, lt, shadows, st, dev)  # warm-up (kernels)
        torch.cuda.synchronize()
        t = time.perf_counter()
        fimg, fa, fb = FM.render_film(cam, gfn, lt, shadows, st, dev, keep_buffers=True)
        torch.cuda.synchronize()
        entry["film_render_ms"] = round((time.perf_counter() - t) * 1000, 1)
        entry["gpu_after_film"] = gpu_state()
        inside = fa > 0.99
        entry["film_buffers"] = {
            "coverage": round(float(inside.mean()), 4),
            **{
                k: [round(float(x), 4) for x in fb[k][inside].mean(0)] if inside.any() else None
                for k in ("albedo", "irradiance", "ao", "diffuse", "specular", "key_shadow")
                if k in fb
            },
        }
        film = FM.aces_filmic(fimg, st.exposure)
        FM.write_film_png(out / f"splat_{stem}.png", fimg, st.exposure)

        # (c) polygon twin, same film shading: LBS mesh, colour looked up per pixel
        mesh_posed = (
            lod1_rest if world is None else lbs(lod1_rest, ch.skeleton, b.joint_indices, b.joint_weights, world)
        )
        ipts, itris = implant_mesh(imp, T)
        pts = np.vstack([mesh_posed, ipts])
        all_tris = np.vstack([tris, itris + len(mesh_posed)])
        pvn = vertex_normals(pts, all_tris)
        t = time.perf_counter()
        # sun shadows from the exact mesh z-buffer; the soft environment visibility from surfels on it
        pshadows = FM.make_shadows(
            FM.depth_fn_gsplat(mesh_surfels(pts, all_tris, pvn)),
            lt,
            cen,
            rad,
            st,
            dev,
            sun_depth_fn=FM.depth_fn_mesh(pts, all_tris),
        )
        mat_fn = poly_material_fn(pts, all_tris, len(tris), lod1_rest, lod1_tree, ch.splats.albedo)
        pimg, pa, pb = FM.render_film(
            cam, FM.mesh_gbuffer(pts, all_tris, pvn, mat_fn), lt, pshadows, st, dev, keep_buffers=True
        )
        if "key_shadow" in pb and "key_shadow" in fb:
            both = (pa > 0.99) & (fa > 0.99)
            entry["key_light_shadowed"] = {
                "splat": round(float(fb["key_shadow"][both, 0].mean()), 4),
                "poly": round(float(pb["key_shadow"][both, 0].mean()), 4),
            }
        entry["poly_film_s"] = round(time.perf_counter() - t, 1)
        poly = FM.aces_filmic(pimg, st.exposure)
        FM.write_film_png(out / f"poly_{stem}.png", pimg, st.exposure)

        # (d) Cycles path-traced reference (random-walk SSS) of the polygon twin
        ref = None
        if stem in cycles_shots and not a.no_cycles:
            dist, idx = lod1_tree.query(lod1_rest, k=4)
            wv = 1 / np.maximum(dist, 1e-6)
            vert_alb = np.einsum("nk,nki->ni", wv / wv.sum(1, keepdims=True), ch.splats.albedo[idx])
            npz = out / f"cycles_{stem}.npz"
            export_shot(npz, mesh_posed, tris, vert_alb, cam, lt, implant=(ipts, itris), samples=a.cycles_samples)
            cr = cycles_render(npz, out / f"cycles_{stem}")
            npz.unlink(missing_ok=True)
            if "image" in cr:
                cimg = cr["image"] * cr["alpha"][..., None] + (1 - cr["alpha"][..., None]) * bg
                ref = FM.aces_filmic(cimg, st.exposure)
                FM.write_film_png(out / f"cycles_{stem}.png", cimg, st.exposure)
                entry["cycles"] = {"seconds": cr["seconds"], "log": cr["log"]}
            else:
                entry["cycles"] = {k: v for k, v in cr.items() if k != "image"}

        # metrics on skin both renders cover (the implant is excluded by the skin flag)
        from scipy.ndimage import binary_erosion

        mask = (fa > 0.99) & (pa > 0.99) & (la > 0.5)
        mask = binary_erosion(mask, iterations=3)
        if mask.sum() > 500:
            entry["metrics"] = {
                "legacy": IM.compare(legacy, mask, ref),
                "splat_film": IM.compare(film, mask, ref),
                "poly_film": IM.compare(poly, mask, ref),
            }
            if ref is not None:
                entry["metrics"]["cycles"] = IM.compare(ref, mask)
                # the reference has no pores: score the splats without them too, to separate
                # fit noise from intended detail
                st_np = dataclasses.replace(st, pores=False)
                nimg, _, _ = FM.render_film(cam, FM.gsplat_gbuffer(full, feat, st_np), lt, shadows, st_np, dev)
                entry["metrics"]["splat_film_no_pores"] = IM.compare(FM.aces_filmic(nimg, st.exposure), mask, ref)
        entry["see_through"] = {
            "legacy": leak_and_holes(cam, full, len(ch.splats), legacy=True),
            "film": leak_and_holes(FM.scaled_camera(cam, st.ssaa), full, len(ch.splats), False, st),
        }
        panels = [("before: PR 30 splats", legacy), ("after: film splats", film), ("polygon twin, film shading", poly)]
        if ref is not None:
            panels.append(("Cycles path-traced reference", ref))
        side_by_side(out / f"compare_{stem}.png", panels)
        rep["renders"].append(entry)
        print(json.dumps({k: v for k, v in entry.items() if not k.startswith("gpu_")}, default=str), flush=True)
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
    print(json.dumps({k: v for k, v in rep.items() if k != "renders"}, default=str))


if __name__ == "__main__":
    main()
