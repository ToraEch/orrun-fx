# SPDX-License-Identifier: GPL-3.0-or-later
"""Polygon track, gate A (phase P1): the hero character as a mesh carried by the skin sheet, in Cycles.

1. **Body**: the go/no-go hero (full Z-Anatomy field body on the MHR skeleton, neck plug implant),
   its skin sheet seeded on MHR LOD ``--sheet-lod`` and the render mesh MHR LOD ``--lod``
   (LOD 0: 147k triangles) bound to the sheet (``splatchar.polymesh``).
2. **Look**: surfels on the sheet carry a procedural skin albedo, roughness and specular (the look
   itself is phase P2); they are baked once into UDIM textures on MHR's UVs.
3. **Animation**: ``--frames`` frames at 24 fps from rest into the go/no-go's extreme pose (elbow 120,
   hip 90, knee 110 degrees, neck extended against the plug) and back, simulated by the flesh
   solver with jiggle. Every frame the mesh is posed on the sheet (Warp), tangles are blended to
   linear blend skinning, and the frame goes into a USD cache with the plug as a rigid part.
4. **Measures**: per-frame write time, skin-to-implant clipping of the mesh vs the polygon twin
   (the same mesh, linear blend skinned), tangled triangles before and after the fallback.
5. **Cycles**: ``orrunfx-blender`` renders the cache (``--blender``): every frame small for a
   contact sheet, and hero stills at full size.

Writes report.json, the cache and the renders to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]  # orrun-fx/


def value_noise(p: np.ndarray, freq: float, seed: int) -> np.ndarray:
    """Smooth 3D value noise in about -1..1 (trilinear on a hashed lattice)."""
    rng = np.random.default_rng(seed)
    table = rng.uniform(-1, 1, 4096)
    q = p * freq
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)

    def h(a, b, c):
        return table[(a * 73856093 ^ b * 19349663 ^ c * 83492791) % 4096]

    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (f[:, 0] if dx else 1 - f[:, 0])
                    * (f[:, 1] if dy else 1 - f[:, 1])
                    * (f[:, 2] if dz else 1 - f[:, 2])
                )
                out = out + w * h(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
    return out


def skin_look(p: np.ndarray) -> dict:
    """A plain procedural skin (ACEScg albedo, roughness, specular) on rest positions: an even
    light-medium tone with soft blotches and fine mottling. A stand-in until P2's skin model."""
    base = np.array([0.42, 0.29, 0.22])
    low = value_noise(p, 9.0, 1)
    mid = value_noise(p, 40.0, 2)
    fine = value_noise(p, 220.0, 3)
    red = np.array([0.04, -0.015, -0.012])
    alb = base * (1 + 0.06 * low[:, None] + 0.035 * mid[:, None] + 0.02 * fine[:, None]) + red * (
        0.5 + 0.5 * mid[:, None]
    )
    rough = np.clip(0.48 + 0.05 * mid + 0.04 * fine, 0.3, 0.7)
    spec = np.clip(0.5 + 0.05 * low, 0.3, 0.7)
    return {"albedo": np.clip(alb, 0.02, 0.9), "roughness": rough, "specular": spec}


def camera(eye, target, fov_deg: float) -> tuple[np.ndarray, float]:
    """(world_from_camera 4x4 looking down -Z with +Y up, vertical fov)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, up, back, eye
    return M, fov_deg


def smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def animation(ch, frames: int) -> list[dict]:
    """Rest -> extreme pose -> neck extension only -> rest, eased, as pose dicts per frame."""
    from splatchar.appearance.gate import dof_euler

    neck = {"c_neck": dof_euler(ch, "c_neck", {"flexion": -35}), "c_head": dof_euler(ch, "c_head", {"flexion": -20})}
    action = {
        "l_lowarm": dof_euler(ch, "l_lowarm", {"flexion": 120}),
        "l_upleg": dof_euler(ch, "l_upleg", {"flexion": 90}),
        "l_lowleg": dof_euler(ch, "l_lowleg", {"flexion": 110})
        if any(js.joint == "l_lowleg" and js.dofs for js in ch.joint_specs)
        else [0, 0, 0],
        **neck,
    }
    keys = [(0.0, {}), (0.4, action), (0.6, action), (0.8, neck), (1.0, {})]
    joints = sorted(action)
    out = []
    for f in range(frames):
        t = f / max(frames - 1, 1)
        k = max(i for i, (tk, _) in enumerate(keys) if tk <= t + 1e-9)
        k = min(k, len(keys) - 2)
        (t0, a), (t1, b) = keys[k], keys[k + 1]
        s = smooth((t - t0) / max(t1 - t0, 1e-9))
        out.append(
            {
                j: [(1 - s) * x + s * y for x, y in zip(a.get(j, [0, 0, 0]), b.get(j, [0, 0, 0]), strict=True)]
                for j in joints
            }
        )
    return out, {"action": action, "neck_extension": neck}


def rigid_plug(ch, imp: dict):
    """The neck plug as a rigid :class:`Implant` on c_neck (pinned rim, collider), seated on the sheet
    the same way the solver seats it, so measures and the exported part use the solver's geometry."""
    from splatchar.flesh.implants import Implant

    sk = ch.skeleton
    j = sk.index(imp["joint"])
    B = sk.bind[j]
    inv = np.linalg.inv(B)
    n0 = imp["normal"]
    t1 = np.cross(n0, [1.0, 0, 0] if abs(n0[0]) < 0.9 else [0, 1.0, 0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n0, t1)
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = imp["skin_point"] + imp["radius"] * (np.cos(th)[:, None] * t1 + np.sin(th)[:, None] * t2)

    def loc(p):
        return (inv @ np.r_[p, 1.0])[:3]

    plug = Implant(
        "neck_plug", imp["joint"], [(loc(imp["a"]), loc(imp["b"]), imp["radius"])], np.array([loc(p) for p in rim])
    )
    return plug.seated(ch.sheet.rest, B)


def cylinder_mesh(a: np.ndarray, b: np.ndarray, r: float, segs: int = 48, bevel: float = 0.0008):
    """A closed capped cylinder from a to b (the collider's exact shape, edges chamfered by ``bevel``)."""
    u = (b - a) / np.linalg.norm(b - a)
    t1 = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(u, t1)
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    ring = np.cos(th)[:, None] * t1 + np.sin(th)[:, None] * t2
    rings = [a + (r - bevel) * ring, a + bevel * u + r * ring, b - bevel * u + r * ring, b + (r - bevel) * ring]
    V = np.vstack([*rings, a[None], b[None]])
    tris = []
    for k in range(3):
        for i in range(segs):
            j = (i + 1) % segs
            p, q = k * segs, (k + 1) * segs
            tris += [[p + i, q + i, q + j], [p + i, q + j, p + j]]
    ca, cb = 4 * segs, 4 * segs + 1
    tris += [[ca, (i + 1) % segs, i] for i in range(segs)]
    last = 3 * segs
    tris += [[cb, last + i, last + (i + 1) % segs] for i in range(segs)]
    return V, np.array(tris, np.int64)


def build(a):
    from hero_e2e import add_implant, implant_geometry

    from splatchar.appearance.raster import triangulate
    from splatchar.full_body import zanatomy_body
    from splatchar.mhr import MHRModel
    from splatchar.polymesh import bind_mesh, vertex_normals
    from splatchar.sheet import bind_to_sheet, seed_sheet

    ch = zanatomy_body("Hero")
    sheet_model = MHRModel.load(a.assets, a.sheet_lod)
    sb = sheet_model.character("MHR").body
    ch.body = sb
    stris = triangulate(sb.face_counts, sb.face_indices)
    imp = implant_geometry(ch, sb.points, vertex_normals(sb.points, stris))
    rigid = getattr(a, "implant", "rigid") == "rigid"
    if not rigid:
        add_implant(ch, imp)  # PR 30's way: the plug as a hard organ in the field
    ch.sheet = seed_sheet(sb.points, stris, a.spacing, sb.joint_indices, sb.joint_weights)
    imp["rigid"] = rigid_plug(ch, imp) if rigid else None
    model = sheet_model if a.lod == a.sheet_lod else MHRModel.load(a.assets, a.lod)
    mb = model.character("MHR").body
    mtris = triangulate(mb.face_counts, mb.face_indices)
    tc, tf = model.vertex_uv()
    uv = np.asarray(tc, np.float64)[np.asarray(tf, np.int64)]  # (T, 3, 2) face-varying
    from splatchar.flesh.pose import pose_skin

    implants = [imp["rigid"]] if imp["rigid"] is not None else None
    rest_skin = pose_skin(ch, None, device=getattr(a, "device", None), implants=implants)  # the solver's rest normals
    sm = bind_mesh(
        ch.sheet, mb.points, mtris, joint_indices=mb.joint_indices, joint_weights=mb.joint_weights, uv=uv,
        sheet_normals=rest_skin.normals,
    )  # fmt: skip
    # look surfels on the sheet: one per mesh vertex region is plenty for a procedural look
    n = len(mb.points) * 2
    rng = np.random.default_rng(5)
    from splatchar.surfels import sample_surface

    ti, bary = sample_surface(mb.points, mtris, n, rng)
    vn = vertex_normals(mb.points, mtris)
    pos = np.einsum("nk,nki->ni", bary, mb.points[mtris[ti]])
    nrm = np.einsum("nk,nki->ni", bary, vn[mtris[ti]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    area = float(
        np.linalg.norm(np.cross(*(mb.points[mtris[:, k]] - mb.points[mtris[:, 0]] for k in (1, 2))), axis=1).sum() / 2
    )
    sig = 0.75 * np.sqrt(area / n)
    look = skin_look(pos)
    ch.splats = bind_to_sheet(
        ch.sheet, pos, nrm, np.tile([sig, sig, 0.0], (n, 1)), np.full(n, 0.95), look["albedo"],
        roughness=look["roughness"], specular=look["specular"],
    )  # fmt: skip
    return ch, imp, sm, (pos, nrm, sig, look)


def render(a, cache: Path, out: Path, rep: dict) -> None:
    """orrunfx-blender: a contact sheet of every frame, then hero stills."""
    if not a.blender:
        rep["cycles"] = {"skipped": "no --blender"}
        return
    env = {**__import__("os").environ, "PYTHONPATH": str(REPO / "src")}
    base = [sys.executable, "-m", "orrunfx.render.blender", str(cache), "--blender", a.blender, "--device", "AUTO"]
    jobs = [
        (
            "contact",
            ["--camera", "body", "--frames", "all", "--res", a.contact_res, "--samples", str(a.contact_samples)],
        ),
    ]
    for cam, frame in (
        ("body", a.frames * 2 // 5),
        ("face", 1),
        ("face", a.frames // 2),
        ("neck", a.frames * 3 // 4),
        ("body", 1),
    ):
        jobs.append(
            (
                f"still_{cam}_{frame:03d}",
                ["--camera", cam, "--frames", str(frame), "--res", a.res, "--samples", str(a.samples)],
            )
        )
    rep["cycles"] = []
    for name, extra in jobs:
        t = time.perf_counter()
        target = out / "renders" / name / "f_####"
        p = subprocess.run(base + extra + ["--out", str(target)], capture_output=True, text=True, env=env)
        entry = {"job": name, "s": round(time.perf_counter() - t, 1), "exit": p.returncode}
        lines = [ln for ln in (p.stdout + p.stderr).splitlines() if "orrun-fx:" in ln or "Error" in ln]
        entry["log"] = lines[-6:]
        if p.returncode != 0:
            entry["tail"] = (p.stdout + p.stderr)[-2000:]
        rep["cycles"].append(entry)
        print(json.dumps(entry)[:1500], flush=True)
    contact_sheet(out / "renders" / "contact", out / "contact_sheet.png")


def contact_sheet(folder: Path, dst: Path, cols: int = 8) -> None:
    from PIL import Image

    files = sorted(folder.glob("*.png"))
    if not files:
        return
    ims = [Image.open(f).convert("RGB") for f in files]
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), (20, 20, 20))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet.save(dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="poly-out")
    ap.add_argument("--assets", default=None)
    ap.add_argument("--lod", type=int, default=0, help="MHR LOD of the render mesh (0: 147k triangles)")
    ap.add_argument("--sheet-lod", type=int, default=1, help="MHR LOD the skin sheet is seeded on")
    ap.add_argument("--spacing", type=float, default=0.006)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tex-res", type=int, default=4096)
    ap.add_argument("--format", default="usdc", choices=["usdc", "usda"])
    ap.add_argument(
        "--implant", default="rigid", choices=["rigid", "field"], help="plug as a rigid part or a field organ"
    )
    ap.add_argument("--blender", default="", help="Blender executable for the Cycles renders (none: skip)")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--contact-res", default="480x270")
    ap.add_argument("--contact-samples", type=int, default=48)
    a = ap.parse_args()

    from hero_e2e import gpu_state, implant_mesh, implant_sdf, implant_transform

    from splatchar.flesh.implants import capped_cylinder_np
    from splatchar.flesh.pose import simulate_skin, world_from_spec
    from splatchar.mesh_cache import MeshCacheWriter
    from splatchar.polymesh import MeshPoser, bake_textures, push_out_of_cylinders, surfel_lookup, untangle
    from splatchar.skinning import lbs

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"gpu_before": gpu_state(), "args": vars(a)}

    def save():
        (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))

    t = time.perf_counter()
    ch, imp, sm, (spos, snrm, ssig, look) = build(a)
    rep["build_s"] = round(time.perf_counter() - t, 1)
    rep["mesh"] = {
        "vertices": len(sm),
        "triangles": len(sm.tris),
        **{k: v for k, v in sm.info.items() if not k.startswith("_")},
    }
    rep["sheet_particles"] = len(ch.sheet)
    print(json.dumps({k: rep[k] for k in ("build_s", "mesh", "sheet_particles")}), flush=True)
    save()

    # look: bake once at rest
    t = time.perf_counter()
    rest_surfels = np.einsum("nk,nki->ni", ch.splats.weights, ch.sheet.rest[ch.splats.particles]) + ch.splats.rest_delta
    lk = surfel_lookup(rest_surfels, snrm, np.full(len(spos), ssig))
    tex = bake_textures(sm, look, lk, out / "textures", res=a.tex_res)
    rep["bake"] = {**tex, "s": round(time.perf_counter() - t, 1)}
    save()

    # animation through the flesh solver, mesh posed per frame
    poses, keyposes = animation(ch, a.frames)
    rep["poses"] = keyposes
    poser = MeshPoser(sm, ch.sheet, a.device)
    rep["pose_device"] = poser.device
    ext = "usdc" if a.format == "usdc" else "usda"
    cache = out / f"hero_poly.{ext}"
    sk = ch.skeleton
    plug = imp["rigid"]
    jp = sk.index(imp["joint"])
    if plug is not None:
        ca, cb, cr = (
            plug.world_cylinders(sk.bind[jp])[0][:3],
            plug.world_cylinders(sk.bind[jp])[0][3:6],
            plug.world_cylinders(sk.bind[jp])[0][6],
        )
        ipts, itris = cylinder_mesh(ca, cb, cr)
        rep["implant"] = {"kind": "rigid", **{k: v for k, v in plug.extra.items()}}
    else:
        ipts, itris = implant_mesh(imp, np.eye(4))
        rep["implant"] = {"kind": "field organ"}

    def plug_sdf(T, world, x):
        if plug is None:
            return implant_sdf(imp, T, x)
        c = plug.world_cylinders(world[jp])[0]
        return capped_cylinder_np(np.asarray(x, np.float64), c[:3], c[3:6], c[6])

    w = MeshCacheWriter(cache, "Hero", sm.tris, sm.rest, uv=sm.uv, look={"skin": dict(tex["files"])})
    w.add_implant("neck_plug", ipts, itris)
    lo, hi = sm.rest.min(0), sm.rest.max(0)
    c = 0.5 * (lo + hi)
    head = np.array([c[0], c[1], hi[2] - 0.11])
    hgt = hi[2] - lo[2]
    for name, eye, target, fov in (
        ("body", c + np.array([-1.3, -3.8, 0.05]) * hgt / 1.8, c + [0, 0, -0.02], 30.0),
        ("face", head + [-0.14, -0.62, 0.03], head + [0, 0, -0.01], 28.0),
        ("neck", imp["skin_point"] + [0.22, 0.48, 0.10], imp["skin_point"] + [0, 0, 0.0], 30.0),
    ):
        M, fov = camera(eye, target, fov)
        w.add_camera(name, M, fov, 16 / 9)
        if name == "neck":
            neck_rest = M
    world0 = world_from_spec(ch, {})
    outside = plug_sdf(np.eye(4), world0, sm.rest) > 0
    sheet_outside = plug_sdf(np.eye(4), world0, ch.sheet.rest) > 0
    implants = [plug] if plug is not None else None
    frames_rep = []
    t_sim = time.perf_counter()
    for f, skin in enumerate(simulate_skin(ch, poses, device=a.device, implants=implants), start=1):
        world = world_from_spec(ch, poses[f - 1])
        t0 = time.perf_counter()
        x = poser.pose(skin.points, skin.normals)
        t1 = time.perf_counter()
        lb = lbs(sm.rest, sk, sm.joint_indices, sm.joint_weights, world)
        x, tang = untangle(sm, x, lb)
        T = implant_transform(ch, imp, world)
        d_raw = plug_sdf(T, world, x)
        pushed = 0
        if plug is not None:
            x, pushed = push_out_of_cylinders(x, plug.world_cylinders(world[jp]), outside)
        t2 = time.perf_counter()
        neck_cam = T @ neck_rest  # the neck camera rides with the plug
        dt_write = w.add_frame(f, x, {"neck_plug": T}, {"neck": neck_cam})
        d_mesh = plug_sdf(T, world, x)
        d_lbs = plug_sdf(T, world, lb)
        d_sheet = plug_sdf(T, world, skin.points)
        near = outside & (d_mesh < 0.03)
        near_l = outside & (d_lbs < 0.03)
        near_s = sheet_outside & (d_sheet < 0.03)
        e = {
            "frame": f,
            "pose_ms": round((t1 - t0) * 1000, 1),
            "fix_ms": round((t2 - t1) * 1000, 1),
            "write_ms": round(dt_write * 1000, 1),
            **tang,
            "pushed_out": pushed,
            "sheet_clip_mm": round(float(-min(d_sheet[near_s].min(), 0.0) * 1000), 3) if near_s.any() else 0.0,
            "raw_clip_mm": round(float(-min(d_raw[near].min(), 0.0) * 1000), 3) if near.any() else 0.0,
            "clip_mm": round(float(-min(d_mesh[near].min(), 0.0) * 1000), 3) if near.any() else 0.0,
            "clip_frac": round(float((d_mesh[near] < -0.0005).mean()), 4) if near.any() else 0.0,
            "lbs_clip_mm": round(float(-min(d_lbs[near_l].min(), 0.0) * 1000), 3) if near_l.any() else 0.0,
            "lbs_clip_frac": round(float((d_lbs[near_l] < -0.0005).mean()), 4) if near_l.any() else 0.0,
        }
        frames_rep.append(e)
        if f % 8 == 0 or f == 1:
            print(json.dumps(e), flush=True)
    rep["sim_and_export_s"] = round(time.perf_counter() - t_sim, 1)
    rep["cache"] = w.close()
    rep["frames"] = frames_rep
    fr = frames_rep
    rep["summary"] = {
        "triangles": len(sm.tris),
        "mean_write_ms": round(float(np.mean([e["write_ms"] for e in fr])), 1),
        "mean_pose_ms": round(float(np.mean([e["pose_ms"] for e in fr])), 1),
        "max_clip_mm": max(e["clip_mm"] for e in fr),
        "max_sheet_clip_mm": max(e["sheet_clip_mm"] for e in fr),
        "max_raw_mesh_clip_mm": max(e["raw_clip_mm"] for e in fr),
        "max_clip_frac": max(e["clip_frac"] for e in fr),
        "lbs_max_clip_mm": max(e["lbs_clip_mm"] for e in fr),
        "lbs_max_clip_frac": max(e["lbs_clip_frac"] for e in fr),
        "max_tangled_before": max(e["tangled_before"] for e in fr),
        "max_tangled_after": max(e["tangled_after"] for e in fr),
    }
    s = rep["summary"]
    s["gate"] = {
        "write_under_0.5s": rep["cache"]["per_frame_with_save_s"] < 0.5,
        "clip_under_0.5mm": s["max_clip_mm"] < 0.5,
    }
    print(json.dumps(s), flush=True)
    save()
    render(a, cache, out, rep)
    rep["gpu_after"] = gpu_state()
    save()


if __name__ == "__main__":
    main()
