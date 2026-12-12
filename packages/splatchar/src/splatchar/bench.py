# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-body frame-time benchmark of the field-riding character, per stage.

What a frame costs on one GPU, for a background-sized and a hero-sized character on the
MHR body:

1. **rows**: the posed field rows (bones and muscles as round cones) from the skeleton,
   on the CPU (``BodyField.at_pose``), then uploaded;
2. **anchors**: linear blend skinning of the skin-sheet particles (Warp; the numpy
   version the solver uses today is timed too);
3. **sim**: one frame of phase 3's fat-and-skin solver (``FleshSolver.step_frame``) on the
   skin sheet;
4. **field**: the field's distance and normal at every simulated particle, every row
   (``dense``, what the solver does today) and only the rows near each particle
   (``culled``, lists built at rest);
5. **pose**: every surfel from its 8 particles (the MLS deformation gradient of
   ``sheet.pose_sheet_splats``, as a Warp kernel);
6. **render**: gsplat's 2DGS rasterizer at 1080p, the whole body in frame and a close-up.

The field is the full Z-Anatomy body on the MHR skeleton (``full_body.zanatomy_body``, about
11k rows), or a lighter **proxy** (round-cone muscles around the MHR bones, about 1k rows).
The nearby-row lists are rebuilt on the GPU every frame (``cull_refresh``).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import warp as wp

from .anatomy import Muscle
from .flesh.solver import field_eval, round_cone
from .gpu_pose import SheetPoser, TrianglePoser
from .sheet import SheetSplats, bind_to_sheet, pose_sheet_splats, seed_sheet
from .splats import SplatSet
from .splats import pose as pose_triangles
from .surfels import sample_surface, triangle_areas

SIZES = {
    "background": {"particles": 20_000, "splats": 100_000},
    "hero": {"particles": 200_000, "splats": 1_500_000},
}

# proxy muscle groups: (from joint, to joint, muscles around the segment); l_ entries are mirrored
PROXY = [
    ("c_spine0", "l_upleg", 4),  # gluteals, hip flexors
    ("c_spine0", "c_spine1", 6),  # abdomen, lower back
    ("c_spine1", "c_spine2", 6),
    ("c_spine2", "c_spine3", 6),  # ribcage wall, lats
    ("c_spine3", "l_uparm", 4),  # pectorals, trapezius, upper lats
    ("l_clavicle", "l_uparm", 3),  # deltoid
    ("l_uparm", "l_lowarm", 4),
    ("l_lowarm", "l_wrist", 5),
    ("l_wrist", "l_middle1", 2),
    ("l_upleg", "l_lowleg", 6),
    ("l_lowleg", "l_foot", 4),
    ("l_foot", "l_ball", 2),
    ("c_spine3", "c_neck", 4),
    ("c_neck", "c_head", 4),
    ("c_head", "c_head_null", 2),
]


def _mirror(name: str) -> str:
    return "r_" + name[2:] if name.startswith("l_") else name


def proxy_groups(scale: float = 1.0) -> list[tuple[str, str, int]]:
    out = []
    for a, b, n in PROXY:
        n = max(1, int(round(n * scale)))
        out.append((a, b, n))
        if a.startswith("l_") or b.startswith("l_"):
            out.append((_mirror(a), _mirror(b), n))
    return out


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1), t


def proxy_muscles(ch, scale: float = 1.0, inset: float = 0.006) -> list[Muscle]:
    """Round-cone muscles around the MHR bones, sized from the skin: for each group, n muscles
    spaced around the segment, each filling its angular sector out to ``inset`` under the skin."""
    sk = ch.skeleton
    pos = sk.bind[:, :3, 3]
    skin = np.asarray(ch.body.points, np.float64)
    groups = proxy_groups(scale)
    segs = [(pos[sk.index(a)], pos[sk.index(b)]) for a, b, _ in groups]
    dist = np.stack([_segment_distance(skin, a, b)[0] for a, b in segs], 1)
    owner = dist.argmin(1)
    inv = np.linalg.inv(sk.bind)
    out = []
    for g, (ja, jb, n) in enumerate(groups):
        a, b = segs[g]
        u = (b - a) / np.linalg.norm(b - a)
        ref = np.array([0.0, -1.0, 0.0]) if abs(u[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = ref - (ref @ u) * u
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        mine = skin[owner == g]
        d, t = _segment_distance(mine, a, b) if len(mine) else (np.zeros(0), np.zeros(0))
        keep = (t > 0.1) & (t < 0.9)
        rel = mine[keep] - (a + t[keep, None] * (b - a))
        ang = np.arctan2(rel @ e2, rel @ e1)
        for i in range(n):
            th = 2 * np.pi * i / n
            sector = np.abs(np.angle(np.exp(1j * (ang - th)))) < np.pi / max(n, 2)
            r_skin = float(np.median(d[keep][sector])) if sector.sum() > 3 else 0.03
            r_skin = max(r_skin - inset, 0.01)
            r = 0.45 * r_skin if n > 1 else 0.8 * r_skin
            off = (np.cos(th) * e1 + np.sin(th) * e2) * (r_skin - r if n > 1 else 0.0)
            pa, pb = a + 0.08 * (b - a) + off, b - 0.08 * (b - a) + off
            ia, ib = sk.index(ja), sk.index(jb)
            out.append(
                Muscle(
                    f"proxy_{ja}_{jb}_{i}",
                    ja,
                    jb,
                    tuple((inv[ia] @ np.r_[pa, 1.0])[:3]),
                    tuple((inv[ib] @ np.r_[pb, 1.0])[:3]),
                    radii=np.array([0.5 * r, r, 0.5 * r]),
                    blend_radius=0.01,
                )
            )
    return out


def mhr_proxy_character(assets: str = "", lod: int = 1, scale: float = 1.0):
    from .mhr import MHRModel

    model = MHRModel.load(assets or None, lod)
    ch = model.character("MHRBench")
    ch.muscles = proxy_muscles(ch, scale)
    return ch


def skin_triangles(ch) -> np.ndarray:
    from .appearance.raster import triangulate

    return triangulate(ch.body.face_counts, np.asarray(ch.body.face_indices, np.int64))


def build_skin(ch, particles: int, splats: int, seed: int = 0) -> tuple:
    """Skin sheet of about ``particles`` particles on the MHR rest skin, and ``splats`` surfels bound to it."""
    from .sheet import _vertex_normals

    pts = np.asarray(ch.body.points, np.float64)
    tris = skin_triangles(ch)
    area = float(triangle_areas(pts, tris).sum())
    spacing = math.sqrt(area / particles)
    sheet = seed_sheet(pts, tris, spacing, ch.body.joint_indices, ch.body.joint_weights, seed=seed)
    rng = np.random.default_rng(seed + 1)
    ti, bary = sample_surface(pts, tris, splats, rng)
    pos = np.einsum("nk,nki->ni", bary, pts[tris[ti]])
    vn = _vertex_normals(pts, tris)
    nrm = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    sigma = 0.75 * math.sqrt(area / splats)
    scale = np.tile([sigma, sigma, 0.0], (splats, 1))
    albedo = np.tile([0.6, 0.45, 0.38], (splats, 1)) * rng.uniform(0.9, 1.1, (splats, 1))
    bound = bind_to_sheet(sheet, pos, nrm, scale, np.full(splats, 0.95), albedo)
    # the same surfels bound to the mesh triangles (the fallback and export path), for its posing cost
    tri_bound = SplatSet(
        tris[ti], bary, np.zeros(splats), np.tile([1.0, 0, 0, 0], (splats, 1)), scale, np.full(splats, 0.95), albedo
    )
    ch.splats = tri_bound
    return sheet, bound, {"area_m2": area, "spacing_mm": spacing * 1000, "sigma_mm": sigma * 1000}


# ---------------------------------------------------------------- Warp kernels
@wp.kernel
def lbs_kernel(
    rest: wp.array(dtype=wp.vec3),
    ji: wp.array2d(dtype=int),
    jw: wp.array2d(dtype=float),
    skin: wp.array(dtype=wp.mat44),
    origin: wp.vec3,
    out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    p = rest[i]
    acc = wp.vec3(0.0, 0.0, 0.0)
    for k in range(ji.shape[1]):
        acc += jw[i, k] * wp.transform_point(skin[ji[i, k]], p)
    out[i] = acc - origin


@wp.kernel
def field_dense(
    x: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    ra: wp.array(dtype=float),
    rb: wp.array(dtype=float),
    k: wp.array(dtype=float),
    k_normal: float,
    all_rows: wp.array(dtype=int),  # 0 .. M-1
    dist: wp.array(dtype=float),
    normal: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    d, g = field_eval(x[i], a, b, ra, rb, a, b, ra, rb, k, 0.0, k_normal, all_rows, 0, all_rows.shape[0])
    dist[i] = d
    normal[i] = g


@wp.kernel
def field_culled(
    x: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    ra: wp.array(dtype=float),
    rb: wp.array(dtype=float),
    k: wp.array(dtype=float),
    rows: wp.array2d(dtype=int),
    count: wp.array(dtype=int),
    k_normal: float,
    dist: wp.array(dtype=float),
    normal: wp.array(dtype=wp.vec3),
):
    """The same smooth union as ``field_eval``, over this particle's own rows (in row order)."""
    i = wp.tid()
    p = x[i]
    d = float(1.0e9)  # noqa: UP018 (Warp needs a dynamic variable to mutate in the loop)
    g = wp.vec3(0.0, 0.0, 0.0)
    dg = float(1.0e9)  # noqa: UP018
    for j in range(count[i]):
        m = rows[i, j]
        di, gi = round_cone(p, a[m], b[m], ra[m], rb[m])
        km = k[m]
        if j == 0:
            d = di
            g = gi
            dg = di
        else:
            h = wp.clamp(0.5 + 0.5 * (d - di) / km, 0.0, 1.0)
            d = d * (1.0 - h) + di * h - km * h * (1.0 - h)
            kg = wp.max(km, k_normal)
            hg = wp.clamp(0.5 + 0.5 * (dg - di) / kg, 0.0, 1.0)
            dg = dg * (1.0 - hg) + di * hg - kg * hg * (1.0 - hg)
            g = g * (1.0 - hg) + gi * hg
    gl = wp.length(g)
    if gl > 1.0e-12:
        g = g / gl
    dist[i] = d
    normal[i] = g


@wp.func
def _capsule_bound(p: wp.vec3, a: wp.vec3, b: wp.vec3, r: float):
    ab = b - a
    t = wp.clamp(wp.dot(p - a, ab) / wp.max(wp.dot(ab, ab), 1.0e-12), 0.0, 1.0)
    return wp.length(p - (a + t * ab)) - r


@wp.kernel
def cull_rows(
    x: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    ra: wp.array(dtype=float),
    rb: wp.array(dtype=float),
    reach: float,  # largest blend radius + motion headroom
    rows: wp.array2d(dtype=int),
    count: wp.array(dtype=int),
    wanted: wp.array(dtype=int),  # rows that qualified, before the cap
):
    """Per point, the rows that can change its field value, in row order (the smooth union is order
    dependent), at most ``rows.shape[1]``: rows whose lower bound (thicker capsule) is within the
    nearest row's upper bound (thinner capsule) + ``reach``. Rows farther than the running distance
    + their blend radius leave a smooth union unchanged, so with enough reach this matches the
    dense field (tests/test_bench.py)."""
    i = wp.tid()
    p = x[i]
    best = float(1.0e9)  # noqa: UP018 (an upper bound on the nearest row's distance: its thinner capsule)
    for m in range(a.shape[0]):
        best = wp.min(best, _capsule_bound(p, a[m], b[m], wp.min(ra[m], rb[m])))
    lim = best + reach
    n = int(0)  # noqa: UP018
    cap = rows.shape[1]
    for m in range(a.shape[0]):
        if _capsule_bound(p, a[m], b[m], wp.max(ra[m], rb[m])) <= lim:
            if n < cap:
                rows[i, n] = m
            n += 1
    count[i] = wp.min(n, cap)
    wanted[i] = n


# ---------------------------------------------------------------- the benchmark
def _poses(ch, frames: int) -> list[np.ndarray]:
    """A walk-ish loop: elbows, knees, shoulders and spine bend and come back."""
    from .skinning import axis_angle, rotate_about_joint, world_transforms

    sk = ch.skeleton
    out = []
    for f in range(frames):
        ph = 2 * np.pi * f / max(frames, 1)
        rot = {
            "l_lowarm": axis_angle([1, 0, 0], -0.9 * (0.5 - 0.5 * np.cos(ph))),
            "r_lowarm": axis_angle([1, 0, 0], -0.9 * (0.5 + 0.5 * np.cos(ph))),
            "l_lowleg": axis_angle([1, 0, 0], 0.8 * (0.5 - 0.5 * np.cos(ph))),
            "r_lowleg": axis_angle([1, 0, 0], 0.8 * (0.5 + 0.5 * np.cos(ph))),
            "l_uparm": axis_angle([1, 0, 0], 0.4 * np.sin(ph)),
            "r_uparm": axis_angle([1, 0, 0], -0.4 * np.sin(ph)),
            "c_spine2": axis_angle([0, 0, 1], 0.15 * np.sin(ph)),
        }
        out.append(world_transforms(sk, rotate_about_joint(sk, rot)))
    return out


class _Timer:
    def __init__(self, device: str):
        self.device = device
        self.t: dict[str, list[float]] = {}

    def __call__(self, name: str, fn):
        wp.synchronize_device(self.device)
        _cuda_sync()
        t0 = time.perf_counter()
        r = fn()
        wp.synchronize_device(self.device)
        _cuda_sync()
        self.t.setdefault(name, []).append((time.perf_counter() - t0) * 1000)
        return r

    def summary(self, skip: int) -> dict:
        return {k: round(float(np.median(v[skip:] if len(v) > skip else v)), 3) for k, v in self.t.items()}


def _cuda_sync():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _gpu_used_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return round((total - free) / 2**20, 1)
    except ImportError:
        pass
    return None


def bench_size(
    ch,
    particles: int,
    splats: int,
    frames: int = 24,
    warmup: int = 4,
    device: str | None = None,
    render: bool = True,
    width: int = 1920,
    height: int = 1080,
    out_dir: str | Path | None = None,
    seed: int = 0,
    max_rows: int = 256,
    cull_margin: float = 0.02,
) -> dict:
    from .flesh import field as F
    from .flesh.solver import FleshSolver
    from .skinning import lbs

    wp.init()
    dev = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
    rep: dict = {"device": dev, "gpu_mb": {"start": _gpu_used_mb()}}
    t0 = time.perf_counter()
    sheet, bound, info = build_skin(ch, particles, splats, seed)
    ch.sheet = sheet
    rep["build_s"] = {"skin": round(time.perf_counter() - t0, 2)}
    rep.update(
        particles=len(sheet),
        edges=int(len(sheet.edges)),
        splats=len(bound),
        muscles=len(ch.muscles),
        **{k: round(v, 3) for k, v in info.items()},
    )

    t0 = time.perf_counter()
    solver = FleshSolver()
    solver.build(ch, dev, sheet=sheet)
    rep["build_s"]["solver"] = round(time.perf_counter() - t0, 2)
    rep["rows"] = solver._M
    rep["substeps"] = solver.substeps
    rep["edge_iterations"] = solver.edge_iterations
    origin = solver.origin

    rows_d = wp.zeros((len(sheet), max_rows), dtype=int, device=dev)
    count_d = wp.zeros(len(sheet), dtype=int, device=dev)
    wanted_d = wp.zeros(len(sheet), dtype=int, device=dev)
    reach = float(np.max(solver.rest_prims.k)) + cull_margin
    all_rows = wp.array(np.arange(solver._M, dtype=np.int32), dtype=int, device=dev)

    P = len(sheet)
    rest_d = wp.array(sheet.rest.astype(np.float32), dtype=wp.vec3, device=dev)
    ji = wp.array(np.asarray(sheet.joint_indices, np.int32), dtype=int, device=dev)
    jw = wp.array(np.asarray(sheet.joint_weights, np.float32), dtype=float, device=dev)
    anchors_d = wp.zeros(P, dtype=wp.vec3, device=dev)
    dist_d = wp.zeros(P, dtype=float, device=dev)
    nrm_d = wp.zeros(P, dtype=wp.vec3, device=dev)
    dist_c = wp.zeros(P, dtype=float, device=dev)
    nrm_c = wp.zeros(P, dtype=wp.vec3, device=dev)
    M = solver._M
    prim = [wp.zeros(M, dtype=wp.vec3, device=dev), wp.zeros(M, dtype=wp.vec3, device=dev)]
    prim += [wp.zeros(M, dtype=float, device=dev), wp.zeros(M, dtype=float, device=dev)]
    prim_k = wp.array(solver.rest_prims.k.astype(np.float32), dtype=float, device=dev)
    skin_d = wp.zeros(len(ch.skeleton.joints), dtype=wp.mat44, device=dev)
    inv_bind = np.linalg.inv(ch.skeleton.bind)
    poser = SheetPoser(sheet, bound, dev)
    mesh_rest = np.asarray(ch.body.points, np.float64)
    tri_poser = TrianglePoser(mesh_rest, ch.splats, dev)
    mesh_d = wp.zeros(len(mesh_rest), dtype=wp.vec3, device=dev)
    k_normal = solver.settings.normal_blend
    rep["gpu_mb"]["built"] = _gpu_used_mb()

    render_fn = None
    if render and dev.startswith("cuda"):
        render_fn = _renderer(ch, bound, width, height, poser)

    poses = _poses(ch, frames)
    T = _Timer(dev)
    field_err = []
    for f in range(frames + warmup):
        world = poses[f % len(poses)]
        prims = T("rows_cpu", lambda world=world: F.posed_primitives(solver.muscle_field, world))
        anchors_np = T(
            "anchors_cpu_numpy", lambda world=world: lbs(sheet.rest, ch.skeleton, solver._ji, solver._jw, world)
        )
        skin = np.einsum("jab,jbc->jac", world, inv_bind).astype(np.float32)
        T(
            "anchors_gpu",
            lambda skin=skin: (
                skin_d.assign(skin),
                wp.launch(lbs_kernel, P, [rest_d, ji, jw, skin_d, wp.vec3(*origin)], outputs=[anchors_d], device=dev),
            ),
        )
        T("targets_upload", lambda a=anchors_np, p=prims: solver.set_targets(a, p))
        T("sim_frame", solver.step_frame)
        o = origin  # rows relative to the solver's origin, like its positions
        T(
            "rows_upload",
            lambda prims=prims, o=o: [
                dst.assign(np.asarray(src, np.float32))
                for dst, src in zip(prim, (prims.a - o, prims.b - o, prims.ra, prims.rb), strict=True)
            ],
        )
        T(
            "cull_refresh",
            lambda: wp.launch(cull_rows, P, [solver.x, *prim, reach], outputs=[rows_d, count_d, wanted_d], device=dev),
        )
        T(
            "field_dense",
            lambda: wp.launch(
                field_dense, P, [solver.x, *prim, prim_k, k_normal, all_rows], outputs=[dist_d, nrm_d], device=dev
            ),
        )
        T(
            "field_culled",
            lambda: wp.launch(
                field_culled,
                P,
                [solver.x, *prim, prim_k, rows_d, count_d, k_normal],
                outputs=[dist_c, nrm_c],
                device=dev,
            ),
        )
        if f % 6 == 0:
            field_err.append(np.abs(dist_c.numpy() - dist_d.numpy()))
        T("pose_splats", lambda: poser.pose(solver.x, nrm_c, tuple(origin)))
        mesh_np = lbs(mesh_rest, ch.skeleton, ch.body.joint_indices, ch.body.joint_weights, world)
        mesh_d.assign(mesh_np.astype(np.float32))
        T("pose_splats_triangle", lambda: tri_poser.pose(mesh_d))
        if render_fn is not None:
            render_fn(T)
    rep["gpu_mb"]["peak_after_frames"] = _gpu_used_mb()
    wanted = wanted_d.numpy()
    rep["culled_rows"] = {
        "mean": round(float(count_d.numpy().mean()), 1),
        "p99": int(np.percentile(wanted, 99)),
        "max": int(wanted.max()),
        "cap": max_rows,
        "over_cap": round(float((wanted > max_rows).mean()), 6),
    }
    ms = T.summary(warmup)
    rep["ms"] = ms
    if field_err:
        e = np.concatenate(field_err) * 1000  # lists refreshed every frame at the simulated points
        rep["culled_error_mm"] = {
            "p99": round(float(np.percentile(e, 99)), 4),
            "p999": round(float(np.percentile(e, 99.9)), 4),
            "max": round(float(e.max()), 4),
            "over_0.1mm": round(float((e > 0.1).mean()), 6),
        }
    render_ms = ms.get("render_body", 0.0)
    # the solver culls its own field rows (refreshed every few frames); the normals for posing reuse
    # such lists, so the per-frame cull_refresh here is a worst case and is left out of the sum
    gpu = ("anchors_gpu", "sim_frame", "field_culled", "pose_splats")
    rep["frame_ms_gpu_path"] = round(sum(ms[k] for k in gpu) + render_ms, 3)
    today = (
        "rows_cpu",
        "anchors_cpu_numpy",
        "targets_upload",
        "sim_frame",
        "rows_upload",
        "field_dense",
        "pose_splats",
    )
    rep["frame_ms_today"] = round(sum(ms[k] for k in today) + render_ms, 3)
    # the numpy references, once each, on the last frame's inputs (what the GPU versions replace)
    x_np = solver.points()
    t0 = time.perf_counter()
    pose_sheet_splats(sheet, x_np, nrm_c.numpy().astype(np.float64), bound)
    ms["pose_splats_numpy_reference"] = round((time.perf_counter() - t0) * 1000, 1)
    t0 = time.perf_counter()
    ref = pose_triangles(mesh_rest, mesh_np, ch.splats)
    ms["pose_splats_triangle_numpy_reference"] = round((time.perf_counter() - t0) * 1000, 1)
    rep["pose_triangle_max_error_m"] = float(np.abs(tri_poser.pos.numpy() - ref[0]).max())
    st = solver.stats()
    rep["sim_check"] = {
        "max_slide_mm": round(st["max_slide_m"] * 1000, 3),
        "finite": bool(np.isfinite(st["kinetic_energy"])),
    }
    if out_dir is not None and render_fn is not None:
        render_fn.save(Path(out_dir))
    return rep


def _renderer(ch, s: SheetSplats, width: int, height: int, poser: SheetPoser):
    import torch
    from gsplat import rasterization_2dgs

    from .render import intrinsics, look_at

    pts = np.asarray(ch.body.points)
    lo, hi = pts.min(0), pts.max(0)
    centre = 0.5 * (lo + hi)
    head = np.array([centre[0], centre[1], hi[2] - 0.12])
    cams = {
        "render_body": (look_at(centre + [0, -4.2, 0.0], centre), 28.0),
        "render_closeup": (look_at(head + [0.05, -0.55, 0.0], head), 35.0),
    }
    dev = "cuda"
    colors = torch.as_tensor(np.asarray(s.albedo, np.float32), device=dev)[None]
    opac = torch.as_tensor(np.asarray(s.opacity, np.float32), device=dev)
    bg = torch.ones((1, 3), device=dev)
    mats = {
        k: (
            torch.as_tensor(v.astype(np.float32), device=dev)[None],
            torch.as_tensor(intrinsics(width, height, fov).astype(np.float32), device=dev)[None],
        )
        for k, (v, fov) in cams.items()
    }
    last = {}

    def run(T):
        means = wp.to_torch(poser.pos)
        quats = wp.to_torch(poser.quat)
        scales = wp.to_torch(poser.scale).clone()
        scales[:, 2] = 1e-7
        for name, (view, K) in mats.items():

            def go(view=view, K=K):
                with torch.no_grad():
                    return rasterization_2dgs(
                        means, quats, scales, opac, colors, view, K, width, height, backgrounds=bg
                    )

            out = T(name, go)
            last[name] = out[0][0]

    def save(out_dir: Path):
        from .render import to_srgb, write_png

        out_dir.mkdir(parents=True, exist_ok=True)
        for name, img in last.items():
            write_png(out_dir / f"{name}_{width}x{height}.png", to_srgb(img.float().cpu().numpy()))

    run.save = save
    return run


def run_bench(
    out_dir: str | Path,
    sizes: dict | None = None,
    assets: str = "",
    scale: float = 1.0,
    frames: int = 24,
    render: bool = True,
    field: str = "zanatomy",
) -> dict:
    """Each size on the MHR body; writes bench.json and images to ``out_dir``. ``field``:
    "zanatomy" (the full Z-Anatomy muscle, bone and organ set, ~11k rows) or "proxy"."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"sizes": {}, "field": field}
    try:
        import torch

        if torch.cuda.is_available():
            report["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    for name, sz in (sizes or SIZES).items():
        if field == "zanatomy":
            from .full_body import zanatomy_body

            ch = zanatomy_body()
        elif field == "proxy":
            ch = mhr_proxy_character(assets, scale=scale)
        else:
            raise ValueError(f"field must be 'zanatomy' or 'proxy', not {field!r}")
        from .cloud.gpu_state import quiet, snapshot, summary

        before = snapshot(f"{name} before")
        report["sizes"][name] = bench_size(
            ch, sz["particles"], sz["splats"], frames=frames, render=render, out_dir=out / name
        )
        after = snapshot(f"{name} after")
        report["sizes"][name]["gpu_state"] = {
            **quiet(before, after, idle_check=False),
            "before": summary(before),
            "after": summary(after),
        }
        (out / "bench.json").write_text(json.dumps(report, indent=2))
    return report
