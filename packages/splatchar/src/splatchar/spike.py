# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 1 spike: skin surfels on the MHR body, and the 1.5x skin-stretch gate.

Roadmap gate: "no holes or smearing at 1.5x local stretch". Here that means,
for every sample point on skin stretched to 1.5x or more:

* holes: accumulated surfel opacity at the point is below 0.5 for at most
  0.1% of the points (as at rest);
* smearing: the colour the surfels reconstruct there differs from the true
  test-pattern colour by at most 1.25 times the rest error, and by no more
  than a small absolute amount.

Three deformations are run on the left forearm and the whole body:

* ``forearm_along``: 1.5x along the forearm only (anisotropic, like a limb
  being pulled; area grows 1.5x);
* ``forearm_both``: 1.5x along and 1.5x around (area 2.25x, like a strong bulge);
* ``uniform``: the whole body scaled 1.5x.

Each is measured with the binding as specified (surfel axes follow the skin's
deformation gradient) and with a naive control that only moves surfels and
keeps their rest size, which must show the holes the real binding avoids.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .surfels import checker_color, sample_surface, seed_surfels, surface_coverage, triangle_areas

STRETCH = 1.5
HOLE_ALPHA = 0.5
MAX_HOLE_FRACTION = 0.001
MAX_ERROR_RATIO = 1.25
MAX_ERROR_ABS = 0.02  # linear albedo units, mean over RGB


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def zone_weight(t: np.ndarray, lo=0.25, hi=0.75, ramp=0.12) -> np.ndarray:
    """1 inside [lo, hi] along the limb, smooth ramps to 0 outside."""
    return _smooth((t - (lo - ramp)) / ramp) * _smooth(((hi + ramp) - t) / ramp)


def limb_stretch(points, a, b, along=STRETCH, around=STRETCH, side_x=None) -> np.ndarray:
    """Stretch the skin of the limb a->b by ``along`` along its axis and ``around`` radially, smoothly
    in its middle half; everything beyond b (the hand) moves rigidly with the stretched end."""
    p = np.asarray(points, np.float64)
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    L = np.linalg.norm(b - a)
    axis = (b - a) / L
    t = (p - a) @ axis / L
    radial = (p - a) - np.outer(t * L, axis)
    mask = np.ones(len(p), bool) if side_x is None else p[:, 0] > side_x
    # integrate the along-scale: s(t) = t + (along - 1) * integral of zone weight
    grid = np.linspace(-0.5, 1.5, 4001)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (zone_weight(grid[1:]) + zone_weight(grid[:-1])) * np.diff(grid))])
    t_new = t + (along - 1) * np.interp(t, grid, cum)
    w = zone_weight(t)
    r_new = radial * (1 + (around - 1) * w)[:, None]
    out = p.copy()
    out[mask] = a + np.outer(t_new[mask] * L, axis) + r_new[mask]
    return out


def principal_stretch(rest_points, posed_points, tris) -> tuple[np.ndarray, np.ndarray]:
    """Per triangle (largest in-plane stretch, sqrt of area ratio)."""
    p0, p1 = np.asarray(rest_points)[tris], np.asarray(posed_points)[tris]
    A0 = np.stack([p0[:, 1] - p0[:, 0], p0[:, 2] - p0[:, 0]], -1)  # (T, 3, 2)
    A1 = np.stack([p1[:, 1] - p1[:, 0], p1[:, 2] - p1[:, 0]], -1)
    # F restricted to the tangent plane: A1 = F A0 -> singular values of A1 (A0^T A0)^-1/2 in rest metric
    G0 = np.einsum("nki,nkj->nij", A0, A0)
    G1 = np.einsum("nki,nkj->nij", A1, A1)
    ev = np.linalg.eigvals(np.linalg.solve(G0, G1)).real
    ev = np.sqrt(np.maximum(ev, 0))
    return ev.max(1), np.sqrt(np.prod(ev, 1))


@dataclass
class SpikeSetup:
    rest: np.ndarray
    tris: np.ndarray
    splats: object
    uv_of: object
    color: object
    joints: dict[str, np.ndarray]
    source: str


def mhr_setup(n_splats: int = 200_000, lod: int = 1, assets=None, seed: int = 0, cells: int = 48) -> SpikeSetup:
    from .mhr import MHRModel

    m = MHRModel.load(assets, lod)
    ch = m.character()
    tris = m.faces
    tc, tcf = m.vertex_uv()

    def uv_of(ti, bary):
        return np.einsum("nk,nki->ni", bary, tc[tcf[ti]])

    color = checker_color(uv_of, cells)
    sp = seed_surfels(ch.body.points, tris, n_splats, color=color, seed=seed)
    W = ch.skeleton.bind
    joints = {n: W[i, :3, 3] for i, n in enumerate(m.joint_names)}
    return SpikeSetup(ch.body.points, tris, sp, uv_of, color, joints, ch.source)


def deformation_maps(setup: SpikeSetup) -> dict:
    """name -> function mapping rest points (N, 3) to stretched points."""
    a, b = setup.joints["l_lowarm"], setup.joints["l_wrist"]
    side = a[0] - 0.06
    c = setup.rest.mean(0)
    return {
        "forearm_along": lambda p: limb_stretch(p, a, b, STRETCH, 1.0, side_x=side),
        "forearm_both": lambda p: limb_stretch(p, a, b, STRETCH, STRETCH, side_x=side),
        "uniform": lambda p: c + STRETCH * (np.asarray(p) - c),
    }


def deformations(setup: SpikeSetup) -> dict[str, np.ndarray]:
    """name -> posed body points."""
    return {k: f(setup.rest) for k, f in deformation_maps(setup).items()}


def mapped_normals(f, x: np.ndarray, n: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Normals carried through a deformation map: J^-T n, with J by central differences."""
    J = np.stack([(f(x + e) - f(x - e)) / (2 * eps) for e in np.eye(3) * eps], -1)  # (N, 3, 3)
    m = np.einsum("nji,nj->ni", np.linalg.inv(J), n)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def _verdict(r, rest) -> dict:
    holes = float((r["alpha"] < HOLE_ALPHA).mean())
    err, err0 = float(r["error"].mean()), float(rest["error"].mean())
    return {
        "hole_fraction": holes,
        "mean_alpha": float(r["alpha"].mean()),
        "p01_alpha": float(np.quantile(r["alpha"], 0.001)),
        "color_error": err,
        "color_error_rest": err0,
        "error_ratio": err / max(err0, 1e-9),
        "pass": bool(holes <= MAX_HOLE_FRACTION and err <= MAX_ERROR_RATIO * err0 and err - err0 <= MAX_ERROR_ABS),
    }


def field_setup(setup: SpikeSetup, spacing: float = 0.008, seed: int = 0):
    """The same surfels, bound to a skin sheet seeded on the rest body instead of to its triangles."""
    from .sheet import bind_to_sheet, seed_sheet
    from .splats import quat_to_matrix, rest_world

    sheet = seed_sheet(setup.rest, setup.tris, spacing, seed=seed)
    pos, quat, scale = rest_world(setup.rest, setup.splats)
    nrm = quat_to_matrix(quat)[:, :, 2]
    s = setup.splats
    bound = bind_to_sheet(sheet, pos, nrm, scale, s.opacity, s.albedo, roughness=s.roughness, specular=s.specular)
    return sheet, bound


def evaluate(setup: SpikeSetup, n_samples: int = 400_000, max_eval: int = 40_000, seed: int = 1, field=True) -> dict:
    from .sheet import pose_sheet_splats
    from .splats import quat_to_matrix
    from .surfels import coverage

    rng = np.random.default_rng(seed)
    s_tri, s_bary = sample_surface(setup.rest, setup.tris, n_samples, rng)
    truth_all = setup.color(s_tri, s_bary)
    report = {
        "surfels": len(setup.splats),
        "sigma_mm": float(setup.splats.local_scale[0, 0] * 1000),
        "skin_area_m2": float(triangle_areas(setup.rest, setup.tris).sum()),
        "triangles": len(setup.tris),
        "source": setup.source,
        "gate": {
            "stretch": STRETCH,
            "hole_alpha": HOLE_ALPHA,
            "max_hole_fraction": MAX_HOLE_FRACTION,
            "max_error_ratio": MAX_ERROR_RATIO,
            "max_error_abs": MAX_ERROR_ABS,
        },
        "cases": {},
    }
    if field:
        sheet, fsplats = field_setup(setup)
        report["sheet_particles"] = len(sheet)
        report["sheet_edges"] = len(sheet.edges)
    rest_P = setup.rest[setup.tris[s_tri]]
    x_rest_all = np.einsum("nk,nki->ni", s_bary, rest_P)
    from .splats import triangle_frames

    n_rest_all = triangle_frames(setup.rest, setup.tris[s_tri])[1][:, :, 2]
    for name, f in deformation_maps(setup).items():
        posed = f(setup.rest)
        pmax, parea = principal_stretch(setup.rest, posed, setup.tris)
        hit = pmax[s_tri] >= STRETCH - 0.05
        idx = np.flatnonzero(hit)
        if len(idx) > max_eval:
            idx = rng.choice(idx, max_eval, replace=False)
        st, sb, tr = s_tri[idx], s_bary[idx], truth_all[idx]
        case = {"samples": len(idx), "max_principal_stretch": float(pmax.max()), "max_area_stretch": float(parea.max())}
        t0 = time.perf_counter()
        rest = surface_coverage(setup.rest, setup.rest, setup.splats, st, sb, setup.tris, tr)
        case["bound"] = _verdict(surface_coverage(setup.rest, posed, setup.splats, st, sb, setup.tris, tr), rest)
        case["naive"] = _verdict(
            surface_coverage(setup.rest, posed, setup.splats, st, sb, setup.tris, tr, stretch_scales=False), rest
        )
        case["rest_hole_fraction"] = float((rest["alpha"] < HOLE_ALPHA).mean())
        if field:
            xr, nr = x_rest_all[idx], n_rest_all[idx]
            xp, np_ = f(xr), mapped_normals(f, xr, nr)
            sp = sheet.rest
            r0 = pose_sheet_splats(sheet, sp, sheet.rest_normals, fsplats)
            rest_f = coverage(r0[0], quat_to_matrix(r0[1]), r0[2], fsplats.opacity, fsplats.albedo, xr, nr, tr)
            pp, pn = f(sp), mapped_normals(f, sp, sheet.rest_normals)
            pos, quat, sc, _ = pose_sheet_splats(sheet, pp, pn, fsplats)
            rot = quat_to_matrix(quat)
            case["field"] = _verdict(coverage(pos, rot, sc, fsplats.opacity, fsplats.albedo, xp, np_, tr), rest_f)
            case["field_naive"] = _verdict(
                coverage(pos, rot, fsplats.local_scale, fsplats.opacity, fsplats.albedo, xp, np_, tr), rest_f
            )
            case["field_rest_hole_fraction"] = float((rest_f["alpha"] < HOLE_ALPHA).mean())
            case["field_rest_vs_mesh_rest_error"] = float(rest_f["error"].mean() - rest["error"].mean())
        case["seconds"] = round(time.perf_counter() - t0, 2)
        report["cases"][name] = case
    report["pass"] = all(c["bound"]["pass"] for c in report["cases"].values())
    report["control_catches_holes"] = any(not c["naive"]["pass"] for c in report["cases"].values())
    if field:
        report["field_pass"] = all(c["field"]["pass"] for c in report["cases"].values())
    return report


def run(out_dir: str | Path, n_splats: int = 200_000, lod: int = 1, assets=None, publish_package: bool = True) -> dict:
    """Run the spike end to end: MHR body, surfels, stretch gate, optional package. Writes report.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    setup = mhr_setup(n_splats, lod, assets)
    report = {"setup_seconds": round(time.perf_counter() - t0, 2)}
    report.update(evaluate(setup))
    if publish_package:
        from .mhr import MHRModel
        from .package import publish

        report["packages"] = {}
        for mode in ("triangle", "sheet"):
            ch = MHRModel.load(assets, lod).character(f"MHRSpike{mode.title()}")
            if mode == "triangle":
                ch.splats = setup.splats
            else:
                ch.sheet, ch.splats = field_setup(setup)
            pub = publish(ch, out / "packages", note=f"phase 1 spike, {len(setup.splats)} surfels, {mode} binding")
            files = list(pub.path.parent.glob("*.usd*"))
            report["packages"][mode] = {"path": str(pub.path), "bytes": int(sum(f.stat().st_size for f in files))}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def ride_demo(flex_deg: float = 90.0, activation: float = 1.0, n_splats: int = 20_000, seed: int = 0) -> dict:
    """Field riding on a real muscle field (the stub arm: bones, biceps, triceps): bend the elbow,
    fire the biceps, settle the skin sheet on the field with and without the rest pull, and measure
    holes, colour drift and how far the skin slid. Runs on CPU in seconds."""
    from .muscles import MuscleField, triangles
    from .sheet import bind_to_sheet, pose_sheet_splats, ride, seed_sheet
    from .skinning import axis_angle, lbs, rotate_about_joint, world_transforms
    from .splats import quat_to_matrix
    from .stub import ARM_DIR, stub_arm
    from .surfels import coverage

    ch = stub_arm(rings=41, segments=24, splats=False)
    tris = triangles(ch.body)
    pts = ch.body.points
    sheet = seed_sheet(pts, tris, 0.004, ch.body.joint_indices, ch.body.joint_weights, seed=seed)
    field = MuscleField(ch)
    rest_field = field.at_pose()
    sheet.fat_depth = rest_field.sdf(sheet.rest)
    # surfels with a 3D checker in rest space as the "texture"
    cell = 0.012

    def tex(p):
        k = np.floor(p / cell).astype(np.int64).sum(1) % 2
        return np.where(k[:, None] == 1, [0.20, 0.11, 0.08], [0.62, 0.44, 0.36])

    rng = np.random.default_rng(seed + 1)
    ti, bary = sample_surface(pts, tris, n_splats, rng)
    sp_pos = np.einsum("nk,nki->ni", bary, pts[tris[ti]])
    from .sheet import _vertex_normals

    vn = _vertex_normals(pts, tris)
    sp_n = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
    sp_n /= np.linalg.norm(sp_n, axis=1, keepdims=True)
    sigma = 0.75 * np.sqrt(triangle_areas(pts, tris).sum() / n_splats)
    m = len(ti)
    sc = np.stack([np.full(m, sigma), np.full(m, sigma), np.zeros(m)], 1)
    fs = bind_to_sheet(sheet, sp_pos, sp_n, sc, np.full(m, 0.95), tex(sp_pos))
    # pose: elbow flexion about the axis perpendicular to the arm and the front
    axis = np.cross(ARM_DIR, [0.0, -1.0, 0.0])
    sk = ch.skeleton
    world = world_transforms(sk, rotate_about_joint(sk, {"lowerarm01.L": axis_angle(axis, np.radians(flex_deg))}))
    posed_field = field.at_pose(world, {"biceps_brachii.L": activation})
    anchors = lbs(sheet.rest, sk, sheet.joint_indices, sheet.joint_weights, world)
    # samples = the sheet's own particles, truth = their rest texture
    truth = tex(sheet.rest)
    r0 = pose_sheet_splats(sheet, sheet.rest, sheet.rest_normals, fs)
    rest_cov = coverage(
        r0[0], quat_to_matrix(r0[1]), r0[2], fs.opacity, fs.albedo, sheet.rest, sheet.rest_normals, truth
    )
    out = {
        "particles": len(sheet),
        "surfels": m,
        "flex_deg": flex_deg,
        "activation": activation,
        "biceps_radius_scale": float(posed_field.muscles["biceps_brachii.L"].radius_scale),
    }
    for label, kw in (("rest_pull", {}), ("free_slide", {"slide_pull": 0.0, "limit_pull": 0.0})):
        x, n = ride(sheet, anchors, posed_field.sdf, posed_field.gradient, **kw)
        pos, quat, scale, stretch = pose_sheet_splats(sheet, x, n, fs)
        cov = coverage(pos, quat_to_matrix(quat), scale, fs.opacity, fs.albedo, x, n, truth)
        ga = posed_field.gradient(anchors)
        rest_point = anchors - (posed_field.sdf(anchors) - sheet.fat_depth)[:, None] * ga
        slide = np.linalg.norm(x - rest_point, axis=1)
        v = _verdict(cov, rest_cov)
        v.update(
            {
                "slide_median_mm": float(np.median(slide) * 1000),
                "slide_p99_mm": float(np.quantile(slide, 0.99) * 1000),
                "max_stretch": float(stretch.max()),
                "p99_stretch": float(np.quantile(stretch, 0.99)),
                "depth_error_p99_mm": float(np.quantile(np.abs(posed_field.sdf(x) - sheet.fat_depth), 0.99) * 1000),
                "depth_error_max_mm": float(np.abs(posed_field.sdf(x) - sheet.fat_depth).max() * 1000),
            }
        )
        out[label] = v
    return out
