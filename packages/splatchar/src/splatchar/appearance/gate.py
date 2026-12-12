# SPDX-License-Identifier: GPL-3.0-or-later
"""The phase 4 gate: one character renders correctly under three lightings in extreme poses.

``relight_check`` renders every (pose, lighting, view) and measures:

- holes: the share of pixels inside the posed body's silhouette (eroded by 2 px,
  open borders left out) where the splats cover less than 90%;
- shading leak: whether lighting is baked into the albedo (see fit.shading_leak);
- stretch range: the smallest and largest skin stretch the poses produce.

It writes a contact sheet so a person or an agent can look at the result.
The default lightings are the built-in studio, sunset and overcast environments;
pass .hdr files to use real HDRIs.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .camera import frame_points
from .color import write_png
from .fit import shading_leak
from .lighting import Lighting
from .raster import rasterize_mesh, triangulate
from .render import render

MAX_HOLES = 0.005
MAX_LEAK = 0.3
MAX_GROWTH = 1.5  # posed splats' 99th-percentile in-plane size over the rest pose's
EDGE_TOLERANCE = 0.003  # metres of silhouette band not counted as holes
CLOSEUP_RADIUS = 0.12  # metres of skin around the joint a close-up frames
DEFAULT_LIGHTINGS = ("studio", "sunset", "overcast")


def dof_euler(ch, joint: str, dofs: dict[str, float]) -> list[float]:
    """Joint-local XYZ Euler degrees (the pose format) for named anatomical DOF angles,
    e.g. ``{"flexion": 120}``, using the axes in the character's joint specs."""
    from ..skinning import axis_angle

    spec = next(js for js in ch.joint_specs if js.joint == joint)
    axes = {d.name: d.axis for d in spec.dofs}
    R = np.eye(3)
    for name, deg in dofs.items():
        R = R @ axis_angle(axes[name], np.radians(deg))
    x = np.arctan2(R[2, 1], R[2, 2])
    y = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    z = np.arctan2(R[1, 0], R[0, 0])
    return [round(float(np.degrees(a)), 4) for a in (x, y, z)]


def default_poses(ch) -> dict[str, dict]:
    """Extreme poses for the joints the character has: the stub arm's elbow and shoulder, or
    a human's (MHR joint names) elbow, shoulder, hip and knee, from its joint-spec DOF axes."""
    j = set(ch.skeleton.joints)
    poses: dict[str, dict] = {"rest": {}}
    if "lowerarm01.L" in j:
        poses["elbow_flexed_120"] = {"lowerarm01.L": [0, -120, 0]}
    if "upperarm01.L" in j and "lowerarm01.L" in j:
        poses["arm_raised_elbow_60"] = {"upperarm01.L": [0, -60, 0], "lowerarm01.L": [0, -60, 0]}
    specs = {js.joint for js in getattr(ch, "joint_specs", None) or [] if js.dofs}
    if {"l_uparm", "l_lowarm"} <= specs:
        poses["elbow_flexed_120"] = {"l_lowarm": dof_euler(ch, "l_lowarm", {"flexion": 120})}
        poses["arm_raised_elbow_60"] = {
            "l_uparm": dof_euler(ch, "l_uparm", {"abduction": 60}),
            "l_lowarm": dof_euler(ch, "l_lowarm", {"flexion": 60}),
        }
    if {"l_upleg", "l_lowleg"} <= specs:
        poses["hip_90_knee_110"] = {
            "l_upleg": dof_euler(ch, "l_upleg", {"flexion": 90}),
            "l_lowleg": dof_euler(ch, "l_lowleg", {"flexion": 110}),
        }
    return poses


def default_closeups(ch, poses: dict[str, dict]) -> dict[str, str]:
    """{pose name: joint} for close-ups of the bent joints in the default poses."""
    j = set(ch.skeleton.joints)
    pick = {
        "elbow_flexed_120": ("lowerarm01.L", "l_lowarm"),
        "arm_raised_elbow_60": ("lowerarm01.L", "l_lowarm"),
        "hip_90_knee_110": ("l_lowleg",),
    }
    out = {}
    for pname, names in pick.items():
        if pname in poses:
            hit = next((n for n in names if n in j), None)
            if hit:
                out[pname] = hit
    return out


def _joint_position(ch, spec: dict | None, joint: str) -> np.ndarray:
    from ..skinning import rotate_about_joint, world_transforms
    from .render import euler_xyz

    sk = ch.skeleton
    local = rotate_about_joint(sk, {k: euler_xyz(v) for k, v in (spec or {}).items()})
    return world_transforms(sk, local)[sk.index(joint)][:3, 3]


def _splat_size(sv) -> np.ndarray:
    return np.asarray(sv.scales)[:, :2].max(1)


def _open_border_triangles(tris: np.ndarray) -> np.ndarray:
    """Triangles touching an open border (an edge used by only one triangle). Their pixels
    are not counted as holes: a cut edge, like the stub arm's ends, is not a hole in the skin."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
    _, inv, counts = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    border_edge = counts[inv.ravel()] == 1
    border_pts = np.unique(e[border_edge])
    return np.isin(tris, border_pts).any(1)


def _erode(mask: np.ndarray, r: int) -> np.ndarray:
    m = mask.copy()
    for _ in range(r):
        m[1:] &= m[:-1].copy()
        m[:-1] &= m[1:].copy()
        m[:, 1:] &= m[:, :-1].copy()
        m[:, :-1] &= m[:, 1:].copy()
    return m


def _gate_shot(cam, pts, tris, border, sv, s, names, lts, renderer):
    """[(lighting name, image, hole fraction)] for one camera."""
    mr = rasterize_mesh(cam, pts, tris)
    # leave out open borders, and the inside of an open surface seen through its opening
    facing = np.einsum("hwi,hwi->hw", mr.normal, cam.center - mr.position) > 0
    # the mask mesh only approximates the skin's silhouette (by about EDGE_TOLERANCE when it is
    # carried along by a posed sheet), so leave that band out: 2 px, more in close-ups
    r = 2
    if mr.mask.any():
        depth = float(np.median(np.linalg.norm(mr.position[mr.mask] - cam.center, axis=1)))
        r = max(2, int(np.ceil(EDGE_TOLERANCE * float(cam.K[0, 0]) / max(depth, 1e-6))))
    mask = _erode(mr.mask & facing, r) & ~np.where(mr.mask, border[np.maximum(mr.triangle, 0)], False)
    out = []
    for lname, lt in zip(names, lts, strict=True):
        if renderer == "gsplat":  # same image within ~0.005 (docs/appearance.md), much faster
            from .gsplat_backend import render_gsplat
            from .render import splat_radiance

            img, alpha = render_gsplat(cam, sv, splat_radiance(cam, sv, s, lt), background=(0.02, 0.02, 0.02))
        else:
            img, alpha = render(cam, sv, s, lt, background=(0.02, 0.02, 0.02))
        out.append((lname, img, float((alpha[mask] < 0.9).mean()) if mask.any() else 0.0))
    return out


def relight_check(
    ch,
    out_dir: str | Path,
    poses: dict[str, dict] | None = None,
    lightings=DEFAULT_LIGHTINGS,
    views=(0.0, 60.0),
    size: int = 256,
    base_dir: str | Path = ".",
    device: str | None = None,
    renderer: str = "numpy",
    closeups: dict[str, str] | None = None,
) -> dict:
    """Render the character relit in extreme poses (plus close-ups of the bent joints), write
    a contact sheet, and report holes, lighting baked into the albedo, and how much bigger
    splats get when posed (``splat_growth``: 99th percentile in-plane size over rest)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from .bindings import (
        body_points_from_sheet,
        is_sheet_bound,
        make_view_fn,
        posed_nodes,
        render_view_fn,
        rest_points_of,
    )

    sheet_bound = is_sheet_bound(ch)
    poses = poses or default_poses(ch)
    closeups = default_closeups(ch, poses) if closeups is None else closeups
    view_fn = render_view_fn(ch)
    lts = [Lighting.from_spec(lt, base_dir) for lt in lightings]
    names = [lt if isinstance(lt, str) else Lighting.from_spec(lt, base_dir).name for lt in lightings]
    s = ch.splats
    rest = ch.body.points
    tris = triangulate(ch.body.face_counts, ch.body.face_indices)
    border = _open_border_triangles(tris)
    rows, results, row_names = [], [], []
    worst_holes = 0.0
    smin, smax = np.inf, 0.0
    timings, growth = {}, {}
    rest_size = None
    for pname, spec in poses.items():
        t0 = time.perf_counter()
        posed, posed_n = posed_nodes(ch, spec, device)
        timings[pname] = round(time.perf_counter() - t0, 3)
        # the mesh only masks coverage: for sheet skin it follows the posed sheet
        pts = body_points_from_sheet(ch, posed) if sheet_bound else (rest if posed is None else posed)
        sv = view_fn(posed, posed_n, s)
        smin, smax = min(smin, float(sv.stretch.min())), max(smax, float(sv.stretch.max()))
        if rest_size is None:
            rest_size = float(np.percentile(_splat_size(view_fn(None, None, s)), 99))
        growth[pname] = round(float(np.percentile(_splat_size(sv), 99)) / max(rest_size, 1e-12), 3)
        shots = [(pname, pts)]
        if pname in closeups:
            c = _joint_position(ch, spec, closeups[pname])
            near = pts[np.linalg.norm(pts - c, axis=1) < CLOSEUP_RADIUS]
            if len(near) > 3:
                shots.append((f"{pname}_closeup", near))
                m = np.linalg.norm(sv.means - c, axis=1) < CLOSEUP_RADIUS
                if m.any():
                    growth[f"{pname}_closeup"] = round(
                        float(np.percentile(_splat_size(sv)[m], 99)) / max(rest_size, 1e-12), 3
                    )
        for shot, frame in shots:
            row = []
            for az in views:
                cam = frame_points(frame, az, 10.0, size, size, name=f"{shot}_az{az:g}")
                img_row = _gate_shot(cam, pts, tris, border, sv, s, names, lts, renderer)
                for lname, img, holes in img_row:
                    worst_holes = max(worst_holes, holes)
                    results.append({"pose": shot, "view": az, "lighting": lname, "holes": round(holes, 5)})
                    row.append(img)
            rows.append(np.concatenate(row, 1))
            row_names.append(shot)
    sheet = np.concatenate(rows, 0)
    sheet_path = out / "relight_check.png"
    write_png(sheet_path, sheet)
    leak = shading_leak(rest_points_of(ch), s, lts, view=make_view_fn(rest_points_of(ch), ch.sheet)(None, None, s))
    worst_growth = max(growth.values()) if growth else 1.0
    ok = worst_holes <= MAX_HOLES and leak <= MAX_LEAK and worst_growth <= MAX_GROWTH
    return {
        "ok": ok,
        "sheet": str(sheet_path),
        "layout": {"rows": row_names, "columns": [f"az{az:g}/{n}" for az in views for n in names]},
        "worst_holes": round(worst_holes, 5),
        "max_holes": MAX_HOLES,
        "shading_leak": leak,
        "max_shading_leak": MAX_LEAK,
        "stretch_range": [round(smin, 3), round(smax, 3)],
        "splat_growth": growth,
        "max_splat_growth": MAX_GROWTH,
        "renders": results,
        "pose_seconds": timings,
        "note": "sheet-bound skin posed by the flesh solver (settled: slide and sag, no jiggle)" if sheet_bound else "",
    }
