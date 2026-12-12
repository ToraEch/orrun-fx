# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 3 gate on the stub arm: skin slides instead of stretching over a flexing
biceps, and jiggle settles without jitter.

The clip: from A-pose the elbow flexes to ``flex_deg`` and the shoulder swings forward
by ``swing_deg`` in ``move_s`` seconds, then both stop dead and hold. The sudden stop is
what makes the fat jiggle.

Measured against the *glued* baseline (anchors pushed out to their rest fat depth,
no sliding), at the end of the hold:

- ``stretch_ratio``: mean edge strain over the biceps, sim / glued (lower = the skin
  slid instead of stretching). Gate: <= ``max_stretch_ratio``.
- ``mean_slide_mm`` over the biceps: the skin actually moved along the surface.
  Gate: >= ``min_slide_mm``.
- ``jiggle_mm``: largest distance of a point over the biceps from where it finally
  comes to rest, after the stop (there must be visible jiggle). Gate: >= ``min_jiggle_mm``.
- ``settle_s``: time after the stop until kinetic energy stays below 0.1 % of its peak.
  Gate: <= ``max_settle_s``.
- ``jitter_mm``: largest back-and-forth motion (second difference of a point's position
  over three frames) in the last ``tail_s`` seconds. Gate: <= ``max_jitter_mm``.
  ``creep_mm_per_frame`` reports any slow one-way easing that is left.

Settling and jitter leave out the elbow crease (``crease_halfwidth`` either side of
the elbow): at 110 degrees the skin there folds into itself, which needs skin
self-collision, a later step. ``crease_jitter_mm`` reports it so it stays visible.
- no NaNs, no point more than 3 cm from its anchor.
"""

from __future__ import annotations

import time

import numpy as np

from ..skinning import axis_angle
from ..stub import ARM_DIR, SHOULDER, UPPER, stub_arm
from . import field as F
from .solver import FleshSettings, FleshSolver, glued

FLEX_AXIS = np.cross(ARM_DIR, [0.0, -1.0, 0.0])  # rotating ARM_DIR toward the front (-Y)
FLEX_AXIS = FLEX_AXIS / np.linalg.norm(FLEX_AXIS)

THRESHOLDS = {
    "max_stretch_ratio": 0.6,
    "min_slide_mm": 1.0,
    "min_jiggle_mm": 1.0,
    "max_settle_s": 1.0,
    "max_jitter_mm": 0.01,  # 1/30 of a pixel for a 4K close-up 1 m away (a pixel is about 0.3 mm there)
    "max_anchor_dist_mm": 30.0,
}


def _ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def pose_at(ch, t: float, flex_deg: float, swing_deg: float, move_s: float) -> np.ndarray:
    u = _ease(t / move_s)
    rot = {
        "lowerarm01.L": axis_angle(FLEX_AXIS, np.radians(flex_deg) * u),
        "upperarm01.L": axis_angle(FLEX_AXIS, np.radians(swing_deg) * u),
    }
    return F.posed_from_rotations(ch, rot)


def biceps_region(
    rest: np.ndarray, prims: F.Primitives, edges: np.ndarray, within: float = 0.02, elbow_gap: float = 0.04
):
    """Edges over the biceps belly: rest midpoint within ``within`` metres of the biceps'
    surface and at least ``elbow_gap`` above the elbow. The elbow crease itself is left
    out: there the skin folds onto itself, which needs self-collision (a later step),
    not sliding."""
    sub = prims.subset(np.array([o.startswith("biceps") for o in prims.owner]))
    mid = 0.5 * (rest[edges[:, 0]] + rest[edges[:, 1]])
    d, _ = F.sdf(sub, mid)
    along = (mid - SHOULDER) @ ARM_DIR
    return (d < within) & (along < UPPER - elbow_gap)


def edge_strain(points, edges, rest_len) -> np.ndarray:
    return np.abs(np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1) / rest_len - 1.0)


def run_gate(
    settings: FleshSettings | None = None,
    device: str | None = None,
    flex_deg: float = 110.0,
    swing_deg: float = 35.0,
    move_s: float = 0.35,
    hold_s: float = 2.0,
    tail_s: float = 0.5,
    crease_halfwidth: float = 0.05,
    rings: int = 29,
    segments: int = 16,
    thresholds: dict | None = None,
    record: bool = False,
    sheet_spacing: float = 0.0,
) -> dict:
    """``sheet_spacing`` > 0 runs on phase 1's meshless skin sheet seeded over the stub arm at
    that spacing (metres) instead of on the arm's mesh points."""
    th = {**THRESHOLDS, **(thresholds or {})}
    s = settings or FleshSettings()
    ch = stub_arm(rings=rings, segments=segments, splats=False)
    sol = FleshSolver(s)
    from .solver import mesh_edges

    if sheet_spacing > 0:
        from ..sheet import seed_sheet

        b = ch.body
        quads = b.face_indices.reshape(-1, 4)
        tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        sheet = seed_sheet(b.points, tris, sheet_spacing, b.joint_indices, b.joint_weights)
        sol.build(ch, device, sheet=sheet)
        edges = sol.edges.numpy().astype(np.int64)
    else:
        sol.build(ch, device)
        edges = mesh_edges(ch.body.face_counts, ch.body.face_indices, diagonals=False)
    rest = sol.rest_points
    rest_len = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    region = biceps_region(rest, sol.rest_prims, edges)
    region_pts = np.unique(edges[region])
    along = (rest - SHOULDER) @ ARM_DIR
    crease = np.abs(along - UPPER) < crease_halfwidth

    n_frames = int(round((move_s + hold_s) * s.fps))
    stop_frame = int(np.ceil(move_s * s.fps))
    ke, frames, post = [], [], []
    import warp as wp

    t0 = time.perf_counter()
    sim_s = 0.0
    for f in range(n_frames + 1):
        world = pose_at(ch, f / s.fps, flex_deg, swing_deg, move_s)
        sol.set_pose(world)
        if f:
            wp.synchronize_device(sol.device)
            ts = time.perf_counter()
            sol.step_frame()
            wp.synchronize_device(sol.device)
            if f > 1:  # the first frame compiles or captures
                sim_s += time.perf_counter() - ts
        x = sol.points()
        v = sol.velocities()
        ke.append(0.5 * float(np.sum(v[~crease] ** 2)))
        if f >= stop_frame:
            post.append(x)
        if record:
            frames.append(x)
    wall = time.perf_counter() - t0

    x = sol.points()
    prims = sol._prims_np
    g = glued(prims, sol.anchors(), sol.depth0, s.normal_blend)
    strain_sim = edge_strain(x, edges, rest_len)[region]
    strain_glued = edge_strain(g, edges, rest_len)[region]
    slide = np.linalg.norm(sol.slide_offsets()[region_pts], axis=1)

    ke = np.array(ke)
    after = ke[stop_frame:]
    peak = after.max() if len(after) else 0.0
    above = np.nonzero(after > 1e-3 * max(peak, 1e-30))[0]
    settle_s = (above[-1] + 1) / s.fps if len(above) else 0.0
    post = np.array(post)
    jig = np.linalg.norm(post[:, region_pts] - x[None, region_pts], axis=2).max(axis=1)
    tail = post[-int(tail_s * s.fps) - 1 :]
    # jitter = back-and-forth motion: the second difference of positions over frames. A slow
    # steady creep (skin still easing into place) has almost none and is reported separately.
    if len(tail) > 2:
        shake = np.linalg.norm(np.diff(tail, n=2, axis=0), axis=2).max(axis=0)
        creep = np.linalg.norm(tail[-1] - tail[-2], axis=1)
    else:
        shake = creep = np.zeros(len(x))
    jitter = float(shake[~crease].max())
    crease_jitter = float(shake[crease].max())
    anchor_dist = float(np.linalg.norm(x - sol.anchors(), axis=1)[~crease].max())

    m = {
        "stretch_glued": float(strain_glued.mean()),
        "stretch_sim": float(strain_sim.mean()),
        "stretch_ratio": float(strain_sim.mean() / max(strain_glued.mean(), 1e-12)),
        "max_stretch_glued": float(strain_glued.max()),
        "max_stretch_sim": float(strain_sim.max()),
        "mean_slide_mm": float(slide.mean() * 1e3),
        "max_slide_mm": float(slide.max() * 1e3),
        "jiggle_mm": float(jig.max() * 1e3),
        "settle_s": float(settle_s),
        "jitter_mm": jitter * 1e3,
        "crease_jitter_mm": crease_jitter * 1e3,  # reported, not gated: needs self-collision
        "creep_mm_per_frame": float(creep.max() * 1e3),  # reported: slow easing at the end of the hold
        "max_anchor_dist_mm": anchor_dist * 1e3,
        "finite": bool(np.isfinite(x).all()),
    }
    checks = {
        "slides_not_stretches": m["stretch_ratio"] <= th["max_stretch_ratio"]
        and m["mean_slide_mm"] >= th["min_slide_mm"],
        "jiggles": m["jiggle_mm"] >= th["min_jiggle_mm"],
        "settles": m["settle_s"] <= th["max_settle_s"],
        "no_jitter": m["jitter_mm"] <= th["max_jitter_mm"],
        "stable": m["finite"] and m["max_anchor_dist_mm"] <= th["max_anchor_dist_mm"],
    }
    out = {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": m,
        "thresholds": th,
        "settings": s.to_dict(),
        "clip": {"flex_deg": flex_deg, "swing_deg": swing_deg, "move_s": move_s, "hold_s": hold_s, "frames": n_frames},
        "device": str(sol.device),
        "particles": sol._P,
        "wall_s": wall,
        "ms_per_frame": wall / max(n_frames, 1) * 1e3,  # whole loop: rig on the host, readback, metrics
        "sim_ms_per_frame": sim_s / max(n_frames - 1, 1) * 1e3,  # the solver's substeps only
        "kinetic_energy": ke.tolist(),
        "jiggle_by_frame_mm": [j * 1e3 for j in jig],
    }
    if record:
        out["frames"] = np.array(frames)
    return out


def write_cache(result: dict, path: str, name: str = "StubArm", rings: int = 29, segments: int = 16) -> str:
    """Write a recorded gate run (``run_gate(record=True)``) as a self-contained USD point
    cache: the stub body mesh with time-sampled points, metres, Z up, 24 fps. Opens in
    usdview and Blender, and is how the sim hands frames to other tools."""
    from pxr import Usd, UsdGeom, Vt

    from .. import conventions as C

    ch = stub_arm(name, rings=rings, segments=segments, splats=False)
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, C.METERS_PER_UNIT)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    st.SetTimeCodesPerSecond(result["settings"]["fps"])
    frames = result["frames"]
    st.SetStartTimeCode(0)
    st.SetEndTimeCode(len(frames) - 1)
    root = UsdGeom.Xform.Define(st, f"/{ch.root}")
    st.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(st, f"/{ch.root}/{C.GEO}/{C.BODY}")
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(ch.body.face_counts.astype(np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(ch.body.face_indices.astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    pts = mesh.CreatePointsAttr()
    for f, x in enumerate(frames):
        pts.Set(Vt.Vec3fArray.FromNumpy(np.asarray(x, np.float32)), f)
    st.GetRootLayer().Save()
    return str(path)
