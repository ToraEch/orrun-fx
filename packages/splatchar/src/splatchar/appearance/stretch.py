# SPDX-License-Identifier: GPL-3.0-or-later
"""Splat density tied to skin stretch.

Three parts, all driven by the skin's deformation gradient F per triangle (the
same F that ``splats.pose`` uses to stretch each surfel, PhysGaussian's rule):

1. Build time: ``plan_density`` finds each triangle's largest principal stretch
   over a set of sample poses (elbows, knees, mouth), and ``densify`` adds
   splats there, so that at the most stretched pose the splats are no bigger than
   at rest and detail does not smear.
2. Render time, compression: ``stretch_opacity`` lowers opacity where skin is
   squashed, so piled-up surfels keep the same coverage per area instead of
   darkening fringes.
3. Render time, wrinkles: ``compression_wrinkles`` tilts shading normals into
   fine folds across the direction of compression. Wrinkles come from the
   compression map, not from extra splats.
"""

from __future__ import annotations

import numpy as np

from ..splats import SplatSet, triangle_frames


def in_plane_stretch(rest_points: np.ndarray, posed_points: np.ndarray, tris: np.ndarray):
    """Principal stretches of each triangle in its own plane.

    Returns (sigma_min (T,), sigma_max (T,), u_min (T, 2) direction of least stretch in
    the rest triangle's (t, b) frame, A (T, 3, 2) images of the rest t and b axes)."""
    R0, E0 = triangle_frames(rest_points, tris)
    _, E1 = triangle_frames(posed_points, tris)
    F = np.einsum("nij,njk->nik", E1, np.linalg.inv(E0))
    A = np.einsum("nij,njk->nik", F, R0[:, :, :2])
    C = np.einsum("nji,njk->nik", A, A)
    w, V = np.linalg.eigh(C)
    s = np.sqrt(np.maximum(w, 0))
    return s[:, 0], s[:, 1], V[:, :, 0], A


def stretch_opacity(opacity: np.ndarray, stretch: np.ndarray) -> np.ndarray:
    """Opacity under compression (stretch < 1): 1 - (1 - a)^(stretch^2) keeps coverage per
    unit area constant as surfels crowd together. Stretched skin keeps its opacity:
    its surfels grow with the skin instead."""
    a = np.clip(np.asarray(opacity, np.float64), 0, 0.999)
    s2 = np.clip(np.asarray(stretch, np.float64), 0, 1) ** 2
    return np.where(np.asarray(stretch) < 1, 1 - (1 - a) ** s2, a)


def compression_wrinkles(
    rest_points: np.ndarray,
    posed_points: np.ndarray,
    s: SplatSet,
    normals: np.ndarray,
    wavelength: float = 0.006,
    full_at: float = 0.25,
    max_tilt: float = 0.45,
) -> np.ndarray:
    """Shading normals with fine folds where the skin is compressed.

    Folds run across the direction of greatest compression with the given
    wavelength (metres, in rest space, so they stay put on the skin). Their depth
    grows with compression and is full at ``full_at`` (25% shorter). ``max_tilt``
    is the largest normal tilt in radians. Folds need at least two splats per
    wavelength to show; finer folds alias, so keep wavelength above twice the splat
    spacing."""
    smin, _, u, A = in_plane_stretch(rest_points, posed_points, s.triangle)
    comp = np.clip((1 - smin) / full_at, 0, 1)
    if not comp.any():
        return normals
    R0, _ = triangle_frames(rest_points, s.triangle)
    d0 = np.einsum("nij,nj->ni", R0[:, :, :2], u)  # rest-space compression direction
    P0 = np.asarray(rest_points, np.float64)[s.triangle]
    x0 = np.einsum("nk,nki->ni", s.barycentric, P0)
    phase = 2 * np.pi * np.einsum("ni,ni->n", x0, d0) / wavelength
    d1 = np.einsum("nij,nj->ni", A, u)
    d1 /= np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-12)
    tilt = np.tan(max_tilt * comp * np.sin(phase))
    n = normals + tilt[:, None] * d1
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def plan_density(rest_points: np.ndarray, s: SplatSet, posed_points_list, max_factor: int = 9) -> np.ndarray:
    """How many times more splats each splat's triangle needs: ceil(max principal stretch^2)
    over the sample poses, clipped to 1..max_factor. Returns a factor per splat."""
    tris = s.triangle
    worst = np.ones(len(tris))
    for posed in posed_points_list:
        _, smax, _, _ = in_plane_stretch(rest_points, posed, tris)
        worst = np.maximum(worst, smax)
    return np.clip(np.ceil(worst**2 - 1e-6), 1, max_factor).astype(np.int64)


def densify(s: SplatSet, factor: np.ndarray, seed: int = 0) -> tuple[SplatSet, np.ndarray]:
    """Replace each splat whose factor k > 1 by k smaller splats spread over the same
    area of its triangle. In-plane scales shrink by sqrt(k), so coverage stays the
    same; material is copied from the parent. Returns (new splats, parent index)."""
    factor = np.asarray(factor, np.int64)
    rng = np.random.default_rng(seed)
    parent = np.repeat(np.arange(len(s)), factor)
    k = factor[parent].astype(np.float64)
    # children jitter around the parent inside its footprint, in barycentric space
    first = np.r_[0, np.cumsum(factor)[:-1]]
    child = np.arange(len(parent)) - first[parent]
    golden = 2.39996323
    r = np.sqrt((child + 0.5) / k) * (k > 1)
    th = child * golden + rng.uniform(0, 2 * np.pi, len(s))[parent]
    # footprint radius in barycentric units, about the parent's sigma relative to its triangle size
    spread = 0.3
    du, dv = spread * r * np.cos(th), spread * r * np.sin(th)
    bary = s.barycentric[parent] + np.stack([-du - dv, du, dv], -1)
    bary = np.clip(bary, 0, None)
    bary /= bary.sum(1, keepdims=True)
    scale = s.local_scale[parent].copy()
    scale[:, :2] /= np.sqrt(k)[:, None]

    def take(a):
        return None if a is None else np.asarray(a)[parent]

    out = SplatSet(
        triangle=s.triangle[parent],
        barycentric=bary,
        offset=s.offset[parent],
        local_orientation=s.local_orientation[parent],
        local_scale=scale,
        opacity=s.opacity[parent],
        albedo=s.albedo[parent],
        roughness=take(s.roughness),
        specular=take(s.specular),
        normal=take(s.normal),
        kernel=s.kernel,
        extra={kk: np.asarray(v)[parent] for kk, v in s.extra.items()},
    )
    return out, parent


# ---------------------------------------------------------------- field-riding (sheet) skin
def sheet_stretch(sheet, s, posed: np.ndarray, posed_normals: np.ndarray):
    """Per sheet surfel: principal stretches (s1 >= s2) of the skin around it and the rest-space
    tangent direction d1 (unit, world) that stretches by s1."""
    from ..sheet import sheet_gradient
    from ..splats import quat_to_matrix

    _, F, _, _ = sheet_gradient(sheet, posed, posed_normals, s)
    T0 = quat_to_matrix(s.rest_orientation)[:, :, :2]  # rest tangent frame (N, 3, 2)
    _, sv, Vt = np.linalg.svd(np.einsum("nij,njk->nik", F, T0), full_matrices=False)
    d1 = np.einsum("nij,nj->ni", T0, Vt[:, 0, :])
    return sv[:, 0], sv[:, 1], d1


def plan_sheet_density(sheet, s, posed_list, max_factor: int = 9):
    """For each sheet surfel, over the sample poses ((points, normals) of the sheet): its worst
    stretch, as (n1, n2, d1). n1 children go along the rest direction d1 that stretches most
    and n2 across it, n = ceil(stretch), with n1 * n2 <= max_factor. Splitting along the
    stretch, not evenly, needs about s1 times as many splats instead of s1 squared. Also
    returns s1 itself (pass it to :func:`densify_sheet` as ``slack``)."""
    N = len(s)
    s1 = np.ones(N)
    s2 = np.ones(N)
    d1 = None
    for pts, nrm in posed_list:
        a, b, d = sheet_stretch(sheet, s, pts, nrm)
        if d1 is None:
            d1 = d.copy()
        worse = a > s1
        s1[worse], d1[worse] = a[worse], d[worse]
        s2 = np.maximum(s2, b)  # cross-stretch: the worst over the poses (rarely another pose's)
    if d1 is None:
        d1 = np.zeros((N, 3))
    n1 = np.clip(np.ceil(s1 - 0.05), 1, max_factor).astype(np.int64)  # 5% slack: no split for noise
    n2 = np.clip(np.ceil(s2 - 0.05), 1, None).astype(np.int64)
    n2 = np.maximum(np.minimum(n2, max_factor // n1), 1)
    return n1, n2, d1, s1


def densify_sheet(
    s,
    n1: np.ndarray,
    n2: np.ndarray,
    d1: np.ndarray,
    slack: np.ndarray | None = None,
    spacing_per_sigma: float = 1.33,
    overlap: float = 1.15,
):
    """Split each sheet surfel into an n1 x n2 grid of smaller surfels over its own footprint,
    n1 along the rest direction d1. Children hang from the parent's particles with the parent's
    weights and offset rest deltas, so posing spreads them along the stretch; each child's
    scale is the parent's divided by n along that axis (times ``overlap``), so at full stretch it is back to
    about the parent's rest size. ``slack`` (per parent: the anatomical slack, or else
    the planned stretch s1) is stored on the children as the ``slack`` extra: that skin is
    spare at rest, like the loose skin on the back of the elbow, and renders folded until
    it is stretched out (see :func:`slack_folds`). Returns (new splats, parent index)."""
    from ..sheet import SheetSplats
    from ..splats import matrix_to_quat, quat_to_matrix

    n1 = np.asarray(n1, np.int64)
    n2 = np.asarray(n2, np.int64)
    k = n1 * n2
    parent = np.repeat(np.arange(len(s)), k)
    first = np.r_[0, np.cumsum(k)[:-1]]
    c = np.arange(len(parent)) - first[parent]
    a1, a2 = n1[parent], n2[parent]
    i, j = c % a1, c // a1
    R0 = quat_to_matrix(s.rest_orientation)
    nrm = R0[:, :, 2]
    d = np.asarray(d1, np.float64)
    d = d - np.einsum("ni,ni->n", d, nrm)[:, None] * nrm
    dn = np.linalg.norm(d, axis=1)
    d = np.where(dn[:, None] > 1e-9, d / np.maximum(dn, 1e-12)[:, None], R0[:, :, 0])  # unsplit: keep frame
    e = np.cross(nrm, d)
    # the parent's sigma along d and e (its in-plane covariance in the rest frame)
    sx, sy = s.local_scale[:, 0], s.local_scale[:, 1]
    du = np.einsum("ni,ni->n", d, R0[:, :, 0]), np.einsum("ni,ni->n", d, R0[:, :, 1])
    eu = np.einsum("ni,ni->n", e, R0[:, :, 0]), np.einsum("ni,ni->n", e, R0[:, :, 1])
    sig_d = np.sqrt((du[0] * sx) ** 2 + (du[1] * sy) ** 2)
    sig_e = np.sqrt((eu[0] * sx) ** 2 + (eu[1] * sy) ** 2)
    split = k[parent] > 1
    off = ((i + 0.5) / a1 - 0.5)[:, None] * (spacing_per_sigma * sig_d)[parent][:, None] * d[parent]
    off += ((j + 0.5) / a2 - 0.5)[:, None] * (spacing_per_sigma * sig_e)[parent][:, None] * e[parent]
    R = np.stack([d, e, nrm], -1)
    rot = np.where(split[:, None], matrix_to_quat(R)[parent], s.rest_orientation[parent])
    scale = s.local_scale[parent].copy()
    # a little wider than an exact tiling, so the children's tails close the gaps the parent's
    # tails used to cover
    scale[split, 0] = overlap * sig_d[parent][split] / a1[split]
    scale[split, 1] = overlap * sig_e[parent][split] / a2[split]

    def take(x):
        return None if x is None else np.asarray(x)[parent]

    out = SheetSplats(
        particles=s.particles[parent],
        weights=s.weights[parent],
        rest_delta=s.rest_delta[parent] + off,
        rest_orientation=rot,
        local_scale=scale,
        opacity=s.opacity[parent],
        albedo=s.albedo[parent],
        roughness=take(s.roughness),
        specular=take(s.specular),
        extra={kk: np.asarray(v)[parent] for kk, v in s.extra.items()},
        kernel=s.kernel,
        normal=_rotate_normals(s, R, split, parent),
    )
    if slack is not None:
        old = np.asarray(s.extra.get("slack", np.ones(len(s))), np.float64)[parent]
        out.extra["slack"] = np.maximum(np.asarray(slack, np.float64)[parent], old)
    return out, parent


MAX_FOLD_TILT = 0.6  # radians: the deepest a slack fold ever tilts the shading normal


def splat_slack(ch, s) -> np.ndarray | None:
    """Anatomical slack per sheet surfel (spare skin over elbows, knees, knuckles; 1 = none),
    from the flesh solver's joint-slack map (``splatchar.flesh.slack.sheet_slack``) at the
    character's age, weighted over each surfel's particles. None when that map is not
    available, and densify_sheet then uses the planned stretch instead."""
    try:
        from ..flesh.slack import sheet_slack
    except ImportError:
        return None
    age = float((getattr(ch, "measurements", None) or {}).get("age_years", 30.0))
    p = np.asarray(sheet_slack(ch, ch.sheet, age=age), np.float64)
    return np.einsum("nk,nk->n", s.weights, p[s.particles])


def slack_scale_for(ch) -> float:
    """How much spare skin a character's joints carry, from ``measurements["age_years"]``
    (default 30): 1 up to age 25, rising to 1.5 by 75. When the flesh solver's slack map is
    available it already depends on age, so this is 1. More slack means deeper folds that
    take more stretch to smooth out; it never becomes loose flaps (folds are shading only,
    and their depth is capped at MAX_FOLD_TILT)."""
    try:
        from ..flesh import slack as _  # noqa: F401

        return 1.0
    except ImportError:
        pass
    age = float((getattr(ch, "measurements", None) or {}).get("age_years", 30.0))
    return 1.0 + 0.5 * float(np.clip((age - 25.0) / 50.0, 0.0, 1.0))


def slack_folds(
    s,
    rest_positions: np.ndarray,
    stretch_x: np.ndarray,
    normals: np.ndarray,
    axis_x: np.ndarray,
    wavelength: float = 0.008,
    max_tilt: float = 0.4,
    scale: float = 1.0,
) -> np.ndarray:
    """Shading normals with folds where the skin has slack (the ``slack`` extra: how far that
    skin can stretch, as on the back of the elbow or over the knuckles). The folds run across
    the surfel's local x (the direction the slack stretches out along), sit fixed on the rest
    skin, are deepest at rest and flatten as the skin's stretch along x (``stretch_x``) reaches
    the slack. ``axis_x`` is each surfel's posed local x axis. ``scale`` (see
    :func:`slack_scale_for`) adds spare skin with age: deeper folds that need more stretch to
    flatten, capped at MAX_FOLD_TILT."""
    slack = s.extra.get("slack") if hasattr(s, "extra") else None
    if slack is None:
        return normals
    slack = 1.0 + (np.asarray(slack, np.float64) - 1.0) * scale
    a = np.clip((slack - np.asarray(stretch_x)) / np.maximum(slack - 1.0, 1e-6), 0.0, 1.0) * (slack > 1.05)
    if not a.any():
        return normals
    from ..splats import quat_to_matrix

    d0 = quat_to_matrix(s.rest_orientation)[:, :, 0]
    phase = 2 * np.pi * np.einsum("ni,ni->n", rest_positions, d0) / wavelength
    depth = min(max_tilt * scale, MAX_FOLD_TILT)
    n = normals + np.tan(depth * a * np.sin(phase))[:, None] * axis_x
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _rotate_normals(s, R, split, parent):
    """Shading normals live in the surfel's own frame: re-express them in the child frame."""
    if s.normal is None:
        return None
    from ..splats import quat_to_matrix

    R0 = quat_to_matrix(s.rest_orientation)
    world = np.einsum("nij,nj->ni", R0, s.normal)
    child = np.einsum("nji,nj->ni", R, world)  # R^T world
    return np.where(split[:, None], child[parent], np.asarray(s.normal)[parent])


def densify_sheet_for_stretch(ch, poses, max_factor: int = 9, device: str | None = None):
    """Densify a sheet-bound character's skin for the given poses ({joint: [x, y, z] degrees}),
    posed by the flesh solver. Returns (new splats, report)."""
    from .bindings import posed_nodes

    posed = [p for p in (posed_nodes(ch, ps, device) for ps in poses) if p[0] is not None]
    n1, n2, d1, s1 = plan_sheet_density(ch.sheet, ch.splats, posed, max_factor)
    slack = splat_slack(ch, ch.splats)
    out, parent = densify_sheet(ch.splats, n1, n2, d1, slack=s1 if slack is None else slack)
    k = n1 * n2
    return out, {
        "splats_before": len(ch.splats),
        "splats_after": len(out),
        "max_factor_used": int(k.max()),
        "split_fraction": round(float((k > 1).mean()), 4),
        "parent": parent,
    }
