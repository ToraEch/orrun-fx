# SPDX-License-Identifier: GPL-3.0-or-later
"""Fat and skin that slide over the muscles and jiggle (Warp, XPBD with small steps).

Every body point is a particle of the skin. Each frame the rig gives it an *anchor*
(where linear blend skinning puts it) and the bone-and-muscle field (:mod:`.field`)
gives the surface it rides on. Its *rest point* is the anchor pushed along the field
normal to the particle's rest depth (where skin glued to the muscle would be). The
rest point depends only on the rig, never on the particle; measuring everything from
it is what keeps skin in folds (a bent elbow) from chattering. Per substep, every particle:

1. moves by its velocity (inertia is the jiggle);
2. keeps the skin together: each mesh edge resists stretch firmly and compression
   hardly at all, as skin does (Jacobi XPBD, so it runs in parallel on the GPU); compression
   is left for phase 4 to draw as wrinkles instead of the sim buckling;
3. keeps its fat depth: a spring along the normal pulls it to its rest point's depth,
   so a bulging muscle pushes the skin out; the spring is softer where the fat is
   thicker (``normal_hz`` is for ``ref_thickness``);
4. slides: along the surface it is tied to its rest point only loosely (``slide_hz``)
   until it has slid ``slide_slack`` metres, then firmly (``slide_limit_hz``); so the
   skin slides to where it is pulled instead of stretching, but cannot wander off;
5. cannot sink below its rest point by more than ``max_compression`` of its fat
   (a stiff spring, ``contact_hz``);
6. loses energy only relative to its anchor (``damping_ratio``), so the layer jiggles
   and settles while the arm itself moves freely.

Springs are given as natural frequencies in hertz, which makes them independent
of particle mass, substep count and frame rate, and easy for an agent to tune.

The field is phase 2's :class:`splatchar.muscles.MuscleField`, evaluated in the kernel
row by row exactly as its numpy ``sdf`` does (see :mod:`.field`).

The class follows the solver adapter shape of Orrun FX (``name``, ``substeps``,
``build``, ``step(dt)``, ``reset``, ``stats``) so it can later be registered there as
a solver, but it imports nothing from Orrun FX.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import warp as wp

from ..package import Character
from ..sheet import SkinSheet
from . import field as F

# the CLI and the MCP server speak JSON on stdout, so Warp must not print its banner there
wp.config.quiet = True  # Warp < 1.12
if hasattr(wp.config, "log_level"):
    wp.config.log_level = 30  # warnings only


@dataclass
class FleshSettings:
    fps: float = 24.0
    substeps: int = 16  # per frame
    normal_hz: float = 7.0  # fat jiggle frequency along the surface normal, at ref_thickness
    ref_thickness: float = 0.006  # metres; thicker fat is softer (frequency ~ 1/sqrt(thickness))
    slide_hz: float = 1.5  # weak pull back to the anchor along the surface, within the slack
    slide_slack: float = 0.004  # metres the skin slides freely before the limit spring
    slide_limit_hz: float = 12.0  # pull back beyond the slack
    skin_stretch_hz: float = 60.0  # skin edge stiffness against stretch
    skin_compress_hz: float = 0.5  # and against compression: low, so dense skin does not buckle and chatter
    damping_ratio: float = 0.18  # of the normal spring, on velocity relative to the anchor
    max_compression: float = 0.6  # fraction of the fat depth that can be squashed
    contact_hz: float = 30.0  # stiffness of that limit
    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rest shape already holds gravity sag
    relax: float = 1.0  # Jacobi relaxation for the skin edges
    # skin edge passes per substep; 0 = from the edge length (sliding has to cross more
    # edges on denser skin, and Jacobi passes are cheap on a GPU: 30k points at 16 passes
    # take about 1.5 ms a frame on an RTX 4090)
    edge_iterations: int = 0
    surface: str = "body"  # ride the body's outer (fat) surface, or "muscle" for bones and muscles only
    normal_blend: float = 0.01  # metres: the skin's normal blends field rows at least this softly
    cull_margin: float = 0.03  # metres of motion a particle's field-row list allows for
    cull_refresh: int = 8  # frames between rebuilding those lists (0 = only at build)
    # metres: rows a particle may ever use are those this close (plus blend reach) at rest.
    # Keeps refreshes cheap on an 11k-row body, and keeps one limb's anatomy from reshaping
    # another limb's skin when they touch (that is contact, not the surface). 0 = every row.
    region_margin: float = 0.1
    # adaptive substeps: 0 = always ``substeps``; otherwise each frame uses enough substeps
    # that nothing moves more than ``substep_travel`` metres per substep, at least this many
    min_substeps: int = 0
    substep_travel: float = 0.002
    # "sim": fat and skin dynamics. "skinned": no sim (crowds): every particle sits on its
    # rest point, the skinned anchor pushed out to its fat depth on the posed field.
    # "lbs": plain linear blend skinning, no field at all (far crowds; no muscle bulge)
    mode: str = "sim"
    # spare skin over elbows, knees and knuckles (see .slack): edges there may lengthen up
    # to max_slack before they resist, so bending unfolds skin instead of stretching it.
    # 0 = from skin_age (more with age, never past 2: folds, not flaps); 1 = off
    max_slack: float = 0.0
    skin_age: float = 30.0  # years
    sleep_speed: float = 5e-5  # m/s; slower motion relative to the anchor is float32 noise, so it is dropped

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def preset(cls, level: str, **overrides) -> FleshSettings:
        """Level-of-detail presets. ``hero``: full dynamics. ``background``: half the
        substeps (10 of 16), still slides and jiggles. ``crowd``: no sim, the skinned field only.
        ``far``: plain skinning, no field."""
        base = {
            "hero": {},
            "background": {"substeps": 10, "cull_margin": 0.02},
            "crowd": {"mode": "skinned", "substeps": 1},
            "far": {"mode": "lbs", "substeps": 1},
        }
        if level not in base:
            raise ValueError(f"level must be one of {sorted(base)}, not {level!r}")
        return cls(**{**base[level], **overrides})


def _alpha(hz: float) -> float:
    """XPBD compliance of a unit-mass spring with the given natural frequency."""
    w = 2.0 * math.pi * max(hz, 1e-6)
    return 1.0 / (w * w)


# ---------------------------------------------------------------- warp kernels
@wp.func
def unit_or(v: wp.vec3, fallback: wp.vec3):
    n = wp.length(v)
    if n > 1.0e-12:
        return v / n
    return fallback


@wp.func
def round_cone(p: wp.vec3, a: wp.vec3, b: wp.vec3, ra: float, rb: float):
    """Exact round-cone distance and its unit gradient (matches field.sdf and muscles.round_cone_sdf)."""
    ba = b - a
    l2 = wp.dot(ba, ba)
    rr = ra - rb
    a2 = l2 - rr * rr
    pa = p - a
    up = wp.vec3(0.0, 0.0, 1.0)
    if l2 < 1.0e-16 or a2 <= 1.0e-16:
        if ra >= rb:
            return wp.length(pa) - ra, unit_or(pa, up)
        return wp.length(p - b) - rb, unit_or(p - b, up)
    il2 = 1.0 / l2
    y = wp.dot(pa, ba)
    z = y - l2
    q = pa * l2 - ba * y
    x2 = wp.dot(q, q)
    y2 = y * y * l2
    z2 = z * z * l2
    k = wp.sign(rr) * rr * rr * x2
    if wp.sign(z) * a2 * z2 > k:
        return wp.sqrt(x2 + z2) * il2 - rb, unit_or(p - b, up)
    if wp.sign(y) * a2 * y2 < k:
        return wp.sqrt(x2 + y2) * il2 - ra, unit_or(pa, up)
    ln = wp.sqrt(l2)
    d = (wp.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra
    g = unit_or(q, up) * (wp.sqrt(a2) / ln) + ba * (rr / l2)
    return d, g


@wp.func
def field_eval(
    x: wp.vec3,
    a0: wp.array(dtype=wp.vec3),
    b0: wp.array(dtype=wp.vec3),
    ra0: wp.array(dtype=float),
    rb0: wp.array(dtype=float),
    a1: wp.array(dtype=wp.vec3),
    b1: wp.array(dtype=wp.vec3),
    ra1: wp.array(dtype=float),
    rb1: wp.array(dtype=float),
    k: wp.array(dtype=float),
    t: float,
    k_normal: float,
    rows: wp.array(dtype=int),
    row_begin: int,
    row_end: int,
):
    """Smooth union of the round cones ``rows[row_begin:row_end]`` (ascending row order),
    rows lerped between two frames. Returns (d, grad).

    Each particle evaluates only its candidate rows: the ones that can come within reach
    of the smooth minimum (see :func:`candidate_rows`); rows further away add exactly
    nothing, because the smin weight clamps to zero.

    ``d`` is exactly the field's distance. The normal blends rows over at least
    ``k_normal`` metres, so it turns smoothly where muscles, tendons and bones meet
    instead of flipping (which makes skin chatter); 0 gives the exact gradient."""
    d = float(1.0e9)  # noqa: UP018 (Warp needs a dynamic variable to mutate in the loop)
    g = wp.vec3(0.0, 0.0, 1.0)
    dg = float(1.0e9)  # noqa: UP018 (the distance the normal's blend weights are taken from)
    for j in range(row_begin, row_end):
        m = rows[j]
        di, gi = round_cone(
            x,
            wp.lerp(a0[m], a1[m], t),
            wp.lerp(b0[m], b1[m], t),
            wp.lerp(ra0[m], ra1[m], t),
            wp.lerp(rb0[m], rb1[m], t),
        )
        km = k[m]
        if j == row_begin:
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
    return d, g


@wp.func
def region_row(i: int, j: int, use_all: int, region: wp.array(dtype=int), region_start: wp.array(dtype=int)):
    """The j-th row particle i may use: every row, or its region's j-th."""
    if use_all == 1:
        return j
    return region[region_start[i] + j]


@wp.func
def region_size(i: int, M: int, use_all: int, region_start: wp.array(dtype=int)):
    if use_all == 1:
        return M
    return region_start[i + 1] - region_start[i]


@wp.kernel
def nearest_row_distance(
    x: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    ra: wp.array(dtype=float),
    rb: wp.array(dtype=float),
    use_all: int,
    region: wp.array(dtype=int),
    region_start: wp.array(dtype=int),
    dmin: wp.array(dtype=float),
):
    i = wp.tid()
    best = float(1.0e9)  # noqa: UP018
    for j in range(region_size(i, a.shape[0], use_all, region_start)):
        m = region_row(i, j, use_all, region, region_start)
        di, gi = round_cone(x[i], a[m], b[m], ra[m], rb[m])
        best = wp.min(best, di)
    dmin[i] = best


@wp.kernel
def candidate_rows_pass(
    x: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    ra: wp.array(dtype=float),
    rb: wp.array(dtype=float),
    k: wp.array(dtype=float),
    dmin: wp.array(dtype=float),
    margin: float,
    use_all: int,
    region: wp.array(dtype=int),
    region_start: wp.array(dtype=int),
    write: int,
    start: wp.array(dtype=int),
    count: wp.array(dtype=int),
    rows: wp.array(dtype=int),
):
    """Pass 1 (write = 0) counts each particle's candidate rows; pass 2 writes them, in
    ascending row order (the region lists are ascending too)."""
    i = wp.tid()
    n = int(0)  # noqa: UP018 (Warp needs a dynamic variable)
    for j in range(region_size(i, a.shape[0], use_all, region_start)):
        m = region_row(i, j, use_all, region, region_start)
        di, gi = round_cone(x[i], a[m], b[m], ra[m], rb[m])
        if di <= dmin[i] + 3.0 * k[m] + margin:
            if write == 1:
                rows[start[i] + n] = m
            n += 1
    count[i] = n


@wp.kernel
def eval_points(
    x: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    ra: wp.array(dtype=float),
    rb: wp.array(dtype=float),
    k: wp.array(dtype=float),
    k_normal: float,
    rows: wp.array(dtype=int),
    start: wp.array(dtype=int),
    d: wp.array(dtype=float),
    n: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    di, gi = field_eval(x[i], a, b, ra, rb, a, b, ra, rb, k, 0.0, k_normal, rows, start[i], start[i + 1])
    d[i] = di
    n[i] = gi


@wp.kernel
def rest_point_kernel(
    anchor: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    ra: wp.array(dtype=float),
    rb: wp.array(dtype=float),
    k: wp.array(dtype=float),
    depth0: wp.array(dtype=float),
    k_normal: float,
    rows: wp.array(dtype=int),
    row_start: wp.array(dtype=int),
    tgt: wp.array(dtype=wp.vec3),
    nrm: wp.array(dtype=wp.vec3),
):
    """Each particle's rest point for one frame: its anchor pushed along the field normal
    to its rest depth (3 projections; the numpy reference is :func:`glued`), and the normal there."""
    i = wp.tid()
    p = anchor[i]
    n = wp.vec3(0.0, 0.0, 1.0)
    for _it in range(3):
        dd, nn = field_eval(p, a, b, ra, rb, a, b, ra, rb, k, 0.0, k_normal, rows, row_start[i], row_start[i + 1])
        p = p - nn * (dd - depth0[i])
        n = nn
    tgt[i] = p
    nrm[i] = n


@wp.kernel
def slack_rest_kernel(
    edges: wp.array(dtype=wp.vec2i),
    tgt: wp.array(dtype=wp.vec3),
    rest0: wp.array(dtype=float),
    slack: wp.array(dtype=float),
    rest: wp.array(dtype=float),
):
    """Spare skin unfolds as the rig bends: an edge's rest length follows how far its
    rest points (rig only) have moved apart, up to its slack. Driving it from the rig, not
    the particles, keeps it smooth in time, so slack skin cannot chatter."""
    e = wp.tid()
    s = slack[e]
    if s <= 1.0:
        return
    r0 = rest0[e]
    lr = wp.length(tgt[edges[e][0]] - tgt[edges[e][1]])
    rest[e] = r0 * wp.clamp(lr / r0, 1.0, s)


@wp.kernel
def frame_motion(
    anchor0: wp.array(dtype=wp.vec3),
    anchor1: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    frame_dt: float,
    out: wp.array(dtype=float),
):
    """Largest distance anything travels this frame: the rig, or the skin's own velocity."""
    i = wp.tid()
    m = wp.max(wp.length(anchor1[i] - anchor0[i]), wp.length(v[i]) * frame_dt)
    wp.atomic_max(out, 0, m)


@wp.kernel
def lbs_kernel(
    rest: wp.array(dtype=wp.vec3),
    ji: wp.array2d(dtype=int),
    jw: wp.array2d(dtype=float),
    skin: wp.array(dtype=wp.mat44),
    out: wp.array(dtype=wp.vec3),
):
    """Linear blend skinning: sum_k w_k (skin_k p), matching skinning.lbs."""
    i = wp.tid()
    p = wp.vec3(0.0, 0.0, 0.0)
    for c in range(ji.shape[1]):
        w = jw[i, c]
        if w != 0.0:
            p = p + w * wp.transform_point(skin[ji[i, c]], rest[i])
    out[i] = p


@wp.kernel
def lbs_normals_kernel(
    rest_n: wp.array(dtype=wp.vec3),
    ji: wp.array2d(dtype=int),
    jw: wp.array2d(dtype=float),
    skin: wp.array(dtype=wp.mat44),
    out: wp.array(dtype=wp.vec3),
):
    """Skinned normals for ``mode="lbs"``: the blended rotation applied to the rest normal."""
    i = wp.tid()
    n = wp.vec3(0.0, 0.0, 0.0)
    for c in range(ji.shape[1]):
        w = jw[i, c]
        if w != 0.0:
            n = n + w * wp.transform_vector(skin[ji[i, c]], rest_n[i])
    out[i] = unit_or(n, rest_n[i])


@wp.kernel
def integrate(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    x_start: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    gravity: wp.vec3,
    dt: float,
):
    i = wp.tid()
    x_start[i] = x[i]
    if inv_mass[i] == 0.0:
        return
    v[i] = v[i] + gravity * dt
    x[i] = x[i] + v[i] * dt


@wp.kernel
def solve_edges(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    edges: wp.array(dtype=wp.vec2i),
    rest: wp.array(dtype=float),
    alpha_dt2: float,
    alpha_compress_dt2: float,
    dx: wp.array(dtype=wp.vec3),
    count: wp.array(dtype=float),
):
    e = wp.tid()
    i = edges[e][0]
    j = edges[e][1]
    wi = inv_mass[i]
    wj = inv_mass[j]
    w = wi + wj
    if w == 0.0:
        return
    d = x[i] - x[j]
    L = wp.length(d)
    if L < 1.0e-12:
        return
    n = d / L
    c = L - rest[e]
    a = alpha_dt2
    if c < 0.0:
        a = alpha_compress_dt2  # skin gives way under compression (wrinkles come from phase 4's maps)
    lam = -c / (w + a)
    wp.atomic_add(dx, i, n * (lam * wi))
    wp.atomic_add(dx, j, n * (-lam * wj))
    wp.atomic_add(count, i, 1.0)
    wp.atomic_add(count, j, 1.0)


@wp.kernel
def apply_dx(
    x: wp.array(dtype=wp.vec3),
    dx: wp.array(dtype=wp.vec3),
    count: wp.array(dtype=float),
    relax: float,
):
    i = wp.tid()
    c = count[i]
    if c > 0.0:
        x[i] = x[i] + dx[i] * (relax / c)
    dx[i] = wp.vec3(0.0, 0.0, 0.0)
    count[i] = 0.0


@wp.kernel
def solve_attachment(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    x_start: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    anchor0: wp.array(dtype=wp.vec3),
    anchor1: wp.array(dtype=wp.vec3),
    depth0: wp.array(dtype=float),
    alpha_n: wp.array(dtype=float),
    damp_n: wp.array(dtype=float),
    min_depth: wp.array(dtype=float),
    tgt0: wp.array(dtype=wp.vec3),
    tgt1: wp.array(dtype=wp.vec3),
    n0: wp.array(dtype=wp.vec3),
    n1: wp.array(dtype=wp.vec3),
    t: float,
    frame_dt: float,
    dt: float,
    alpha_slide: float,
    alpha_limit: float,
    slack: float,
    sleep: float,
    alpha_contact: float,
    slide: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    anchor = wp.lerp(anchor0[i], anchor1[i], t)
    va = (anchor1[i] - anchor0[i]) / frame_dt
    if inv_mass[i] == 0.0:
        x[i] = anchor
        v[i] = va
        return
    p = x[i]
    dt2 = dt * dt
    # 3. fat depth: the rest point is the anchor pushed along the field normal to its rest
    # depth (what skin glued to the muscle would do). It depends only on the rig, never on
    # the particle, so folds and ridges in the field cannot feed back into chatter. It is
    # found once per frame (rest_point_kernel) and blended across the substeps.
    tgt = wp.lerp(tgt0[i], tgt1[i], t)
    n = unit_or(wp.lerp(n0[i], n1[i], t), n1[i])
    r = p - tgt
    rn = wp.dot(r, n)
    p = p - n * (rn / (1.0 + alpha_n[i] / dt2))
    # 4. sliding: tangential offset from that rest point, loose within the slack
    r = p - tgt
    rt = r - n * wp.dot(r, n)
    lt = wp.length(rt)
    if lt > 1.0e-12:
        u = rt / lt
        p = p - u * (lt / (1.0 + alpha_slide / dt2))
        lt2 = lt * (1.0 - 1.0 / (1.0 + alpha_slide / dt2))
        if lt2 > slack:
            p = p - u * ((lt2 - slack) / (1.0 + alpha_limit / dt2))
    # 5. contact: fat can only compress so far, measured along the rest point's normal.
    # Measuring it there rather than with the field at the particle keeps it smooth in
    # time: in folds the field's gradient at the particle flips, and the skin would chatter.
    # Sliding is limited to a few millimetres, so the two agree everywhere else.
    depth = wp.dot(p - tgt, n)
    limit = min_depth[i] - depth0[i]  # negative: how far below the rest point it may go
    if depth < limit:
        p = p + n * ((limit - depth) / (1.0 + alpha_contact / dt2))
    x[i] = p
    # 6. velocity, damped relative to the anchor's velocity
    vel = (p - x_start[i]) / dt
    rel = vel - va
    if wp.length(rel) < sleep:
        rel = wp.vec3(0.0, 0.0, 0.0)
    v[i] = va + rel * wp.exp(-damp_n[i] * dt)
    r2 = p - tgt
    slide[i] = r2 - n * wp.dot(r2, n)
    normal[i] = n


# ---------------------------------------------------------------- solver
def mesh_edges(face_counts: np.ndarray, face_indices: np.ndarray, diagonals: bool = True) -> np.ndarray:
    """Unique undirected edges of a polygon mesh; quads also get one diagonal for shear."""
    out = []
    o = 0
    for c in np.asarray(face_counts):
        f = face_indices[o : o + c]
        o += c
        for s in range(c):
            out.append((f[s], f[(s + 1) % c]))
        if diagonals and c == 4:
            out.append((f[0], f[2]))
            out.append((f[1], f[3]))
    e = np.sort(np.array(out, np.int64), axis=1)
    return np.unique(e, axis=0)


def auto_edge_iterations(edge_length: float) -> int:
    """Edge passes per substep for skin with this typical edge length: 4 at 1 cm or more,
    rising as edges shorten (tuned on a 4090: 7.5k-point arm with 4.5 mm edges needs 8)."""
    return int(np.clip(round(0.036 / max(edge_length, 1e-4)), 4, 32))


class FleshSolver:
    """Fat and sliding skin on one character. Drive it with :meth:`set_pose` once per
    frame, then :meth:`step_frame` (or ``substeps`` calls of :meth:`step`)."""

    name = "flesh"

    def __init__(self, settings: FleshSettings | None = None):
        self.settings = settings or FleshSettings()
        self.substeps = self.settings.substeps
        self.device = None
        self.frame = 0
        self._sub = 0
        self._graphs: dict[int, object] = {}
        # set to {} to collect per-stage wall times of set_pose (ms, synchronised; slows it down)
        self.profile: dict[str, list[float]] | None = None
        self._t = 0.0

    def _mark(self, name: str | None) -> None:
        if self.profile is None:
            return
        import time

        wp.synchronize_device(self.device)
        now = time.perf_counter()
        if name is not None:
            self.profile.setdefault(name, []).append((now - self._t) * 1e3)
        self._t = now

    # ---- build
    def build(
        self,
        character: Character,
        device: str | None = None,
        pinned: np.ndarray | None = None,
        sheet: SkinSheet | None = None,
        implants: list | None = None,
    ) -> None:
        """Set up on a character. The skin particles are its body mesh points, or, with
        ``sheet``, phase 1's meshless :class:`splatchar.sheet.SkinSheet` (its own rest points,
        neighbour edges, anchor skin weights, fat depth and pinned flags); the character
        then only supplies the skeleton and the field. ``implants``: rigid
        :class:`.implants.Implant` parts (a neck plug) the skin is pinned around and
        cannot pass through."""
        wp.init()
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        ch = character
        self.character = ch
        self.sheet = sheet
        body = ch.body
        s = self.settings
        if sheet is not None:
            rest = np.asarray(sheet.rest, np.float64)
            self._ji, self._jw = np.asarray(sheet.joint_indices), np.asarray(sheet.joint_weights, np.float64)
            fat = sheet.fat_depth
            pinned = sheet.pinned if pinned is None else pinned
            edges = np.unique(np.sort(np.asarray(sheet.edges, np.int64), axis=1), axis=0)
        else:
            rest = np.asarray(body.points, np.float64)
            self._ji, self._jw = body.joint_indices, body.joint_weights
            fat = body.fat_thickness
            edges = mesh_edges(body.face_counts, body.face_indices)
        # weights stored to 4 decimals can sum to 1 +- 1e-4: 0.1 mm off a metre from the origin
        jw = np.asarray(self._jw, np.float64)
        self._jw = jw / np.maximum(jw.sum(axis=1, keepdims=True), 1e-12)
        self.rest_points = rest
        P = len(rest)
        self.implants = list(implants or [])
        self.implant_covered = np.zeros(P, bool)
        if self.implants:
            from .implants import capped_cylinder_np, rim_distance, under_footprint

            pinned = np.zeros(P, bool) if pinned is None else np.asarray(pinned, bool).copy()
            ji = np.array(self._ji, copy=True)
            jw = np.array(self._jw, copy=True)
            self.implants = [imp.seated(rest, ch.skeleton.bind[ch.skeleton.index(imp.joint)]) for imp in self.implants]
            for imp in self.implants:
                j = ch.skeleton.index(imp.joint)
                B = ch.skeleton.bind[j]
                cyl = imp.world_cylinders(B)
                d = np.min([capped_cylinder_np(rest, c[:3], c[3:6], c[6]) for c in cyl], axis=0)
                hold = d < 0.001  # under the implant
                for c in cyl:
                    hold |= under_footprint(rest, c[:3], c[3:6], c[6])
                self.implant_covered |= hold
                if imp.rim is not None:
                    # at least one particle deep, however coarse the sheet
                    e0 = np.asarray(sheet.edges if sheet is not None else [[0, 0]], np.int64)
                    spacing = float(np.median(np.linalg.norm(rest[e0[:, 0]] - rest[e0[:, 1]], axis=1)))
                    rim = imp.rim @ B[:3, :3].T + B[:3, 3]
                    hold |= rim_distance(rest, rim) < max(imp.rim_width, 0.75 * spacing)
                pinned |= hold
                ji[hold] = j
                jw[hold] = 0.0
                jw[hold, 0] = 1.0  # rigid on the implant's joint
            self._ji, self._jw = ji, jw
        fat = np.full(P, s.ref_thickness) if fat is None else np.asarray(fat, np.float64)
        fat = np.maximum(fat, 1e-3)
        self.muscle_field = F.make_field(ch, s.surface)
        self.rest_prims = F.posed_primitives(self.muscle_field)
        hz = s.normal_hz * np.sqrt(s.ref_thickness / fat)
        alpha_n = np.array([_alpha(h) for h in hz])
        damp = 2.0 * s.damping_ratio * 2.0 * np.pi * hz
        inv_mass = np.ones(P) if pinned is None else np.where(np.asarray(pinned, bool), 0.0, 1.0)
        rest_len = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
        from .slack import edge_slack, particle_slack, slack_for_age

        cap = s.max_slack or slack_for_age(s.skin_age)
        if cap > 1.0:
            self.edge_slack = edge_slack(ch, rest, edges, self._ji, self._jw, max_slack=cap)
        else:
            self.edge_slack = np.ones(len(edges))
        self._particle_slack = particle_slack(len(rest), edges, self.edge_slack)
        self._edges_np = edges
        self.edge_iterations = s.edge_iterations or auto_edge_iterations(float(np.median(rest_len)))
        # positions live on the device relative to the body's centre: float32 keeps ~0.1 um
        # there instead of ~0.1 um * |position|, which matters once divided by a substep dt
        self.origin = rest.mean(axis=0)
        local = rest - self.origin
        dev = self.device
        f32 = lambda a: wp.array(np.asarray(a, np.float32), dtype=float, device=dev)  # noqa: E731
        v3 = lambda a: wp.array(np.asarray(a, np.float32), dtype=wp.vec3, device=dev)  # noqa: E731
        self.x = v3(local)
        self.v = v3(np.zeros((P, 3)))
        self.x_start = v3(local)
        self.dx = v3(np.zeros((P, 3)))
        self.count = f32(np.zeros(P))
        self.slide = v3(np.zeros((P, 3)))
        self.inv_mass = f32(inv_mass)
        self.alpha_n = f32(alpha_n)
        self.damp_n = f32(damp)
        self.edges = wp.array(edges.astype(np.int32), dtype=wp.vec2i, device=dev)
        self.rest_len0 = f32(rest_len)
        self.rest_len = f32(rest_len)  # follows the rig over spare skin (slack_rest_kernel)
        self.slack_w = f32(self.edge_slack)
        self._rest_len_np = rest_len * self.edge_slack
        self.anchor0 = v3(local)
        self.anchor1 = v3(local)
        self.rest_local = v3(local)
        self.ji_w = wp.array(np.asarray(self._ji, np.int32), dtype=int, device=dev)
        self.jw_w = wp.array(np.asarray(self._jw, np.float32), dtype=float, device=dev)
        self._skin = wp.zeros(len(ch.skeleton.joints), dtype=wp.mat44, device=dev)
        M = len(self.rest_prims)
        rp = self.rest_prims
        self.prim1 = [v3(rp.a - self.origin), v3(rp.b - self.origin), f32(rp.ra), f32(rp.rb)]
        self.prim_k = f32(self.rest_prims.k)
        self._P, self._E, self._M = P, len(edges), M
        self._motion = wp.zeros(1, dtype=float, device=dev)
        n_cyl = sum(len(i.cylinders) for i in self.implants)
        self._n_cyl = n_cyl
        self.implant_collide = True  # False: implants still hold their rim, skin may pass through
        self._cyl = wp.zeros((max(n_cyl, 1), 14), dtype=float, device=dev)
        # the rows each particle may ever use (its region), then its candidate rows, then
        # its rest depth and normal from them
        self.region, self.region_start = None, None
        if s.region_margin > 0:
            self.refresh_candidates(self.x, self.prim1, margin=s.region_margin)
            self.region, self.region_start = self.rows, self.row_start
            self.region_mean = self.candidates_mean
        self.refresh_candidates(self.x, self.prim1)
        d0 = wp.zeros(P, dtype=float, device=dev)
        n0 = wp.zeros(P, dtype=wp.vec3, device=dev)
        wp.launch(
            eval_points,
            P,
            [self.x, *self.prim1, self.prim_k, s.normal_blend, self.rows, self.row_start, d0, n0],
            device=dev,
        )
        depth0 = d0.numpy().astype(np.float64)
        self.depth0 = depth0
        self.rest_normals = n0.numpy().astype(np.float64)
        self.normal = v3(self.rest_normals)
        self.tgt0, self.tgt1 = v3(local), v3(local)
        self.n0, self.n1 = v3(self.rest_normals), v3(self.rest_normals)
        self.rest_n_w = v3(self.rest_normals)
        self.depth0_w = f32(depth0)
        self.min_depth = f32(depth0 - s.max_compression * fat)
        self._anchors_np = rest.copy()
        self._prims_np = self.rest_prims
        self.frame = 0
        self._sub = 0
        self._graphs = {}
        self._posed = False

    def refresh_candidates(
        self, points: wp.array | None = None, prim: list | None = None, margin: float | None = None
    ) -> int:
        """Rebuild each particle's list of field rows worth evaluating: rows of its region
        within reach of the smooth minimum at ``points`` (default: the next frame's anchors),
        plus ``margin`` (``cull_margin``) for motion until the next refresh. Returns the
        longest list."""
        s, dev = self.settings, self.device
        points = self.anchor1 if points is None else points
        prim = self.prim1 if prim is None else prim
        margin = s.cull_margin if margin is None else margin
        P = self._P
        dummy = wp.zeros(1, dtype=int, device=dev)
        if self.region is None:
            reg = [1, dummy, dummy]
        else:
            reg = [0, self.region, self.region_start]
        dmin = wp.zeros(P, dtype=float, device=dev)
        wp.launch(nearest_row_distance, P, [points, *prim, *reg, dmin], device=dev)
        count = wp.zeros(P, dtype=int, device=dev)
        start = wp.zeros(P + 1, dtype=int, device=dev)
        args = [points, *prim, self.prim_k, dmin, margin, *reg]
        wp.launch(candidate_rows_pass, P, [*args, 0, start, count, dummy], device=dev)
        c = count.numpy()
        st = np.concatenate([[0], np.cumsum(c)]).astype(np.int32)
        start.assign(st)
        rows = wp.zeros(max(int(st[-1]), 1), dtype=int, device=dev)
        wp.launch(candidate_rows_pass, P, [*args, 1, start, count, rows], device=dev)
        self.rows, self.row_start = rows, start
        self._graphs = {}  # a captured frame holds the old arrays
        self.candidates_max = int(c.max())
        self.candidates_mean = float(c.mean())
        return self.candidates_max

    # ---- driving
    def set_pose(
        self, world: np.ndarray, activation: dict[str, float] | None = None, prims: F.Primitives | None = None
    ) -> None:
        """Targets for the next frame from posed joint world matrices (J, 4, 4). The
        anchors are skinned on the device (linear blend skinning, UsdSkel semantics).
        ``prims``: the posed field rows, if the caller already has them."""
        self._mark(None)
        ch = self.character
        skin = np.einsum("jab,jbc->jac", np.asarray(world, np.float64), np.linalg.inv(ch.skeleton.bind))
        # in the device's local frame (positions relative to self.origin): p' = R p + (R o + t - o)
        o = self.origin
        local = skin.copy()
        local[:, :3, 3] = np.einsum("jab,b->ja", skin[:, :3, :3], o) + skin[:, :3, 3] - o
        self._skin.assign(local.astype(np.float32))
        self._mark("skin_upload")
        if self.settings.mode == "lbs":  # no field: skinning only
            wp.launch(
                lbs_kernel,
                self._P,
                [self.rest_local, self.ji_w, self.jw_w, self._skin, self.anchor1],
                device=self.device,
            )
            wp.launch(
                lbs_normals_kernel,
                self._P,
                [self.rest_n_w, self.ji_w, self.jw_w, self._skin, self.n1],
                device=self.device,
            )
            wp.copy(self.tgt1, self.anchor1)
            self._anchors_np = None
            return
        if prims is None:
            prims = F.posed_primitives(self.muscle_field, world, activation)
            self._mark("rows_host")
        self._begin_frame(prims)
        if self._n_cyl:
            self._set_implants(np.asarray(world, np.float64))
        self._mark("rows_upload")
        wp.launch(
            lbs_kernel,
            self._P,
            [self.rest_local, self.ji_w, self.jw_w, self._skin, self.anchor1],
            device=self.device,
        )
        self._mark("lbs")
        self._anchors_np = None
        self._end_frame()

    def _set_implants(self, world: np.ndarray) -> None:
        """This frame's implant cylinders (frame end); the last frame's become the start."""
        sk = self.character.skeleton
        rows = np.concatenate([imp.world_cylinders(world[sk.index(imp.joint)]) for imp in self.implants])
        rows[:, :6] -= np.tile(self.origin, 2)
        c = self._cyl.numpy()
        c[:, 7:] = rows
        if not self._posed:
            c[:, :7] = rows
        self._cyl.assign(c)

    def set_targets(self, anchors: np.ndarray, prims: F.Primitives) -> None:
        """Lower level than :meth:`set_pose`: give anchors and field primitives directly
        (for example from phase 2's muscle field, or from Orrun FX's coupler)."""
        self._begin_frame(prims)
        self.anchor1.assign(np.asarray(np.asarray(anchors, np.float64) - self.origin, np.float32))
        self._anchors_np = np.asarray(anchors, np.float64)
        self._end_frame()

    def _begin_frame(self, prims: F.Primitives) -> None:
        if len(prims) != self._M:
            raise ValueError(f"primitive count changed ({len(prims)} != {self._M}); rebuild the solver")
        if self._posed:  # last frame's targets become this frame's start
            if self._n_cyl:
                c = self._cyl.numpy()
                c[:, :7] = c[:, 7:]
                self._cyl.assign(c)
            wp.copy(self.anchor0, self.anchor1)
            wp.copy(self.tgt0, self.tgt1)
            wp.copy(self.n0, self.n1)
        self._copy_prims(self.prim1, prims)
        self._prims_np = prims

    def _end_frame(self) -> None:
        s = self.settings
        r = s.cull_refresh
        if r and self.frame % r == 0:
            self._mark(None)
            self.refresh_candidates()
            self._mark("refresh")
        wp.launch(
            rest_point_kernel,
            self._P,
            [self.anchor1, *self.prim1, self.prim_k, self.depth0_w, s.normal_blend, self.rows, self.row_start],
            outputs=[self.tgt1, self.n1],
            device=self.device,
        )
        if self.edge_slack.max() > 1.0:
            wp.launch(
                slack_rest_kernel,
                self._E,
                [self.edges, self.tgt1, self.rest_len0, self.slack_w, self.rest_len],
                device=self.device,
            )
        self._mark("rest_point")
        if not self._posed:  # first frame: start at rest on the targets, no jump
            wp.copy(self.anchor0, self.anchor1)
            wp.copy(self.tgt0, self.tgt1)
            wp.copy(self.n0, self.n1)
            wp.copy(self.x, self.tgt1)
            wp.copy(self.normal, self.n1)
            self._posed = True

    def _copy_prims(self, prim, prims) -> None:
        o = self.origin
        for dst, src in zip(prim, (prims.a - o, prims.b - o, prims.ra, prims.rb), strict=True):
            dst.assign(np.asarray(src, np.float32))

    # ---- stepping
    def step(self, dt: float | None = None) -> None:
        """One substep. ``dt`` defaults to a frame / substeps."""
        s = self.settings
        frame_dt = 1.0 / s.fps
        dt = dt or frame_dt / self.substeps
        t = (self._sub + 1) / self.substeps
        dev = self.device
        dt2 = dt * dt
        g = wp.vec3(*s.gravity)
        wp.launch(integrate, self._P, [self.x, self.v, self.x_start, self.inv_mass, g, dt], device=dev)
        # fewer substeps get more edge passes each, so sliding spreads as far per frame
        passes = math.ceil(self.edge_iterations * s.substeps / max(self.substeps, 1))
        for _ in range(passes):
            self._solve_edges(dt2)
        self._attach(t, frame_dt, dt)
        if self._n_cyl and self.implant_collide:
            from .implants import solve_implants

            wp.launch(
                solve_implants,
                self._P,
                [self.x, self.v, self.inv_mass, self._cyl, self._n_cyl, t, dt, 0.0005],
                device=dev,
            )
        self._sub = (self._sub + 1) % self.substeps
        if self._sub == 0:
            self.frame += 1

    def _solve_edges(self, dt2: float) -> None:
        s, dev = self.settings, self.device
        wp.launch(
            solve_edges,
            self._E,
            [
                self.x,
                self.inv_mass,
                self.edges,
                self.rest_len,
                _alpha(s.skin_stretch_hz) / dt2,
                _alpha(s.skin_compress_hz) / dt2,
                self.dx,
                self.count,
            ],
            device=dev,
        )
        wp.launch(apply_dx, self._P, [self.x, self.dx, self.count, s.relax], device=dev)

    def _attach(self, t: float, frame_dt: float, dt: float) -> None:
        s, dev = self.settings, self.device
        wp.launch(
            solve_attachment,
            self._P,
            [
                self.x,
                self.v,
                self.x_start,
                self.inv_mass,
                self.anchor0,
                self.anchor1,
                self.depth0_w,
                self.alpha_n,
                self.damp_n,
                self.min_depth,
                self.tgt0,
                self.tgt1,
                self.n0,
                self.n1,
                t,
                frame_dt,
                dt,
                _alpha(s.slide_hz),
                _alpha(s.slide_limit_hz),
                s.slide_slack,
                s.sleep_speed,
                _alpha(s.contact_hz),
                self.slide,
                self.normal,
            ],
            device=dev,
        )

    def frame_substeps(self) -> int:
        """Substeps this frame needs: ``substeps``, or with ``min_substeps`` set, enough that
        neither the rig nor the skin's own motion moves more than ``substep_travel`` per substep."""
        s = self.settings
        if not s.min_substeps or self._sub != 0:
            return self.substeps
        self._motion.zero_()
        wp.launch(
            frame_motion, self._P, [self.anchor0, self.anchor1, self.v, 1.0 / s.fps, self._motion], device=self.device
        )
        need = math.ceil(float(self._motion.numpy()[0]) / max(s.substep_travel, 1e-6))
        return int(np.clip(need, s.min_substeps, s.substeps))

    def step_frame(self) -> None:
        """All substeps of one frame. On CUDA each substep count's frame is captured once
        and replayed. In ``skinned`` mode there is no sim: the skin sits on its rest points."""
        if self.settings.mode in ("skinned", "lbs"):
            wp.copy(self.x, self.tgt1)
            wp.copy(self.normal, self.n1)
            self.v.zero_()
            self.frame += 1
            self.last_substeps = 0
            return
        n = self.frame_substeps()
        self.substeps = n
        self.last_substeps = n
        dev = wp.get_device(self.device)
        if dev.is_cuda and self._sub == 0:
            graph = self._graphs.get(n)
            if graph is None:
                frame = self.frame
                with wp.ScopedCapture(device=dev) as cap:
                    for _ in range(n):
                        self.step()
                graph = self._graphs[n] = cap.graph
                self.frame = frame  # capture does not run the work
            wp.capture_launch(graph)
            self.frame += 1
            return
        for _ in range(n):
            self.step()

    def reset(self) -> None:
        local = np.asarray(self.rest_points - self.origin, np.float32)
        self.x.assign(local)
        self.v.zero_()
        self.anchor0.assign(local)
        self.anchor1.assign(local)
        for a in (self.tgt0, self.tgt1):
            a.assign(local)
        wp.copy(self.rest_len, self.rest_len0)
        for a in (self.normal, self.n0, self.n1):
            a.assign(np.asarray(self.rest_normals, np.float32))
        self._anchors_np = self.rest_points.copy()
        self._prims_np = self.rest_prims
        self.frame = 0
        self._sub = 0
        self._posed = False

    # ---- results
    def points(self) -> np.ndarray:
        """Simulated body points (P, 3), metres: feed these to ``splats.pose``."""
        return self.x.numpy().astype(np.float64) + self.origin

    def normals(self) -> np.ndarray:
        """Skin normal of each particle (P, 3): the field normal at its rest point, blended
        over ``normal_blend`` so it is smooth where rows meet. Surfels should use these."""
        return self.normal.numpy().astype(np.float64)

    def particle_slack(self) -> np.ndarray:
        """(P,) spare skin per particle (1 = none; 1.5 = half as much skin again is folded
        away at rest). Surfel density at rest can be ``slack**2`` higher there."""
        return self._particle_slack.copy()

    def particle_strain(self) -> np.ndarray:
        """(P,) mean length of each particle's edges over their rest length, slack
        included: below 1 the skin is loose (wrinkles, folds), above 1 it is stretched."""
        x = self.points()
        e = self._edges_np
        r = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / np.maximum(self._rest_len_np, 1e-12)
        acc = np.zeros(self._P)
        cnt = np.zeros(self._P)
        for c in (0, 1):
            np.add.at(acc, e[:, c], r)
            np.add.at(cnt, e[:, c], 1.0)
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), 1.0)

    def velocities(self) -> np.ndarray:
        return self.v.numpy().astype(np.float64)

    def slide_offsets(self) -> np.ndarray:
        """Tangential offset of each point from its anchor (P, 3): how far the skin slid."""
        return self.slide.numpy().astype(np.float64)

    def anchors(self) -> np.ndarray:
        """This frame's skinned anchors (P, 3), metres."""
        if self._anchors_np is None:
            self._anchors_np = self.anchor1.numpy().astype(np.float64) + self.origin
        return self._anchors_np.copy()

    def stats(self) -> dict:
        v = self.velocities()
        sl = np.linalg.norm(self.slide_offsets(), axis=1)
        return {
            "frame": self.frame,
            "device": str(self.device),
            "particles": self._P,
            "edges": self._E,
            "primitives": self._M,
            "edge_iterations": self.edge_iterations,
            "slack_edges": int((self.edge_slack > 1.0).sum()),
            "field_rows_per_particle_max": self.candidates_max,
            "field_rows_per_particle_mean": self.candidates_mean,
            "region_rows_per_particle_mean": getattr(self, "region_mean", float(self._M)),
            "mode": self.settings.mode,
            "substeps_last_frame": getattr(self, "last_substeps", self.substeps),
            "kinetic_energy": float(0.5 * np.sum(v * v)),
            "max_slide_m": float(sl.max()),
            "mean_slide_m": float(sl.mean()),
        }


def glued(
    prims: F.Primitives, anchors: np.ndarray, depth0: np.ndarray, normal_blend: float = 0.01, iters: int = 3
) -> np.ndarray:
    """The no-slide baseline: each anchor pushed along the field normal to its rest depth.
    This is what a skin glued to the muscle would do, and it is the rest point the solver's
    depth spring, slide and compression limit are measured from (same iterations as the kernel)."""
    x = np.asarray(anchors, np.float64).copy()
    for _ in range(iters):
        d, n = F.sdf(prims, x, normal_blend)
        x -= n * (d - depth0)[:, None]
    return x
