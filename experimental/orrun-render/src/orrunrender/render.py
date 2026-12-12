"""R1 hybrid path tracer: polygon meshes and Gaussian splats in one traversal (NVIDIA Warp).

How a ray finds the first thing it hits
- Triangles live in a Warp mesh BVH (``wp.Mesh``); the nearest triangle comes from ``mesh_query_ray``.
- Every Gaussian lives in a second Warp BVH as the box around its 3-sigma ellipsoid (``wp.Bvh``).
  The ray visits each Gaussian whose box it crosses before the nearest triangle.
- A Gaussian is a *stochastic surface*: the ray stops at it with probability equal to its opacity at
  the point of the ray closest to its centre (in its own scaled frame, as in 3DGRT). The nearest
  accepted Gaussian wins. Because each Gaussian is accepted independently, "nearest accepted" gives the
  same expected image as compositing them front to back in sorted order, without sorting.
- Shadow rays don't need a random choice: their transmittance is the exact product of (1 - alpha)
  over the Gaussians they cross, and zero if a triangle blocks them.
- 2D surfels (third scale 0) are discs: the ray meets their plane, and alpha falls off with the
  distance from the centre in the disc's own axes. This is exact and matches a Cycles disc mesh whose
  shader mixes a Transparent BSDF by the same alpha.

Light transport (R1): unidirectional path tracing, two-sided Lambertian surfaces, two-sided emissive
triangles, a constant environment, next-event estimation on emissive triangles with multiple
importance sampling (power heuristic), and Russian roulette from the fourth bounce on.
``max_bounces`` counts like Cycles' "Max Bounces": 0 is direct light only.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import warp as wp

from . import spectral as sp
from .scene import CUTOFF_SIGMA, Scene

CUTOFF_M2 = CUTOFF_SIGMA * CUTOFF_SIGMA
RAY_EPS = 1.0e-4
PI = math.pi


@wp.struct
class Hit:
    t: float
    kind: int  # 0 miss, 1 triangle, 2 Gaussian
    prim: int
    normal: wp.vec3  # unit geometric normal (not yet flipped toward the ray)


@wp.func
def gaussian_t_m2(o: wp.vec3, d: wp.vec3, pos: wp.vec3, rt: wp.mat33, inv_s: wp.vec3, surfel: int) -> wp.vec2:
    """Distance along the ray to the Gaussian's response peak, and the squared Mahalanobis distance there.
    Returns t < 0 for a miss."""
    if surfel >= 1:
        n = wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2])
        denom = wp.dot(d, n)
        if wp.abs(denom) < 1.0e-12:
            return wp.vec2(-1.0, 1.0e30)
        t = wp.dot(pos - o, n) / denom
        x = o + t * d - pos
        u = wp.dot(x, wp.vec3(rt[0, 0], rt[0, 1], rt[0, 2])) * inv_s[0]
        v = wp.dot(x, wp.vec3(rt[1, 0], rt[1, 1], rt[1, 2])) * inv_s[1]
        return wp.vec2(t, u * u + v * v)
    ol = wp.cw_mul(rt * (o - pos), inv_s)
    dl = wp.cw_mul(rt * d, inv_s)
    dd = wp.dot(dl, dl)
    t = -wp.dot(ol, dl) / dd
    p = ol + t * dl
    return wp.vec2(t, wp.dot(p, p))


@wp.func
def gaussian_normal(x: wp.vec3, pos: wp.vec3, rt: wp.mat33, inv_s: wp.vec3, surfel: int, d: wp.vec3) -> wp.vec3:
    if surfel >= 1:
        return wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2])
    # gradient of the Mahalanobis distance: Sigma^-1 (x - mu); falls back to facing the ray at the centre
    p = wp.cw_mul(rt * (x - pos), inv_s)
    g = wp.transpose(rt) * wp.cw_mul(p, inv_s)
    if wp.length_sq(g) < 1.0e-20:
        return -d
    return wp.normalize(g)


@wp.func
def trace(mesh: wp.uint64, gbvh: wp.uint64, o: wp.vec3, d: wp.vec3, skip_g: int, seed: int,
          g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
          g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), tmax: float, leaving: int) -> Hit:
    """Nearest accepted hit before ``tmax``. With ``leaving`` = 1 (subsurface walks) a surfel only counts
    when the ray crosses it from its back to its front, i.e. leaves the shell: a skin of overlapping
    surfels is several discs deep, and a walk must not stop at the next disc behind the one it entered."""
    h = Hit()
    h.t = tmax
    h.kind = 0
    h.prim = -1
    q = wp.mesh_query_ray(mesh, o, d, tmax)
    if q.result:
        h.t = q.t
        h.kind = 1
        h.prim = q.face
        h.normal = q.normal
    gq = wp.bvh_query_ray(gbvh, o, d)
    gi = int(0)
    while wp.bvh_query_next(gq, gi, h.t):
        if gi == skip_g:
            continue
        sf = g_surfel[gi]
        if sf >= 1 and (leaving == 1 or sf == 2):
            rt = g_rt[gi]
            facing = wp.dot(d, wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2]))
            if leaving == 1 and facing <= 0.0:
                continue
            if leaving == 0 and facing >= 0.0:  # shell surfels are seen from outside only
                continue
        tm = gaussian_t_m2(o, d, g_pos[gi], g_rt[gi], g_inv_s[gi], g_surfel[gi])
        if tm[0] > RAY_EPS and tm[0] < h.t and tm[1] < CUTOFF_M2:
            alpha = g_op[gi] * wp.exp(-0.5 * tm[1])
            rs = wp.rand_init(seed, gi)
            if wp.randf(rs) < alpha:
                h.t = tm[0]
                h.kind = 2
                h.prim = gi
    return h


@wp.func
def transmittance(mesh: wp.uint64, gbvh: wp.uint64, o: wp.vec3, d: wp.vec3, dist: float, skip_g: int,
                  g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
                  g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int)) -> float:
    q = wp.mesh_query_ray(mesh, o, d, dist)
    if q.result:
        return 0.0
    tr = float(1.0)
    gq = wp.bvh_query_ray(gbvh, o, d)
    gi = int(0)
    while wp.bvh_query_next(gq, gi, dist):
        if gi == skip_g:
            continue
        if g_surfel[gi] == 2:
            rt = g_rt[gi]
            if wp.dot(d, wp.vec3(rt[2, 0], rt[2, 1], rt[2, 2])) >= 0.0:
                continue
        tm = gaussian_t_m2(o, d, g_pos[gi], g_rt[gi], g_inv_s[gi], g_surfel[gi])
        if tm[0] > RAY_EPS and tm[0] < dist and tm[1] < CUTOFF_M2:
            tr = tr * (1.0 - g_op[gi] * wp.exp(-0.5 * tm[1]))
    return tr


@wp.func
def onb_cosine(n: wp.vec3, u1: float, u2: float) -> wp.vec3:
    r = wp.sqrt(u1)
    phi = 2.0 * PI * u2
    x = r * wp.cos(phi)
    y = r * wp.sin(phi)
    z = wp.sqrt(wp.max(0.0, 1.0 - u1))
    a = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(n[0]) > 0.9:
        a = wp.vec3(0.0, 1.0, 0.0)
    t = wp.normalize(wp.cross(a, n))
    b = wp.cross(n, t)
    return x * t + y * b + z * n


@wp.func
def sample_light(u: float, cdf: wp.array(dtype=float), n: int) -> int:
    lo = int(0)
    hi = n - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


LOCAL_LIGHTS_MAX = 64


@wp.struct
class LightPick:
    tri: int
    pmf: float


@wp.func
def light_weight(x: wp.vec3, n: wp.vec3, li: int, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
                 tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float)) -> float:
    """How much light triangle ``li`` is likely to send to point ``x`` (normal ``n``): its power over the
    squared distance, cut to a tenth when it is behind the surface. Never zero, so nothing is missed."""
    c = (verts[tris[li, 0]] + verts[tris[li, 1]] + verts[tris[li, 2]]) / 3.0
    v = c - x
    d2 = wp.max(wp.dot(v, v), tri_area[li])
    hemi = float(1.0)
    if wp.dot(v, n) <= 0.0:
        hemi = 0.1
    return tri_light_pmf[li] * hemi / d2


@wp.func
def pick_light(u: float, x: wp.vec3, n: wp.vec3, light_tri: wp.array(dtype=int), light_cdf: wp.array(dtype=float),
               n_lights: int, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
               tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float)) -> LightPick:
    """Choose an emissive triangle for next-event estimation. Up to LOCAL_LIGHTS_MAX lights, by
    ``light_weight`` at the shading point (near lights win, like Cycles' light tree does); beyond that,
    by power alone (a real light tree is phase R6)."""
    lp = LightPick()
    if n_lights > LOCAL_LIGHTS_MAX:
        lp.tri = light_tri[sample_light(u, light_cdf, n_lights)]
        lp.pmf = tri_light_pmf[lp.tri]
        return lp
    total = float(0.0)
    for k in range(n_lights):
        total += light_weight(x, n, light_tri[k], verts, tris, tri_area, tri_light_pmf)
    target = u * total
    acc = float(0.0)
    lp.tri = light_tri[n_lights - 1]
    lp.pmf = light_weight(x, n, lp.tri, verts, tris, tri_area, tri_light_pmf) / total
    for k in range(n_lights):
        w = light_weight(x, n, light_tri[k], verts, tris, tri_area, tri_light_pmf)
        acc += w
        if target < acc:
            lp.tri = light_tri[k]
            lp.pmf = w / total
            return lp
    return lp


@wp.func
def light_pmf(x: wp.vec3, n: wp.vec3, li: int, light_tri: wp.array(dtype=int), n_lights: int,
              verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
              tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float)) -> float:
    """The probability that ``pick_light`` at (x, n) chooses triangle ``li`` (for MIS on BSDF hits)."""
    if n_lights > LOCAL_LIGHTS_MAX:
        return tri_light_pmf[li]
    total = float(0.0)
    for k in range(n_lights):
        total += light_weight(x, n, light_tri[k], verts, tris, tri_area, tri_light_pmf)
    return light_weight(x, n, li, verts, tris, tri_area, tri_light_pmf) / total


# ------------------------------------------------------------------ subsurface scattering (R3)
#
# Random-walk subsurface scattering, written to match Cycles' "Random Walk" method (Chiang, Kutz and
# Burley 2016, with the van de Hulst albedo mapping and the Dwivedi guided walk of Cycles 3.0+), so the
# two can be compared pixel for pixel on meshes. What is new is the boundary: the walk ends at the first
# surface that ``trace`` accepts, and that includes Gaussians. A closed shell of surfels (the splat skin)
# therefore holds the walk exactly like a closed mesh does, and a surfel of opacity alpha lets a walk
# through with probability 1 - alpha.
#
# Every walk carries four channels (vec4): the four hero wavelengths in spectral renders, or R, G, B and
# an unused fourth channel with zero throughput in RGB renders (it is then never sampled).

SSS_MAX_STEPS = 256
SSS_MIN_ALPHA = 0.2
SSS_GUIDED_FRACTION = 0.5  # Cycles' heuristic for isotropic scattering: 1 - max(0.5, |g|^(1/8))
INV_4PI = 1.0 / (4.0 * math.pi)
INV_2PI = 1.0 / (2.0 * math.pi)


@wp.struct
class Walk:
    ok: int
    x: wp.vec3  # exit point
    n: wp.vec3  # outward normal at the exit point
    kind: int  # what was hit at the exit: 1 triangle, 2 Gaussian
    prim: int
    beta: wp.vec4


@wp.func
def vdh_alpha(c: float) -> float:
    """Single-scattering albedo that gives multiple-scattering albedo ``c`` (van de Hulst, as in Cycles,
    isotropic phase function)."""
    cc = wp.clamp(c, 0.0, 1.0)
    s = 4.20863 * cc - wp.sqrt(9.59217 + 41.6808 * cc + 17.7126 * cc * cc) + 4.09712
    return wp.clamp(1.0 - s * s, 0.0, 0.999999)


@wp.func
def exp4(v: wp.vec4) -> wp.vec4:
    return wp.vec4(wp.exp(v[0]), wp.exp(v[1]), wp.exp(v[2]), wp.exp(v[3]))


@wp.func
def max4(v: wp.vec4) -> float:
    return wp.max(wp.max(v[0], v[1]), wp.max(v[2], v[3]))


@wp.func
def onb_t(n: wp.vec3) -> wp.vec3:
    a = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(n[0]) > 0.9:
        a = wp.vec3(0.0, 1.0, 0.0)
    return wp.normalize(wp.cross(a, n))


@wp.func
def direction_from_cosine(n: wp.vec3, cos_t: float, u: float) -> wp.vec3:
    sin_t = wp.sqrt(wp.max(0.0, 1.0 - cos_t * cos_t))
    phi = 2.0 * PI * u
    t = onb_t(n)
    b = wp.cross(n, t)
    return wp.normalize((sin_t * wp.cos(phi)) * t + (sin_t * wp.sin(phi)) * b + cos_t * n)


@wp.func
def ggx_vndf(wi: wp.vec3, alpha: float, u1: float, u2: float) -> wp.vec3:
    """A GGX microfacet normal sampled from the distribution of visible normals (Heitz 2018), local frame."""
    vh = wp.normalize(wp.vec3(alpha * wi[0], alpha * wi[1], wi[2]))
    lensq = vh[0] * vh[0] + vh[1] * vh[1]
    t1 = wp.vec3(1.0, 0.0, 0.0)
    if lensq > 0.0:
        t1 = wp.vec3(-vh[1], vh[0], 0.0) / wp.sqrt(lensq)
    t2 = wp.cross(vh, t1)
    r = wp.sqrt(u1)
    phi = 2.0 * PI * u2
    p1 = r * wp.cos(phi)
    p2 = r * wp.sin(phi)
    sh = 0.5 * (1.0 + vh[2])
    p2 = (1.0 - sh) * wp.sqrt(wp.max(0.0, 1.0 - p1 * p1)) + sh * p2
    nh = p1 * t1 + p2 * t2 + wp.sqrt(wp.max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh
    return wp.normalize(wp.vec3(alpha * nh[0], alpha * nh[1], wp.max(1.0e-7, nh[2])))


@wp.func
def sss_entry(n: wp.vec3, wi: wp.vec3, ior: float, rough: float, u1: float, u2: float) -> wp.vec3:
    """Direction into the material through a rough dielectric boundary (Cycles' refractive entry bounce:
    direction only, no Fresnel weight). ``n`` faces the viewer, ``wi`` points to the viewer. Returns a
    zero vector when the sample does not go into the surface."""
    cos_ni = wp.dot(n, wi)
    if cos_ni <= 0.0:
        return wp.vec3(0.0)
    tx = onb_t(n)
    ty = wp.cross(n, tx)
    a = wp.clamp(rough, 0.0, 1.0)
    li = wp.vec3(wp.dot(tx, wi), wp.dot(ty, wi), cos_ni)
    lh = ggx_vndf(li, wp.max(a, 1.0e-4), u1, u2)
    hh = lh[0] * tx + lh[1] * ty + lh[2] * n
    neta = 1.0 / wp.clamp(ior, 1.01, 3.8)
    cos_hi = wp.dot(hh, wi)
    arg = 1.0 - neta * neta * (1.0 - cos_hi * cos_hi)
    if arg < 0.0:
        return wp.vec3(0.0)
    nk = neta * cos_hi - wp.max(wp.sqrt(arg), 1.0e-7)
    wo = -(neta * wi) + nk * hh
    if wp.dot(n, wo) >= 0.0:
        return wp.vec3(0.0)
    return wp.normalize(wo)


@wp.func
def walk_pdf(sigma_t: wp.vec4, t: float, hit: int) -> wp.vec4:
    tr = exp4(-sigma_t * t)
    if hit == 1:
        return tr
    return wp.cw_mul(sigma_t, tr)


@wp.func
def sss_walk(mesh: wp.uint64, gbvh: wp.uint64,
             g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
             g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int),
             p0: wp.vec3, n0: wp.vec3, d0: wp.vec3, skip0: int,
             sigma_t: wp.vec4, ss_albedo: wp.vec4, beta_in: wp.vec4, seed: int) -> Walk:
    """Random walk from ``p0`` (on the surface, outward normal ``n0``) into direction ``d0`` until the
    walk crosses a surface again. Cycles' estimator: spectral MIS over the channels (balance heuristic)
    and MIS between classic and Dwivedi-guided sampling (forward and, once the far side of a thin part is
    seen, backward)."""
    res = Walk()
    res.ok = 0
    rng = wp.rand_init(seed)
    thr = beta_in
    alpha = ss_albedo
    for i in range(4):
        if alpha[i] < SSS_MIN_ALPHA:
            thr[i] = thr[i] * alpha[i] / SSS_MIN_ALPHA
            alpha[i] = SSS_MIN_ALPHA
    sigma_s = wp.cw_mul(sigma_t, alpha)
    a_max = max4(alpha)
    dl = 1.0 / wp.sqrt(1.0 - wp.pow(a_max, 2.44294 - 0.0215813 * a_max + 0.578637 / a_max))
    if dl <= 1.0 + 1.0e-6:
        return res
    phase_log = wp.log((dl + 1.0) / (dl - 1.0))
    sig_min = wp.min(wp.min(sigma_t[0], sigma_t[1]), wp.min(sigma_t[2], sigma_t[3]))
    rp = p0
    rd = d0
    have_opp = int(0)
    opp_dist = float(0.0)
    for step in range(SSS_MAX_STEPS):
        # pick the channel that sets the free-flight distance
        wch = wp.vec4(wp.abs(thr[0] * alpha[0]), wp.abs(thr[1] * alpha[1]),
                      wp.abs(thr[2] * alpha[2]), wp.abs(thr[3] * alpha[3]))
        wsum = wch[0] + wch[1] + wch[2] + wch[3]
        if wsum <= 0.0:
            return res
        ch_pdf = wch / wsum
        uc = wp.randf(rng)
        ch = int(3)
        acc = float(0.0)
        for k in range(3):
            acc += ch_pdf[k]
            if uc < acc and ch == 3:
                ch = k
        sample_sigma = sigma_t[ch]
        back_frac = float(0.0)
        fwd_fac = float(0.0)
        back_fac = float(0.0)
        fwd_str = float(1.0)
        back_str = float(1.0)
        guided = int(0)
        if step > 0:
            if wp.randf(rng) < SSS_GUIDED_FRACTION:
                guided = 1
            guide_back = int(0)
            if have_opp == 1:
                xx = wp.clamp(wp.dot(rp - p0, -n0), 0.0, opp_dist)
                back_frac = 1.0 / (1.0 + wp.exp((opp_dist - 2.0 * xx) / dl))
                if wp.randf(rng) < back_frac:
                    guide_back = 1
            u1 = wp.randf(rng)
            u2 = wp.randf(rng)
            cos_t = float(0.0)
            if guided == 1:
                cos_t = dl - (dl + 1.0) * wp.exp(-u1 * phase_log)
                if guide_back == 1:
                    cos_t = -cos_t
                rd = direction_from_cosine(n0, cos_t, u2)
            else:
                z = 1.0 - 2.0 * u1
                r = wp.sqrt(wp.max(0.0, 1.0 - z * z))
                phi = 2.0 * PI * u2
                rd = wp.vec3(r * wp.cos(phi), r * wp.sin(phi), z)
                cos_t = wp.dot(rd, n0)
            fwd_fac = INV_2PI / ((dl - cos_t) * phase_log) / INV_4PI
            back_fac = INV_2PI / ((dl + cos_t) * phase_log) / INV_4PI
            fwd_str = 1.0 - cos_t / dl
            back_str = 1.0 + cos_t / dl
            if guided == 1:
                if guide_back == 1:
                    sample_sigma = sample_sigma * back_str
                else:
                    sample_sigma = sample_sigma * fwd_str
        t = -wp.log(wp.max(1.0 - wp.randf(rng), 1.0e-12)) / sample_sigma
        tmax = t
        skip = int(-1)
        if step == 0:
            tmax = wp.max(t, 10.0 / sig_min)
            skip = skip0
        h = trace(mesh, gbvh, rp, rd, skip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel, tmax, 1)
        hit = int(0)
        if h.kind != 0:
            hit = 1
        if step == 0:
            if hit == 1:
                have_opp = 1
                opp_dist = wp.dot(rp + h.t * rd - p0, -n0)
                if h.t >= t:
                    hit = 0
        if hit == 1:
            t = h.t
        rp = rp + t * rd
        tr = exp4(-sigma_t * t)
        pdf = walk_pdf(sigma_t, t, hit)
        if step > 0:
            gpdf = walk_pdf(sigma_t * fwd_str, t, hit)
            if have_opp == 1:
                bpdf = walk_pdf(sigma_t * back_str, t, hit)
                gpdf = gpdf * (fwd_fac * (1.0 - back_frac)) + bpdf * (back_fac * back_frac)
            else:
                gpdf = gpdf * fwd_fac
            pdf = pdf * (1.0 - SSS_GUIDED_FRACTION) + gpdf * SSS_GUIDED_FRACTION
        num = tr
        if hit == 0:
            num = wp.cw_mul(sigma_s, tr)
        thr = wp.cw_mul(thr, num) * (1.0 / wp.dot(ch_pdf, pdf))
        if hit == 1:
            nn = h.normal
            if h.kind == 2:
                nn = gaussian_normal(rp, g_pos[h.prim], g_rt[h.prim], g_inv_s[h.prim], g_surfel[h.prim], rd)
            if wp.dot(nn, rd) < 0.0:
                nn = -nn
            res.ok = 1
            res.x = rp
            res.n = nn
            res.kind = h.kind
            res.prim = h.prim
            res.beta = thr
            return res
        if max4(thr) < 1.0e-6:
            return res
    return res


@wp.kernel
def render_kernel(
    mesh: wp.uint64, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
    tri_mat: wp.array(dtype=int), tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float),
    mat_albedo: wp.array(dtype=wp.vec3), mat_emit: wp.array(dtype=wp.vec3),
    light_tri: wp.array(dtype=int), light_cdf: wp.array(dtype=float), n_lights: int,
    gbvh: wp.uint64, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
    g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), g_albedo: wp.array(dtype=wp.vec3),
    mat_sss: wp.array(dtype=float), mat_sss_r: wp.array(dtype=wp.vec3), mat_sss_ior: wp.array(dtype=float),
    mat_sss_rough: wp.array(dtype=float), g_sss: wp.array(dtype=float), g_sss_r: wp.array(dtype=wp.vec3),
    g_sss_ior: float, g_sss_rough: float,
    env: wp.vec3, cam_pos: wp.vec3, cam_right: wp.vec3, cam_up: wp.vec3, cam_fwd: wp.vec3,
    tan_half: float, width: int, height: int, max_bounces: int, sample0: int, n_samples: int, seed: int,
    accum: wp.array(dtype=wp.vec3),
):
    pix = wp.tid()
    px = pix % width
    py = pix // width
    aspect = float(height) / float(width)
    total = wp.vec3(0.0)
    for s in range(n_samples):
        rng = wp.rand_init(seed, (sample0 + s) * width * height + pix)
        sx = (float(px) + wp.randf(rng)) / float(width) * 2.0 - 1.0
        sy = 1.0 - (float(py) + wp.randf(rng)) / float(height) * 2.0
        d = wp.normalize(cam_fwd + cam_right * (sx * tan_half) + cam_up * (sy * tan_half * aspect))
        o = cam_pos
        beta = wp.vec3(1.0)
        radiance = wp.vec3(0.0)
        skip = int(-1)
        pdf_bsdf = float(0.0)
        n_prev = wp.vec3(0.0, 0.0, 1.0)
        for bounce in range(max_bounces + 2):
            h = trace(mesh, gbvh, o, d, skip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel, 1.0e30, 0)
            if h.kind == 0:
                radiance += wp.cw_mul(beta, env)
                break
            x = o + h.t * d
            albedo = wp.vec3(0.0)
            if h.kind == 1:
                m = tri_mat[h.prim]
                le = mat_emit[m]
                if wp.length_sq(le) > 0.0:
                    if bounce == 0:
                        radiance += wp.cw_mul(beta, le)
                    else:
                        cos_l = wp.abs(wp.dot(h.normal, d))
                        pdf_l = light_pmf(o, n_prev, h.prim, light_tri, n_lights, verts, tris, tri_area, tri_light_pmf) / tri_area[h.prim] * h.t * h.t / wp.max(cos_l, 1.0e-8)
                        w = pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l)
                        radiance += wp.cw_mul(beta, le) * w
                albedo = mat_albedo[m]
            else:
                albedo = g_albedo[h.prim]
            if bounce == max_bounces + 1:
                break
            n = h.normal
            if h.kind == 2:
                n = gaussian_normal(x, g_pos[h.prim], g_rt[h.prim], g_inv_s[h.prim], g_surfel[h.prim], d)
            if wp.dot(n, d) > 0.0:
                n = -n
            cur_skip = int(-1)
            origin = x + n * RAY_EPS
            if h.kind == 2:
                cur_skip = h.prim
                origin = x
            # subsurface: walk inside, then leave through a diffuse exit (weight 1; colour comes from the walk)
            sss_w = float(0.0)
            rad = wp.vec3(1.0)
            ior = float(1.4)
            rough = float(1.0)
            if h.kind == 1:
                mi = tri_mat[h.prim]
                sss_w = mat_sss[mi]
                rad = mat_sss_r[mi]
                ior = mat_sss_ior[mi]
                rough = mat_sss_rough[mi]
            else:
                sss_w = g_sss[h.prim]
                rad = g_sss_r[h.prim]
                ior = g_sss_ior
                rough = g_sss_rough
            if sss_w > 0.0:
                if wp.randf(rng) < sss_w:
                    wo = sss_entry(n, -d, ior, rough, wp.randf(rng), wp.randf(rng))
                    if wp.length_sq(wo) == 0.0:
                        break
                    p_in = x - n * RAY_EPS
                    skip_in = int(-1)
                    if h.kind == 2:
                        p_in = x
                        skip_in = h.prim
                    sig = wp.vec4(1.0 / rad[0], 1.0 / rad[1], 1.0 / rad[2], 1.0 / rad[0])
                    a4 = wp.vec4(vdh_alpha(albedo[0]), vdh_alpha(albedo[1]), vdh_alpha(albedo[2]), vdh_alpha(albedo[0]))
                    wk = sss_walk(mesh, gbvh, g_pos, g_rt, g_inv_s, g_op, g_surfel, p_in, n, wo, skip_in,
                                  sig, a4, wp.vec4(beta[0], beta[1], beta[2], 0.0), wp.randi(rng))
                    if wk.ok == 0:
                        break
                    beta = wp.vec3(wk.beta[0], wk.beta[1], wk.beta[2])
                    x = wk.x
                    n = wk.n
                    albedo = wp.vec3(1.0)
                    origin = x + n * RAY_EPS
                    cur_skip = int(-1)
                    if wk.kind == 2:
                        origin = x
                        cur_skip = wk.prim
            # next-event estimation on an emissive triangle
            if n_lights > 0:
                lpick = pick_light(wp.randf(rng), origin, n, light_tri, light_cdf, n_lights, verts, tris,
                                   tri_area, tri_light_pmf)
                li = lpick.tri
                a = verts[tris[li, 0]]
                b = verts[tris[li, 1]]
                c = verts[tris[li, 2]]
                r1 = wp.sqrt(wp.randf(rng))
                r2 = wp.randf(rng)
                y = a * (1.0 - r1) + b * (r1 * (1.0 - r2)) + c * (r1 * r2)
                wi = y - origin
                dist = wp.length(wi)
                wi = wi / dist
                cos_x = wp.dot(n, wi)
                nl = wp.normalize(wp.cross(b - a, c - a))
                cos_l = wp.abs(wp.dot(nl, wi))
                if cos_x > 0.0 and cos_l > 1.0e-8:
                    pdf_l = lpick.pmf / tri_area[li] * dist * dist / cos_l
                    tr = transmittance(mesh, gbvh, origin, wi, dist * (1.0 - 1.0e-4), cur_skip,
                                       g_pos, g_rt, g_inv_s, g_op, g_surfel)
                    if tr > 0.0:
                        pdf_b = cos_x / PI
                        w = pdf_l * pdf_l / (pdf_l * pdf_l + pdf_b * pdf_b)
                        le = mat_emit[tri_mat[li]]
                        radiance += wp.cw_mul(wp.cw_mul(beta, albedo), le) * (cos_x / PI * tr * w / pdf_l)
            # cosine-sampled diffuse bounce (f cos / pdf = albedo)
            nd = onb_cosine(n, wp.randf(rng), wp.randf(rng))
            pdf_bsdf = wp.max(wp.dot(n, nd), 1.0e-8) / PI
            beta = wp.cw_mul(beta, albedo)
            if bounce >= 3:
                p = wp.min(wp.max(beta[0], wp.max(beta[1], beta[2])), 0.95)
                if wp.randf(rng) >= p:
                    break
                beta = beta / p
            o = origin
            d = nd
            skip = cur_skip
            n_prev = n
        total += radiance
    accum[pix] = accum[pix] + total


# ------------------------------------------------------------------ spectral (R2)

@wp.func
def table_lookup(tab: wp.array(dtype=float), lam: float) -> float:
    x = wp.clamp(lam - 360.0, 0.0, 469.999)
    i = int(x)
    f = x - float(i)
    return tab[i] * (1.0 - f) + tab[i + 1] * f


@wp.func
def table_lookup3(tab: wp.array(dtype=wp.vec3), lam: float) -> wp.vec3:
    x = wp.clamp(lam - 360.0, 0.0, 469.999)
    i = int(x)
    f = x - float(i)
    return tab[i] * (1.0 - f) + tab[i + 1] * f


@wp.func
def sigmoid_poly(c: wp.vec3, lam: float) -> float:
    if c[2] > 1.0e5:
        return 1.0
    if c[2] < -1.0e5:
        return 0.0
    t = (lam - 360.0) / 470.0
    x = (c[0] * t + c[1]) * t + c[2]
    return 0.5 + x / (2.0 * wp.sqrt(1.0 + x * x))


@wp.func
def refl4(c: wp.vec3, lam: wp.vec4) -> wp.vec4:
    return wp.vec4(sigmoid_poly(c, lam[0]), sigmoid_poly(c, lam[1]), sigmoid_poly(c, lam[2]), sigmoid_poly(c, lam[3]))


@wp.func
def planck(lam_nm: float, temp: float) -> float:
    lam = lam_nm * 1.0e-9
    # 2 h c^2 = 1.19104e-16, h c / k = 1.438777e-2
    return 1.19104e-16 / (lam * lam * lam * lam * lam) / (wp.exp(1.438777e-2 / (lam * temp)) - 1.0)


@wp.func
def emit1(kind: int, c: wp.vec3, k: float, temp: float, lam: float, d65: wp.array(dtype=float)) -> float:
    if kind == 1:
        return k * sigmoid_poly(c, lam) * table_lookup(d65, lam)  # k includes the D65 normalisation
    if kind == 2:
        return k * planck(lam, temp)  # k includes the blackbody normalisation
    return 0.0


@wp.func
def emit4(kind: int, c: wp.vec3, k: float, temp: float, lam: wp.vec4, d65: wp.array(dtype=float)) -> wp.vec4:
    return wp.vec4(emit1(kind, c, k, temp, lam[0], d65), emit1(kind, c, k, temp, lam[1], d65),
                   emit1(kind, c, k, temp, lam[2], d65), emit1(kind, c, k, temp, lam[3], d65))


@wp.kernel
def render_spectral_kernel(
    mesh: wp.uint64, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
    tri_mat: wp.array(dtype=int), tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float),
    mat_refl: wp.array(dtype=wp.vec3), mat_ekind: wp.array(dtype=int), mat_ec: wp.array(dtype=wp.vec3),
    mat_ek: wp.array(dtype=float), mat_et: wp.array(dtype=float),
    light_tri: wp.array(dtype=int), light_cdf: wp.array(dtype=float), n_lights: int,
    gbvh: wp.uint64, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
    g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), g_refl: wp.array(dtype=wp.vec3),
    mat_sss: wp.array(dtype=float), mat_sss_rc: wp.array(dtype=wp.vec3), mat_sss_rk: wp.array(dtype=float),
    mat_sss_ior: wp.array(dtype=float), mat_sss_rough: wp.array(dtype=float),
    g_sss: wp.array(dtype=float), g_sss_rc: wp.array(dtype=wp.vec3), g_sss_rk: wp.array(dtype=float),
    g_sss_ior: float, g_sss_rough: float,
    env_kind: int, env_c: wp.vec3, env_k: float, d65: wp.array(dtype=float), cmf: wp.array(dtype=wp.vec3),
    cam_pos: wp.vec3, cam_right: wp.vec3, cam_up: wp.vec3, cam_fwd: wp.vec3,
    tan_half: float, width: int, height: int, max_bounces: int, sample0: int, n_samples: int, seed: int,
    accum: wp.array(dtype=wp.vec3),
):
    """Like render_kernel, but every path carries four wavelengths (hero-wavelength sampling) and the
    result is CIE XYZ."""
    pix = wp.tid()
    px = pix % width
    py = pix // width
    aspect = float(height) / float(width)
    total = wp.vec3(0.0)
    for s in range(n_samples):
        rng = wp.rand_init(seed, (sample0 + s) * width * height + pix)
        sx = (float(px) + wp.randf(rng)) / float(width) * 2.0 - 1.0
        sy = 1.0 - (float(py) + wp.randf(rng)) / float(height) * 2.0
        u0 = wp.randf(rng)
        lam = wp.vec4(360.0 + 470.0 * u0, 360.0 + 470.0 * wp.mod(u0 + 0.25, 1.0),
                      360.0 + 470.0 * wp.mod(u0 + 0.5, 1.0), 360.0 + 470.0 * wp.mod(u0 + 0.75, 1.0))
        d = wp.normalize(cam_fwd + cam_right * (sx * tan_half) + cam_up * (sy * tan_half * aspect))
        o = cam_pos
        beta = wp.vec4(1.0)
        radiance = wp.vec4(0.0)
        skip = int(-1)
        pdf_bsdf = float(0.0)
        n_prev = wp.vec3(0.0, 0.0, 1.0)
        for bounce in range(max_bounces + 2):
            h = trace(mesh, gbvh, o, d, skip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel, 1.0e30, 0)
            if h.kind == 0:
                radiance += wp.cw_mul(beta, emit4(env_kind, env_c, env_k, 0.0, lam, d65))
                break
            x = o + h.t * d
            albedo = wp.vec4(0.0)
            if h.kind == 1:
                m = tri_mat[h.prim]
                if mat_ekind[m] != 0:
                    le = emit4(mat_ekind[m], mat_ec[m], mat_ek[m], mat_et[m], lam, d65)
                    if bounce == 0:
                        radiance += wp.cw_mul(beta, le)
                    else:
                        cos_l = wp.abs(wp.dot(h.normal, d))
                        pdf_l = light_pmf(o, n_prev, h.prim, light_tri, n_lights, verts, tris, tri_area, tri_light_pmf) / tri_area[h.prim] * h.t * h.t / wp.max(cos_l, 1.0e-8)
                        w = pdf_bsdf * pdf_bsdf / (pdf_bsdf * pdf_bsdf + pdf_l * pdf_l)
                        radiance += wp.cw_mul(beta, le) * w
                albedo = refl4(mat_refl[m], lam)
            else:
                albedo = refl4(g_refl[h.prim], lam)
            if bounce == max_bounces + 1:
                break
            n = h.normal
            if h.kind == 2:
                n = gaussian_normal(x, g_pos[h.prim], g_rt[h.prim], g_inv_s[h.prim], g_surfel[h.prim], d)
            if wp.dot(n, d) > 0.0:
                n = -n
            cur_skip = int(-1)
            origin = x + n * RAY_EPS
            if h.kind == 2:
                cur_skip = h.prim
                origin = x
            # subsurface: walk inside, then leave through a diffuse exit (weight 1; colour comes from the walk)
            sss_w = float(0.0)
            rc = wp.vec3(0.0)
            rk = float(1.0)
            ior = float(1.4)
            rough = float(1.0)
            if h.kind == 1:
                mi = tri_mat[h.prim]
                sss_w = mat_sss[mi]
                rc = mat_sss_rc[mi]
                rk = mat_sss_rk[mi]
                ior = mat_sss_ior[mi]
                rough = mat_sss_rough[mi]
            else:
                sss_w = g_sss[h.prim]
                rc = g_sss_rc[h.prim]
                rk = g_sss_rk[h.prim]
                ior = g_sss_ior
                rough = g_sss_rough
            if sss_w > 0.0:
                if wp.randf(rng) < sss_w:
                    wo = sss_entry(n, -d, ior, rough, wp.randf(rng), wp.randf(rng))
                    if wp.length_sq(wo) == 0.0:
                        break
                    p_in = x - n * RAY_EPS
                    skip_in = int(-1)
                    if h.kind == 2:
                        p_in = x
                        skip_in = h.prim
                    r4 = refl4(rc, lam) * rk
                    sig = wp.vec4(1.0 / wp.max(r4[0], 1.0e-9), 1.0 / wp.max(r4[1], 1.0e-9),
                                  1.0 / wp.max(r4[2], 1.0e-9), 1.0 / wp.max(r4[3], 1.0e-9))
                    a4 = wp.vec4(vdh_alpha(albedo[0]), vdh_alpha(albedo[1]), vdh_alpha(albedo[2]), vdh_alpha(albedo[3]))
                    wk = sss_walk(mesh, gbvh, g_pos, g_rt, g_inv_s, g_op, g_surfel, p_in, n, wo, skip_in,
                                  sig, a4, beta, wp.randi(rng))
                    if wk.ok == 0:
                        break
                    beta = wk.beta
                    x = wk.x
                    n = wk.n
                    albedo = wp.vec4(1.0)
                    origin = x + n * RAY_EPS
                    cur_skip = int(-1)
                    if wk.kind == 2:
                        origin = x
                        cur_skip = wk.prim
            if n_lights > 0:
                lpick = pick_light(wp.randf(rng), origin, n, light_tri, light_cdf, n_lights, verts, tris,
                                   tri_area, tri_light_pmf)
                li = lpick.tri
                a = verts[tris[li, 0]]
                b = verts[tris[li, 1]]
                c = verts[tris[li, 2]]
                r1 = wp.sqrt(wp.randf(rng))
                r2 = wp.randf(rng)
                y = a * (1.0 - r1) + b * (r1 * (1.0 - r2)) + c * (r1 * r2)
                wi = y - origin
                dist = wp.length(wi)
                wi = wi / dist
                cos_x = wp.dot(n, wi)
                nl = wp.normalize(wp.cross(b - a, c - a))
                cos_l = wp.abs(wp.dot(nl, wi))
                if cos_x > 0.0 and cos_l > 1.0e-8:
                    pdf_l = lpick.pmf / tri_area[li] * dist * dist / cos_l
                    tr = transmittance(mesh, gbvh, origin, wi, dist * (1.0 - 1.0e-4), cur_skip,
                                       g_pos, g_rt, g_inv_s, g_op, g_surfel)
                    if tr > 0.0:
                        pdf_b = cos_x / PI
                        w = pdf_l * pdf_l / (pdf_l * pdf_l + pdf_b * pdf_b)
                        lm = tri_mat[li]
                        le = emit4(mat_ekind[lm], mat_ec[lm], mat_ek[lm], mat_et[lm], lam, d65)
                        radiance += wp.cw_mul(wp.cw_mul(beta, albedo), le) * (cos_x / PI * tr * w / pdf_l)
            nd = onb_cosine(n, wp.randf(rng), wp.randf(rng))
            pdf_bsdf = wp.max(wp.dot(n, nd), 1.0e-8) / PI
            beta = wp.cw_mul(beta, albedo)
            if bounce >= 3:
                p = wp.min(wp.max(wp.max(beta[0], beta[1]), wp.max(beta[2], beta[3])), 0.95)
                if wp.randf(rng) >= p:
                    break
                beta = beta / p
            o = origin
            d = nd
            skip = cur_skip
            n_prev = n
        # XYZ estimate: mean over the four wavelengths of L * cmf / pdf, pdf = 1 / 470 nm
        xyz = wp.vec3(0.0)
        for k in range(4):
            xyz += table_lookup3(cmf, lam[k]) * radiance[k]
        total += xyz * (470.0 / 4.0)
    accum[pix] = accum[pix] + total


def radius_spectra(radius_rgb) -> tuple[np.ndarray, np.ndarray]:
    """Subsurface mean free paths (n, 3 RGB) as smooth spectra: sigmoid-polynomial coefficients of the
    radius divided by its largest channel, and that largest channel (spectral renders only)."""
    r = np.atleast_2d(np.asarray(radius_rgb, dtype=np.float64))
    k = r.max(axis=1)
    return sp.uplift(r / k[:, None]), k


@dataclass
class RenderStats:
    samples: int
    seconds: float
    device: str

    @property
    def samples_per_second(self) -> float:
        return self.samples / self.seconds if self.seconds > 0 else 0.0


class Renderer:
    """Uploads a Scene once and renders it progressively.

    ``spectral=False`` (R1) renders linear Rec.709 RGB, like Cycles. ``spectral=True`` (R2) carries four
    wavelengths per path and accumulates CIE XYZ; ``image(space)`` then gives linear sRGB or ACEScg."""

    def __init__(self, scene: Scene, device: str | None = None, spectral: bool = False):
        wp.init()
        self.scene = scene
        self.spectral = bool(spectral)
        self.device = wp.get_device(device)
        dev = self.device
        verts, tris, mats = scene.merged_triangles()
        if len(tris) == 0:  # Warp needs at least one triangle: a tiny one far away that nothing reaches
            verts = np.array([[1e6, 1e6, 1e6], [1e6 + 1e-3, 1e6, 1e6], [1e6, 1e6 + 1e-3, 1e6]])
            tris = np.array([[0, 1, 2]])
            mats = np.zeros(1, dtype=np.int32)
        self.verts = wp.array(verts.astype(np.float32), dtype=wp.vec3, device=dev)
        self.tris = wp.array(tris.astype(np.int32), dtype=int, device=dev)
        self.mesh = wp.Mesh(points=self.verts, indices=wp.array(tris.astype(np.int32).ravel(), dtype=int, device=dev))
        e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
        e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        albedo = np.array([m.albedo for m in scene.materials], dtype=np.float32)
        emit = np.array([sp.emission_rgb(m) for m in scene.materials], dtype=np.float32)
        lum = emit @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        power = area * lum[mats]
        light_idx = np.nonzero(power > 0)[0]
        pmf = np.zeros(len(tris), dtype=np.float32)
        if len(light_idx):
            pmf[light_idx] = power[light_idx] / power[light_idx].sum()
            cdf = np.cumsum(pmf[light_idx]).astype(np.float32)
            cdf[-1] = 1.0
        else:
            light_idx, cdf = np.zeros(1, dtype=np.int64), np.ones(1, dtype=np.float32)
        self.n_lights = int((power > 0).sum())
        self.tri_mat = wp.array(mats.astype(np.int32), dtype=int, device=dev)
        self.tri_area = wp.array(np.maximum(area, 1e-20).astype(np.float32), dtype=float, device=dev)
        self.tri_pmf = wp.array(pmf, dtype=float, device=dev)
        self.mat_albedo = wp.array(albedo, dtype=wp.vec3, device=dev)
        self.mat_emit = wp.array(emit, dtype=wp.vec3, device=dev)
        self.light_tri = wp.array(light_idx.astype(np.int32), dtype=int, device=dev)
        self.light_cdf = wp.array(cdf, dtype=float, device=dev)
        ms = scene.materials
        self.mat_sss = wp.array(np.array([m.subsurface for m in ms], dtype=np.float32), dtype=float, device=dev)
        sss_r = np.array([m.subsurface_radius for m in ms], dtype=np.float64)
        self.mat_sss_r = wp.array(sss_r.astype(np.float32), dtype=wp.vec3, device=dev)
        self.mat_sss_ior = wp.array(np.array([m.subsurface_ior for m in ms], dtype=np.float32), dtype=float, device=dev)
        self.mat_sss_rough = wp.array(np.array([m.subsurface_roughness for m in ms], dtype=np.float32), dtype=float,
                                      device=dev)
        if self.spectral:
            rc, rk = radius_spectra(sss_r)
            self.mat_sss_rc = wp.array(rc.astype(np.float32), dtype=wp.vec3, device=dev)
            self.mat_sss_rk = wp.array(rk.astype(np.float32), dtype=float, device=dev)
        if self.spectral:
            self._upload_spectral(dev)

        g = scene.gaussians
        if g is None or len(g) == 0:  # one invisible Gaussian far away keeps the kernel signature simple
            pos = np.array([[1e6, 1e6, 1e6]])
            rt = np.eye(3)[None]
            inv_s = np.ones((1, 3))
            op = np.zeros(1)
            surfel = np.zeros(1, dtype=np.int32)
            alb = np.zeros((1, 3))
            g_sss, g_sss_r, self.g_sss_ior, self.g_sss_rough = np.zeros(1), np.ones((1, 3)), 1.4, 1.0
            lo, hi = pos - 1e-3, pos + 1e-3
        else:
            pos = g.positions
            rt = np.transpose(g.rotation_matrices(), (0, 2, 1))  # rows are the local axes
            surfel = g.is_surfel.astype(np.int32)
            inv_s = 1.0 / np.where(g.scales > 0, g.scales, 1.0)
            inv_s[surfel == 1, 2] = 0.0
            # surfels with subsurface form a closed, outward-facing shell (the skin): mark them one-sided
            surfel[(surfel == 1) & (g.subsurface > 0)] = 2
            op, alb = g.opacities, g.albedos
            g_sss, g_sss_r = g.subsurface, g.subsurface_radius
            self.g_sss_ior, self.g_sss_rough = float(g.subsurface_ior), float(g.subsurface_roughness)
            lo, hi = g.bounds()
        self.n_gaussians = 0 if g is None else len(g)
        self.g_pos = wp.array(pos.astype(np.float32), dtype=wp.vec3, device=dev)
        self.g_rt = wp.array(rt.astype(np.float32), dtype=wp.mat33, device=dev)
        self.g_inv_s = wp.array(inv_s.astype(np.float32), dtype=wp.vec3, device=dev)
        self.g_op = wp.array(op.astype(np.float32), dtype=float, device=dev)
        self.g_surfel = wp.array(surfel, dtype=int, device=dev)
        self.g_albedo = wp.array(alb.astype(np.float32), dtype=wp.vec3, device=dev)
        self.g_lo = wp.array(lo.astype(np.float32), dtype=wp.vec3, device=dev)
        self.g_hi = wp.array(hi.astype(np.float32), dtype=wp.vec3, device=dev)
        self.gbvh = wp.Bvh(self.g_lo, self.g_hi)
        self.g_sss = wp.array(g_sss.astype(np.float32), dtype=float, device=dev)
        self.g_sss_r = wp.array(g_sss_r.astype(np.float32), dtype=wp.vec3, device=dev)
        if self.spectral:
            used = g_sss > 0  # only Gaussians with subsurface need a radius spectrum
            rc = np.zeros((len(g_sss), 3))
            rk = np.ones(len(g_sss))
            if used.any():
                rc[used], rk[used] = radius_spectra(g_sss_r[used])
            self.g_sss_rc = wp.array(rc.astype(np.float32), dtype=wp.vec3, device=dev)
            self.g_sss_rk = wp.array(rk.astype(np.float32), dtype=float, device=dev)
        if self.spectral:
            refl = sp.uplift(alb) if self.n_gaussians else np.zeros((1, 3))
            self.g_refl = wp.array(refl.astype(np.float32), dtype=wp.vec3, device=dev)

        cam = scene.camera
        self.width, self.height = int(cam.width), int(cam.height)
        self.accum = wp.zeros(self.width * self.height, dtype=wp.vec3, device=dev)
        self.samples = 0
        self.seconds = 0.0

    def _upload_spectral(self, dev) -> None:
        mats = self.scene.materials
        refl = sp.uplift([m.albedo for m in mats])
        kind = np.zeros(len(mats), dtype=np.int32)
        ec = np.zeros((len(mats), 3))
        ek = np.zeros(len(mats))
        et = np.zeros(len(mats))
        for i, m in enumerate(mats):
            if not m.is_emissive:
                continue
            if m.blackbody_k > 0:
                kind[i], et[i] = 2, m.blackbody_k
                ek[i] = max(m.emission) * sp.blackbody_norm(m.blackbody_k)
            else:
                c, k = sp.emitter_spectrum_params(m.emission)
                kind[i], ec[i], ek[i] = 1, c[0], k[0] * sp.d65_norm()
        self.mat_refl = wp.array(refl.astype(np.float32), dtype=wp.vec3, device=dev)
        self.mat_ekind = wp.array(kind, dtype=int, device=dev)
        self.mat_ec = wp.array(ec.astype(np.float32), dtype=wp.vec3, device=dev)
        self.mat_ek = wp.array(ek.astype(np.float32), dtype=float, device=dev)
        self.mat_et = wp.array(et.astype(np.float32), dtype=float, device=dev)
        env = np.asarray(self.scene.environment, dtype=np.float64)
        if env.max() > 0:
            c, k = sp.emitter_spectrum_params(env)
            self.env_spec = (1, wp.vec3(*c[0]), float(k[0] * sp.d65_norm()))
        else:
            self.env_spec = (0, wp.vec3(0.0), 0.0)
        _, cmf, d65 = sp.tables()
        self.d65 = wp.array(d65.astype(np.float32), dtype=float, device=dev)
        self.cmf = wp.array(cmf.astype(np.float32), dtype=wp.vec3, device=dev)

    def reset(self) -> None:
        self.accum.zero_()
        self.samples = 0
        self.seconds = 0.0

    def render(self, spp: int, seed: int = 0, chunk: int = 16) -> np.ndarray:
        """Adds ``spp`` samples per pixel and returns the running mean as an (h, w, 3) float32 image,
        row 0 at the top."""
        cam = self.scene.camera
        pos, right, up, fwd = cam.basis()
        tan_half = math.tan(math.radians(cam.fov_deg) / 2)
        done = 0
        t0 = time.perf_counter()
        while done < spp:
            n = min(chunk, spp - done)
            cam_args = [wp.vec3(*pos), wp.vec3(*right), wp.vec3(*up), wp.vec3(*fwd), tan_half, self.width,
                        self.height, int(self.scene.max_bounces), self.samples + done, n, int(seed), self.accum]
            if self.spectral:
                wp.launch(render_spectral_kernel, dim=self.width * self.height, device=self.device, inputs=[
                    self.mesh.id, self.verts, self.tris, self.tri_mat, self.tri_area, self.tri_pmf,
                    self.mat_refl, self.mat_ekind, self.mat_ec, self.mat_ek, self.mat_et,
                    self.light_tri, self.light_cdf, self.n_lights,
                    self.gbvh.id, self.g_pos, self.g_rt, self.g_inv_s, self.g_op, self.g_surfel, self.g_refl,
                    self.mat_sss, self.mat_sss_rc, self.mat_sss_rk, self.mat_sss_ior, self.mat_sss_rough,
                    self.g_sss, self.g_sss_rc, self.g_sss_rk, self.g_sss_ior, self.g_sss_rough,
                    *self.env_spec, self.d65, self.cmf, *cam_args])
            else:
                wp.launch(render_kernel, dim=self.width * self.height, device=self.device, inputs=[
                    self.mesh.id, self.verts, self.tris, self.tri_mat, self.tri_area, self.tri_pmf,
                    self.mat_albedo, self.mat_emit, self.light_tri, self.light_cdf, self.n_lights,
                    self.gbvh.id, self.g_pos, self.g_rt, self.g_inv_s, self.g_op, self.g_surfel, self.g_albedo,
                    self.mat_sss, self.mat_sss_r, self.mat_sss_ior, self.mat_sss_rough,
                    self.g_sss, self.g_sss_r, self.g_sss_ior, self.g_sss_rough,
                    wp.vec3(*self.scene.environment), *cam_args])
            done += n
        wp.synchronize_device(self.device)
        self.seconds += time.perf_counter() - t0
        self.samples += spp
        return self.image()

    def render_for(self, seconds: float, seed: int = 0, chunk: int = 4) -> np.ndarray:
        """Renders until ``seconds`` of wall time have passed (equal-time comparisons)."""
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            self.render(chunk, seed=seed, chunk=chunk)
        return self.image()

    def image(self, space: str = "srgb") -> np.ndarray:
        """The running mean, (h, w, 3) float32, row 0 at the top, in linear ``srgb`` (Rec.709),
        ``acescg`` or ``xyz``."""
        img = self.accum.numpy().reshape(self.height, self.width, 3).astype(np.float64) / max(self.samples, 1)
        xyz = img if self.spectral else img @ sp.SRGB_TO_XYZ.T
        if not self.spectral and space == "srgb":
            return img.astype(np.float32)
        return sp.xyz_to(xyz, space)

    @property
    def stats(self) -> RenderStats:
        return RenderStats(self.samples, self.seconds, str(self.device))


def render(scene: Scene, spp: int = 64, seed: int = 0, device: str | None = None, spectral: bool = False) -> np.ndarray:
    return Renderer(scene, device=device, spectral=spectral).render(spp, seed=seed)
