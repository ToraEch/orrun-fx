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
    if surfel == 1:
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
    if surfel == 1:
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
          g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int)) -> Hit:
    h = Hit()
    h.t = 1.0e30
    h.kind = 0
    h.prim = -1
    q = wp.mesh_query_ray(mesh, o, d, 1.0e30)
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


@wp.kernel
def render_kernel(
    mesh: wp.uint64, verts: wp.array(dtype=wp.vec3), tris: wp.array(dtype=int, ndim=2),
    tri_mat: wp.array(dtype=int), tri_area: wp.array(dtype=float), tri_light_pmf: wp.array(dtype=float),
    mat_albedo: wp.array(dtype=wp.vec3), mat_emit: wp.array(dtype=wp.vec3),
    light_tri: wp.array(dtype=int), light_cdf: wp.array(dtype=float), n_lights: int,
    gbvh: wp.uint64, g_pos: wp.array(dtype=wp.vec3), g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3),
    g_op: wp.array(dtype=float), g_surfel: wp.array(dtype=int), g_albedo: wp.array(dtype=wp.vec3),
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
        for bounce in range(max_bounces + 2):
            h = trace(mesh, gbvh, o, d, skip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel)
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
                        pdf_l = tri_light_pmf[h.prim] / tri_area[h.prim] * h.t * h.t / wp.max(cos_l, 1.0e-8)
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
            # next-event estimation on an emissive triangle
            if n_lights > 0:
                li = light_tri[sample_light(wp.randf(rng), light_cdf, n_lights)]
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
                    pdf_l = tri_light_pmf[li] / tri_area[li] * dist * dist / cos_l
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
        for bounce in range(max_bounces + 2):
            h = trace(mesh, gbvh, o, d, skip, wp.randi(rng), g_pos, g_rt, g_inv_s, g_op, g_surfel)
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
                        pdf_l = tri_light_pmf[h.prim] / tri_area[h.prim] * h.t * h.t / wp.max(cos_l, 1.0e-8)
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
            if n_lights > 0:
                li = light_tri[sample_light(wp.randf(rng), light_cdf, n_lights)]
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
                    pdf_l = tri_light_pmf[li] / tri_area[li] * dist * dist / cos_l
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
        # XYZ estimate: mean over the four wavelengths of L * cmf / pdf, pdf = 1 / 470 nm
        xyz = wp.vec3(0.0)
        for k in range(4):
            xyz += table_lookup3(cmf, lam[k]) * radiance[k]
        total += xyz * (470.0 / 4.0)
    accum[pix] = accum[pix] + total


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
            lo, hi = pos - 1e-3, pos + 1e-3
        else:
            pos = g.positions
            rt = np.transpose(g.rotation_matrices(), (0, 2, 1))  # rows are the local axes
            surfel = g.is_surfel.astype(np.int32)
            inv_s = 1.0 / np.where(g.scales > 0, g.scales, 1.0)
            inv_s[surfel == 1, 2] = 0.0
            op, alb = g.opacities, g.albedos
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
                    *self.env_spec, self.d65, self.cmf, *cam_args])
            else:
                wp.launch(render_kernel, dim=self.width * self.height, device=self.device, inputs=[
                    self.mesh.id, self.verts, self.tris, self.tri_mat, self.tri_area, self.tri_pmf,
                    self.mat_albedo, self.mat_emit, self.light_tri, self.light_cdf, self.n_lights,
                    self.gbvh.id, self.g_pos, self.g_rt, self.g_inv_s, self.g_op, self.g_surfel, self.g_albedo,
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
