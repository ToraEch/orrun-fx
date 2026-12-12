# SPDX-License-Identifier: GPL-3.0-or-later
"""Film-look rendering of splat skin: deferred shading, shadows, subsurface scattering.

The first renderer (``render.py``, ``gsplat_backend.render_gsplat``) shades every splat
once and alpha-blends the colours. That is what made the hero test look hazy and glassy:

- every surfel is a little transparent and nothing stops the back of the body (or the far
  side of an arm) from blending in where the front coverage dips below 1;
- each splat's colour is fixed before compositing, so the image cannot have detail finer
  than a splat, and per-splat normal noise becomes per-splat highlight noise (speckle);
- there were no shadows and no subsurface scattering, so light did not wrap, bleed red or
  pool in creases, and a single hard GGX lobe at F0 4% read as wet.

This module renders the way relightable avatar work does now (deferred shading of Gaussians,
e.g. Relightable Full-Body Gaussian Codec Avatars 2025; RGS-DR 2025; GS-IR; 3DGS-DR):

1. **G-buffer by splatting.** gsplat's 2DGS rasterizer composites *material*, not colour:
   albedo, roughness, F0, world normal, rest-space position and a material id, plus median
   depth. Back-facing skin surfels are culled (skin is a closed sheet) and splats whose
   centre lies behind the first surface are dropped in a second pass, so nothing shows
   through. Features are divided by coverage, so the inside of the body is fully opaque and
   only true silhouettes are soft.
2. **Per-pixel shading** in torch:
   - pore and fine-wrinkle detail from a 3D procedural field evaluated at each pixel's
     *rest-space* position (no UVs, any resolution, rides with the skin), turned into a
     normal by bump mapping on the unparametrised surface (Mikkelsen 2010), faded with the
     pixel footprint so it never aliases;
   - dual-lobe GGX specular for skin (F0 2.8%, IOR 1.4; lobes at 0.75x and 1.3x roughness);
   - shadow maps per sun, rendered with the same splats from the light (percentage-closer
     filtered), and environment visibility from a ring of directional depth maps (soft
     shadows and ambient occlusion from the SH environment);
   - screen-space subsurface scattering of the diffuse light with the measured skin
     profile as a sum of Gaussians (d'Eon and Luebke 2007, from Jensen et al. 2001's skin
     data), scaled by depth and stopped at depth edges (separable SSS, Jimenez 2015);
3. **Supersampling** (default 2x2) and an ACES filmic display transform.

``render_film`` takes a ``GBufferFn`` so the same shading runs on gsplat's G-buffer (GPU),
the numpy surfel rasterizer (tests on CPU) or a polygon z-buffer (the polygon twin), which
keeps splat-versus-polygon comparisons about geometry, not shading.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .camera import Camera
from .lighting import Lighting

# Skin diffusion profile as a sum of Gaussians: (variance mm^2, (r, g, b) weights).
# d'Eon & Luebke, "Advanced Techniques for Realistic Real-Time Skin Rendering", GPU Gems 3 ch. 14,
# fitted to the three-layer skin model on Jensen et al. 2001's measurements. Each colour sums to 1.
SKIN_GAUSSIANS = (
    (0.0064, (0.233, 0.455, 0.649)),
    (0.0484, (0.100, 0.336, 0.344)),
    (0.187, (0.118, 0.198, 0.0)),
    (0.567, (0.113, 0.007, 0.007)),
    (1.99, (0.358, 0.004, 0.0)),
    (7.41, (0.078, 0.0, 0.0)),
)
SKIN_F0 = 0.028  # IOR 1.4
# feature channels of the G-buffer
CH_ALBEDO, CH_ROUGH, CH_F0, CH_NORMAL, CH_REST, CH_SKIN = slice(0, 3), 3, 4, slice(5, 8), slice(8, 11), 11
N_FEATURES = 12
HIT_ALPHA = 0.25  # coverage above this is surface; features are divided by coverage, so gaps between
# surfels never show the background (the old renderer's see-through)


@dataclass
class FilmSettings:
    ssaa: int = 2  # supersampling factor per axis
    shadow_res: int = 2048  # sun shadow maps
    env_dirs: int = 32  # directional depth maps for environment visibility
    env_res: int = 384
    shadow_softness_m: float = 0.004  # PCF radius in metres (penumbra)
    sss: bool = True
    sss_scale: float = 1.0  # multiplies the profile radii (1 = adult human skin)
    sss_taps: int = 17
    # roughness scales and weight of lobe 0. Measured skin is broad: Weyrich et al. 2006 fit
    # Torrance-Sparrow m of about 0.3 to 0.45 over the face (GGX alpha about the same), so the
    # sharp lobe sits near alpha 0.3 for skin roughness 0.6. The old (0.75, 1.30, 0.85) on
    # roughness 0.5 put 85% of the energy at alpha 0.14: the wet look.
    dual_lobe: tuple[float, float, float] = (0.85, 1.25, 0.7)
    skin_roughness: tuple[float, float] = (0.5, 0.8)  # clamp for skin (perceptual)
    # specular anti-aliasing: detail finer than a pixel (normal spread inside the pixel, normal
    # change between pixels, pores faded out by the footprint) widens the lobe instead of
    # sparkling or vanishing (Toksvig 2005; Kaplanyan et al. 2016; Tokuyoshi and Kaplanyan 2019)
    specular_aa: bool = True
    specular_aa_max: float = 0.18  # cap on the added GGX alpha^2
    multi_bounce: bool = True  # occlusion keeps the light that bounces between nearby skin
    pores: bool = True
    pore_cell_m: float = 0.0007  # mean pore spacing
    pore_depth_m: float = 0.00004
    wrinkle_m: float = 0.0025  # fine wrinkle scale
    wrinkle_depth_m: float = 0.00002  # 30 um read as wet grooves in grazing light
    cull_backfaces: bool = True
    depth_cull_m: float = 0.015  # splats this far behind the first surface are dropped
    exposure: float = 1.6  # into the ACES curve (mid grey 0.18 -> ~0.17 display-linear)
    background: tuple[float, float, float] = (0.05, 0.05, 0.055)
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- G-buffer
@dataclass
class GBuffer:
    """Per-pixel material at render resolution, torch tensors on one device."""

    feat: object  # (H, W, N_FEATURES), divided by coverage
    alpha: object  # (H, W) coverage
    depth: object  # (H, W) camera z of the first surface, +inf where empty
    cam: Camera


GBufferFn = Callable[[Camera, object], GBuffer]  # (camera, device) -> GBuffer


def scaled_camera(cam: Camera, s: int) -> Camera:
    K = np.array(cam.K, np.float64)
    K[:2] *= s
    return Camera(K, cam.world_to_camera, cam.width * s, cam.height * s, cam.name)


def splat_features(sv, albedo, roughness, f0, rest_pos, skin) -> np.ndarray:
    """(N, N_FEATURES) material rows of splats: albedo, roughness, F0, world normal, rest position, skin flag."""
    N = len(sv.means)
    f = np.zeros((N, N_FEATURES), np.float32)
    f[:, CH_ALBEDO] = albedo
    f[:, CH_ROUGH] = roughness
    f[:, CH_F0] = f0
    f[:, CH_NORMAL] = sv.normals
    f[:, CH_REST] = rest_pos
    f[:, CH_SKIN] = skin
    return f


def _splat_tensors(sv, device, cache: dict, extra=None):
    """means, quats (wxyz), scales, opacity (and ``extra``) as float32 tensors on ``device``,
    converted once per view: the numpy-to-GPU copy and quaternion conversion of a million
    splats cost seconds, the rasterization itself milliseconds."""
    import torch

    from ..splats import matrix_to_quat

    key = str(device)
    if key not in cache:
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
        cache[key] = (
            t(sv.means),
            t(matrix_to_quat(sv.rotations)),
            t(sv.scales),
            t(sv.opacity),
            None if extra is None else t(extra),
        )
    return cache[key]


def gsplat_gbuffer(sv, features: np.ndarray, settings: FilmSettings | None = None) -> GBufferFn:
    """G-buffer from splats with gsplat (2DGS). Skin surfels facing away are culled; a second
    pass drops splats behind the first surface (no see-through)."""
    st = settings or FilmSettings()
    cache: dict = {}

    def fn(cam: Camera, device) -> GBuffer:
        import torch
        from gsplat import rasterization_2dgs

        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
        means, quats, scales, opac, feat = _splat_tensors(sv, device, cache, features)
        center = t(cam.center)
        vd = center - means
        vd = vd / vd.norm(dim=-1, keepdim=True)
        n = feat[:, CH_NORMAL]
        facing = (n * vd).sum(-1)
        if st.cull_backfaces:
            opac = torch.where((feat[:, CH_SKIN] > 0.5) & (facing < -0.05), torch.zeros_like(opac), opac)
        # normals always face the camera in the G-buffer (metal/implant surfels are two-sided)
        feat = feat.clone()
        feat[:, CH_NORMAL] = torch.where((facing < 0)[:, None], -n, n)
        vm = t(cam.world_to_camera)[None]
        K = t(cam.K)[None]

        def raster(o):
            # expected depth (RGB+ED) rather than render_median: the median output came back as
            # zeros from the pod's gsplat 1.5.3 build, and with back faces culled and opaque skin
            # the expected depth is the front surface anyway
            out = rasterization_2dgs(
                means, quats, scales, o, feat[None], vm, K, cam.width, cam.height, packed=False, render_mode="RGB+ED"
            )
            return out[0][0, ..., :-1], out[1][0, ..., 0], out[0][0, ..., -1]

        img, alpha, median = raster(opac)
        if st.depth_cull_m > 0:
            zc = means @ vm[0, :3, :3].T + vm[0, :3, 3]
            uv = zc[:, :2] / zc[:, 2:3].clamp_min(1e-6) @ K[0, :2, :2].T + K[0, :2, 2]
            px = uv[:, 0].long().clamp(0, cam.width - 1)
            py = uv[:, 1].long().clamp(0, cam.height - 1)
            first = torch.where(alpha > HIT_ALPHA, median, torch.full_like(median, float("inf")))[py, px]
            behind = zc[:, 2] > first + st.depth_cull_m
            img, alpha, median = raster(torch.where(behind, torch.zeros_like(opac), opac))
        cov = alpha.clamp_min(1e-6)[..., None]
        feat_img = img / cov
        depth = torch.where(alpha > HIT_ALPHA, median, torch.full_like(median, float("inf")))
        return GBuffer(feat_img, alpha, depth, cam)

    return fn


def numpy_gbuffer(sv, features: np.ndarray, settings: FilmSettings | None = None) -> GBufferFn:
    """The same G-buffer with the numpy surfel rasterizer (CPU, for tests). Depth is the
    coverage-weighted depth of front-facing splats."""
    st = settings or FilmSettings()

    def fn(cam: Camera, device) -> GBuffer:
        import torch

        from .raster import rasterize_surfels

        vd = cam.center - sv.means
        vd /= np.linalg.norm(vd, axis=1, keepdims=True)
        facing = np.einsum("ni,ni->n", features[:, CH_NORMAL], vd)
        opac = np.asarray(sv.opacity, np.float64).copy()
        if st.cull_backfaces:
            opac[(features[:, CH_SKIN] > 0.5) & (facing < -0.05)] = 0.0
        f = features.astype(np.float64).copy()
        f[:, CH_NORMAL] = np.where((facing < 0)[:, None], -f[:, CH_NORMAL], f[:, CH_NORMAL])
        r = rasterize_surfels(cam, sv.means, sv.rotations, sv.scales, opac)
        H, W = cam.height, cam.width
        a = r.alpha()
        z = cam.to_camera(sv.means)[:, 2]
        if st.depth_cull_m > 0:  # as on the GPU: drop splats behind the first surface, render again
            d0 = np.where(a > HIT_ALPHA, r.apply(z).reshape(H, W) / np.maximum(a, 1e-6), np.inf)
            mc = cam.to_camera(sv.means)
            uv = mc[:, :2] / np.maximum(mc[:, 2:3], 1e-6) @ cam.K[:2, :2].T + cam.K[:2, 2]
            px = np.clip(uv[:, 0].astype(np.int64), 0, W - 1)
            py = np.clip(uv[:, 1].astype(np.int64), 0, H - 1)
            behind = z > d0[py, px] + st.depth_cull_m
            if behind.any():
                opac = np.where(behind, 0.0, opac)
                r = rasterize_surfels(cam, sv.means, sv.rotations, sv.scales, opac)
                a = r.alpha()
        img = r.apply(f).reshape(H, W, -1) / np.maximum(a, 1e-6)[..., None]
        d = r.apply(z).reshape(H, W) / np.maximum(a, 1e-6)
        d = np.where(a > HIT_ALPHA, d, np.inf)
        tt = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        return GBuffer(tt(img), tt(a), tt(d), cam)

    return fn


def mesh_gbuffer(points, tris, vertex_normals, material_fn) -> GBufferFn:
    """G-buffer of a triangle mesh with the numpy z-buffer (the polygon twin).
    ``material_fn(world positions (P, 3), triangle ids (P,))`` returns a dict with albedo
    (P, 3), roughness (P,), f0 (P,), skin (P,) and rest (P, 3) rest-space positions."""

    def fn(cam: Camera, device) -> GBuffer:
        import torch

        from .raster import rasterize_mesh

        m = rasterize_mesh(cam, points, tris, vertex_normals)
        H, W = m.depth.shape
        hit = m.triangle >= 0
        f = np.zeros((H, W, N_FEATURES))
        pos = m.position[hit]
        mat = material_fn(pos, m.triangle[hit])
        nrm = m.normal[hit]
        vd = cam.center - pos
        nrm = np.where((np.einsum("ni,ni->n", nrm, vd) < 0)[:, None], -nrm, nrm)
        f[hit, CH_ALBEDO] = mat["albedo"]
        f[hit, CH_ROUGH] = mat["roughness"]
        f[hit, CH_F0] = mat["f0"]
        f[hit, CH_NORMAL] = nrm
        f[hit, CH_REST] = mat["rest"]
        f[hit, CH_SKIN] = mat["skin"]
        tt = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        return GBuffer(tt(f), tt(hit.astype(float)), tt(np.where(hit, m.depth, np.inf)), cam)

    return fn


# ---------------------------------------------------------------- shadow maps
@dataclass
class DepthMap:
    cam: Camera
    depth: object  # (H, W) torch, +inf where empty


def light_camera(direction, center, radius: float, res: int, dist_factor: float = 20.0) -> Camera:
    """A near-orthographic pinhole camera looking at the bounding sphere from ``direction``."""
    d = np.asarray(direction, np.float64)
    d = d / np.linalg.norm(d)
    eye = np.asarray(center, np.float64) + d * radius * dist_factor
    f = -d
    up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    dn = np.cross(f, r)
    M = np.eye(4)
    M[:3, :3] = np.stack([r, dn, f])
    M[:3, 3] = -M[:3, :3] @ eye
    half = math.asin(min(1.0, radius / (radius * dist_factor))) * 1.03
    fpx = 0.5 * res / math.tan(half)
    K = np.array([[fpx, 0, res / 2], [0, fpx, res / 2], [0, 0, 1.0]])
    return Camera(K, M, res, res, "light")


def caster_scales(scales, cam: Camera, center) -> np.ndarray | object:
    """Splat scales for a shadow map: at least 0.8 of a texel, so casters never leave holes
    (2DGS surfels smaller than a texel can miss pixel centres and let light through)."""
    texel = float(np.linalg.norm(np.asarray(center) - cam.center)) / float(cam.K[0, 0])
    out = scales.clone() if hasattr(scales, "clone") else np.array(scales, np.float64)
    out[:, :2] = out[:, :2].clamp_min(0.8 * texel) if hasattr(out, "clamp_min") else np.maximum(out[:, :2], 0.8 * texel)
    return out


def depth_fn_gsplat(sv) -> Callable[[Camera, object], object]:
    """Depth renders of splats from a light (two-sided, every splat casts, opaque)."""
    cache: dict = {}
    center = np.asarray(sv.means).mean(0)

    def fn(cam: Camera, device):
        import torch
        from gsplat import rasterization_2dgs

        means, quats, scales, _, _ = _splat_tensors(sv, device, cache)
        N = len(means)
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
        out = rasterization_2dgs(
            means,
            quats,
            caster_scales(scales, cam, center),
            torch.ones(N, device=device),  # casters are opaque
            torch.zeros(1, N, 1, device=device),
            t(cam.world_to_camera)[None],
            t(cam.K)[None],
            cam.width,
            cam.height,
            packed=False,
            render_mode="ED",
        )
        a, med = out[1][0, ..., 0], out[0][0, ..., 0]
        return torch.where(a > HIT_ALPHA, med, torch.full_like(med, float("inf")))

    return fn


def depth_fn_numpy(sv) -> Callable[[Camera, object], object]:
    def fn(cam: Camera, device):
        import torch

        from .raster import rasterize_surfels

        sc = caster_scales(sv.scales, cam, np.asarray(sv.means).mean(0))
        r = rasterize_surfels(cam, sv.means, sv.rotations, sc, np.maximum(sv.opacity, 0.9))
        a = r.alpha()
        z = cam.to_camera(sv.means)[:, 2]
        d = r.apply(z).reshape(cam.height, cam.width) / np.maximum(a, 1e-6)
        return torch.as_tensor(np.where(a > HIT_ALPHA, d, np.inf), dtype=torch.float32, device=device)

    return fn


def depth_fn_mesh(points, tris) -> Callable[[Camera, object], object]:
    """Exact z-buffer depth of a triangle mesh from a light (the polygon twin's sun shadows)."""

    def fn(cam: Camera, device):
        import torch

        from .raster import rasterize_mesh

        m = rasterize_mesh(cam, points, tris)
        return torch.as_tensor(np.where(m.triangle >= 0, m.depth, np.inf), dtype=torch.float32, device=device)

    return fn


def fibonacci_dirs(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = math.pi * (3 - math.sqrt(5)) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)


def _project(cam: Camera, P):
    import torch

    M = torch.as_tensor(cam.world_to_camera, dtype=P.dtype, device=P.device)
    K = torch.as_tensor(cam.K, dtype=P.dtype, device=P.device)
    c = P @ M[:3, :3].T + M[:3, 3]
    z = c[..., 2]
    u = K[0, 0] * c[..., 0] / z.clamp_min(1e-6) + K[0, 2]
    v = K[1, 1] * c[..., 1] / z.clamp_min(1e-6) + K[1, 2]
    return u, v, z


def shadow_lookup(dm: DepthMap, P, N, L, softness_m: float, taps: int = 12, bias_m: float = 0.002):
    """Visibility (0..1) of light along L at world points P (..., 3), with normal-offset bias and
    a Vogel-disc percentage-closer filter of ``softness_m`` radius."""
    import torch
    import torch.nn.functional as F

    H, W = dm.depth.shape
    fpx = float(dm.cam.K[0, 0])
    _, _, z0 = _project(dm.cam, P)
    texel = z0[..., None] / fpx  # metres per shadow-map texel
    nl = (N * L).sum(-1, keepdim=True).clamp(0, 1)
    off = torch.maximum(torch.full_like(texel, bias_m), 2.0 * texel)
    Po = P + N * (off * (1.5 - nl))  # normal offset, larger at grazing light
    u, v, z = _project(dm.cam, Po)
    bias_m = torch.maximum(torch.full_like(z, bias_m), 2.0 * texel[..., 0])
    rad_px = softness_m * fpx / z.clamp_min(1e-6)
    dmap = torch.nan_to_num(dm.depth, posinf=1e9)[None, None]
    vis = torch.zeros_like(z)
    ga = math.pi * (3 - math.sqrt(5))
    for k in range(taps):
        rr = math.sqrt((k + 0.5) / taps)
        ox, oy = rr * math.cos(k * ga), rr * math.sin(k * ga)
        gx = (u + ox * rad_px) / W * 2 - 1
        gy = (v + oy * rad_px) / H * 2 - 1
        g = torch.stack([gx, gy], -1).reshape(1, -1, 1, 2)
        d = F.grid_sample(dmap, g, mode="nearest", padding_mode="border", align_corners=False).reshape(z.shape)
        vis = vis + (z - bias_m <= d).float()
    return vis / taps


# ---------------------------------------------------------------- procedural skin detail
def _hash3(ix, iy, iz, seed: int):
    """Integer lattice -> three floats in [0, 1) (PCG-like mixing in int64)."""
    import torch

    h = ix * 73856093 ^ iy * 19349663 ^ iz * 83492791 ^ seed * 2654435761
    out = []
    for m in (0x5BD1E995, 0x27D4EB2D, 0x165667B1):
        x = (h * m) & 0xFFFFFFFF
        x = x ^ (x >> 15)
        x = (x * 0x2C1B3C6D) & 0xFFFFFFFF
        x = x ^ (x >> 12)
        out.append((x & 0xFFFFFF).to(torch.float32) / float(0x1000000))
    return out


def cellular_f1(p, seed: int = 0):
    """Distance to the nearest feature point of a jittered 3D grid (Worley F1), p in cell units."""
    import torch

    base = torch.floor(p).long()
    f = p - base
    best = torch.full(p.shape[:-1], 9.0, device=p.device)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                hx, hy, hz = _hash3(base[..., 0] + dx, base[..., 1] + dy, base[..., 2] + dz, seed)
                d = torch.stack([hx + dx, hy + dy, hz + dz], -1) - f
                best = torch.minimum(best, (d * d).sum(-1))
    return best.sqrt()


def value_noise(p, seed: int = 0):
    """Trilinear value noise in [-1, 1], p in lattice units."""
    import torch

    b = torch.floor(p).long()
    f = p - b
    f = f * f * (3 - 2 * f)
    acc = torch.zeros(p.shape[:-1], device=p.device)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = _hash3(b[..., 0] + dx, b[..., 1] + dy, b[..., 2] + dz, seed)[0]
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1])
                w = w * (f[..., 2] if dz else 1 - f[..., 2])
                acc = acc + w * (2 * h - 1)
    return acc


def skin_height(rest, st: FilmSettings):
    """Height (metres, negative into the skin) of pores and fine wrinkles at rest positions (..., 3)."""
    import torch

    f1 = cellular_f1(rest / st.pore_cell_m, seed=11)
    pore = -st.pore_depth_m * torch.clamp(1 - f1 / 0.32, 0, 1) ** 2  # pits ~0.2 mm wide
    wr = value_noise(rest / st.wrinkle_m * torch.tensor([1.0, 1.0, 3.0], device=rest.device), seed=5)
    wr = wr + 0.5 * value_noise(rest / (0.4 * st.wrinkle_m), seed=6)
    return pore + st.wrinkle_depth_m * wr


def _dx(a):
    """Screen-space derivatives along x and y, choosing the smaller of the forward and backward
    difference so depth edges do not leak."""
    import torch

    def d(a, dim):
        fwd = torch.roll(a, -1, dim) - a
        bwd = a - torch.roll(a, 1, dim)
        return fwd, bwd

    fx, bx = d(a, 1)
    fy, by = d(a, 0)
    return fx, bx, fy, by


def bump_normals(P, N, h, footprint_fade):
    """Perturbed normals from a height field h on an unparametrised surface (Mikkelsen 2010):
    screen-space derivatives of position and height."""
    import torch

    fx, bx, fy, by = _dx(P)
    hfx, hbx, hfy, hby = _dx(h)
    use_fx = fx.norm(dim=-1) <= bx.norm(dim=-1)
    dPdx = torch.where(use_fx[..., None], fx, bx)
    dhdx = torch.where(use_fx, hfx, hbx)
    use_fy = fy.norm(dim=-1) <= by.norm(dim=-1)
    dPdy = torch.where(use_fy[..., None], fy, by)
    dhdy = torch.where(use_fy, hfy, hby)
    Rx = torch.cross(dPdy, N, dim=-1)
    Ry = torch.cross(N, dPdx, dim=-1)
    det = (dPdx * Rx).sum(-1, keepdim=True)
    grad = torch.sign(det) * (dhdx[..., None] * Rx + dhdy[..., None] * Ry)
    nb = det.abs() * N - grad * footprint_fade[..., None]
    nb = nb / nb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ok = det.abs() > 1e-14
    return torch.where(ok, nb, N)


_SLOPE_CACHE: dict = {}


def detail_slope_variance(st: FilmSettings) -> float:
    """Mean squared slope of the pore and wrinkle height field: the normal variance the bump
    adds where it is resolved, and what the lobe must absorb where the footprint fades it."""
    key = (st.pore_cell_m, st.pore_depth_m, st.wrinkle_m, st.wrinkle_depth_m)
    if key not in _SLOPE_CACHE:
        import torch

        n, step = 384, st.pore_cell_m / 12
        g = (torch.arange(n, dtype=torch.float32) * step)[:, None].expand(n, n)
        pts = torch.stack([g, g.T, torch.full_like(g, 0.01234)], -1) + 0.1
        h = skin_height(pts, st).numpy().astype(np.float64)
        gy, gx = np.gradient(h, step)
        _SLOPE_CACHE[key] = float((gx * gx + gy * gy).mean())
    return _SLOPE_CACHE[key]


def normal_variance(N, nlen, ssaa: int):
    """Per-pixel normal variance (GGX alpha^2 units) from the spread of composited normals
    (their mean is shorter than 1: Toksvig) and from how fast the normal turns between
    pixels, scaled to the final pixel's footprint."""
    import torch

    nl = nlen.clamp(1e-3, 1.0)
    toksvig = (1 - nl) / nl
    fx, bx, fy, by = _dx(N)
    dx2 = torch.minimum((fx * fx).sum(-1), (bx * bx).sum(-1))
    dy2 = torch.minimum((fy * fy).sum(-1), (by * by).sum(-1))
    deriv = 0.25 * (dx2 + dy2) * float(ssaa * ssaa)
    return toksvig + 2.0 * deriv


def multi_bounce(visibility, albedo):
    """Ambient visibility with interreflections from surfaces of this albedo put back
    (Jimenez et al. 2016's fit to path-traced references); visibility (..., 1 or 3)."""
    import torch

    a = 2.0404 * albedo - 0.3324
    b = -4.7951 * albedo + 0.6417
    c = 2.7552 * albedo + 0.6903
    v = visibility
    return torch.maximum(v, ((a * v + b) * v + c) * v)


def widen(rough, extra):
    """Perceptual roughness with extra GGX alpha^2 added."""
    a = rough.clamp_min(0.0) ** 2
    return (a * a + extra).clamp_min(0.0) ** 0.25


# ---------------------------------------------------------------- BRDF
def ggx(n, v, ld, rough, f0):
    """Cosine-weighted GGX with height-correlated Smith visibility and Schlick Fresnel."""
    import torch

    h = v + ld
    h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    nl = (n * ld).sum(-1).clamp(0, 1)
    nv = (n * v).sum(-1).clamp(1e-4, 1)
    nh = (n * h).sum(-1).clamp(0, 1)
    vh = (v * h).sum(-1).clamp(0, 1)
    a = rough.clamp_min(0.04) ** 2
    a2 = a * a
    d = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
    vis = 0.5 / (nl * torch.sqrt(nv * nv * (1 - a2) + a2) + nv * torch.sqrt(nl * nl * (1 - a2) + a2)).clamp_min(1e-9)
    f = f0 + (1 - f0) * (1 - vh) ** 5
    return d * vis * f * nl


def env_brdf(rough, nv):
    import torch

    c0 = torch.tensor([-1, -0.0275, -0.572, 0.022], device=rough.device)
    c1 = torch.tensor([1, 0.0425, 1.04, -0.04], device=rough.device)
    r = rough[..., None] * c0 + c1
    a004 = torch.minimum(r[..., 0] ** 2, torch.exp2(-9.28 * nv)) * r[..., 0] + r[..., 1]
    return a004 * -1.04 + r[..., 2], a004 * 1.04 + r[..., 3]


def _sh_eval(d, sh, band_scale=None, blur=None):
    """SH radiance along directions d (..., 3); band_scale (9,) multiplies the basis (cosine
    lobe for irradiance); blur (...,) is a roughness that low-passes higher bands."""
    import torch

    from .lighting import SH_BAND

    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    basis = torch.stack(
        [
            0.282095 * torch.ones_like(x),
            0.488603 * y,
            0.488603 * z,
            0.488603 * x,
            1.092548 * x * y,
            1.092548 * y * z,
            0.315392 * (3 * z * z - 1),
            1.092548 * x * z,
            0.546274 * (x * x - y * y),
        ],
        -1,
    )
    sh_t = torch.as_tensor(np.asarray(sh), dtype=torch.float32, device=d.device)
    if band_scale is not None:
        basis = basis * band_scale
    if blur is not None:
        band = torch.as_tensor(SH_BAND, dtype=torch.float32, device=d.device)
        basis = basis * torch.exp(-(band**2) * 2.0 * blur[..., None] ** 2)
    return basis @ sh_t


def env_irradiance(n, sh):
    import torch

    from .lighting import COSINE_LOBE, SH_BAND

    lobe = torch.as_tensor(COSINE_LOBE[SH_BAND], dtype=torch.float32, device=n.device)
    return _sh_eval(n, sh, band_scale=lobe).clamp_min(0)


# ---------------------------------------------------------------- subsurface scattering
def sss_blur(E, depth, skin, cam: Camera, st: FilmSettings):
    """Separable screen-space blur of diffuse irradiance E (H, W, 3) with the skin profile,
    per colour channel, radius in world units projected by depth, stopped at depth jumps."""
    import torch
    import torch.nn.functional as F

    H, W = depth.shape
    fpx = float(cam.K[0, 0])
    var = torch.tensor([g[0] for g in SKIN_GAUSSIANS], device=E.device) * (1e-3 * st.sss_scale) ** 2  # m^2
    wts = torch.tensor([g[1] for g in SKIN_GAUSSIANS], device=E.device)  # (6, 3)
    smax = float(var.max().sqrt()) * 3.0
    n = st.sss_taps
    half = n // 2
    # taps denser near the centre: x_j = smax * (j / half)^2, symmetric
    xs = torch.tensor([math.copysign((abs(j) / half) ** 2, j) for j in range(-half, half + 1)], device=E.device) * smax
    edges = torch.cat([xs[:1] - (xs[1] - xs[0]) / 2, (xs[1:] + xs[:-1]) / 2, xs[-1:] + (xs[-1] - xs[-2]) / 2])
    # integral of each 1D Gaussian over the tap's interval, summed with the profile weights
    sd = var.sqrt()[:, None]
    cdf = 0.5 * (1 + torch.erf(edges[None] / (sd * math.sqrt(2))))  # (6, n+1)
    mass = cdf[:, 1:] - cdf[:, :-1]  # (6, n)
    k = (mass[:, :, None] * wts[:, None, :]).sum(0)  # (n, 3)
    k = k / k.sum(0, keepdim=True)
    z = torch.nan_to_num(depth, posinf=1e9)
    valid = (skin > 0.5) & torch.isfinite(depth)
    out = E
    yy, xx = torch.meshgrid(
        torch.arange(H, device=E.device, dtype=torch.float32),
        torch.arange(W, device=E.device, dtype=torch.float32),
        indexing="ij",
    )
    zpix = fpx / z.clamp_min(1e-6)  # pixels per metre at this depth
    for axis in (0, 1):
        src = out
        acc = torch.zeros_like(src)
        wsum = torch.zeros_like(src)
        stack = torch.cat([src, z[..., None], valid[..., None].float()], -1).permute(2, 0, 1)[None]
        for j in range(n):
            off = xs[j] * zpix
            gx = xx + (off if axis == 1 else 0.0)
            gy = yy + (off if axis == 0 else 0.0)
            g = torch.stack([(gx + 0.5) / W * 2 - 1, (gy + 0.5) / H * 2 - 1], -1)[None]
            s = F.grid_sample(stack, g, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
            dz = (s[..., 3] - z).abs()
            ok = (s[..., 4] > 0.5) & (dz < 3 * smax)
            w = k[j][None, None, :] * ok[..., None].float() * torch.exp(-((dz / smax) ** 2))[..., None]
            acc = acc + w * s[..., :3]
            wsum = wsum + w
        blurred = acc / wsum.clamp_min(1e-6)
        out = torch.where(valid[..., None], blurred, src)
    return out


# ---------------------------------------------------------------- the renderer
@dataclass
class ShadowSet:
    suns: list  # DepthMap per sun (None where the sun is unshadowed)
    env: list  # DepthMap per environment direction
    env_dirs: np.ndarray


def make_shadows(
    depth_fn, lighting: Lighting, center, radius: float, st: FilmSettings, device, sun_depth_fn=None
) -> ShadowSet:
    """Sun shadow maps and environment visibility maps. ``sun_depth_fn`` (default ``depth_fn``)
    renders the sun maps, e.g. an exact mesh z-buffer while the soft environment maps use splats."""
    suns = []
    for s in lighting.suns:
        cam = light_camera(s.direction, center, radius, st.shadow_res)
        suns.append(DepthMap(cam, (sun_depth_fn or depth_fn)(cam, device)))
    dirs = fibonacci_dirs(st.env_dirs) if st.env_dirs else np.zeros((0, 3))
    env = []
    for d in dirs:
        cam = light_camera(d, center, radius, st.env_res)
        env.append(DepthMap(cam, depth_fn(cam, device)))
    return ShadowSet(suns, env, dirs)


def _ray_positions(cam: Camera, depth, device):
    import torch

    H, W = depth.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    K = cam.K
    xc = (xx - float(K[0, 2])) / float(K[0, 0])
    yc = (yy - float(K[1, 2])) / float(K[1, 1])
    z = torch.nan_to_num(depth, posinf=0.0)
    pc = torch.stack([xc * z, yc * z, z], -1)
    M = torch.as_tensor(cam.world_to_camera, dtype=torch.float32, device=device)
    R, t = M[:3, :3], M[:3, 3]
    return (pc - t) @ R  # R^T (pc - t)


def shade_gbuffer(gb: GBuffer, lighting: Lighting, shadows: ShadowSet | None, st: FilmSettings, device):
    """Linear ACEScg radiance (H, W, 3) and the intermediate buffers (dict) of a G-buffer."""
    import torch

    f = gb.feat
    cam = gb.cam
    hit = torch.isfinite(gb.depth)
    P = _ray_positions(cam, gb.depth, device)
    N = f[..., CH_NORMAL]
    nlen = N.norm(dim=-1)  # shorter than 1 where the composited splat normals disagree
    N = N / nlen[..., None].clamp_min(1e-12)
    skin = (f[..., CH_SKIN] > 0.5) & hit
    albedo = f[..., CH_ALBEDO].clamp(0, 1)
    rough = f[..., CH_ROUGH]
    rough = torch.where(skin, rough.clamp(*st.skin_roughness), rough)
    f0 = f[..., CH_F0]
    V = torch.as_tensor(cam.center, dtype=torch.float32, device=device) - P
    V = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    bufs = {}
    aa = torch.zeros_like(rough)
    if st.specular_aa:
        aa = normal_variance(N, nlen, st.ssaa)
    if st.pores:
        h = skin_height(f[..., CH_REST], st)
        h = torch.where(skin, h, torch.zeros_like(h))
        z = torch.nan_to_num(gb.depth, posinf=1e9)
        footprint = z / float(cam.K[0, 0])  # metres per pixel
        fade = torch.clamp(st.pore_cell_m / (2.5 * footprint) - 0.5, 0, 1)
        Nb = bump_normals(P, N, h, fade)
        N = torch.where(skin[..., None], Nb, N)
        # pores are slightly rougher and less reflective than the skin between them
        pit = (h < -0.3 * st.pore_depth_m).float() * fade
        rough = rough + 0.08 * pit
        if st.specular_aa:  # what the footprint faded out of the bump goes into the lobe
            aa = aa + torch.where(skin, (1 - fade) * detail_slope_variance(st), torch.zeros_like(fade))
        bufs["height"] = h
    # flip normals that face away after perturbation
    nv = (N * V).sum(-1, keepdim=True)
    N = torch.where(nv < 0, N - 1.01 * nv * V, N)
    N = N / N.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # environment: SH irradiance, scaled by directional visibility
    E_env = env_irradiance(N, lighting.sh)
    ao_d = torch.ones_like(E_env)
    ao_s = torch.ones_like(E_env[..., 0])
    if shadows is not None and len(shadows.env):
        dirs = torch.as_tensor(shadows.env_dirs, dtype=torch.float32, device=device)
        Ld = _sh_eval(dirs, lighting.sh).clamp_min(0)  # (K, 3) radiance from each direction
        R = 2 * (N * V).sum(-1, keepdim=True) * N - V
        p = (2.0 / rough.clamp_min(0.1) ** 4 - 2).clamp(1, 64)
        num = torch.zeros_like(E_env)
        den = torch.zeros_like(E_env)
        snum = torch.zeros_like(ao_s)
        sden = torch.zeros_like(ao_s)
        for k, dm in enumerate(shadows.env):
            L = dirs[k].expand_as(N)
            vis = shadow_lookup(dm, P, N, L, softness_m=0.03, taps=6, bias_m=0.006)
            cosw = (N * L).sum(-1).clamp_min(0)
            w = cosw[..., None] * Ld[k]
            num = num + w * vis[..., None]
            den = den + w
            ws = (R * L).sum(-1).clamp_min(0) ** p * (Ld[k].sum() + 1e-6)
            snum = snum + ws * vis
            sden = sden + ws
        ao_d = torch.where(den > 1e-8, num / den.clamp_min(1e-8), torch.ones_like(num))
        ao_s = torch.where(sden > 1e-8, snum / sden.clamp_min(1e-8), torch.ones_like(snum))
        if st.multi_bounce:
            # occluded directions see more skin, which is lit too: light bounces back in
            # (Jimenez et al. 2016, "Practical real-time strategies for accurate indirect occlusion")
            ao_d = multi_bounce(ao_d, albedo)
            ao_s = multi_bounce(ao_s[..., None], f0[..., None].expand(*f0.shape, 1))[..., 0]
    E = E_env * ao_d
    aa = torch.where(hit, aa.clamp(0, st.specular_aa_max), torch.zeros_like(aa))
    bufs["spec_aa"] = aa
    r0 = widen(rough * st.dual_lobe[0], aa)
    r1 = widen((rough * st.dual_lobe[1]).clamp_max(1), aa)
    r_other = widen(rough, aa)
    # suns
    lw = st.dual_lobe
    spec = torch.zeros_like(E)
    for i, s in enumerate(lighting.suns):
        L = torch.as_tensor(s.direction, dtype=torch.float32, device=device).expand_as(N)
        irr = torch.as_tensor(s.irradiance, dtype=torch.float32, device=device)
        vis = torch.ones_like(gb.depth)
        if shadows is not None and shadows.suns[i] is not None:
            vis = shadow_lookup(shadows.suns[i], P, N, L, st.shadow_softness_m)
        nl = (N * L).sum(-1).clamp(0, 1)
        if i == 0:
            bufs["key_shadow"] = (1 - vis)[..., None].expand(*vis.shape, 3)
        E = E + (nl * vis)[..., None] * irr
        g_skin = lw[2] * ggx(N, V, L, r0, f0) + (1 - lw[2]) * ggx(N, V, L, r1, f0)
        g_other = ggx(N, V, L, r_other, f0)
        g = torch.where(skin, g_skin, g_other)
        spec = spec + (g * vis)[..., None] * irr
    # environment specular (split sum), occluded
    nvc = (N * V).sum(-1).clamp(1e-4, 1)
    R = 2 * nvc[..., None] * N - V
    r_env = torch.where(skin, lw[2] * r0 + (1 - lw[2]) * r1, r_other)
    sc, bi = env_brdf(r_env, nvc)
    env_spec = _sh_eval(R, lighting.sh, blur=r_env).clamp_min(0) * (f0 * sc + bi)[..., None] * ao_s[..., None]
    spec = spec + env_spec
    bufs["irradiance"] = E
    bufs["ao"] = ao_d
    # subsurface scattering of diffuse light on skin, with pre- and post-scatter albedo
    pre = torch.where(skin[..., None], albedo.sqrt(), albedo)
    post = torch.where(skin[..., None], albedo.sqrt(), torch.ones_like(albedo))
    D = E * pre
    if st.sss:
        D = sss_blur(D, gb.depth, skin.float(), cam, st)
    diffuse = torch.where(skin[..., None], D * post, E * albedo) / math.pi
    # energy kept for diffuse is what specular did not reflect (approximate)
    diffuse = diffuse * (1 - f0[..., None])
    color = diffuse + spec
    color = torch.where(hit[..., None], color, torch.zeros_like(color))
    bufs["normal"] = N
    bufs["specular"] = spec
    bufs["diffuse"] = diffuse
    return color, bufs


def opaque_coverage(alpha):
    """Coverage to composite with: 1 wherever the skin is (gaps between surfels closed), a short
    ramp at silhouettes, which supersampling turns into anti-aliased edges."""
    return ((alpha - HIT_ALPHA) / 0.35).clamp(0, 1)


def downsample(x, s: int):
    import torch.nn.functional as F

    if s == 1:
        return x
    t = x.permute(2, 0, 1)[None] if x.dim() == 3 else x[None, None]
    t = F.avg_pool2d(t, s)
    return t[0].permute(1, 2, 0) if x.dim() == 3 else t[0, 0]


def render_film(
    cam: Camera,
    gbuffer_fn: GBufferFn,
    lighting: Lighting,
    shadows: ShadowSet | None = None,
    settings: FilmSettings | None = None,
    device="cuda",
    keep_buffers: bool = False,
):
    """(image (H, W, 3) linear ACEScg with background, alpha (H, W), buffers dict) as numpy."""
    import torch

    st = settings or FilmSettings()
    big = scaled_camera(cam, st.ssaa)
    with torch.no_grad():
        gb = gbuffer_fn(big, device)
        color, bufs = shade_gbuffer(gb, lighting, shadows, st, device)
        hit = torch.isfinite(gb.depth).float()
        a = opaque_coverage(gb.alpha) * hit
        bg = torch.as_tensor(st.background, dtype=torch.float32, device=device)
        img = color * a[..., None] + (1 - a[..., None]) * bg
        img = downsample(img, st.ssaa)
        alpha = downsample(a, st.ssaa)
        out = {}
        if keep_buffers:
            for k in ("irradiance", "ao", "specular", "diffuse", "key_shadow", "spec_aa"):
                if k in bufs:
                    out[k] = downsample(bufs[k], st.ssaa).cpu().numpy()
            out["albedo"] = downsample(gb.feat[..., CH_ALBEDO] * hit[..., None], st.ssaa).cpu().numpy()
        return img.cpu().numpy(), alpha.cpu().numpy(), out


# ---------------------------------------------------------------- display
ACES_IN = np.array([[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]])
ACES_OUT = np.array([[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]])


def aces_filmic(rgb_acescg: np.ndarray, exposure: float = 1.6) -> np.ndarray:
    """Linear ACEScg -> display sRGB (0..1) through Stephen Hill's fit of the ACES RRT + sRGB ODT."""
    from .color import ACESCG_TO_REC709, linear_to_srgb

    lin = np.asarray(rgb_acescg, np.float64) @ ACESCG_TO_REC709.T * exposure
    v = lin @ ACES_IN.T
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)
    v = np.clip(v @ ACES_OUT.T, 0, 1)
    return linear_to_srgb(v)


def write_film_png(path, rgb_acescg: np.ndarray, exposure: float = 1.6) -> None:
    from pathlib import Path

    from PIL import Image

    s = aces_filmic(rgb_acescg, exposure)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((s * 255 + 0.5).astype(np.uint8)).save(path)
