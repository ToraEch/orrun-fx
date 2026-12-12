# SPDX-License-Identifier: GPL-3.0-or-later
"""Appearance fitting and rendering on the GPU with gsplat's 2D Gaussian rasterizer.

This is the production path for real captures (thousands of images, a million
splats). It optimises the same model as ``fit.py``, end to end through
``gsplat.rasterization_2dgs`` (exact ray-surfel intersection), with Adam:

- per-splat albedo, roughness, specular (sigmoids) and a shading-normal tilt in
  the triangle frame (bounded by ``max_normal_tilt_deg``);
- one SH environment plus one sun per lighting group when lighting is unknown
  (initialise from ``fit.fit_appearance``'s estimate for speed);
- L1 + L2 photometric loss, and smoothness of albedo and material over splats
  that share body points.

Shading is per splat per camera (shade-then-splat), mirrored in torch from
``shading.py``; ``tests/gpu`` checks both paths agree.

Needs torch with CUDA and gsplat (``pip install -e .[splat]``); RunPod pods
built from the shared image have both.
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np

from ..splats import SplatSet, matrix_to_quat
from .fit import Capture
from .lighting import COSINE_LOBE, SH_BAND, Lighting
from .shading import F0_SCALE, MIN_ROUGHNESS


def available() -> bool:
    """True when torch sees a CUDA device and gsplat imports. Kernel errors are not hidden:
    the GPU tests and the benchmark exercise them and fail loudly."""
    try:
        import gsplat  # noqa: F401
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


# ---------------------------------------------------------------- torch shading (mirrors shading.py)
def _sh_basis_t(d):
    import torch

    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return torch.stack(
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


def shade_t(albedo, n, v, rough, spec, sh, suns):
    """Torch twin of shading.shade. sh: (9, 3); suns: list of (dir (3,), irradiance (3,))."""
    import torch

    def nrm(a):
        return a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    n, v = nrm(n), nrm(v)
    band = torch.as_tensor(SH_BAND, device=n.device)
    lobe = torch.as_tensor(COSINE_LOBE, device=n.device, dtype=n.dtype)[band]
    D = (_sh_basis_t(n) @ (lobe[:, None] * sh)).clamp_min(0) / math.pi
    f0 = F0_SCALE * spec
    nv = (n * v).sum(-1).clamp(1e-4, 1.0)
    r = nrm(2 * nv[..., None] * n - v)
    k = torch.exp(-(band[None, :] ** 2) * 2.0 * rough[:, None] ** 2)
    env = ((_sh_basis_t(r) * k) @ sh).clamp_min(0)
    c0 = torch.tensor([-1, -0.0275, -0.572, 0.022], device=n.device, dtype=n.dtype)
    c1 = torch.tensor([1, 0.0425, 1.04, -0.04], device=n.device, dtype=n.dtype)
    rr = rough[:, None] * c0 + c1
    a004 = torch.minimum(rr[:, 0] ** 2, torch.exp2(-9.28 * nv)) * rr[:, 0] + rr[:, 1]
    S = env * (f0 * (a004 * -1.04 + rr[:, 2]) + (a004 * 1.04 + rr[:, 3]))[:, None]
    for d, irr in suns:
        nl = (n * d).sum(-1).clamp(0, 1)
        D = D + nl[:, None] * irr / math.pi
        h = nrm(v + d)
        nh = (n * h).sum(-1).clamp(0, 1)
        vh = (v * h).sum(-1).clamp(0, 1)
        a = rough.clamp_min(MIN_ROUGHNESS) ** 2
        a2 = a * a
        dd = a2 / (math.pi * (nh * nh * (a2 - 1) + 1) ** 2)
        vis = 0.5 / (nl * torch.sqrt(nv * nv * (1 - a2) + a2) + nv * torch.sqrt(nl * nl * (1 - a2) + a2)).clamp_min(
            1e-9
        )
        f = f0 + (1 - f0) * (1 - vh) ** 5
        S = S + (dd * vis * f * nl)[:, None] * irr
    return albedo * D + S


# ---------------------------------------------------------------- render
def _cam_tensors(cam, device):
    import torch

    return (
        torch.as_tensor(cam.world_to_camera, dtype=torch.float32, device=device)[None],
        torch.as_tensor(cam.K, dtype=torch.float32, device=device)[None],
    )


def render_gsplat(cam, sv, colors, background=(0.0, 0.0, 0.0), device="cuda"):
    """(image (H, W, 3), alpha (H, W)) as numpy, from a SplatView and per-splat colours."""
    import torch
    from gsplat import rasterization_2dgs

    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
    vm, K = _cam_tensors(cam, device)
    out = rasterization_2dgs(
        t(sv.means),
        t(matrix_to_quat(sv.rotations)),
        t(sv.scales),
        t(sv.opacity),
        t(colors)[None],
        vm,
        K,
        cam.width,
        cam.height,
        backgrounds=t(background)[None],
        packed=False,
    )
    return out[0][0].detach().cpu().numpy(), out[1][0, ..., 0].detach().cpu().numpy()


# ---------------------------------------------------------------- fit
def _frames_about(n: np.ndarray) -> np.ndarray:
    """(N, 3, 3) orthonormal frames with z = n (columns t, b, n); z itself gives the identity."""
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    # tangent: x projected off n (x is never parallel to a shading normal near z)
    ref = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t = ref - (ref * n).sum(1, keepdims=True) * n
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    b = np.cross(n, t)
    return np.stack([t, b, n], -1)


def fit_appearance_gsplat(
    rest_points: np.ndarray,
    s: SplatSet,
    captures: list[Capture],
    steps: int = 3000,
    lr: float = 0.01,
    smooth: float = 1e-3,
    max_normal_tilt_deg: float = 35.0,
    init_lighting: dict[int, Lighting] | None = None,
    device: str = "cuda",
    log_every: int = 250,
    view_fn=None,
    sheet=None,
    fit_material: bool = True,
) -> tuple[SplatSet, dict]:
    """Optimise per-splat material against the captures with gsplat. Captures with
    lighting None share one learnable environment (SH plus one sun). ``fit_material``
    False keeps roughness and specular as given (AI-painted views bake their highlights in,
    so fitting gloss to them makes skin look wet)."""
    import torch
    from gsplat import rasterization_2dgs

    from .bindings import make_view_fn, neighbour_groups

    view_fn = view_fn or make_view_fn(rest_points, sheet)
    torch.manual_seed(0)
    N = len(s)
    f32 = dict(dtype=torch.float32, device=device)

    def logit(x):
        x = np.clip(np.asarray(x, np.float64), 1e-3, 1 - 1e-3)
        return torch.tensor(np.log(x / (1 - x)), **f32)

    a_p = logit(s.albedo).requires_grad_()
    r_p = logit(np.full(N, 0.45) if s.roughness is None else s.roughness).requires_grad_()
    s_p = logit(np.full(N, 0.5) if s.specular is None else s.specular).requires_grad_()
    # the tilt is fitted around each splat's base shading normal (the geometry detail kept at
    # binding, or z), so a small tilt cap limits what the captures add, not the geometry
    base = np.tile([0.0, 0.0, 1.0], (N, 1)) if s.normal is None else np.asarray(s.normal, np.float64)
    base_frames = torch.tensor(_frames_about(base), **f32)
    tilt_p = torch.zeros(N, 2, **f32).requires_grad_()
    params = [a_p, r_p, s_p, tilt_p] if fit_material else [a_p, tilt_p]
    # lighting
    unknown = [i for i, c in enumerate(captures) if c.lighting is None]
    lt0 = (init_lighting or {}).get(0) or Lighting.from_spec("flat")
    sh_p = torch.tensor(lt0.sh, **f32).requires_grad_()
    sun_d = torch.tensor(lt0.suns[0].direction if lt0.suns else [0.3, -0.5, 0.8], **f32).requires_grad_()
    sun_e = torch.tensor(lt0.suns[0].irradiance if lt0.suns else [0.5, 0.5, 0.5], **f32).requires_grad_()
    if unknown:
        params += [sh_p, sun_d, sun_e]
    opt = torch.optim.Adam(params, lr=lr)
    # fixed per-capture geometry
    views = []
    for c in captures:
        sv = view_fn(c.posed_points, c.posed_normals, s)
        vm, K = _cam_tensors(c.camera, device)
        views.append(
            dict(
                means=torch.tensor(sv.means, **f32),
                quats=torch.tensor(matrix_to_quat(sv.rotations), **f32),
                scales=torch.tensor(sv.scales, **f32),
                opac=torch.tensor(sv.opacity, **f32),
                frames=torch.tensor(sv.tri_frames, **f32),
                vm=vm,
                K=K,
                img=torch.tensor(c.image, **f32),
                mask=None if c.mask is None else torch.tensor(c.mask, **f32)[..., None],
                bg=torch.tensor(c.background, **f32)[None],
                cam=c.camera,
                light=None
                if c.lighting is None
                else (
                    torch.tensor(c.lighting.sh, **f32),
                    [(torch.tensor(u.direction, **f32), torch.tensor(u.irradiance, **f32)) for u in c.lighting.suns],
                ),
            )
        )
    tris = torch.as_tensor(neighbour_groups(s), device=device)
    K = tris.shape[1]
    flat = tris.reshape(-1)
    count = torch.bincount(flat, minlength=len(rest_points)).clamp_min(1).float()

    def lap(x):
        m = (
            torch.zeros(len(rest_points), x.shape[1], **f32).index_add_(0, flat, x.repeat_interleave(K, 0))
            / count[:, None]
        )
        return K * x - m[tris].sum(1)

    max_tan = math.tan(math.radians(max_normal_tilt_deg))
    t0 = time.time()
    log = []
    for step in range(steps):
        v = views[step % len(views)]
        albedo = torch.sigmoid(a_p)
        rough = torch.sigmoid(r_p)
        spec = torch.sigmoid(s_p)
        tilt = max_tan * torch.tanh(tilt_p / max_tan)
        n_local = torch.einsum("nij,nj->ni", base_frames, torch.cat([tilt, torch.ones(N, 1, **f32)], 1))
        n = torch.einsum("nij,nj->ni", v["frames"], n_local)
        center = torch.tensor(v["cam"].center, **f32)
        vd = center - v["means"]
        vd = vd / vd.norm(dim=-1, keepdim=True)
        n = n / n.norm(dim=-1, keepdim=True)
        n = torch.where(((n * vd).sum(-1) < 0)[:, None], -n, n)
        if v["light"] is None:
            d = sun_d / sun_d.norm()
            sh, suns = sh_p, [(d, sun_e.clamp_min(0))]
        else:
            sh, suns = v["light"]
        colors = shade_t(albedo, n, vd, rough, spec, sh, suns)
        out = rasterization_2dgs(
            v["means"],
            v["quats"],
            v["scales"],
            v["opac"],
            colors[None],  # (cameras, N, 3): colours are per camera
            v["vm"],
            v["K"],
            v["cam"].width,
            v["cam"].height,
            backgrounds=v["bg"],
            packed=False,
        )
        pred = out[0][0]
        diff = pred - v["img"]
        if v["mask"] is not None:
            diff = diff * v["mask"]
        loss = diff.abs().mean() + diff.pow(2).mean()
        loss = loss + smooth * (lap(albedo).pow(2).mean() + 0.1 * lap(torch.stack([rough, spec], 1)).pow(2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log_every and step % log_every == 0:
            log.append({"step": step, "loss": float(loss.detach()), "seconds": round(time.time() - t0, 1)})
    with torch.no_grad():
        tilt = max_tan * torch.tanh(tilt_p / max_tan)
        nl = torch.einsum("nij,nj->ni", base_frames, torch.cat([tilt, torch.ones(N, 1, **f32)], 1)).cpu().numpy()
        nl /= np.linalg.norm(nl, axis=1, keepdims=True)
        out = dataclasses.replace(s)
        out.albedo = torch.sigmoid(a_p).cpu().numpy().astype(np.float64)
        out.roughness = torch.sigmoid(r_p).cpu().numpy().astype(np.float64)
        out.specular = torch.sigmoid(s_p).cpu().numpy().astype(np.float64)
        out.normal = nl
        report = {"steps": steps, "log": log, "seconds": round(time.time() - t0, 1), "final_loss": float(loss.detach())}
        if unknown:
            d = (sun_d / sun_d.norm()).cpu().numpy()
            report["estimated_lighting"] = Lighting(sh_p.cpu().numpy(), [], "estimated").to_json()
            report["estimated_lighting"]["suns"] = [
                {"direction": d.tolist(), "irradiance": sun_e.cpu().numpy().tolist()}
            ]
    return out, report
