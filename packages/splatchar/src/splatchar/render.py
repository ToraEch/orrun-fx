# SPDX-License-Identifier: GPL-3.0-or-later
"""Render skin surfels with gsplat's 2D Gaussian rasterizer (CUDA only).

Needs ``torch`` with CUDA and ``gsplat`` (the ``render`` extra). Everything
else in splatchar runs without them. Images are written as 8-bit PNGs in
display sRGB from linear values, with a plain Lambert light so shape reads;
relighting proper is phase 4.
"""

from __future__ import annotations

import json
import struct
import time
import zlib
from pathlib import Path

import numpy as np

from .splats import SplatSet, pose, quat_to_matrix


def write_png(path: str | Path, rgb: np.ndarray) -> None:
    """Minimal PNG writer (8-bit RGB), so no imaging library is needed."""
    a = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    h, w, _ = a.shape
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """World-to-camera matrix (OpenCV: x right, y down, z forward), as gsplat expects."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = -R @ eye
    return m


def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    f = 0.5 * height / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def shade(splat_albedo: np.ndarray, normals: np.ndarray, light=(0.3, -0.8, 0.5)) -> np.ndarray:
    lv = np.asarray(light, np.float64)
    lv /= np.linalg.norm(lv)
    lam = np.abs(normals @ lv)  # two-sided: surfels have no inside
    return splat_albedo * (0.25 + 0.75 * lam[:, None])


def posed_gaussians(rest_points, posed_points, s: SplatSet, stretch_scales: bool = True):
    pos, quat, scale, _, _ = pose(rest_points, posed_points, s)
    if not stretch_scales:
        scale = s.local_scale.copy()
    normals = quat_to_matrix(quat)[:, :, 2]
    return pos, quat, scale, normals


def render(
    pos, quat, scale, opacity, colors, viewmat, K, width: int, height: int, device: str = "cuda", background=1.0
):
    """One image: (rgb (H, W, 3) linear, alpha (H, W)). Uses gsplat.rasterization_2dgs."""
    import torch
    from gsplat import rasterization_2dgs

    def t(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    sc = np.asarray(scale, np.float64).copy()
    sc[:, 2] = np.maximum(sc[:, 2], 1e-7)
    with torch.no_grad():
        out = rasterization_2dgs(
            t(pos),
            t(quat),
            t(sc),
            t(opacity),
            t(colors)[None],  # 2DGS wants per-camera colours (C, N, D); it does not broadcast (gsplat 1.5)
            t(viewmat)[None],
            t(K)[None],
            width,
            height,
            backgrounds=torch.full((1, 3), float(background), device=device),
        )
    rgb, alpha = out[0], out[1]
    return rgb[0].detach().float().cpu().numpy(), alpha[0, ..., 0].detach().float().cpu().numpy()


def interior_holes(alpha: np.ndarray, threshold: float = 0.5, close: int = 7) -> float:
    """Fraction of covered pixels that are pin-holes: uncovered pixels a small closing would fill."""
    from scipy.ndimage import binary_closing

    mask = alpha > threshold
    closed = binary_closing(mask, structure=np.ones((close, close), bool))
    return float((closed & ~mask).sum() / max(mask.sum(), 1))


def render_spike(setup, out_dir: str | Path, width: int = 1920, height: int = 1080, frames: int = 50) -> dict:
    """Pictures and numbers for the spike: full body and forearm close-up, rest and 1.5x stretched,
    bound and naive; fps and GPU memory for the full body at 1080p."""
    import torch

    from .spike import deformations

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rest = setup.rest
    s = setup.splats
    poses = {"rest": rest, **deformations(setup)}
    centre = rest.mean(0)
    a, b = setup.joints["l_lowarm"], setup.joints["l_wrist"]
    fore = 0.5 * (a + b)
    cams = {
        "body": (look_at(centre + [0, -3.4, 0.1], centre), 28.0),
        "forearm": (look_at(fore + [0.05, -0.55, 0.12], fore + [0.03, 0, 0]), 30.0),
    }
    stats: dict = {"width": width, "height": height, "images": {}}
    for pname, posed in poses.items():
        for mode in ("bound", "naive") if pname != "rest" else ("bound",):
            pos, quat, scale, normals = posed_gaussians(rest, posed, s, stretch_scales=mode == "bound")
            colors = shade(s.albedo, normals)
            for cname, (view, fov) in cams.items():
                view = view.copy()
                if pname == "uniform":  # keep the subject the same size on screen
                    eye = -view[:3, :3].T @ view[:3, 3]
                    c = rest.mean(0)
                    target_eye = c + 1.5 * (eye - c)
                    view[:3, 3] = -view[:3, :3] @ target_eye
                Kc = intrinsics(width, height, fov)
                rgb, alpha = render(pos, quat, scale, s.opacity, colors, view, Kc, width, height)
                name = f"{cname}_{pname}_{mode}"
                write_png(out / f"{name}.png", to_srgb(rgb))
                stats["images"][name] = {
                    "interior_hole_fraction": interior_holes(alpha),
                    "coverage_px": int((alpha > 0.5).sum()),
                }
    # field-riding binding: the same surfels on the skin sheet, same stretches
    from .sheet import pose_sheet_splats
    from .spike import deformation_maps, field_setup, mapped_normals

    sheet, fs = field_setup(setup)
    maps = {"rest": lambda p: p, **deformation_maps(setup)}
    for pname, f in maps.items():
        pp = f(sheet.rest)
        pn = sheet.rest_normals if pname == "rest" else mapped_normals(f, sheet.rest, sheet.rest_normals)
        pos, quat, scale, _ = pose_sheet_splats(sheet, pp, pn, fs)
        colors = shade(fs.albedo, quat_to_matrix(quat)[:, :, 2])
        for cname, (view, fov) in cams.items():
            view = view.copy()
            if pname == "uniform":
                eye = -view[:3, :3].T @ view[:3, 3]
                c = rest.mean(0)
                view[:3, 3] = -view[:3, :3] @ (c + 1.5 * (eye - c))
            rgb, alpha = render(
                pos, quat, scale, fs.opacity, colors, view, intrinsics(width, height, fov), width, height
            )
            name = f"{cname}_{pname}_field"
            write_png(out / f"{name}.png", to_srgb(rgb))
            stats["images"][name] = {
                "interior_hole_fraction": interior_holes(alpha),
                "coverage_px": int((alpha > 0.5).sum()),
            }
    # speed and memory: full body, rest, 1080p
    pos, quat, scale, normals = posed_gaussians(rest, rest, s)
    colors = shade(s.albedo, normals)
    view, fov = cams["body"]
    Kc = intrinsics(width, height, fov)
    torch.cuda.reset_peak_memory_stats()
    render(pos, quat, scale, s.opacity, colors, view, Kc, width, height)
    torch.cuda.synchronize()
    from gsplat import rasterization_2dgs

    def t(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device="cuda")

    sc = scale.copy()
    sc[:, 2] = 1e-7
    args = (t(pos), t(quat), t(sc), t(s.opacity), t(colors)[None], t(view)[None], t(Kc)[None], width, height)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(frames):
            rasterization_2dgs(*args)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / frames
    stats["render_ms_1080p"] = round(dt * 1000, 3)
    stats["fps_1080p"] = round(1 / dt, 1)
    stats["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    stats["gpu"] = torch.cuda.get_device_name(0)
    stats["surfels"] = len(s)
    (out / "render.json").write_text(json.dumps(stats, indent=2))
    return stats
