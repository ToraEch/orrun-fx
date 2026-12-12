# SPDX-License-Identifier: GPL-3.0-or-later
"""Hand a shot to Blender Cycles for a path-traced reference (``scripts/cycles_reference.py``).

bpy needs its own Python (3.11 for bpy 5.0), so the render runs in a subprocess given by
the ``CYCLES_PY`` environment variable (or the ``python`` argument). Colours cross over in
linear Rec.709, Blender's default scene-linear space.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .camera import Camera
from .color import ACESCG_TO_REC709, REC709_TO_ACESCG
from .film import SKIN_GAUSSIANS  # noqa: F401 (documents that both use the same skin data)
from .lighting import Lighting

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "cycles_reference.py"
# Jensen et al. 2001 skin1 diffuse mean free path (mm), the data behind SKIN_GAUSSIANS
SKIN_DMFP_MM = (3.67, 1.37, 0.68)


def env_blender(lighting: Lighting, h: int = 128, w: int = 256) -> np.ndarray:
    """(h, w, 3) linear Rec.709 radiance of the SH environment in Blender's equirectangular
    layout: pixel rows from the bottom, u = 0.5 looking along +X, u growing towards -Y."""
    v = (np.arange(h) + 0.5) / h
    u = (np.arange(w) + 0.5) / w
    uu, vv = np.meshgrid(u, v)
    phi = -(uu - 0.5) * 2 * np.pi
    theta = (vv - 0.5) * np.pi
    d = np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), np.sin(theta)], -1)
    rad = np.clip(lighting.radiance(d.reshape(-1, 3)), 0, None).reshape(h, w, 3)
    return rad @ ACESCG_TO_REC709.T


def export_shot(
    path: str | Path,
    verts: np.ndarray,
    tris: np.ndarray,
    albedo_acescg: np.ndarray,
    cam: Camera,
    lighting: Lighting,
    implant: tuple[np.ndarray, np.ndarray] | None = None,
    samples: int = 256,
    skin_detail=None,
    roughness: float = 0.5,
    rest: np.ndarray | None = None,
) -> None:
    """``skin_detail`` (a ``film.FilmSettings``) gives the reference the film renderer's skin:
    its dual-lobe specular and its pore and wrinkle bump at rest positions (``rest``, default
    ``verts``), so close-up comparisons are about the renderer, not missing detail."""
    extra: dict = {"roughness": float(roughness)}
    if implant is not None:
        extra.update(implant_verts=implant[0], implant_tris=implant[1])
    if skin_detail is not None:
        st = skin_detail
        extra.update(
            dual_lobe=np.array(st.dual_lobe, np.float64),
            pore=np.array([st.pore_cell_m, st.pore_depth_m, st.wrinkle_m, st.wrinkle_depth_m]),
            rest=np.asarray(verts if rest is None else rest, np.float64),
            passes=1,
        )
    np.savez(
        path,
        verts=np.asarray(verts, np.float64),
        tris=np.asarray(tris, np.int64),
        albedo=np.clip(np.asarray(albedo_acescg) @ ACESCG_TO_REC709.T, 0, 1),
        K=cam.K,
        world_to_camera=cam.world_to_camera,
        size=np.array([cam.width, cam.height]),
        sun_dirs=np.array([s.direction for s in lighting.suns]).reshape(-1, 3),
        sun_irr=np.array([s.irradiance for s in lighting.suns]).reshape(-1, 3) @ ACESCG_TO_REC709.T,
        env=env_blender(lighting),
        samples=samples,
        sss_radius_mm=np.array(SKIN_DMFP_MM),
        **extra,
    )


def render(npz: str | Path, out_stem: str | Path, python: str | None = None, timeout: int = 900) -> dict:
    """Run Cycles on an exported shot. Returns {"image": (H, W, 3) ACEScg, "alpha": (H, W),
    "seconds", "log"} or {"error": ...}."""
    py = python or os.environ.get("CYCLES_PY")
    if not py:
        return {"error": "no CYCLES_PY (a Python with bpy) set"}
    t = time.time()
    p = subprocess.run([py, str(SCRIPT), str(npz), str(out_stem)], capture_output=True, text=True, timeout=timeout)
    log = (p.stdout + p.stderr)[-1500:]
    npy = Path(str(out_stem) + ".npy")
    if p.returncode != 0 or not npy.exists():
        return {"error": f"cycles exit {p.returncode}", "log": log}
    arr = np.load(npy)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("cycles_reference:")]
    res = {
        "image": arr[..., :3] @ REC709_TO_ACESCG.T,
        "alpha": arr[..., 3],
        "seconds": round(time.time() - t, 1),
        "log": line[-1] if line else log[-300:],
    }
    for tmp in (npy, Path(str(out_stem) + ".exr")):  # the caller keeps the image, not the files
        tmp.unlink(missing_ok=True)
    pz = Path(str(out_stem) + "_passes.npz")
    if pz.exists():  # light split: glossy and diffuse (Cycles puts subsurface in diffuse)
        d = np.load(pz)
        res["passes"] = {k: d[k] @ REC709_TO_ACESCG.T for k in ("specular", "diffuse")}
        pz.unlink(missing_ok=True)
    return res
