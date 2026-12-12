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

from pathlib import Path

import numpy as np

from .camera import frame_points
from .color import write_png
from .fit import shading_leak
from .lighting import Lighting
from .raster import rasterize_mesh, triangulate
from .render import pose_points, render

MAX_HOLES = 0.005
MAX_LEAK = 0.3
DEFAULT_LIGHTINGS = ("studio", "sunset", "overcast")


def default_poses(ch) -> dict[str, dict]:
    """Extreme poses for the joints the character has (the stub arm's elbow and shoulder)."""
    j = set(ch.skeleton.joints)
    poses: dict[str, dict] = {"rest": {}}
    if "lowerarm01.L" in j:
        poses["elbow_flexed_120"] = {"lowerarm01.L": [0, -120, 0]}
    if "upperarm01.L" in j and "lowerarm01.L" in j:
        poses["arm_raised_elbow_60"] = {"upperarm01.L": [0, -60, 0], "lowerarm01.L": [0, -60, 0]}
    return poses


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


def relight_check(
    ch,
    out_dir: str | Path,
    poses: dict[str, dict] | None = None,
    lightings=DEFAULT_LIGHTINGS,
    views=(0.0, 60.0),
    size: int = 256,
    base_dir: str | Path = ".",
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from ..sheet import SheetSplats
    from .bindings import make_view_fn, rest_points_of

    sheet_bound = isinstance(ch.splats, SheetSplats)
    poses = {"rest": {}} if sheet_bound else (poses or default_poses(ch))
    view_fn = make_view_fn(rest_points_of(ch), ch.sheet, fitting=False)
    lts = [Lighting.from_spec(lt, base_dir) for lt in lightings]
    names = [lt if isinstance(lt, str) else Lighting.from_spec(lt, base_dir).name for lt in lightings]
    s = ch.splats
    rest = ch.body.points
    tris = triangulate(ch.body.face_counts, ch.body.face_indices)
    border = _open_border_triangles(tris)
    rows, results = [], []
    worst_holes = 0.0
    smin, smax = np.inf, 0.0
    for pname, spec in poses.items():
        posed = pose_points(ch, spec)
        pts = rest if posed is None else posed
        sv = view_fn(posed, None, s)
        smin, smax = min(smin, float(sv.stretch.min())), max(smax, float(sv.stretch.max()))
        row = []
        for az in views:
            cam = frame_points(pts, az, 10.0, size, size, name=f"{pname}_az{az:g}")
            mr = rasterize_mesh(cam, pts, tris)
            # leave out open borders, and the inside of an open surface seen through its opening
            facing = np.einsum("hwi,hwi->hw", mr.normal, cam.center - mr.position) > 0
            mask = _erode(mr.mask & facing, 2) & ~np.where(mr.mask, border[np.maximum(mr.triangle, 0)], False)
            for lname, lt in zip(names, lts, strict=True):
                img, alpha = render(cam, sv, s, lt, background=(0.02, 0.02, 0.02))
                holes = float((alpha[mask] < 0.9).mean()) if mask.any() else 0.0
                worst_holes = max(worst_holes, holes)
                results.append({"pose": pname, "view": az, "lighting": lname, "holes": round(holes, 5)})
                row.append(img)
        rows.append(np.concatenate(row, 1))
    sheet = np.concatenate(rows, 0)
    sheet_path = out / "relight_check.png"
    write_png(sheet_path, sheet)
    leak = shading_leak(rest_points_of(ch), s, lts, view=view_fn(None, None, s))
    ok = worst_holes <= MAX_HOLES and leak <= MAX_LEAK
    return {
        "ok": ok,
        "sheet": str(sheet_path),
        "layout": {"rows": list(poses), "columns": [f"az{az:g}/{n}" for az in views for n in names]},
        "worst_holes": round(worst_holes, 5),
        "max_holes": MAX_HOLES,
        "shading_leak": leak,
        "max_shading_leak": MAX_LEAK,
        "stretch_range": [round(smin, 3), round(smax, 3)],
        "renders": results,
        "note": "sheet-bound skin: rest pose only until posed sheets come from the flesh solver" if sheet_bound else "",
    }
