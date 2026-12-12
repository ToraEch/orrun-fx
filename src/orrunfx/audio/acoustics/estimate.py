# SPDX-License-Identifier: GPL-3.0-or-later
"""Quick room estimates without ray tracing: Sabine and Eyring reverb time, critical distance.

These are the classic statistical formulas (valid for a closed, roughly diffuse room). They give a number
in milliseconds of compute, and tests use them as an independent check on the Steam Audio bake.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import AcousticScene

SPEED_OF_SOUND = 343.0  # m/s at 20 C
# Air intensity attenuation m (1/m) per Steam Audio band at 20 C, 50 % RH (ISO 9613-1, rounded)
AIR_M = (0.0004, 0.003, 0.035)
BANDS_HZ = (400, 2500, 15000)


def air_volume(scene: AcousticScene, seed, max_cells: int = 6_000_000) -> dict:
    """The air around ``seed`` (a listener position): voxelise the surfaces, flood-fill from the seed.

    Works on real sets, which are rarely one closed shell (walls with thickness, props, rugs). Returns the
    enclosed volume, whether the air leaks to the outside (an open or exterior set), and the surface area per
    label that faces this air (props hidden inside walls do not count)."""
    from scipy import ndimage

    v, t = scene.vertices, scene.triangles
    lo, hi = scene.bounds()
    lo, hi = np.asarray(lo) , np.asarray(hi)
    span = np.maximum(hi - lo, 1e-3)
    h = float(np.cbrt(np.prod(span) / max_cells))
    h = min(max(h, 0.02), max(float(span.min()) / 8.0, 1e-3))  # fine enough for the thinnest room size
    while np.prod(np.ceil(span / h) + 5) > 4 * max_cells:  # but never an absurd grid
        h *= 1.25
    lo = lo - 2 * h
    shape = np.ceil((span + 4 * h) / h).astype(int) + 1
    solid = np.zeros(shape, bool)
    p = v[t]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    n_steps = np.ceil(np.maximum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)) / (0.5 * h)).astype(int) + 1
    for steps in np.unique(n_steps):
        sel = n_steps == steps
        a, b = np.meshgrid(np.arange(steps + 1), np.arange(steps + 1), indexing="ij")
        keep = a + b <= steps
        u, w = a[keep] / steps, b[keep] / steps
        pts = p[sel, 0][:, None] + u[None, :, None] * e1[sel][:, None] + w[None, :, None] * e2[sel][:, None]
        idx = np.floor((pts.reshape(-1, 3) - lo) / h).astype(int)
        idx = np.clip(idx, 0, shape - 1)
        solid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    solid = ndimage.binary_dilation(solid)
    s_idx = np.floor((np.asarray(seed, float) - lo) / h).astype(int)
    if np.any(s_idx < 0) or np.any(s_idx >= shape):
        return {"volume_m3": None, "open": True, "voxel_m": h, "area_by_label": None}
    lab, _ = ndimage.label(~solid)
    if solid[tuple(s_idx)]:  # seed right against a surface: use the best air pocket next to it
        win = tuple(slice(max(0, s_idx[k] - 4), s_idx[k] + 5) for k in range(3))
        ids = [i for i in np.unique(lab[win]) if i]
        if not ids:
            return {"volume_m3": None, "open": True, "voxel_m": h, "area_by_label": None}
        sizes = {i: int((lab == i).sum()) for i in ids}
        closed_ids = [i for i in ids if not _touches_border(lab == i)]
        pick = max(closed_ids or ids, key=sizes.get)
    else:
        pick = lab[tuple(s_idx)]
    region = lab == pick
    leaks = _touches_border(region)
    # triangles facing this air: a step of 2.5 cells off either side of the triangle lands in the region
    # (the far face of a wall thicker than that does not count)
    nrm = np.cross(e1, e2)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    cen = p.mean(1)
    facing = np.zeros(len(t), bool)
    for sgn in (1.0, -1.0):
        c = np.clip(np.floor((cen + sgn * 2.5 * h * nrm - lo) / h).astype(int), 0, shape - 1)
        facing |= region[c[:, 0], c[:, 1], c[:, 2]]
    areas = scene.areas()
    by_label = np.bincount(scene.label_index[facing], weights=areas[facing], minlength=len(scene.labels))
    # the filled region stops about 1.5 cells short of each surface; add that shell back
    V = float(region.sum()) * h**3 + 1.5 * h * float(by_label.sum())
    return {"volume_m3": None if leaks else V, "open": leaks, "voxel_m": h, "area_by_label": by_label}


def _touches_border(r: np.ndarray) -> bool:
    return bool(r[0].any() or r[-1].any() or r[:, 0].any() or r[:, -1].any() or r[:, :, 0].any() or r[:, :, -1].any())


def room(scene: AcousticScene, air: bool = True, listener: str | None = None) -> dict:
    """Volume, surface, mean absorption and Sabine / Eyring RT60 per band.

    With listeners in the scene, the room is the air around the listener (``air_volume``), so walls with
    thickness and props are handled; otherwise the scene must be one closed shell."""
    mats, _ = scene.resolve()
    if scene.listeners or listener:
        ep = scene.endpoint(listener) if listener else scene.listeners[0]
        av = air_volume(scene, ep.position)
        closed = not av["open"]
        V = av["volume_m3"] or 0.0
        area = av["area_by_label"] if av["area_by_label"] is not None else scene.area_by_label()
        method = f"air around {ep.name} ({av['voxel_m']:.3f} m voxels)"
    else:
        area = scene.area_by_label()
        V = scene.volume()
        closed = scene.open_edges() == 0
        method = "closed shell"
    S = float(area.sum())
    out = {"closed": closed, "volume_m3": V, "surface_m2": S, "bands_hz": list(BANDS_HZ), "method": method}
    if not closed or V <= 0 or S <= 0:
        out.update(sabine_s=None, eyring_s=None, mean_absorption=None, critical_distance_m=None,
                   note="the scene is not closed, so statistical reverb times do not apply (an exterior "
                        "or open set); use the Steam Audio bake")
        return out
    alpha = np.array([m.absorption for m in mats]).reshape(-1, 3) if mats else np.zeros((0, 3))
    A = (area[:, None] * alpha).sum(0)  # absorption area per band, m^2 sabins
    abar = np.clip(A / S, 0.0, 0.999999)
    m4V = 4.0 * np.array(AIR_M) * V if air else np.zeros(3)
    k = 24.0 * math.log(10.0) / SPEED_OF_SOUND  # 0.161
    with np.errstate(divide="ignore"):
        sab = k * V / (A + m4V)
        eyr = k * V / (-S * np.log1p(-abar) + m4V)
    sab = np.where(np.isfinite(sab), sab, np.inf)
    eyr = np.where(np.isfinite(eyr), eyr, np.inf)
    t_mid = float(eyr[1])
    out.update(sabine_s=[float(x) for x in sab], eyring_s=[float(x) for x in eyr],
               mean_absorption=[float(x) for x in abar],
               mean_free_path_m=4.0 * V / S,
               critical_distance_m=(0.057 * math.sqrt(V / t_mid)) if math.isfinite(t_mid) and t_mid > 0 else None)
    return out


def suggested_duration(scene: AcousticScene, cap: float = 8.0, floor: float = 0.5) -> float:
    """How long an IR to bake: 1.2 x the longest Eyring RT60 (open scenes get 2 s), within [floor, cap]."""
    r = room(scene)
    if not r["eyring_s"]:
        return min(cap, 2.0)
    t = max(x for x in r["eyring_s"] if math.isfinite(x)) if any(math.isfinite(x) for x in r["eyring_s"]) else cap
    return float(min(cap, max(floor, 1.2 * t)))
