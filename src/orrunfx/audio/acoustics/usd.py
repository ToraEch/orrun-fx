# SPDX-License-Identifier: GPL-3.0-or-later
"""Read an acoustic scene from USD (needs ``usd-core``).

Each Mesh prim becomes triangles. Its label is, in order: the ``orrun:acoustic`` attribute, the
``orrun:preset`` of the material bound with the ``physics`` purpose (the sim-ready export, see
docs/SIM_READY_MODELING.md), a Blender custom property exported as ``userProperties:orrun_acoustic`` or
``userProperties:orrun_preset``, the name of the bound render material, then the prim name.
Cameras become listeners; prims with ``orrun:soundSource`` (or ``userProperties:orrun_sound_source``) set
become sources. Y-up stages are turned Z-up and ``metersPerUnit`` is applied.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import AcousticScene, Endpoint, SceneError


def _attr(prim, *names):
    for n in names:
        a = prim.GetAttribute(n)
        if a and a.HasAuthoredValue():
            v = a.Get()
            if v not in (None, ""):
                return v
    return None


def load_usd(path: str | Path) -> AcousticScene:
    try:
        from pxr import Usd, UsdGeom, UsdShade
    except ImportError as e:  # pragma: no cover - usd-core is a dev dependency
        raise SceneError("reading USD needs usd-core (pip install usd-core)") from e
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise SceneError(f"cannot open {path}")
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    y_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y

    def fix(p):
        p = np.asarray(p, float) * mpu
        return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) if y_up else p

    def fix_dir(d):
        d = np.asarray(d, float)
        return np.array([d[0], -d[2], d[1]]) if y_up else d

    cache = UsdGeom.XformCache()
    scene = AcousticScene.empty()
    tc = Usd.TimeCode.Default()
    for prim in stage.Traverse():
        if not prim.IsActive() or (prim.IsA(UsdGeom.Imageable) and UsdGeom.Imageable(prim).ComputeVisibility(tc) == "invisible"):
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim), float) if prim.IsA(UsdGeom.Xformable) else np.eye(4)
        # USD matrices are row-vector: p_world = p_local @ M
        if prim.IsA(UsdGeom.Camera) or _attr(prim, "orrun:listener", "userProperties:orrun_listener"):
            _endpoint(scene.listeners, prim, m, fix, fix_dir)
        if _attr(prim, "orrun:soundSource", "userProperties:orrun_sound_source"):
            _endpoint(scene.sources, prim, m, fix, fix_dir)
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or idx is None:
            continue
        pts = np.asarray(pts, float)
        world = pts @ m[:3, :3] + m[3, :3]
        tris = _fan(np.asarray(counts, int), np.asarray(idx, int))
        if not len(tris):
            continue
        scene.add_mesh(fix(world), tris, _label(prim, UsdShade))
    scene.meta = {"source": str(path), "meters_per_unit": mpu, "y_up": y_up}
    return scene


def _endpoint(out, prim, m, fix, fix_dir):
    pos = fix(m[3, :3])
    ahead = fix_dir(-m[2, :3])
    up = fix_dir(m[1, :3])
    out.append(Endpoint(prim.GetName(), tuple(pos), tuple(ahead), tuple(up)))


def _fan(counts: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = []
    start = 0
    for c in counts:
        f = idx[start:start + c]
        start += c
        for k in range(1, c - 1):
            out.append((f[0], f[k], f[k + 1]))
    return np.asarray(out, np.int64).reshape(-1, 3)


def _label(prim, UsdShade) -> str:
    v = _attr(prim, "orrun:acoustic")
    if v:
        return str(v)
    api = UsdShade.MaterialBindingAPI(prim)
    phys, _ = api.ComputeBoundMaterial("physics")
    if phys:
        v = _attr(phys.GetPrim(), "orrun:acoustic", "orrun:preset")
        if v:
            return str(v)
    v = _attr(prim, "userProperties:orrun_acoustic", "userProperties:orrun_preset")
    if v:
        return str(v)
    full, _ = api.ComputeBoundMaterial()
    if full:
        return full.GetPrim().GetName()
    if phys:
        return phys.GetPrim().GetName()
    return prim.GetName()
