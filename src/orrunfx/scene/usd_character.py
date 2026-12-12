# SPDX-License-Identifier: GPL-3.0-or-later
"""Read InsideOut character packages (and shots that animate them) as collision bodies for cloth.

The package format is InsideOut's ``docs/USD_PACKAGE.md``: plain-text USD, Z up, metres, a ``SkelRoot``
``/<Name>`` with a UsdSkel skeleton, the collision mesh at ``/<Name>/Geo/<Body>_Proxy`` (purpose
"proxy", ``insideout:collider = true``, inheriting the body so it skins with it), and measurements in
``insideout:measure:*`` on the root. A shot sublayers or references the package and binds a
``SkelAnimation``; then the proxy is posed with UsdSkel at every time code.

Needs Pixar's USD library (``pip install usd-core``, the ``usd`` extra).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MEASURE = "insideout:measure:"


class USDError(ValueError):
    """The file cannot be read as a character or collision body."""


@dataclass
class Body:
    """A collision body read from USD: triangles, and its points at each sampled time."""

    name: str  # the character (the default prim's name)
    prim: str  # the mesh it came from
    triangles: np.ndarray  # (T, 3) int
    times: np.ndarray  # (K,) seconds from the shot's start (0 for a still body)
    frames: np.ndarray  # (K, N, 3) world points in metres, Z up
    measurements: dict[str, float] = field(default_factory=dict)
    version: str = ""
    skinned: bool = False


def _pxr():
    try:
        from pxr import Usd, UsdGeom, UsdSkel
    except ImportError as e:  # pragma: no cover - depends on the install
        raise USDError("reading USD needs Pixar's USD library: pip install usd-core") from e
    return Usd, UsdGeom, UsdSkel


def triangulate(counts, indices) -> np.ndarray:
    """Fan-triangulate USD polygons (faceVertexCounts / faceVertexIndices)."""
    counts = np.asarray(counts, int)
    indices = np.asarray(indices, int)
    if counts.sum() != len(indices):
        raise USDError("faceVertexCounts do not add up to faceVertexIndices")
    if np.any(counts < 3):
        raise USDError("a face has fewer than three vertices")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris = [
        (indices[s], indices[s + k], indices[s + k + 1]) for s, c in zip(starts, counts, strict=True) for k in range(1, c - 1)
    ]
    return np.array(tris, int).reshape(-1, 3)


def find_collider(stage, prim: str = ""):
    """The mesh prim to collide with: ``prim`` if given, else the one marked ``insideout:collider``."""
    Usd, UsdGeom, _ = _pxr()
    if prim:
        p = stage.GetPrimAtPath(prim)
        if not p or not p.IsA(UsdGeom.Mesh):
            raise USDError(f"{prim!r} is not a mesh in this file")
        return p
    found = []
    for p in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        a = p.GetAttribute("insideout:collider")
        if p.IsA(UsdGeom.Mesh) and a and a.Get():
            found.append(p)
    if not found:
        raise USDError("no mesh marked insideout:collider; name the mesh with prim")
    if len(found) > 1:
        names = ", ".join(str(p.GetPath()) for p in found)
        raise USDError(f"several collider meshes ({names}); name one with prim")
    return found[0]


def read_body(path: str | Path, prim: str = "", start: float | None = None) -> Body:
    """Read the collision body from a character package or shot, posed at every authored time code."""
    Usd, UsdGeom, UsdSkel = _pxr()
    path = Path(path)
    if not path.is_file():
        raise USDError(f"no such USD file: {path}")
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise USDError(f"USD could not open {path}")
    up = UsdGeom.GetStageUpAxis(stage)
    if up != UsdGeom.Tokens.z:
        raise USDError(f"{path.name} is {up}-up; InsideOut packages are Z-up")
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    mesh_prim = find_collider(stage, prim)
    mesh = UsdGeom.Mesh(mesh_prim)
    tris = triangulate(mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get())

    root = stage.GetDefaultPrim() or mesh_prim.GetParent()
    measurements = {}
    for a in root.GetAttributes():
        if a.GetName().startswith(MEASURE) and a.Get() is not None:
            measurements[a.GetName()[len(MEASURE):]] = float(a.Get())
    va = root.GetAttribute("insideout:version")
    version = str(va.Get()) if va and va.Get() else ""

    # the skeleton that skins this mesh, if any
    target, skel_query, skel_prim = None, None, None
    skel_root = UsdSkel.Root.Find(mesh_prim)
    if skel_root:
        cache = UsdSkel.Cache()
        cache.Populate(skel_root, Usd.PrimDefaultPredicate)
        for binding in cache.ComputeSkelBindings(skel_root, Usd.PrimDefaultPredicate):
            for t in binding.GetSkinningTargets():
                if t.GetPrim() == mesh_prim:
                    target = t
                    skel_query = cache.GetSkelQuery(binding.GetSkeleton())
                    skel_prim = binding.GetSkeleton().GetPrim()

    fps = stage.GetTimeCodesPerSecond() or 24.0
    t0 = stage.GetStartTimeCode() if start is None else float(start)
    t1 = stage.GetEndTimeCode()
    anim = skel_query.GetAnimQuery() if skel_query is not None else None
    animated = (
        bool(anim and anim.JointTransformsMightBeTimeVarying())
        or mesh.GetPointsAttr().GetNumTimeSamples() > 1
        or _moved(mesh_prim, UsdGeom)  # a shot that carries the whole body (a root or parent transform)
    )
    codes = np.arange(t0, max(t1, t0) + 0.5) if animated and stage.HasAuthoredTimeCodeRange() else np.array([t0])
    xcache = UsdGeom.XformCache()
    frames = []
    for code in codes:
        tc = Usd.TimeCode(float(code))
        pts = mesh.GetPointsAttr().Get(tc)
        if pts is None:
            raise USDError(f"{mesh_prim.GetPath()} has no points")
        if target is not None:
            xf = skel_query.ComputeSkinningTransforms(tc)
            if not target.ComputeSkinnedPoints(xf, pts, tc):
                raise USDError(f"UsdSkel could not skin {mesh_prim.GetPath()} at time {code}")
            space = skel_prim  # skinned points are in the skeleton's space
        else:
            space = mesh_prim
        xcache.SetTime(tc)
        m = np.array(xcache.GetLocalToWorldTransform(space), float)  # row vectors: p @ m
        p = np.asarray(pts, float)
        frames.append((p @ m[:3, :3] + m[3, :3]) * mpu)
    return Body(
        name=root.GetName(), prim=str(mesh_prim.GetPath()), triangles=tris,
        times=(codes - t0) / fps, frames=np.stack(frames), measurements=measurements, version=version,
        skinned=target is not None,
    )  # fmt: skip


def _moved(prim, UsdGeom) -> bool:
    """Whether a transform on the prim or any of its parents changes over time."""
    p = prim
    while p and not p.IsPseudoRoot():
        x = UsdGeom.Xformable(p)
        if x and x.TransformMightBeTimeVarying():
            return True
        p = p.GetParent()
    return False


def newest_package(char_dir: str | Path) -> Path:
    """The root layer of the newest version in an InsideOut character folder (it holds versions.json)."""
    import json

    char_dir = Path(char_dir)
    vf = char_dir / "versions.json"
    if not vf.is_file():
        raise USDError(f"{char_dir} has no versions.json; is it an InsideOut character folder?")
    versions = json.loads(vf.read_text(encoding="utf-8")).get("versions", [])
    if not versions:
        raise USDError(f"{vf} lists no versions")
    v = max(versions, key=lambda e: e.get("number", 0))
    name = v.get("version") or v.get("name")
    folder = char_dir / name
    roots = [p for p in folder.glob("*.usda") if p.stem not in ("geo", "rig", "looks", "groom")]
    if len(roots) != 1:
        raise USDError(f"{folder} has no single root layer")
    return roots[0]
