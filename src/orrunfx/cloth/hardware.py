# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware shapes: boxes, buckle frames a strap passes through, and modeled meshes.

A frame is a rectangular ring in its local xy plane with its opening along local z, ``bar`` wide;
with two slots a centre bar runs along x between them (a slide). The ZOZO backend meshes it as one
solid (``cloth_zozo.frame_mesh``); VBD builds it from its bars as boxes on one rigid body.

A mesh piece is read from an OBJ or USD file, or given inline, and must be a closed surface: every
edge shared by exactly two triangles that run opposite ways along it. Its winding is turned outward if
it was authored inside out. The ZOZO backend fills it with tetrahedra (fTetWild); VBD collides with the
surface as a solid mesh.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..scene.scene import Hardware

SHAPES = ("box", "frame", "mesh")
MESH_SUFFIXES = (".obj", ".usd", ".usda", ".usdc", ".usdz")


def _read_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                verts.append([float(c) for c in parts[1:4]])
            elif parts[0] == "f":
                idx = []
                for tok in parts[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)  # OBJ counts from 1; negative counts back
                faces.extend([idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1))  # fan
    return np.array(verts, float).reshape(-1, 3), np.array(faces, np.int64).reshape(-1, 3)


def _read_usd(path: str, prim: str) -> tuple[np.ndarray, np.ndarray]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(path)
    if stage is None:
        raise ValueError(f"cannot open {path}")
    if prim:
        p = stage.GetPrimAtPath(prim)
        if not p.IsValid() or not p.IsA(UsdGeom.Mesh):
            raise ValueError(f"{path} has no mesh at {prim}")
    else:
        p = next((q for q in stage.Traverse() if q.IsA(UsdGeom.Mesh)), None)
        if p is None:
            raise ValueError(f"{path} holds no mesh")
    mesh = UsdGeom.Mesh(p)
    t = Usd.TimeCode.Default()
    pts = np.array(mesh.GetPointsAttr().Get(t), float).reshape(-1, 3)
    counts = list(mesh.GetFaceVertexCountsAttr().Get(t))
    index = list(mesh.GetFaceVertexIndicesAttr().Get(t))
    m = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(t), float)  # row vectors: p @ m
    pts = pts @ m[:3, :3] + m[3, :3]
    pts *= UsdGeom.GetStageMetersPerUnit(stage)
    faces, k = [], 0
    for c in counts:
        faces.extend([index[k], index[k + j], index[k + j + 1]] for j in range(1, c - 1))
        k += c
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        faces = [[a, c, b] for a, b, c in faces]
    return pts, np.array(faces, np.int64).reshape(-1, 3)


def _check_source(source: str) -> str:
    ext = os.path.splitext(source)[1].lower()
    if ext not in MESH_SUFFIXES:
        raise ValueError(f"{source}: read OBJ or USD files ({', '.join(MESH_SUFFIXES)})")
    if not os.path.isfile(source):
        raise ValueError(f"{source}: no such file")
    return ext


def read_mesh(source: str, prim: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a mesh file (OBJ or USD); polygons are split into fans."""
    ext = _check_source(source)
    return _read_obj(source) if ext == ".obj" else _read_usd(source, prim)


def closed_surface(verts, tris, name: str = "mesh") -> tuple[np.ndarray, np.ndarray]:
    """The surface with unused points dropped and its winding outward; ValueError unless it is closed.

    Points at the same place are merged first (files often split them along texture seams).
    """
    v = np.asarray(verts, float).reshape(-1, 3)
    f = np.asarray(tris, np.int64).reshape(-1, 3)
    if len(f) < 4 or len(v) < 4:
        raise ValueError(f"{name}: a closed surface needs at least 4 points and 4 triangles")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError(f"{name}: a triangle names a point that does not exist")
    if not np.isfinite(v).all():
        raise ValueError(f"{name}: points must be finite")
    tol = 1e-9 * max(float(np.ptp(v, axis=0).max()), 1e-12)
    _, first, weld = np.unique(np.round(v / tol), axis=0, return_index=True, return_inverse=True)
    f = weld.ravel()[f]
    v = v[first]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    if (area <= tol * tol).any():
        raise ValueError(f"{name}: {(area <= tol * tol).sum()} triangles have no area")
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    und, count = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    if (count != 2).any():
        open_edges, shared = int((count == 1).sum()), int((count > 2).sum())
        raise ValueError(
            f"{name}: the surface is not closed ({open_edges} open edges, {shared} edges shared by more than two "
            "triangles); fill the holes so the piece has a volume"
        )
    if len(np.unique(directed, axis=0)) != len(directed):
        raise ValueError(f"{name}: triangles are not wound consistently (flip the inverted ones)")
    used = np.unique(f)
    remap = np.full(len(v), -1)
    remap[used] = np.arange(len(used))
    v, f = v[used], remap[f]
    if _signed_volume(v, f) < 0:
        f = f[:, ::-1].copy()
    return v, f


def _signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


@lru_cache(maxsize=32)
def _file_surface(source: str, prim: str, mtime: float) -> tuple[np.ndarray, np.ndarray]:
    return read_mesh(source, prim)


def mesh_surface(h: Hardware) -> tuple[np.ndarray, np.ndarray]:
    """A mesh piece's closed outward surface (points in metres, in its own coordinates; triangles)."""
    if h.source:
        try:
            _check_source(h.source)
            v, f = _file_surface(os.path.abspath(h.source), h.prim, os.path.getmtime(h.source))
        except (OSError, ValueError) as e:
            raise ValueError(f"hardware {h.name!r}: {e}") from None
    elif h.points and h.triangles:
        v, f = np.array(h.points, float), np.array(h.triangles, np.int64)
    else:
        raise ValueError(f"hardware {h.name!r}: a mesh piece needs a source file, or points and triangles")
    v, f = closed_surface(v * float(h.scale), f, f"hardware {h.name!r}")
    if not np.ptp(v, axis=0).min() > 0:
        raise ValueError(f"hardware {h.name!r}: the mesh is flat")
    return v, f


def mesh_bounds(h: Hardware) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half extents of a mesh piece's bounding box, in its own coordinates."""
    v, _ = mesh_surface(h)
    lo, hi = v.min(axis=0), v.max(axis=0)
    return (lo + hi) / 2, (hi - lo) / 2


def check(h: Hardware) -> None:
    """Raise ValueError if a hardware piece's shape cannot be built."""
    if h.shape not in SHAPES:
        raise ValueError(f"hardware {h.name!r}: unknown shape {h.shape!r}; choose from {list(SHAPES)}")
    if h.scale <= 0:
        raise ValueError(f"hardware {h.name!r}: scale must be positive")
    if h.shape == "mesh":
        if h.prong:
            raise ValueError(f"hardware {h.name!r}: only a frame has a prong")
        mesh_surface(h)
    elif h.source or h.points or h.triangles:
        raise ValueError(f"hardware {h.name!r}: a source or points make a mesh piece; set shape 'mesh'")
    elif any(e <= 0 for e in h.half_extents):
        raise ValueError(f"hardware {h.name!r}: half extents must be positive")
    if h.shape == "frame":
        hx, hy, _ = h.half_extents
        if h.slots not in (1, 2):
            raise ValueError(f"hardware {h.name!r}: a buckle frame has one or two slots")
        bars_y = 2 if h.slots == 1 else 3
        if not (0 < h.bar < hx and bars_y * h.bar < 2 * hy):
            raise ValueError(f"hardware {h.name!r}: the frame's bars leave no opening")
        if h.prong and (h.slots != 1 or not 0 < h.prong < 2 * (hx - h.bar)):
            raise ValueError(f"hardware {h.name!r}: a prong goes across a one-slot frame and must leave room beside it")
    elif h.prong:
        raise ValueError(f"hardware {h.name!r}: only a frame has a prong")
    if h.keys and not h.fixed:
        raise ValueError(f"hardware {h.name!r}: keys move a fixed piece; free pieces move with the cloth")


def opening(h: Hardware) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Each slot of a frame as ((x min, x max), (y min, y max)) in the frame's local coordinates."""
    hx, hy, _ = h.half_extents
    xr = (-hx + h.bar, hx - h.bar)
    if h.slots == 1 and h.prong:
        yr = (-hy + h.bar, hy - h.bar)
        return [((xr[0], -h.prong / 2), yr), ((h.prong / 2, xr[1]), yr)]
    if h.slots == 1:
        return [(xr, (-hy + h.bar, hy - h.bar))]
    return [(xr, (-hy + h.bar, -h.bar / 2)), (xr, (h.bar / 2, hy - h.bar))]


def hardware_boxes(h: Hardware) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """The piece as boxes (centre, half extents) in its local coordinates (a mesh piece: its bounds)."""
    check(h)
    if h.shape == "mesh":
        c, he = mesh_bounds(h)
        return [(tuple(map(float, c)), tuple(map(float, he)))]
    hx, hy, hz = h.half_extents
    if h.shape == "box":
        return [((0.0, 0.0, 0.0), (hx, hy, hz))]
    b = h.bar
    boxes = [
        ((-hx + b / 2, 0.0, 0.0), (b / 2, hy, hz)),  # sides along y
        ((hx - b / 2, 0.0, 0.0), (b / 2, hy, hz)),
        ((0.0, -hy + b / 2, 0.0), (hx - b, b / 2, hz)),  # ends along x, between the sides
        ((0.0, hy - b / 2, 0.0), (hx - b, b / 2, hz)),
    ]
    if h.slots == 2:
        boxes.append(((0.0, 0.0, 0.0), (hx - b, b / 2, hz)))
    if h.prong:
        boxes.append(((0.0, 0.0, 0.0), (h.prong / 2, hy - b, hz)))  # the tongue, between the end bars
    return boxes


def volume(h: Hardware) -> float:
    """The piece's solid volume [m^3]."""
    if h.shape == "mesh":
        check(h)
        return _signed_volume(*mesh_surface(h))
    return float(sum(8.0 * he[0] * he[1] * he[2] for _, he in hardware_boxes(h)))


def _ftetwild():
    """fTetWild's mesher (the pytetwild package, MPL 2.0), without the pyvista its package init wants."""
    try:
        from pytetwild import PyfTetWildWrapper  # noqa: PLC0415 - works where pyvista is installed

        return PyfTetWildWrapper
    except ImportError:
        pass
    import glob
    import importlib.metadata
    import importlib.util

    try:
        dist = importlib.metadata.distribution("pytetwild")
    except importlib.metadata.PackageNotFoundError:
        raise ImportError(
            "mesh hardware on the ZOZO backend needs the pytetwild package: pip install -e \".[zozo]\""
        ) from None
    folder = os.path.dirname(str(dist.locate_file("pytetwild/__init__.py")))
    libs = [p for p in glob.glob(os.path.join(folder, "PyfTetWildWrapper*")) if not p.endswith(".pyi")]
    if not libs:
        raise ImportError(f"pytetwild at {folder} has no compiled mesher")
    spec = importlib.util.spec_from_file_location("PyfTetWildWrapper", libs[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TETS: dict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def fill_tets(verts, tris, edge: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points, outward surface triangles and tetrahedra filling a closed surface (fTetWild).

    ``edge`` is the target tetrahedron edge [m]; by default a sixteenth of the bounding box's diagonal.
    fTetWild keeps the surface within 1/2000 of that diagonal of the input. fTetWild does not mesh a piece
    the same way twice (even on one thread), and the sim follows its tetrahedra, so each result is kept in
    a cache folder (``ORRUNFX_TET_CACHE``, default ``~/.cache/orrunfx/tets``) under a hash of its input:
    the same piece then simulates the same way on every run.
    """
    v = np.ascontiguousarray(verts, np.float64)
    f = np.ascontiguousarray(tris, np.uint32)
    key = v.tobytes() + f.tobytes() + np.float64(edge or 0).tobytes()
    if key in _TETS:
        return _TETS[key]
    import hashlib

    folder = Path(os.environ.get("ORRUNFX_TET_CACHE") or Path.home() / ".cache" / "orrunfx" / "tets")
    stored = folder / f"{hashlib.sha256(b'tets-v1' + key).hexdigest()[:32]}.npz"
    if stored.is_file():
        try:
            with np.load(stored) as z:
                _TETS[key] = (z["points"], z["surface"], z["tets"])
            return _TETS[key]
        except (OSError, KeyError, ValueError):
            pass  # unreadable: mesh it again
    diag = float(np.linalg.norm(np.ptp(v, axis=0)))
    import tempfile

    w = _ftetwild()
    here = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="orrunfx-tets-") as scratch:
        os.chdir(scratch)  # fTetWild leaves a __tracked_surface.stl in the working folder
        try:
            pts, tets = w.tetrahedralize_mesh(
                v, f, True, False, 1.0 / 16, float(edge or 0.0), 5e-4, 10.0, False, 1, 80, 6, True, False, False,
                np.zeros((0, 3)), np.zeros((0, 4), np.int32), np.zeros(0),
            )  # fmt: skip
        finally:
            os.chdir(here)
    pts = np.asarray(pts, float)
    tets = np.asarray(tets, np.int64)
    if not len(tets):
        raise ValueError(f"fTetWild could not fill the mesh (bounding box diagonal {diag:.4f} m)")
    p = pts[tets]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    tets[vol < 0] = tets[vol < 0][:, [0, 2, 1, 3]]
    used = np.unique(tets)
    remap = np.full(len(pts), -1)
    remap[used] = np.arange(len(used))
    pts, tets = pts[used], remap[tets]
    # boundary: faces of one tetrahedron only, wound outward (opposite each tet's fourth corner)
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]])
    _, inv, count = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    surface = faces[count[inv.ravel()] == 1]
    _TETS[key] = (pts, surface, tets)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        part = stored.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(part, points=pts, surface=surface, tets=tets)
        os.replace(part, stored)  # whole or not at all, if two runs mesh the same piece at once
    except OSError:
        pass  # no cache folder: this run still has the tets it made
    return _TETS[key]
