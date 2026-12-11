# SPDX-License-Identifier: GPL-3.0-or-later
"""Tetrahedral meshes of solids for modal analysis.

Cells of a regular grid are split into six tetrahedra along their main diagonal
(Kuhn's split). Every cell uses the same diagonal, so neighbouring cells share
faces exactly and the mesh is conforming. Boxes are meshed exactly; closed
triangle meshes are voxelised (cells whose centre is inside).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np

# corner c of a unit cell has offset ((c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1)
_KUHN = []
for perm in permutations(range(3)):
    path, c = [0], 0
    for axis in perm:
        c |= 1 << axis
        path.append(c)
    _KUHN.append(path)
_KUHN = np.array(_KUHN, dtype=np.int64)  # (6, 4)
_OFFS = np.array([[(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)], dtype=np.int64)


@dataclass
class TetMesh:
    vertices: np.ndarray  # (n, 3) float64, metres
    tets: np.ndarray  # (m, 4) int32, positive volume
    surface: np.ndarray  # (k, 3) int32 boundary triangles, outward winding

    @property
    def volumes(self) -> np.ndarray:
        v = self.vertices[self.tets]
        return np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v[:, 3] - v[:, 0]) / 6.0

    @property
    def volume(self) -> float:
        return float(self.volumes.sum())

    def surface_vertices(self) -> np.ndarray:
        return np.unique(self.surface)

    def vertex_normals(self) -> np.ndarray:
        """Area-weighted outward normals times area (m^2) for every vertex; zero inside."""
        v = self.vertices[self.surface]
        an = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) / 2.0  # area * normal
        out = np.zeros_like(self.vertices)
        for k in range(3):
            np.add.at(out, self.surface[:, k], an / 3.0)
        return out


def _from_cells(cells: np.ndarray, origin: np.ndarray, h: np.ndarray) -> TetMesh:
    """Mesh of the given occupied cells (integer (i, j, k) rows)."""
    if len(cells) == 0:
        raise ValueError("no cells to mesh: the solid is thinner than the mesh resolution")
    corners = cells[:, None, :] + _OFFS[None, :, :]  # (c, 8, 3)
    keys, inv = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 8)
    tets = inv[:, _KUHN].reshape(-1, 4)
    verts = origin + keys * h
    mesh = TetMesh(verts.astype(np.float64), tets.astype(np.int32), np.zeros((0, 3), np.int32))
    neg = mesh.volumes < 0
    mesh.tets[neg] = mesh.tets[neg][:, [0, 2, 1, 3]]
    mesh.surface = _boundary(mesh.tets, mesh.vertices)
    return mesh


def _boundary(tets: np.ndarray, verts: np.ndarray) -> np.ndarray:
    # faces opposite each vertex, wound outward for a positive tet
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]])
    key = np.sort(faces, axis=1)
    _, idx, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    return faces[idx[counts == 1]].astype(np.int32)


def _cells_for(size: np.ndarray, resolution: float) -> np.ndarray:
    return np.maximum(1, np.round(size / resolution).astype(np.int64))


def box(half_extents, resolution: float | None = None, cells: int | tuple | None = None, min_cells: int = 2) -> TetMesh:
    """A box centred on the origin. Give ``resolution`` (cell size in metres) or ``cells`` per axis.

    Each axis gets at least ``min_cells`` cells (two by default, so thin boxes can
    bend with linear elements; quadratic elements bend with one).
    """
    size = 2.0 * np.asarray(half_extents, dtype=np.float64)
    if np.any(size <= 0):
        raise ValueError("box half extents must be positive")
    if cells is not None:
        n = np.broadcast_to(np.asarray(cells, dtype=np.int64), (3,)).copy()
    else:
        n = _cells_for(size, resolution or float(size.min()) / 3.0)
    n = np.maximum(n, max(1, int(min_cells)))
    grid = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    return _from_cells(grid, -size / 2.0, size / n)


def voxelize(vertices, faces, resolution: float) -> TetMesh:
    """Fill a closed, outward-wound triangle mesh with tets, ``resolution`` metres per cell.

    A cell is kept when its centre is inside (crossing parity along +x).
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3 or len(F) == 0:
        raise ValueError("voxelize needs (n, 3) vertices and (m, 3) triangle faces")
    if not np.all(np.isfinite(V)):
        raise ValueError("mesh vertices must be finite")
    lo, hi = V.min(0), V.max(0)
    n = _cells_for(hi - lo, resolution)
    h = (hi - lo) / n
    if np.any(h <= 0):
        raise ValueError("mesh is flat; it has no volume to fill")
    tri = V[F]  # (m, 3, 3)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    occupied = []
    ys = lo[1] + (np.arange(n[1]) + 0.5) * h[1]
    zs = lo[2] + (np.arange(n[2]) + 0.5) * h[2]
    xs = lo[0] + (np.arange(n[0]) + 0.5) * h[0]
    # barycentric test of each (y, z) ray against triangles projected on the yz plane
    det = (b[:, 1] - a[:, 1]) * (c[:, 2] - a[:, 2]) - (c[:, 1] - a[:, 1]) * (b[:, 2] - a[:, 2])
    ok = np.abs(det) > 1e-300
    a, b, c, det = a[ok], b[ok], c[ok], det[ok]
    for j, y in enumerate(ys):
        for k, z in enumerate(zs):
            # tiny offset keeps rays off shared edges of the grid-aligned meshes we often get
            py, pz = y + 1.234e-7 * h[1], z + 2.345e-7 * h[2]
            u = ((py - a[:, 1]) * (c[:, 2] - a[:, 2]) - (c[:, 1] - a[:, 1]) * (pz - a[:, 2])) / det
            v = ((b[:, 1] - a[:, 1]) * (pz - a[:, 2]) - (py - a[:, 1]) * (b[:, 2] - a[:, 2])) / det
            hit = (u >= 0) & (v >= 0) & (u + v <= 1)
            if not hit.any():
                continue
            xh = np.sort(a[hit, 0] + u[hit] * (b[hit, 0] - a[hit, 0]) + v[hit] * (c[hit, 0] - a[hit, 0]))
            inside = (np.searchsorted(xh, xs) % 2) == 1
            ii = np.nonzero(inside)[0]
            occupied.append(np.stack([ii, np.full_like(ii, j), np.full_like(ii, k)], 1))
    cells = np.concatenate(occupied) if occupied else np.zeros((0, 3), np.int64)
    return _from_cells(cells, lo, h)
