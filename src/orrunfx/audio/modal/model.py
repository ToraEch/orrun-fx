# SPDX-License-Identifier: GPL-3.0-or-later
"""Vibration modes of a solid: the generalised eigenproblem ``K phi = w^2 M phi``.

It is solved by shift-invert Lanczos (ARPACK through SciPy, sparse LU) just
below zero so the lowest modes come first. The six rigid-body modes (w ~ 0) are
dropped. Mode shapes are mass-normalised (``phi^T M phi = 1``), so a unit impulse
``J`` at vertex ``v`` gives mode ``i`` the velocity ``phi_i[v] . J``.

Only surface vertices are kept: impacts land on the surface and radiation
comes from it.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from . import fem
from .materials import AcousticMaterial
from .tetmesh import TetMesh

AUDIBLE_MIN_HZ = 20.0
SAMPLE_RATE = 48_000


@dataclass
class ModalModel:
    material: AcousticMaterial
    frequencies: np.ndarray  # (k,) Hz, ascending, undamped
    damping: np.ndarray  # (k,) damping ratio xi
    shapes: np.ndarray  # (s, k, 3) mass-normalised mode shapes at surface vertices, 1/sqrt(kg)
    surface_points: np.ndarray  # (s, 3) rest positions in the body frame, m
    surface_normals: np.ndarray  # (s, 3) outward normal * area per vertex, m^2
    mass: float  # kg
    centroid: np.ndarray = field(default_factory=lambda: np.zeros(3))
    size: float = 0.0  # bounding diagonal, m
    thickness: float = 0.0  # m; above 0 for a thin shell (its surface is the mid-surface), 0 for a solid
    two_sided: bool = False  # a loose thin sheet: both faces meet the air and nearly cancel at low pitch
    _cache: dict = field(default_factory=dict, repr=False, compare=False)  # derived data, e.g. radiation weights

    @property
    def omega(self) -> np.ndarray:
        return 2.0 * np.pi * self.frequencies

    @property
    def count(self) -> int:
        return len(self.frequencies)

    def nearest_surface(self, points_body: np.ndarray) -> np.ndarray:
        """Index of the nearest surface vertex for each body-frame point."""
        p = np.atleast_2d(points_body)
        d = ((p[:, None, :] - self.surface_points[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)

    def save(self, path) -> None:
        m = self.material
        np.savez_compressed(
            path, frequencies=self.frequencies, damping=self.damping, shapes=self.shapes,
            surface_points=self.surface_points, surface_normals=self.surface_normals, mass=self.mass,
            centroid=self.centroid, size=self.size, thickness=self.thickness, two_sided=self.two_sided,
            material=np.array([m.name, m.youngs, m.poisson, m.density, m.alpha, m.beta, m.source, m.eta], dtype=object),
        )  # fmt: skip

    @classmethod
    def load(cls, path) -> "ModalModel":
        d = np.load(path, allow_pickle=True)
        n, E, nu, rho, a, b, src, eta = d["material"].tolist()
        mat = AcousticMaterial(n, float(E), float(nu), float(rho), float(a), float(b), src, float(eta))
        return cls(mat, d["frequencies"], d["damping"], d["shapes"], d["surface_points"], d["surface_normals"],
                   float(d["mass"]), d["centroid"], float(d["size"]),
                   float(d["thickness"]) if "thickness" in d else 0.0,
                   bool(d["two_sided"]) if "two_sided" in d else False)  # fmt: skip


def compute(mesh: TetMesh, material: AcousticMaterial, max_modes: int = 64, max_hz: float = SAMPLE_RATE / 2,
            device: str = "cpu", order: int = 2) -> ModalModel:  # fmt: skip
    """Modes of ``mesh`` made of ``material``: up to ``max_modes`` audible modes below ``max_hz``.

    Modes that ring out instantly (damping ratio >= 1) are dropped as well.
    """
    if max_modes < 1:
        raise ValueError("max_modes must be at least 1")
    mu, lam = material.lame()
    sysm = fem.assemble(mesh, mu, lam, material.density, order, device)
    K, Mm = sysm.K, sysm.M
    ndof = K.shape[0]
    k = min(max_modes + 6, ndof - 2)
    # shift just below zero: the six rigid modes sit at ~0, so the shift must not land on them
    scale = float(K.diagonal().mean() / max(Mm.diagonal().mean(), 1e-300))
    sigma = -1e-4 * scale
    vals, vecs = sla.eigsh(K.tocsc(), k=k, M=Mm.tocsc(), sigma=sigma, which="LM",
                             v0=np.random.default_rng(0).standard_normal(ndof))  # seeded: same modes every run
    order_ = np.argsort(vals)
    vals, vecs = vals[order_], vecs[:, order_]
    omega = np.sqrt(np.maximum(vals, 0.0))
    freq = omega / (2 * np.pi)
    xi = material.damping_ratio(np.maximum(omega, 1e-9))
    keep = (freq >= AUDIBLE_MIN_HZ) & (freq <= max_hz) & (xi < 1.0)
    keep[:6] = False  # rigid-body modes, whatever their numerical value
    idx = np.nonzero(keep)[0][:max_modes]
    phi = vecs[:, idx]  # M-orthonormal from eigsh
    surf = mesh.surface_vertices()  # corner nodes keep their mesh ids in both orders
    n = len(sysm.nodes)
    shapes = phi.reshape(n, 3, -1)[surf].transpose(0, 2, 1).copy()  # (s, k, 3)
    normals = mesh.vertex_normals()[surf]
    lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
    return ModalModel(material, freq[idx], xi[idx], shapes, mesh.vertices[surf].copy(), normals,
                      sysm.mass, (lo + hi) / 2, float(np.linalg.norm(hi - lo)))  # fmt: skip


# -- cache ---------------------------------------------------------------------


def cache_dir() -> Path:
    d = os.environ.get("ORRUNFX_MODAL_CACHE")
    return Path(d) if d else Path.home() / ".cache" / "orrunfx" / "modal"


def cache_key(mesh: TetMesh, material: AcousticMaterial, max_modes: int, max_hz: float, order: int = 2) -> str:
    h = hashlib.sha256()
    h.update(b"modal-v3")
    h.update(np.ascontiguousarray(mesh.vertices, np.float64).tobytes())
    h.update(np.ascontiguousarray(mesh.tets, np.int32).tobytes())
    h.update(repr((material, max_modes, float(max_hz), order)).encode())
    return h.hexdigest()[:24]


def compute_cached(mesh: TetMesh, material: AcousticMaterial, max_modes: int = 64, max_hz: float = SAMPLE_RATE / 2,
                   device: str = "cpu", directory: Path | None = None, order: int = 2) -> ModalModel:  # fmt: skip
    """``compute`` with an on-disk cache: the same mesh and material are solved once."""
    d = Path(directory) if directory else cache_dir()
    path = d / f"{cache_key(mesh, material, max_modes, max_hz, order)}.npz"
    if path.exists():
        try:
            return ModalModel.load(path)
        except Exception:  # noqa: BLE001  a damaged cache file is recomputed
            path.unlink(missing_ok=True)
    model = compute(mesh, material, max_modes, max_hz, device, order)
    d.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    model.save(tmp)
    os.replace(tmp, path)
    return model
