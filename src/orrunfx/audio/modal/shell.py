# SPDX-License-Identifier: GPL-3.0-or-later
"""Vibration modes of thin metal shells: hull panels, sheet, tubes, tanks.

A panel a few millimetres thick and metres across cannot be meshed with solid elements: it would
need millions of them. Here the surface itself is the mesh. Each triangle is a flat shell element:

* **bending** is the Discrete Kirchhoff Triangle (Batoz, Bathe and Ho 1980): the rotation of the
  normal varies quadratically over the triangle and is tied to the slope of ``w`` at the corners
  and along the edges, so there is no shear locking however thin the shell is;
* **stretching** is the constant-strain triangle;
* the **drilling** rotation (about the normal) is tied to the in-plane rotation of the element
  with a small penalty, so a free shell has exactly six rigid motions.

Curved shells are built from these flat facets: curvature couples bending to stretching through
the angles between neighbours, which is what makes a curved panel ring higher than a flat one.

Each node has six unknowns: three displacements and a small rotation vector, in world axes.
The result is the same :class:`~orrunfx.audio.modal.model.ModalModel` the solid solver makes, so
impacts, friction, contact damping and the synthesis kernel work on shells unchanged.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from .materials import AcousticMaterial
from .model import AUDIBLE_MIN_HZ, SAMPLE_RATE, ModalModel, cache_dir

DRILLING = 0.1  # penalty tying the drilling rotation to the element's in-plane rotation, times G t A
EDGE_SUPPORTS = ("free", "pinned", "clamped")


@dataclass
class ShellMesh:
    """A triangle mesh of a shell's mid-surface."""

    vertices: np.ndarray  # (n, 3) m
    faces: np.ndarray  # (m, 3) vertex ids, counter-clockwise seen from the side the normal points to

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64).reshape(-1, 3)
        if len(self.faces) == 0:
            raise ValueError("a shell needs at least one triangle")
        if not np.isfinite(self.vertices).all():
            raise ValueError("shell vertices must be finite")
        if self.faces.min() < 0 or self.faces.max() >= len(self.vertices):
            raise ValueError("a triangle names a vertex that does not exist")
        used = np.zeros(len(self.vertices), bool)
        used[self.faces] = True
        if not used.all():
            raise ValueError(f"{int((~used).sum())} vertices belong to no triangle; remove them")
        a = self.areas()
        if a.min() <= 1e-12 * max(a.max(), 1e-300):
            raise ValueError("the shell has a triangle with no area")

    def _cross(self) -> np.ndarray:
        p = self.vertices[self.faces]
        return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])

    def areas(self) -> np.ndarray:
        return 0.5 * np.linalg.norm(self._cross(), axis=1)

    def area(self) -> float:
        return float(self.areas().sum())

    def vertex_normals(self) -> np.ndarray:
        """(n, 3) unit normal times the area each vertex stands for."""
        out = np.zeros_like(self.vertices)
        np.add.at(out, self.faces.ravel(), np.repeat(self._cross() / 6.0, 3, axis=0))
        return out

    def boundary(self) -> np.ndarray:
        """Vertices on an open edge (an edge with one triangle), sorted."""
        e = np.sort(self.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        uniq, count = np.unique(e, axis=0, return_counts=True)
        return np.unique(uniq[count == 1])

    def edge_length(self) -> float:
        p = self.vertices[self.faces]
        return float(np.mean([np.linalg.norm(p[:, i] - p[:, (i + 1) % 3], axis=1).mean() for i in range(3)]))


def refine(mesh: ShellMesh, levels: int = 1) -> ShellMesh:
    """Split every triangle into four, ``levels`` times. The original vertices keep their numbers."""
    v, f = mesh.vertices, mesh.faces
    for _ in range(levels):
        e = np.sort(np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1).reshape(-1, 2), axis=1)
        uniq, inv = np.unique(e, axis=0, return_inverse=True)
        mid = len(v) + inv.reshape(-1, 3)  # per face: the new vertices on edges 01, 12, 20
        v = np.vstack([v, 0.5 * (v[uniq[:, 0]] + v[uniq[:, 1]])])
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        ab, bc, ca = mid[:, 0], mid[:, 1], mid[:, 2]
        f = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return ShellMesh(v, f)


def _grid_faces(nu: int, nv: int, wrap_u: bool = False) -> np.ndarray:
    """Triangles of an ``nu`` x ``nv`` cell grid with alternating diagonals (no directional bias)."""
    cols = nu if wrap_u else nu + 1
    faces = []
    for j in range(nv):
        for i in range(nu):
            a, b = j * cols + i, j * cols + (i + 1) % cols
            c, d = a + cols, b + cols
            faces += [(a, b, d), (a, d, c)] if (i + j) % 2 == 0 else [(a, b, c), (b, d, c)]
    return np.array(faces, dtype=np.int64)


def panel(width: float, height: float, nx: int = 16, ny: int | None = None, radius: float = 0.0) -> ShellMesh:
    """A rectangular panel in the x-y plane, centred, normal +z.

    ``radius`` > 0 bends it into a part of a cylinder of that radius (axis along y, bulging to +z),
    keeping the arc length ``width``: a curved hull plate.
    """
    if width <= 0 or height <= 0:
        raise ValueError("a panel needs a positive width and height")
    if nx < 1 or (ny is not None and ny < 1):
        raise ValueError("a panel needs at least one cell each way")
    if radius < 0 or (radius > 0 and width >= 2 * np.pi * radius):
        raise ValueError("radius must be 0 (flat) or large enough that the panel does not wrap right round")
    ny = ny or max(1, round(nx * height / width))
    x, y = np.meshgrid(np.linspace(-width / 2, width / 2, nx + 1), np.linspace(-height / 2, height / 2, ny + 1))
    x, y = x.ravel(), y.ravel()
    if radius > 0:
        a = x / radius
        v = np.stack([radius * np.sin(a), y, radius * (np.cos(a) - 1.0)], 1)
    else:
        v = np.stack([x, y, np.zeros_like(x)], 1)
    return ShellMesh(v, _grid_faces(nx, ny))


def tube(radius: float, length: float, n_around: int = 32, n_along: int | None = None) -> ShellMesh:
    """An open-ended cylinder along z, centred, normals outward: a pipe, a ring, a fuselage section."""
    if radius <= 0 or length <= 0:
        raise ValueError("a tube needs a positive radius and length")
    if n_around < 3 or (n_along is not None and n_along < 1):
        raise ValueError("a tube needs at least 3 cells around and 1 along")
    n_along = n_along or max(1, round(n_around * length / (2 * np.pi * radius)))
    t = np.arange(n_around) * (2 * np.pi / n_around)
    z = np.linspace(-length / 2, length / 2, n_along + 1)
    v = np.stack([np.tile(radius * np.cos(t), n_along + 1), np.tile(radius * np.sin(t), n_along + 1),
                  np.repeat(z, n_around)], 1)  # fmt: skip
    return ShellMesh(v, _grid_faces(n_around, n_along, wrap_u=True))


# ---------------------------------------------------------------------------------------------
# element matrices
# ---------------------------------------------------------------------------------------------


def _frames(mesh: ShellMesh):
    """Per triangle: rotation R (rows are the local x, y, z axes), local corner coordinates, area."""
    p = mesh.vertices[mesh.faces]
    e1 = p[:, 1] - p[:, 0]
    n = np.cross(e1, p[:, 2] - p[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    e1 = e1 / np.linalg.norm(e1, axis=1)[:, None]
    e3 = n / (2 * area)[:, None]
    e2 = np.cross(e3, e1)
    R = np.stack([e1, e2, e3], 1)  # (m, 3, 3)
    d = p - p[:, :1]
    xy = np.stack([np.einsum("mid,md->mi", d, e1), np.einsum("mid,md->mi", d, e2)], -1)  # (m, 3, 2)
    return R, xy, area


def _plane_stress(E: float, nu: float) -> np.ndarray:
    return E / (1.0 - nu * nu) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]])


_MID = ((1, 2), (2, 0), (0, 1))  # the corner pair each mid-side node sits between


def _dkt(xy: np.ndarray, area: np.ndarray, D: np.ndarray) -> np.ndarray:
    """(m, 9, 9) bending stiffness on (w, theta_x, theta_y) per corner, built from the DKT assumptions.

    The rotation of the normal ``beta`` (so that in-plane displacement is ``z * beta``) is quadratic,
    with nodes at the corners and mid-sides. Kirchhoff's ``beta = -grad w`` is imposed at the corners,
    and along each edge at its midpoint with ``w`` a cubic there; across the edge ``beta`` is linear.
    """
    m = len(xy)
    x, y = xy[..., 0], xy[..., 1]
    # T maps the 9 unknowns to beta at the 6 nodes: rows 0..5 beta_x, rows 6..11 beta_y
    T = np.zeros((m, 12, 9))
    for i in range(3):
        T[:, i, 3 * i + 2] = 1.0  # beta_x = theta_y
        T[:, 6 + i, 3 * i + 1] = -1.0  # beta_y = -theta_x
    for k, (i, j) in enumerate(_MID):
        dx, dy = x[:, j] - x[:, i], y[:, j] - y[:, i]
        ln = np.hypot(dx, dy)
        c, s = dx / ln, dy / ln  # tangent (c, s), normal (s, -c)
        # beta along the edge at its midpoint, from the cubic w: 1.5/l (w_i - w_j) - (beta_s,i + beta_s,j)/4
        bs = np.zeros((m, 9))
        bs[:, 3 * i] = 1.5 / ln
        bs[:, 3 * j] = -1.5 / ln
        bn = np.zeros((m, 9))
        for a in (i, j):
            bs[:, 3 * a + 2] += -0.25 * c  # beta_x part of beta_s
            bs[:, 3 * a + 1] += 0.25 * s  # beta_y = -theta_x
            bn[:, 3 * a + 2] += 0.5 * s
            bn[:, 3 * a + 1] += 0.5 * c
        T[:, 3 + k] = bs * c[:, None] + bn * s[:, None]
        T[:, 9 + k] = bs * s[:, None] - bn * c[:, None]
    # gradients of the area coordinates
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / (2 * area)[:, None]
    cc = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / (2 * area)[:, None]
    K = np.zeros((m, 9, 9))
    for L in ((0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)):  # exact for the quadratic integrand
        dNx, dNy = np.zeros((m, 6)), np.zeros((m, 6))
        for i in range(3):
            dNx[:, i] = (4 * L[i] - 1) * b[:, i]
            dNy[:, i] = (4 * L[i] - 1) * cc[:, i]
        for k, (i, j) in enumerate(_MID):
            dNx[:, 3 + k] = 4 * (L[i] * b[:, j] + L[j] * b[:, i])
            dNy[:, 3 + k] = 4 * (L[i] * cc[:, j] + L[j] * cc[:, i])
        B = np.zeros((m, 3, 9))
        B[:, 0] = np.einsum("mn,mnq->mq", dNx, T[:, :6])
        B[:, 1] = np.einsum("mn,mnq->mq", dNy, T[:, 6:])
        B[:, 2] = np.einsum("mn,mnq->mq", dNy, T[:, :6]) + np.einsum("mn,mnq->mq", dNx, T[:, 6:])
        K += (area / 3.0)[:, None, None] * np.einsum("mai,ab,mbj->mij", B, D, B)
    return K


def element_matrices(mesh: ShellMesh, material: AcousticMaterial, thickness: float):
    """(m, 18, 18) stiffness and mass per triangle in world axes; per corner (u, v, w, rx, ry, rz)."""
    E, nu, rho, t = material.youngs, material.poisson, material.density, float(thickness)
    R, xy, area = _frames(mesh)
    m = len(area)
    x, y = xy[..., 0], xy[..., 1]
    Dm = _plane_stress(E, nu)
    Kl = np.zeros((m, 18, 18))
    # bending on (w, rx, ry)
    bend = [6 * i + o for i in range(3) for o in (2, 3, 4)]
    Kl[:, np.ix_(bend, bend)[0], np.ix_(bend, bend)[1]] = _dkt(xy, area, Dm * t**3 / 12.0)
    # membrane on (u, v)
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / (2 * area)[:, None]
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / (2 * area)[:, None]
    Bm = np.zeros((m, 3, 18))
    rot = np.zeros((m, 18))  # the element's in-plane rotation, (dv/dx - du/dy) / 2
    for i in range(3):
        Bm[:, 0, 6 * i] = b[:, i]
        Bm[:, 1, 6 * i + 1] = c[:, i]
        Bm[:, 2, 6 * i] = c[:, i]
        Bm[:, 2, 6 * i + 1] = b[:, i]
        rot[:, 6 * i + 1] = 0.5 * b[:, i]
        rot[:, 6 * i] = -0.5 * c[:, i]
    Kl += (t * area)[:, None, None] * np.einsum("mai,ab,mbj->mij", Bm, Dm, Bm)
    # drilling: each corner's rotation about the normal follows the element's in-plane rotation
    G = E / (2.0 * (1.0 + nu))
    for i in range(3):
        r = -rot.copy()
        r[:, 6 * i + 5] += 1.0
        Kl += (DRILLING * G * t * area / 3.0)[:, None, None] * np.einsum("mi,mj->mij", r, r)
    # to world axes: every 3-vector block (displacements, rotations) turns with R
    Kg = np.einsum("mia,mpiqj,mjb->mpaqb", R, Kl.reshape(m, 6, 3, 6, 3), R).reshape(m, 18, 18)
    # mass: linear shape functions for the displacements, lumped rotary inertia (isotropic, so no turning)
    Mg = np.zeros((m, 18, 18))
    mt = rho * t * area / 12.0
    mr = rho * t**3 / 12.0 * area / 3.0
    for i in range(3):
        for j in range(3):
            for d in range(3):
                Mg[:, 6 * i + d, 6 * j + d] = mt * (2.0 if i == j else 1.0)
        for d in range(3, 6):
            Mg[:, 6 * i + d, 6 * i + d] = mr
    return Kg, Mg


def assemble(mesh: ShellMesh, material: AcousticMaterial, thickness: float):
    """Sparse stiffness and mass (6 unknowns per vertex: displacement, then rotation vector)."""
    if not thickness > 0:
        raise ValueError("thickness must be positive")
    Kg, Mg = element_matrices(mesh, material, thickness)
    dof = (6 * mesh.faces[:, :, None] + np.arange(6)[None, None, :]).reshape(len(mesh.faces), 18)
    rows = np.repeat(dof, 18, axis=1).ravel()
    cols = np.tile(dof, (1, 18)).ravel()
    n = 6 * len(mesh.vertices)
    K = sp.coo_matrix((Kg.ravel(), (rows, cols)), shape=(n, n)).tocsc()
    M = sp.coo_matrix((Mg.ravel(), (rows, cols)), shape=(n, n)).tocsc()
    return (K + K.T) * 0.5, (M + M.T) * 0.5


def _fixed_dofs(mesh: ShellMesh, edges: str, pinned, clamped) -> np.ndarray:
    if edges not in EDGE_SUPPORTS:
        raise ValueError(f"edges must be one of {EDGE_SUPPORTS}")
    n = len(mesh.vertices)
    pin = np.zeros(n, bool)
    clamp = np.zeros(n, bool)
    if edges != "free":
        (pin if edges == "pinned" else clamp)[mesh.boundary()] = True
    for ids, mask in ((pinned, pin), (clamped, clamp)):
        if ids is not None and len(ids):
            ids = np.asarray(ids, dtype=np.int64)
            if ids.min() < 0 or ids.max() >= n:
                raise ValueError("a support names a vertex that does not exist")
            mask[ids] = True
    fixed = np.zeros((n, 6), bool)
    fixed[pin | clamp, :3] = True
    fixed[clamp, 3:] = True
    return fixed.ravel()


def _solve(Kf, Mf, sigma: float, k: int, above: bool = False):
    """The ``k`` modes whose squared angular frequency is nearest ``sigma`` (or the first ``k`` above it), ascending."""
    n = Kf.shape[0]
    k = min(k, n - 2)
    if k < 1:  # too few unknowns for the sparse solver
        vals, vecs = np.linalg.eigh(np.linalg.solve(Mf.toarray(), Kf.toarray()))
        vals, vecs = vals.real, vecs.real
        vecs = vecs / np.sqrt(np.einsum("ik,ik->k", vecs, Mf @ vecs))
    else:
        # shift-invert turns w^2 into 1 / (w^2 - sigma): the largest of those are the modes just above sigma
        vals, vecs = sla.eigsh(Kf, k=k, M=Mf, sigma=sigma, which="LA" if above else "LM",
                               v0=np.random.default_rng(0).standard_normal(n))  # fmt: skip
    order = np.argsort(vals)
    return vals[order], vecs[:, order]


def point_impedance(material: AcousticMaterial, thickness: float) -> float:
    """Force per speed (N s/m) a large plate offers a push at one point: ``8 sqrt(D rho t)``.

    It does not depend on pitch. A hammer of mass ``m`` is stopped by the plate in about ``m / Z`` seconds,
    however hard its face is: a heavy thing hitting thin sheet makes a dull thump, a light one a bright ping.
    """
    D = material.youngs * thickness**3 / (12.0 * (1.0 - material.poisson**2))
    return float(8.0 * np.sqrt(D * material.density * thickness))


def modal_density(material: AcousticMaterial, thickness: float, area: float) -> float:
    """Bending modes per Hz of a flat plate (it does not depend on pitch): ``A sqrt(rho t / D) / 2``."""
    D = material.youngs * thickness**3 / (12.0 * (1.0 - material.poisson**2))
    return 0.5 * area * np.sqrt(material.density * thickness / D)


def mesh_limit_hz(mesh: ShellMesh, material: AcousticMaterial, thickness: float, edges_per_wave: float = 4.0) -> float:
    """The pitch above which bending waves are shorter than ``edges_per_wave`` triangle edges."""
    D = material.youngs * thickness**3 / (12.0 * (1.0 - material.poisson**2))
    k = 2 * np.pi / (edges_per_wave * mesh.edge_length())
    return float(k * k * np.sqrt(D / (material.density * thickness)) / (2 * np.pi))


def compute(mesh: ShellMesh, material: AcousticMaterial, thickness: float, max_modes: int = 64,
            max_hz: float = SAMPLE_RATE / 2, edges: str = "free", pinned=None, clamped=None,
            two_sided: bool | None = None, spread: bool = False) -> ModalModel:  # fmt: skip
    """Modes of a shell ``thickness`` thick: up to ``max_modes`` audible modes below ``max_hz``.

    ``edges`` supports the open edges: ``"free"`` (a loose sheet), ``"pinned"`` (held in place but free
    to tilt) or ``"clamped"`` (welded or riveted to a frame, like a hull panel). ``pinned`` and
    ``clamped`` add supports at chosen vertices, e.g. along stiffeners.

    ``two_sided`` says how the shell meets the air. A loose sheet radiates from both faces, which
    nearly cancel at low pitch; a panel in a wall or a closed tank radiates from one. By
    default a free shell with open edges is two-sided and anything supported or closed is one-sided.

    A large thin panel has thousands of audible modes, far more than ``max_modes``: the lowest few
    dozen cover only its lowest octave and it would sound like a dull thud. With ``spread`` the lowest
    half of the budget is kept exactly (they set the pitch) and the rest are sampled in bands up to
    the mesh's limit, each sampled mode standing for its neighbours with the energy they would carry.
    """
    if max_modes < 1:
        raise ValueError("max_modes must be at least 1")
    K, M = assemble(mesh, material, thickness)
    fixed = _fixed_dofs(mesh, edges, pinned, clamped)
    free = np.nonzero(~fixed)[0]
    if len(free) < 3:
        raise ValueError("every vertex is clamped: nothing can vibrate")
    supported = bool(fixed.any())
    Kf, Mf = K[free][:, free].tocsc(), M[free][:, free].tocsc()
    lo2, hi2 = (2 * np.pi * AUDIBLE_MIN_HZ) ** 2, (2 * np.pi * max_hz) ** 2
    # the lowest audible modes: the first ones above the hearing floor (rigid motions sit far below it)
    vals, vecs = _solve(Kf, Mf, lo2 * 0.999, max_modes + 2, above=True)
    keep = np.nonzero((vals >= lo2) & (vals <= hi2))[0][:max_modes]
    vals, vecs = vals[keep], vecs[:, keep]
    weight = np.ones(len(vals))
    top_hz = min(max_hz, mesh_limit_hz(mesh, material, thickness))
    if spread and len(vals) == max_modes and max_modes >= 16 and np.sqrt(vals[-1]) / (2 * np.pi) < 0.5 * top_hz:
        exact = max_modes // 2
        f_cut = 0.5 * (np.sqrt(vals[exact - 1]) + np.sqrt(vals[exact])) / (2 * np.pi)
        bands = min(6, (max_modes - exact) // 4)
        per_band = (max_modes - exact) // bands
        edges_hz = np.geomspace(f_cut, top_hz, bands + 1)
        density = modal_density(material, thickness, mesh.area())
        vals, vecs, weight = [vals[:exact]], [vecs[:, :exact]], [np.ones(exact)]
        for f1, f2 in zip(edges_hz[:-1], edges_hz[1:], strict=True):
            bv, bx = _solve(Kf, Mf, (2 * np.pi) ** 2 * f1 * f2, per_band + 2)
            inside = np.nonzero((bv > (2 * np.pi * f1) ** 2) & (bv <= (2 * np.pi * f2) ** 2))[0]
            if len(inside) > per_band:  # the ones nearest the band's centre
                inside = np.sort(inside[np.argsort(np.abs(bv[inside] - (2 * np.pi) ** 2 * f1 * f2))[:per_band]])
            if len(inside) == 0:
                continue
            stands_for = max(1.0, density * (f2 - f1) / len(inside))
            vals.append(bv[inside])
            vecs.append(bx[:, inside])
            # a mode's shape enters twice (how hard it is hit, how well it radiates): the fourth root
            # here gives the square root in pressure, i.e. the summed energy of the modes it stands for
            weight.append(np.full(len(inside), stands_for**0.25))
        vals, vecs, weight = np.concatenate(vals), np.concatenate(vecs, axis=1), np.concatenate(weight)
    omega = np.sqrt(np.maximum(vals, 0.0))
    xi = material.damping_ratio(np.maximum(omega, 1e-9))
    ok = xi < 1.0
    omega, xi, vecs, weight = omega[ok], xi[ok], vecs[:, ok], weight[ok]
    n = len(mesh.vertices)
    phi = np.zeros((6 * n, len(omega)))
    phi[free] = vecs * weight[None, :]
    shapes = phi.reshape(n, 6, -1)[:, :3].transpose(0, 2, 1).copy()  # (n, k, 3): displacements only
    lo, hi = mesh.vertices.min(0), mesh.vertices.max(0)
    if two_sided is None:
        two_sided = not supported and len(mesh.boundary()) > 0
    return ModalModel(material, omega / (2 * np.pi), xi, shapes, mesh.vertices.copy(), mesh.vertex_normals(),
                      material.density * thickness * mesh.area(), (lo + hi) / 2, float(np.linalg.norm(hi - lo)),
                      thickness=float(thickness), two_sided=bool(two_sided))  # fmt: skip


def cache_key(mesh: ShellMesh, material: AcousticMaterial, thickness: float, max_modes: int, max_hz: float,
              edges: str, pinned, clamped, two_sided, spread: bool = False) -> str:  # fmt: skip
    h = hashlib.sha256()
    h.update(b"shell-v1")
    h.update(mesh.vertices.tobytes())
    h.update(mesh.faces.tobytes())
    for ids in (pinned, clamped):
        h.update(np.asarray([] if ids is None else ids, dtype=np.int64).tobytes() + b"|")
    h.update(repr((material, float(thickness), max_modes, float(max_hz), edges, two_sided, spread, DRILLING)).encode())
    return h.hexdigest()[:24]


def compute_cached(mesh: ShellMesh, material: AcousticMaterial, thickness: float, max_modes: int = 64,
                   max_hz: float = SAMPLE_RATE / 2, edges: str = "free", pinned=None, clamped=None,
                   two_sided: bool | None = None, spread: bool = False,
                   directory: Path | None = None) -> ModalModel:  # fmt: skip
    """``compute`` with the on-disk mode cache: the same shell is solved once."""
    d = Path(directory) if directory else cache_dir()
    path = d / f"{cache_key(mesh, material, thickness, max_modes, max_hz, edges, pinned, clamped, two_sided, spread)}.npz"
    if path.exists():
        try:
            return ModalModel.load(path)
        except Exception:  # noqa: BLE001  a damaged cache file is recomputed
            path.unlink(missing_ok=True)
    model = compute(mesh, material, thickness, max_modes, max_hz, edges, pinned, clamped, two_sided, spread)
    d.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return model


__all__ = ["ShellMesh", "assemble", "compute", "compute_cached", "element_matrices", "mesh_limit_hz", "modal_density", "point_impedance",
           "panel", "refine", "tube"]  # fmt: skip
