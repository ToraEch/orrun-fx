# SPDX-License-Identifier: GPL-3.0-or-later
"""Linear-elastic FEM on tetrahedra: element stiffness in Warp, assembly in SciPy.

Two element orders:

* ``order=2`` (default): quadratic 10-node tets, 4-point quadrature, consistent
  mass. Bends well even with one or two elements through a thin plate, so
  plates, panels and shells ring at the right pitch.
* ``order=1``: linear 4-node tets with lumped mass. Cheap and fine for chunky
  solids; far too stiff for thin parts (a 4 mm plate rings 2x too high).

For shape-function gradients ``g_a``, the isotropic stiffness block between
nodes a and b at a quadrature point is
``lam * g_a[i] g_b[j] + mu * g_a[j] g_b[i] + mu * (g_a . g_b) delta_ij``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
import scipy.sparse as sp
import warp as wp

from .tetmesh import TetMesh

# Loops stay loops: unrolling the 10x10x3x3 quadratic-element loops makes a kernel that takes minutes to compile.
wp.set_module_options({"max_unroll": 1})

# edges of a tet in the order of P2 nodes 4..9
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_QA, _QB = 0.5854101966249685, 0.1381966011250105  # degree-2 rule, 4 points, weight 1/4 each


@dataclass
class FEMSystem:
    K: sp.csr_matrix  # (3N, 3N) N/m
    M: sp.csr_matrix  # (3N, 3N) kg
    nodes: np.ndarray  # (N, 3) positions: the mesh vertices first, then edge midpoints
    elements: np.ndarray  # (m, 4 or 10) node ids
    volumes: np.ndarray  # (m,)
    order: int

    @property
    def mass(self) -> float:
        return float(self.M.sum() / 3.0)


@wp.func
def _bary_grads(x0: wp.vec3d, x1: wp.vec3d, x2: wp.vec3d, x3: wp.vec3d) -> wp.mat44d:
    """Rows 0..3: gradients of the barycentric coordinates (only the first 3 columns are used); [3,3] holds the volume."""
    dm = wp.matrix_from_cols(x1 - x0, x2 - x0, x3 - x0)
    dmi = wp.inverse(dm)
    g = wp.mat44d()
    for i in range(3):
        g[1, i] = dmi[0, i]
        g[2, i] = dmi[1, i]
        g[3, i] = dmi[2, i]
        g[0, i] = -(dmi[0, i] + dmi[1, i] + dmi[2, i])
    g[3, 3] = wp.determinant(dm) / wp.float64(6.0)
    return g


@wp.func
def _row(g: wp.mat44d, i: int) -> wp.vec3d:
    return wp.vec3d(g[i, 0], g[i, 1], g[i, 2])


@wp.func
def _add_block(ke: wp.array3d[wp.float64], t: int, a: int, b: int, ga: wp.vec3d, gb: wp.vec3d,
               mu: wp.float64, lam: wp.float64, s: wp.float64):  # fmt: skip
    d = wp.dot(ga, gb)
    for i in range(3):
        for j in range(3):
            k = lam * ga[i] * gb[j] + mu * ga[j] * gb[i]
            if i == j:
                k = k + mu * d
            ke[t, 3 * a + i, 3 * b + j] = ke[t, 3 * a + i, 3 * b + j] + s * k


@wp.kernel
def _stiffness_p1(x: wp.array[wp.vec3d], el: wp.array2d[wp.int32], mu: wp.float64, lam: wp.float64,
                  ke: wp.array3d[wp.float64], vol: wp.array[wp.float64]):  # fmt: skip
    t = wp.tid()
    g = _bary_grads(x[el[t, 0]], x[el[t, 1]], x[el[t, 2]], x[el[t, 3]])
    v = g[3, 3]
    g[3, 3] = wp.float64(0.0)
    vol[t] = v
    for a in range(4):
        for b in range(4):
            _add_block(ke, t, a, b, _row(g, a), _row(g, b), mu, lam, v)


@wp.func
def _p2_grad(n: int, g: wp.mat44d, l0: wp.float64, l1: wp.float64, l2: wp.float64, l3: wp.float64) -> wp.vec3d:
    lam = wp.vec4d(l0, l1, l2, l3)
    if n < 4:
        return (wp.float64(4.0) * lam[n] - wp.float64(1.0)) * _row(g, n)
    i = 0
    j = 1
    if n == 5:
        j = 2
    elif n == 6:
        j = 3
    elif n == 7:
        i = 1
        j = 2
    elif n == 8:
        i = 1
        j = 3
    elif n == 9:
        i = 2
        j = 3
    return wp.float64(4.0) * (lam[i] * _row(g, j) + lam[j] * _row(g, i))


@wp.kernel
def _stiffness_p2(x: wp.array[wp.vec3d], el: wp.array2d[wp.int32], mu: wp.float64, lam: wp.float64,
                  qa: wp.float64, qb: wp.float64, ke: wp.array3d[wp.float64], vol: wp.array[wp.float64]):  # fmt: skip
    t = wp.tid()
    g = _bary_grads(x[el[t, 0]], x[el[t, 1]], x[el[t, 2]], x[el[t, 3]])
    v = g[3, 3]
    g[3, 3] = wp.float64(0.0)
    vol[t] = v
    w = v * wp.float64(0.25)
    for q in range(4):
        l0, l1, l2, l3 = qb, qb, qb, qb
        if q == 0:
            l0 = qa
        elif q == 1:
            l1 = qa
        elif q == 2:
            l2 = qa
        else:
            l3 = qa
        for a in range(10):
            ga = _p2_grad(a, g, l0, l1, l2, l3)
            for b in range(10):
                _add_block(ke, t, a, b, ga, _p2_grad(b, g, l0, l1, l2, l3), mu, lam, w)


def _reference_mass_p2() -> np.ndarray:
    """Exact integral of N_a N_b over a tet, divided by its volume (10x10)."""
    # N as polynomials in barycentric coordinates: dict {exponent tuple: coefficient}
    def mono(e):
        return {tuple(e): 1.0}

    def mul(p, q):
        out = {}
        for ea, ca in p.items():
            for eb, cb in q.items():
                e = tuple(x + y for x, y in zip(ea, eb))
                out[e] = out.get(e, 0.0) + ca * cb
        return out

    lam = [mono([int(k == i) for k in range(4)]) for i in range(4)]
    N = [{**{e: 2 * c for e, c in mul(lam[i], lam[i]).items()}, **{tuple(int(k == i) for k in range(4)): -1.0}}
         for i in range(4)]  # fmt: skip
    N += [{e: 4 * c for e, c in mul(lam[i], lam[j]).items()} for i, j in EDGES]

    def integral(p):  # over a tet of volume 1: a!b!c!d! 3! / (a+b+c+d+3)!
        return sum(c * np.prod([factorial(k) for k in e]) * 6.0 / factorial(sum(e) + 3) for e, c in p.items())

    return np.array([[integral(mul(N[a], N[b])) for b in range(10)] for a in range(10)])


_MREF_P2 = _reference_mass_p2()


def _p2_nodes(mesh: TetMesh) -> tuple[np.ndarray, np.ndarray]:
    t = mesh.tets.astype(np.int64)
    e = np.concatenate([t[:, [i, j]] for i, j in EDGES])
    e.sort(axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    nv = len(mesh.vertices)
    edge_ids = nv + inv.reshape(6, -1).T  # (m, 6)
    nodes = np.concatenate([mesh.vertices, mesh.vertices[uniq].mean(1)])
    return nodes, np.concatenate([t, edge_ids], 1)


def _scatter(blocks: np.ndarray, elements: np.ndarray, ndof: int) -> sp.csr_matrix:
    npe = elements.shape[1] * 3
    dof = (3 * elements[:, :, None] + np.arange(3)[None, None, :]).reshape(-1, npe)
    rows = np.repeat(dof, npe, axis=1).ravel()
    cols = np.tile(dof, (1, npe)).ravel()
    return sp.coo_matrix((blocks.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsr()


def assemble(mesh: TetMesh, mu: float, lam: float, density: float, order: int = 2, device: str = "cpu") -> FEMSystem:
    """Global stiffness and mass for ``mesh``. Element stiffness runs as a Warp kernel on ``device``."""
    if order not in (1, 2):
        raise ValueError("element order must be 1 or 2")
    m = len(mesh.tets)
    if m == 0:
        raise ValueError("mesh has no tetrahedra")
    x = wp.array(mesh.vertices, dtype=wp.vec3d, device=device)
    el = wp.array(mesh.tets.astype(np.int32), dtype=wp.int32, device=device)
    vol = wp.zeros(m, dtype=wp.float64, device=device)
    if order == 1:
        ke = wp.zeros((m, 12, 12), dtype=wp.float64, device=device)
        wp.launch(_stiffness_p1, m, [x, el, wp.float64(mu), wp.float64(lam), ke, vol], device=device)
        nodes, elements = mesh.vertices, mesh.tets.astype(np.int64)
    else:
        ke = wp.zeros((m, 30, 30), dtype=wp.float64, device=device)
        wp.launch(_stiffness_p2, m, [x, el, wp.float64(mu), wp.float64(lam), wp.float64(_QA), wp.float64(_QB), ke, vol],
                  device=device)  # fmt: skip
        nodes, elements = _p2_nodes(mesh)
    v = vol.numpy()
    if np.any(v <= 0) or not np.all(np.isfinite(v)):
        raise ValueError("mesh has inverted or flat tetrahedra")
    ndof = 3 * len(nodes)
    K = _scatter(ke.numpy(), elements, ndof)
    if order == 1:
        node_mass = np.zeros(len(nodes))
        np.add.at(node_mass, elements.ravel(), np.repeat(density * v / 4.0, 4))
        M = sp.diags(np.repeat(node_mass, 3)).tocsr()
    else:
        me = density * v[:, None, None] * np.kron(_MREF_P2, np.eye(3))[None]
        M = _scatter(me, elements, ndof)
    return FEMSystem(K, M, nodes, elements, v, order)


__all__ = ["FEMSystem", "assemble", "EDGES"]
