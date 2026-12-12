# SPDX-License-Identifier: GPL-3.0-or-later
"""Field-riding skin: surfels bound to a sheet of skin particles, not to mesh triangles.

The skin is a sheet of P particles with no faces. Each particle has a rest
position on the target shape (MHR's rest surface, or any body), a rest normal
(the field gradient), an anchor that follows the skeleton (linear blend skinning
weights), and neighbours for the sheet's own springs. The fat and skin solver
(phase 3) moves the particles over the combined field of bones, muscles and fat;
this module only needs the particles' posed positions and normals.

Surfels bind to the K particles nearest them at rest, with Gaussian weights. To
pose them, the local deformation gradient of the sheet is fitted from those
neighbours (moving least squares, tangent plane only, normal from the field), and
then used exactly as the triangle binding uses a triangle's gradient: positions
follow the weighted centroid plus the gradient times the rest offset, and surfel
axes are stretched by the gradient and laid in the posed tangent plane. On a flat
patch any affine deformation is reproduced exactly; on a curved one, offsets along
the normal keep their length (skin stretches in its plane, not in thickness), so a
strong shear of a tightly curved patch is matched to a fraction of a millimetre.

``ride`` is a numpy reference for the sheet itself, enough for spikes and tests:
each particle is held at its rest depth in the field and pulled along the surface
toward its anchor. The Warp solver in ``splatchar.flesh`` is the real one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .splats import matrix_to_quat, quat_to_matrix
from .surfels import sample_surface, triangle_areas

K_NEIGHBOURS = 8
EDGE_NEIGHBOURS = 8  # phase 3's Jacobi XPBD wants 8 to 10


@dataclass
class SkinSheet:
    rest: np.ndarray  # (P, 3) metres, rest pose
    rest_normals: np.ndarray  # (P, 3) unit rest normals (field gradient)
    edges: np.ndarray  # (E, 2) neighbour pairs for the sheet's springs
    joint_indices: np.ndarray  # (P, k) anchor skinning
    joint_weights: np.ndarray  # (P, k)
    fat_depth: np.ndarray | None = None  # (P,) rest signed distance to the muscle/bone field
    pinned: np.ndarray | None = None  # (P,) bool, particles the solver must not move

    def __len__(self) -> int:
        return len(self.rest)


def _vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = points[tris]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = np.zeros_like(points, dtype=np.float64)
    for c in range(3):
        np.add.at(n, tris[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _blend_weights(ji: np.ndarray, jw: np.ndarray, tris: np.ndarray, ti, bary, k: int = 8):
    """Skin weights at surface samples: barycentric blend of the corner weights, top k kept."""
    idx = ji[tris[ti]].reshape(len(ti), -1)  # (n, 3k)
    w = (jw[tris[ti]] * bary[:, :, None]).reshape(len(ti), -1)
    out_i = np.zeros((len(ti), k), np.int64)
    out_w = np.zeros((len(ti), k))
    for r in range(len(ti)):  # small k: merge duplicate joints per row
        acc: dict[int, float] = {}
        for j, v in zip(idx[r], w[r], strict=True):
            if v > 0:
                acc[int(j)] = acc.get(int(j), 0.0) + float(v)
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:k]
        for c, (j, v) in enumerate(top):
            out_i[r, c], out_w[r, c] = j, v
    out_w /= np.maximum(out_w.sum(1, keepdims=True), 1e-12)
    return out_i, out_w


def knn_edges(rest: np.ndarray, normals: np.ndarray, k: int = EDGE_NEIGHBOURS, min_dot: float = 0.5) -> np.ndarray:
    """Unique neighbour pairs from rest-space nearest neighbours, never across sheets (fingers, lips)."""
    from scipy.spatial import cKDTree

    _, nb = cKDTree(rest).query(rest, k + 1)
    i = np.repeat(np.arange(len(rest)), k)
    j = nb[:, 1:].ravel()
    ok = np.einsum("ij,ij->i", normals[i], normals[j]) > min_dot
    e = np.sort(np.stack([i[ok], j[ok]], 1), 1)
    return np.unique(e, axis=0)


def seed_sheet(
    points: np.ndarray,
    tris: np.ndarray,
    spacing: float = 0.008,
    joint_indices: np.ndarray | None = None,
    joint_weights: np.ndarray | None = None,
    seed: int = 0,
    field=None,
    max_move: float = 0.02,
) -> SkinSheet:
    """Particles over a target surface at about ``spacing`` metres. The surface is used only here.

    With ``field`` (a posed body such as ``BodyField(ch).at_pose()``, anything with ``sdf``,
    ``gradient`` and ``project``), rest positions are moved onto the field's outer surface and
    take its normals, so parts authored on the field (implants, projected detail) sit at the
    skin. The mesh only says where skin exists; the field says where it is. Particles farther
    than ``max_move`` metres from the field (fingers merged by the blend, fit misses) stay on
    the mesh. Without ``field`` the rest is the mesh surface, offset from the field by the fit
    residual (2.4 mm RMS on the full body, about 6 mm at the back of the neck).
    """
    tris = np.asarray(tris, np.int64)
    n = int(round(triangle_areas(points, tris).sum() / (spacing * spacing)))
    ti, bary = sample_surface(points, tris, n, np.random.default_rng(seed))
    rest = np.einsum("nk,nki->ni", bary, np.asarray(points, np.float64)[tris[ti]])
    vn = _vertex_normals(np.asarray(points, np.float64), tris)
    nrm = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    if joint_indices is not None:
        ji, jw = _blend_weights(np.asarray(joint_indices), np.asarray(joint_weights, np.float64), tris, ti, bary)
    else:
        ji, jw = np.zeros((n, 1), np.int64), np.ones((n, 1))
    if field is not None:
        near = np.abs(field.sdf(rest)) < max_move
        if near.any():
            rest[near] = field.project(rest[near])
            g = field.gradient(rest[near])
            ok = np.einsum("ni,ni->n", g, nrm[near]) > 0  # keep the mesh normal where the field flips
            idx = np.flatnonzero(near)
            nrm[idx[ok]] = g[ok]
    return SkinSheet(rest, nrm, knn_edges(rest, nrm), ji, jw)


# ---------------------------------------------------------------- surfels on the sheet
@dataclass
class SheetSplats:
    """Surfels bound to sheet particles. Rest-space values, like ``SplatSet`` but with particle binding."""

    particles: np.ndarray  # (N, K) particle ids
    weights: np.ndarray  # (N, K) sum to 1
    rest_delta: np.ndarray  # (N, 3) rest position minus the weighted rest centroid
    rest_orientation: np.ndarray  # (N, 4) wxyz, world rest frame (z = rest normal)
    local_scale: np.ndarray  # (N, 3) metres, z = 0
    opacity: np.ndarray
    albedo: np.ndarray
    roughness: np.ndarray | None = None
    specular: np.ndarray | None = None
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    kernel: str = "surfel"
    normal: np.ndarray | None = None  # (N, 3) unit shading normal in the surfel's own frame; None = (0, 0, 1)

    def __len__(self) -> int:
        return len(self.particles)


def bind_to_sheet(
    sheet: SkinSheet,
    positions: np.ndarray,
    normals: np.ndarray,
    scales: np.ndarray,
    opacity: np.ndarray,
    albedo: np.ndarray,
    spin: np.ndarray | None = None,
    k: int = K_NEIGHBOURS,
    detail_normals: bool = True,
    **kw,
) -> SheetSplats:
    """Bind rest surfels (positions, normals, scales) to their k nearest same-side particles.

    The sheet is coarser than the surface the surfels were sampled on (6 mm particles
    against a face with 1 mm eyelid creases). With ``detail_normals`` each disc faces its
    input normal, so creases, lip lines and nostrils keep their shape and shading, and the
    sheet carries that tilt through every pose; without it every disc lies in the sheet's
    smoothed tangent plane (the go/no-go renders)."""
    from scipy.spatial import cKDTree

    pos = np.asarray(positions, np.float64)
    nrm = np.asarray(normals, np.float64)
    d, ids = cKDTree(sheet.rest).query(pos, k)
    h = np.maximum(d[:, -1:], 1e-9) * 0.8  # wide enough that every surfel sees several particles
    w = np.exp(-0.5 * (d / h) ** 2)
    same = np.einsum("nki,ni->nk", sheet.rest_normals[ids], nrm) > 0.0  # same sheet only
    few = same.sum(1) < 3  # sharp spots (finger tips, ear rims): keep every neighbour
    same[few] = True
    w *= same
    w /= w.sum(1, keepdims=True)
    centroid = np.einsum("nk,nki->ni", w, sheet.rest[ids])
    # the sheet's normal at the surfel (weighted particle normals)
    nrm = np.einsum("nk,nki->ni", w, sheet.rest_normals[ids])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    if detail_normals:  # the disc faces the sampled surface's normal, not the coarser sheet's
        n_in = np.asarray(normals, np.float64)
        n_in = n_in / np.maximum(np.linalg.norm(n_in, axis=1, keepdims=True), 1e-12)
        ok = np.einsum("ni,ni->n", n_in, nrm) > 0.05  # an input normal across the sheet: ignore it
        nrm = np.where(ok[:, None], n_in, nrm)
    # rest frame: z = normal, x = any tangent, then spun about z
    ref = np.where(np.abs(nrm[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t = np.cross(ref, nrm)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    if spin is not None:
        b0 = np.cross(nrm, t)
        t = np.cos(spin)[:, None] * t + np.sin(spin)[:, None] * b0
    b = np.cross(nrm, t)
    R = np.stack([t, b, nrm], -1)
    return SheetSplats(
        ids,
        w,
        pos - centroid,
        matrix_to_quat(R),
        np.asarray(scales, np.float64),
        np.asarray(opacity, np.float64),
        np.asarray(albedo, np.float64),
        **kw,
    )


def _tangent(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    return v - np.einsum("...i,...i->...", v, n)[..., None] * n


def sheet_gradient(sheet: SkinSheet, posed: np.ndarray, posed_normals: np.ndarray, s: SheetSplats):
    """Per surfel: (posed centroid, deformation gradient F (N,3,3), rest normal, posed normal).

    F is the least-squares map of the neighbours' rest tangent offsets to their posed tangent offsets,
    plus rest normal -> posed normal (from the field), so it carries stretch and shear but not the
    curvature of the sheet."""
    w = s.weights
    X = sheet.rest[s.particles]
    x = np.asarray(posed, np.float64)[s.particles]
    n0 = np.einsum("nk,nki->ni", w, sheet.rest_normals[s.particles])
    n1 = np.einsum("nk,nki->ni", w, np.asarray(posed_normals, np.float64)[s.particles])
    n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-12)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-12)
    Xc = np.einsum("nk,nki->ni", w, X)
    xc = np.einsum("nk,nki->ni", w, x)
    dX = _tangent(X - Xc[:, None], n0[:, None])
    dx = _tangent(x - xc[:, None], n1[:, None])
    A = np.einsum("nk,nki,nkj->nij", w, dx, dX) + np.einsum("ni,nj->nij", n1, n0)
    B = np.einsum("nk,nki,nkj->nij", w, dX, dX) + np.einsum("ni,nj->nij", n0, n0)
    # guard against degenerate neighbourhoods: a tiny ridge term scaled to the neighbourhood
    spread = np.einsum("nk,nki,nki->n", w, X - Xc[:, None], X - Xc[:, None])[:, None, None]
    lam = 1e-9 * spread + 1e-16  # only matters when the neighbours are (nearly) collinear
    T0 = np.eye(3) - np.einsum("ni,nj->nij", n0, n0)
    T10 = np.einsum("nij,njk->nik", np.eye(3) - np.einsum("ni,nj->nij", n1, n1), T0)
    F = np.einsum("nij,njk->nik", A + lam * T10, np.linalg.inv(B + lam * T0))
    return xc, F, n0, n1


def pose_sheet_splats(sheet: SkinSheet, posed: np.ndarray, posed_normals: np.ndarray, s: SheetSplats):
    """Posed surfels: (positions, orientations wxyz, scales, stretch = sqrt of local area ratio)."""
    xc, F, n0, n1 = sheet_gradient(sheet, posed, posed_normals, s)
    pos = xc + np.einsum("nij,nj->ni", F, s.rest_delta)
    R0 = quat_to_matrix(s.rest_orientation)
    uv = np.einsum("nij,njk->nik", F, R0[:, :, :2] * s.local_scale[:, None, :2])
    # the disc's posed normal: the rest one carried by F (normals transform by F^-T). A disc
    # laid in the sheet's plane gets the field normal; a detail disc keeps its tilt to it.
    nd = np.einsum("nji,nj->ni", np.linalg.inv(F), R0[:, :, 2])
    nd /= np.maximum(np.linalg.norm(nd, axis=1, keepdims=True), 1e-12)
    nd = np.where((np.einsum("ni,ni->n", nd, n1) > 0.05)[:, None], nd, n1)
    uv = _tangent(np.swapaxes(uv, 1, 2), nd[:, None]).swapaxes(1, 2)  # lie in the disc's posed plane
    U, _, Vt = np.linalg.svd(uv, full_matrices=False)
    axes = np.einsum("nij,njk->nik", U, Vt)
    nz = np.cross(axes[:, :, 0], axes[:, :, 1])
    flip = np.einsum("ni,ni->n", nz, nd) < 0
    axes[flip, :, 1] *= -1
    nz[flip] *= -1
    rot = np.stack([axes[:, :, 0], axes[:, :, 1], nz], -1)
    sc = np.stack([np.linalg.norm(uv[:, :, 0], axis=1), np.linalg.norm(uv[:, :, 1], axis=1), np.zeros(len(uv))], -1)
    T0 = R0[:, :, :2]
    a0 = np.linalg.norm(np.cross(T0[:, :, 0], T0[:, :, 1]), axis=1)
    FT = np.einsum("nij,njk->nik", F, T0)
    a1 = np.linalg.norm(np.cross(FT[:, :, 0], FT[:, :, 1]), axis=1)
    return pos, matrix_to_quat(rot), sc, np.sqrt(a1 / np.maximum(a0, 1e-12))


# ---------------------------------------------------------------- numpy reference sheet
def ride(
    sheet: SkinSheet,
    anchors: np.ndarray,
    sdf,
    gradient,
    start: np.ndarray | None = None,
    iterations: int = 30,
    edge_stiffness: float = 0.5,
    compress_stiffness: float = 0.1,
    slide_pull: float = 0.05,
    slide_slack: float = 0.004,
    limit_pull: float = 0.5,
    max_compression: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Quasi-static numpy reference of the phase 3 sheet (same step order as ``flesh.FleshSolver``,
    without inertia and damping, which a settled pose does not need):

    1. edges keep their rest lengths, firmly against stretch and softly against compression (Jacobi);
    2. depth: each particle moves along the field normal toward its rest fat depth. Depth is measured
       from the *rest point*: the anchor pushed along the field normal to the rest depth;
    3. slide: along the surface, a weak pull toward the rest point within ``slide_slack`` metres,
       a firm one beyond it (the rest pull that stops detail drifting);
    4. compression limit: never deeper than ``max_compression`` of the fat.

    ``anchors`` are the skinned rest particles; ``sdf`` and ``gradient`` describe the posed
    muscle-and-bone field. Returns (positions, normals = field gradient at the particles)."""
    anchors = np.asarray(anchors, np.float64)
    depth = sheet.fat_depth if sheet.fat_depth is not None else sdf(sheet.rest)
    ga = gradient(anchors)
    rest_point = anchors - (sdf(anchors) - depth)[:, None] * ga
    x = np.array(rest_point if start is None else start, np.float64)
    e = sheet.edges
    L0 = np.linalg.norm(sheet.rest[e[:, 1]] - sheet.rest[e[:, 0]], axis=1)
    deg = np.bincount(e.ravel(), minlength=len(x)).astype(np.float64)
    pinned = sheet.pinned if sheet.pinned is not None else np.zeros(len(x), bool)
    for _ in range(iterations):
        # 1. edges
        d = x[e[:, 1]] - x[e[:, 0]]
        L = np.linalg.norm(d, axis=1)
        k = np.where(L > L0, edge_stiffness, compress_stiffness)
        corr = (k * 0.5 * (L - L0) / np.maximum(L, 1e-12))[:, None] * d
        dx = np.zeros_like(x)
        np.add.at(dx, e[:, 0], corr)
        np.add.at(dx, e[:, 1], -corr)
        x += dx / np.maximum(deg, 1)[:, None] * 2
        # 2. depth
        g = gradient(x)
        x -= (sdf(x) - depth)[:, None] * g
        # 3. slide with slack
        t = _tangent(rest_point - x, g)
        tl = np.linalg.norm(t, axis=1)
        over = np.maximum(tl - slide_slack, 0) / np.maximum(tl, 1e-12)
        x += slide_pull * t + limit_pull * over[:, None] * t
        # 4. compression limit
        floor = depth * (1 - max_compression)
        s_now = sdf(x)
        deep = s_now < floor
        x[deep] += (floor[deep] - s_now[deep])[:, None] * g[deep]
        x[pinned] = rest_point[pinned]
    return x, gradient(x)
