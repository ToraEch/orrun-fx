# SPDX-License-Identifier: GPL-3.0-or-later
"""The polygon output of a character: a fixed-topology mesh carried by the skin sheet.

The sim never sees this mesh. The skin sheet (:mod:`splatchar.sheet`) rides the
muscle-and-fat field and the flesh solver moves it (slide, fat sag, jiggle); the mesh
follows the sheet the same way the surfels do, so both outputs of one character move
identically:

- **Binding** (once, at rest): each mesh vertex hangs from the same-side sheet particles
  within a fixed radius, with smooth (Wendland) weights, so neighbouring vertices move
  consistently even where the mesh is much finer than the sheet.
- **Posing** (every frame): the local deformation gradient of the sheet is fitted around
  the vertex (moving least squares, tangent plane plus the field normal) and applied to the
  vertex's rest offset. No marching cubes, so the topology and UVs never change and nothing
  flickers. :class:`MeshPoser` does it in a Warp kernel (GPU or CPU); :func:`pose_mesh`
  is the numpy reference.
- **Tangles** (deep creases: elbow, armpit, back of the knee): a triangle whose normal
  turns against the same triangle under linear blend skinning is *tangled*. Its vertices
  and two rings around them blend smoothly to linear blend skinning
  (:func:`untangle`), which never folds a triangle over its neighbour at those angles.
- **Look**: surfel albedo, roughness and specular are baked once, at rest, into UDIM
  textures on the mesh's own UVs (:func:`bake_textures`).

The mesh is any triangle mesh with skin weights on the character's skeleton; for MHR
bodies it is MHR's own LOD mesh (LOD 0: 73,639 vertices and 147,274 triangles, one UDIM tile).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .sheet import SkinSheet, sheet_gradient

__all__ = [
    "SheetMesh",
    "MeshPoser",
    "bind_mesh",
    "pose_mesh",
    "tangled_triangles",
    "untangle",
    "push_out_of_cylinders",
    "bake_textures",
    "texel_samples",
    "vertex_normals",
]


@dataclass
class SheetMesh:
    """A triangle mesh bound to a skin sheet. Rest values, metres, Z up."""

    rest: np.ndarray  # (V, 3)
    tris: np.ndarray  # (T, 3) int, outward (counter-clockwise) winding
    particles: np.ndarray  # (V, K) sheet particle ids
    weights: np.ndarray  # (V, K), rows sum to 1
    rest_delta: np.ndarray  # (V, 3) rest vertex minus the weighted rest centroid of its particles
    joint_indices: np.ndarray | None = None  # (V, k) for the linear-blend-skinning fallback
    joint_weights: np.ndarray | None = None
    uv: np.ndarray | None = None  # (T, 3, 2) face-varying UVs (UDIM: u in [n, n+1) is tile 1001 + n)
    # (P, 3) the sheet's normals at rest *as the solver reports them* (field gradient); posing measures
    # the turn of the posed normals from these, so the rest pose is the identity. None: sheet.rest_normals
    sheet_normals: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.rest)


def vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (unit)."""
    p = np.asarray(points, np.float64)[tris]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = np.zeros((len(points), 3))
    for c in range(3):
        np.add.at(n, tris[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def sheet_spacing(sheet: SkinSheet) -> float:
    """Median distance between neighbouring sheet particles (metres)."""
    e = np.asarray(sheet.edges, np.int64)
    return float(np.median(np.linalg.norm(sheet.rest[e[:, 0]] - sheet.rest[e[:, 1]], axis=1)))


def bind_mesh(
    sheet: SkinSheet,
    points: np.ndarray,
    tris: np.ndarray,
    radius: float | None = None,
    max_neighbours: int = 32,
    joint_indices: np.ndarray | None = None,
    joint_weights: np.ndarray | None = None,
    uv: np.ndarray | None = None,
    sheet_normals: np.ndarray | None = None,
) -> SheetMesh:
    """Bind mesh vertices to the same-side sheet particles within ``radius`` (see module doc).

    Weights are a Wendland kernel of the distance over one radius for the whole mesh (default
    1.8 particle spacings), so they vary *continuously* from vertex to vertex. Nearest-k weights
    do not: where the k-th neighbour changes between two vertices the weights jump, and on a mesh
    finer than the sheet (MHR LOD 0 has 3 mm edges on a 6 mm sheet) those jumps fold triangles.

    Same-side means the particle's rest normal faces the same way as the vertex normal,
    so a vertex on a lip, finger or eyelid never hangs from the other side of a thin gap.
    Where fewer than three particles pass (sharp tips), the nearest ones are kept.

    ``sheet_normals``: the normals the flesh solver gives at rest (``pose_skin(ch, None).normals``).
    The solver's normals are the field gradient, which differs from the mesh normals the sheet was
    seeded with (by tens of degrees at lips and ears); posing against the mesh normals would turn
    vertices there by that difference even at rest."""
    from scipy.spatial import cKDTree

    pts = np.asarray(points, np.float64)
    tris = np.asarray(tris, np.int64)
    vn = vertex_normals(pts, tris)
    R = float(radius) if radius else 1.8 * sheet_spacing(sheet)
    d, ids = cKDTree(sheet.rest).query(pts, max_neighbours)
    q = np.clip(d / R, 0.0, 1.0)
    w = (1 - q) ** 4 * (4 * q + 1)  # Wendland C2: smooth, zero at the radius
    same = np.einsum("nki,ni->nk", sheet.rest_normals[ids], vn) > 0.0
    w = w * same
    few = (w > 1e-6).sum(1) < 3
    if few.any():  # sharp tips or holes in the sheet: Gaussian weights over the nearest 8, any side
        h = np.maximum(d[few, 7:8], 1e-9) * 0.8
        wf = np.exp(-0.5 * (d[few] / h) ** 2)
        wf[:, 8:] = 0.0
        w[few] = wf
    w /= w.sum(1, keepdims=True)
    # drop columns no vertex uses, so the kernel loops over fewer neighbours
    used = int((w > 0).sum(1).max())
    order = np.argsort(-w, axis=1, kind="stable")[:, :used]
    ids = np.take_along_axis(ids, order, 1)
    w = np.take_along_axis(w, order, 1)
    w /= w.sum(1, keepdims=True)
    centroid = np.einsum("nk,nki->ni", w, sheet.rest[ids])
    return SheetMesh(
        rest=pts,
        tris=tris,
        particles=ids.astype(np.int64),
        weights=w,
        rest_delta=pts - centroid,
        joint_indices=None if joint_indices is None else np.asarray(joint_indices, np.int64),
        joint_weights=None if joint_weights is None else np.asarray(joint_weights, np.float64),
        uv=None if uv is None else np.asarray(uv, np.float64),
        sheet_normals=None if sheet_normals is None else np.asarray(sheet_normals, np.float64),
        info={
            "radius_mm": round(R * 1000, 2),
            "neighbours": used,
            "sharp_vertices": int(few.sum()),
            "max_offset_mm": round(float(np.linalg.norm(pts - centroid, axis=1).max() * 1000), 3),
        },
    )


def _reference(sheet: SkinSheet, sm: SheetMesh) -> SkinSheet:
    if sm.sheet_normals is None:
        return sheet
    from dataclasses import replace

    return replace(sheet, rest_normals=sm.sheet_normals)


def pose_mesh(sm: SheetMesh, sheet: SkinSheet, posed: np.ndarray, posed_normals: np.ndarray) -> np.ndarray:
    """Posed mesh vertices (V, 3) from posed sheet particles and their field normals (numpy reference)."""
    xc, F, _, _ = sheet_gradient(_reference(sheet, sm), posed, posed_normals, sm)  # uses .particles, .weights
    return xc + np.einsum("nij,nj->ni", F, sm.rest_delta)


# ---------------------------------------------------------------- tangles
def _tri_normals(points: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(points, np.float64)[tris]
    c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    a = np.linalg.norm(c, axis=1)
    return c / np.maximum(a, 1e-30)[:, None], 0.5 * a


def tangled_triangles(posed: np.ndarray, reference: np.ndarray, tris: np.ndarray, min_area: float = 0.05) -> np.ndarray:
    """(T,) bool: triangles turned more than 90 degrees from the same triangle in ``reference``
    (the linear-blend-skinned mesh), or squashed below ``min_area`` of its area there."""
    n1, a1 = _tri_normals(posed, tris)
    n0, a0 = _tri_normals(reference, tris)
    return (np.einsum("ni,ni->n", n1, n0) < 0.0) | (a1 < min_area * a0)


def _adjacency(tris: np.ndarray, n_vertices: int):
    from scipy.sparse import coo_matrix

    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n_vertices,) * 2).tocsr()
    A.data[:] = 1.0
    return A


def _dilate(A, mask: np.ndarray, rings: int) -> np.ndarray:
    m = mask.copy()
    for _ in range(rings):
        m |= (A @ m.astype(np.float64)) > 0
    return m


def _harmonic_fill(A, values: np.ndarray, region: np.ndarray) -> np.ndarray:
    """values (V, 3) with the rows in ``region`` replaced by the harmonic (uniform Laplacian)
    interpolation of the values around the region: the smoothest field that meets them."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    out = values.copy()
    idx = np.flatnonzero(region)
    if len(idx) == 0:
        return out
    L = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    Lii = L[idx][:, idx].tocsc()
    rest = ~region
    rhs = -(L[idx][:, np.flatnonzero(rest)] @ values[rest])
    lu = splu(Lii + diags(np.full(len(idx), 1e-12)).tocsc())
    out[idx] = lu.solve(rhs)
    return out


def untangle(
    sm: SheetMesh, posed: np.ndarray, lbs_points: np.ndarray, rings: int = 2, passes: int = 4
) -> tuple[np.ndarray, dict]:
    """Repair tangled regions by falling back to linear blend skinning there, seamlessly.

    The sheet's offset from skinning, ``posed - lbs``, is kept everywhere except around tangled
    triangles; there it is replaced by the harmonic interpolation of the offsets around the
    region, so the surface goes smoothly from the sheet towards skinning with no seam. In
    self-contact creases (groin at 90 degrees of hip flexion, under the chin) the two can disagree
    by centimetres, so a region grows around the triangles still tangled (``rings``, doubling each
    pass). Whatever is still tangled after ``passes`` is pinned to skinning outright (offset zero,
    one ring around it, up to three times), with the harmonic blend around the pins."""
    x0 = np.asarray(posed, np.float64)
    lb = np.asarray(lbs_points, np.float64)
    bad = tangled_triangles(x0, lb, sm.tris)
    rep = {"tangled_before": int(bad.sum()), "blended_vertices": 0, "pinned_vertices": 0, "passes": 0}
    if not bad.any():
        rep["tangled_after"] = 0
        return x0.copy(), rep
    A = sm.info.get("_adjacency")
    if A is None:
        A = sm.info["_adjacency"] = _adjacency(sm.tris, len(x0))
    d0 = x0 - lb
    region = np.zeros(len(x0), bool)
    pinned = np.zeros(len(x0), bool)
    grow = rings
    x = x0
    for p in range(passes + 3):
        seed = np.zeros(len(x0), bool)
        seed[sm.tris[bad].ravel()] = True
        if p >= passes:  # last resort: pin what is left to skinning
            pinned |= _dilate(A, seed, 1)
        else:
            region |= _dilate(A, seed, grow)
        vals = d0.copy()
        vals[pinned] = 0.0
        d = _harmonic_fill(A, vals, region & ~pinned)
        x = lb + d
        bad = tangled_triangles(x, lb, sm.tris)
        rep["passes"] = p + 1
        if not bad.any():
            break
        grow *= 2
    rep["blended_vertices"] = int((region | pinned).sum())
    rep["pinned_vertices"] = int(pinned.sum())
    rep["tangled_after"] = int(bad.sum())
    return x, rep


# ---------------------------------------------------------------- rigid parts
def push_out_of_cylinders(
    points: np.ndarray, cylinders: np.ndarray, mask: np.ndarray | None = None, margin: float = 0.0002
) -> tuple[np.ndarray, int]:
    """Move points out of rigid capped cylinders ((C, 7) rows a, b, radius, posed), along the
    distance gradient, to ``margin`` metres outside. ``mask`` limits it to points that belong
    outside (skin that was outside the part at rest; skin under a plug stays under it).

    The sheet already keeps its particles out of implants; a mesh vertex between particles
    can still dip into a hard edge the particles straddle, and this closes that gap.
    Returns (points, how many moved)."""
    from .flesh.implants import capped_cylinder_np

    x = np.asarray(points, np.float64).copy()
    idx = np.arange(len(x)) if mask is None else np.flatnonzero(mask)
    moved = np.zeros(len(x), bool)
    for c in np.asarray(cylinders, np.float64).reshape(-1, 7):
        a, b, r = c[:3], c[3:6], c[6]
        p = x[idx]
        d = capped_cylinder_np(p, a, b, r)
        inside = d < margin
        if not inside.any():
            continue
        q = p[inside]
        h = 1e-5
        g = np.stack(
            [
                (capped_cylinder_np(q + h * e, a, b, r) - capped_cylinder_np(q - h * e, a, b, r)) / (2 * h)
                for e in np.eye(3)
            ],
            1,
        )
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        q = q + (margin - d[inside])[:, None] * g
        x[idx[inside]] = q
        moved[idx[inside]] = True
    return x, int(moved.sum())


# ---------------------------------------------------------------- Warp posing
_KERNEL = None


def _kernel():
    """The Warp kernel, built on first use so ``import splatchar.polymesh`` needs no Warp."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import warp as wp

    @wp.kernel
    def pose_vertices(
        x: wp.array(dtype=wp.vec3),  # posed particles
        nx: wp.array(dtype=wp.vec3),  # posed particle normals
        X: wp.array(dtype=wp.vec3),  # rest particles
        nX: wp.array(dtype=wp.vec3),
        ids: wp.array2d(dtype=int),
        w: wp.array2d(dtype=float),
        rest_delta: wp.array(dtype=wp.vec3),
        out: wp.array(dtype=wp.vec3),
    ):
        i = wp.tid()
        K = ids.shape[1]
        n0 = wp.vec3(0.0, 0.0, 0.0)
        n1 = wp.vec3(0.0, 0.0, 0.0)
        Xc = wp.vec3(0.0, 0.0, 0.0)
        xc = wp.vec3(0.0, 0.0, 0.0)
        for k in range(K):
            j = ids[i, k]
            wk = w[i, k]
            n0 += wk * nX[j]
            n1 += wk * nx[j]
            Xc += wk * X[j]
            xc += wk * x[j]
        n0 = wp.normalize(n0)
        n1 = wp.normalize(n1)
        A = wp.mat33(0.0)
        B = wp.mat33(0.0)
        spread = float(0.0)  # noqa: UP018
        for k in range(K):
            j = ids[i, k]
            wk = w[i, k]
            dX0 = X[j] - Xc
            dX = dX0 - wp.dot(dX0, n0) * n0
            dx0 = x[j] - xc
            dx = dx0 - wp.dot(dx0, n1) * n1
            A += wk * wp.outer(dx, dX)
            B += wk * wp.outer(dX, dX)
            spread += wk * wp.dot(dX0, dX0)
        inv_s = 1.0 / wp.max(spread, 1.0e-20)
        lam = 1.0e-6
        I3 = wp.identity(n=3, dtype=float)
        T0 = I3 - wp.outer(n0, n0)
        T10 = (I3 - wp.outer(n1, n1)) * T0
        F = (A * inv_s + wp.outer(n1, n0) + lam * T10) * wp.inverse(B * inv_s + wp.outer(n0, n0) + lam * T0)
        out[i] = xc + F * rest_delta[i]

    _KERNEL = pose_vertices
    return _KERNEL


class MeshPoser:
    """Device copies of a sheet-bound mesh, posed with a Warp kernel (float32, GPU or CPU).

    Positions are posed relative to ``origin`` (the rest centroid), so float32 keeps
    sub-micrometre precision anywhere in a shot. ``pose`` takes numpy or Warp arrays."""

    def __init__(self, sm: SheetMesh, sheet: SkinSheet, device: str | None = None):
        import warp as wp

        self.wp = wp
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.origin = np.asarray(sheet.rest, np.float64).mean(0)
        dev = self.device

        def v3(a):
            return wp.array(np.asarray(a, np.float32), dtype=wp.vec3, device=dev)

        self.X = v3(sheet.rest - self.origin)
        self.nX = v3(_reference(sheet, sm).rest_normals)
        self.ids = wp.array(np.asarray(sm.particles, np.int32), dtype=int, device=dev)
        self.w = wp.array(np.asarray(sm.weights, np.float32), dtype=float, device=dev)
        self.rest_delta = v3(sm.rest_delta)
        self.out = wp.zeros(len(sm), dtype=wp.vec3, device=dev)
        self._x = wp.zeros(len(sheet), dtype=wp.vec3, device=dev)
        self._n = wp.zeros(len(sheet), dtype=wp.vec3, device=dev)

    def pose(self, posed: np.ndarray, posed_normals: np.ndarray) -> np.ndarray:
        wp = self.wp
        self._x.assign(np.asarray(np.asarray(posed, np.float64) - self.origin, np.float32))
        self._n.assign(np.asarray(posed_normals, np.float32))
        wp.launch(
            _kernel(),
            len(self.out),
            [self._x, self._n, self.X, self.nX, self.ids, self.w, self.rest_delta],
            outputs=[self.out],
            device=self.device,
        )
        return self.out.numpy().astype(np.float64) + self.origin


# ---------------------------------------------------------------- texture bake
def udim_tiles(uv: np.ndarray) -> list[int]:
    """UDIM tile numbers used by face-varying UVs (T, 3, 2)."""
    c = np.floor(np.asarray(uv).mean(1)).astype(np.int64)
    return sorted({1001 + int(u) + 10 * int(v) for u, v in c})


def texel_samples(
    points: np.ndarray, tris: np.ndarray, uv: np.ndarray, tile: int, res: int, chunk: int = 4096
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Texels of one UDIM tile covered by the mesh's UV triangles.

    Returns (rows, cols, rest points (n, 3)) for every texel whose centre lies in a UV
    triangle; the point is the barycentric mix of that triangle's 3D corners. Row 0 is
    the top of the image (v = 1)."""
    tu, tv = (tile - 1001) % 10, (tile - 1001) // 10
    uv = np.asarray(uv, np.float64)
    c = np.floor(uv.mean(1))
    sel = np.flatnonzero((c[:, 0] == tu) & (c[:, 1] == tv))
    P = np.asarray(points, np.float64)
    rows_out, cols_out, pts_out = [], [], []
    for s in range(0, len(sel), chunk):
        ti = sel[s : s + chunk]
        q = (uv[ti] - [tu, tv]) * res - 0.5  # texel-centre coordinates (x right, y up)
        lo = np.floor(q.min(1)).astype(np.int64) + 1
        hi = np.floor(q.max(1)).astype(np.int64)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, res - 1)
        nx = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0)
        ny = np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
        cnt = nx * ny
        if cnt.sum() == 0:
            continue
        owner = np.repeat(np.arange(len(ti)), cnt)
        start = np.repeat(np.cumsum(cnt) - cnt, cnt)
        local = np.arange(cnt.sum()) - start
        x = lo[owner, 0] + local % np.maximum(nx[owner], 1)
        y = lo[owner, 1] + local // np.maximum(nx[owner], 1)
        a, b, cc = q[owner, 0], q[owner, 1], q[owner, 2]
        e1, e2 = b - a, cc - a
        d = np.stack([x, y], 1) - a
        den = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        den = np.where(np.abs(den) < 1e-20, 1e-20, den)
        l1 = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / den
        l2 = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / den
        l0 = 1 - l1 - l2
        eps = -1e-9
        inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        o = owner[inside]
        bary = np.stack([l0[inside], l1[inside], l2[inside]], 1)
        pts_out.append(np.einsum("nk,nki->ni", bary, P[tris[ti[o]]]))
        rows_out.append(res - 1 - y[inside])
        cols_out.append(x[inside])
    if not pts_out:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3))
    rows, cols, pts = np.concatenate(rows_out), np.concatenate(cols_out), np.vstack(pts_out)
    # a texel on a shared edge is found twice; keep one
    key = rows * res + cols
    _, first = np.unique(key, return_index=True)
    return rows[first], cols[first], pts[first]


def _fill_holes(img: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """Every unfilled texel takes the nearest filled one (padding across UV seams for mip-maps)."""
    from scipy.ndimage import distance_transform_edt

    if filled.all() or not filled.any():
        return img
    _, (ri, ci) = distance_transform_edt(~filled, return_indices=True)
    return img[ri, ci]


def surfel_lookup(
    surfel_points: np.ndarray,
    surfel_normals: np.ndarray | None,
    sigma: np.ndarray,
    k: int = 12,
):
    """A function (points, normals) -> (weights (n, k), ids (n, k)): Gaussian weights of the
    k nearest same-side surfels at each point, for baking surfel attributes onto a surface."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(surfel_points, np.float64))
    sig = np.asarray(sigma, np.float64)

    def look(x: np.ndarray, n: np.ndarray | None = None):
        d, ids = tree.query(x, k, workers=-1)
        s = np.maximum(sig[ids], 1e-6)
        w = np.exp(-0.5 * (d / s) ** 2) + 1e-12 * (ids == ids[:, :1])  # never all zero: nearest wins
        if n is not None and surfel_normals is not None:
            same = np.einsum("nki,ni->nk", surfel_normals[ids], n) > 0.2
            same[:, 0] |= ~same.any(1)  # nothing on this side: keep the nearest
            w = w * same
        w /= w.sum(1, keepdims=True)
        return w, ids

    return look


def bake_textures(
    sm: SheetMesh,
    values: dict[str, np.ndarray],
    lookup,
    out_dir: str | Path,
    res: int = 4096,
    prefix: str = "skin",
) -> dict:
    """Bake per-surfel values onto the mesh's UDIM tiles and write PNGs.

    ``values``: name -> per-surfel array; ``albedo`` (N, 3) linear ACEScg is written as an
    8-bit sRGB PNG in Rec.709 primaries (what Blender and Substance read as colour), any other
    (N,) array in 0..1 as a 16-bit greyscale PNG (non-colour data). ``lookup`` is from
    :func:`surfel_lookup`. Files are ``<prefix>_<name>.<tile>.png``; the returned dict maps
    each name to its path pattern with ``<UDIM>`` in place of the tile."""
    from PIL import Image

    from .appearance.color import ACESCG_TO_REC709, linear_to_srgb

    if sm.uv is None:
        raise ValueError("the mesh has no UVs to bake onto")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vn = vertex_normals(sm.rest, sm.tris)
    report: dict = {"tiles": [], "res": res, "files": {}}
    for tile in udim_tiles(sm.uv):
        rows, cols, pts = texel_samples(sm.rest, sm.tris, sm.uv, tile, res)
        # texel normals for the same-side test: nearest vertex normal is enough at texel scale
        from scipy.spatial import cKDTree

        _, vi = cKDTree(sm.rest).query(pts, 1, workers=-1)
        w, ids = lookup(pts, vn[vi])
        filled = np.zeros((res, res), bool)
        filled[rows, cols] = True
        report["tiles"].append({"tile": tile, "coverage": round(float(filled.mean()), 4)})
        for name, v in values.items():
            v = np.asarray(v, np.float64)
            val = np.einsum("nk,nk...->n...", w, v[ids])
            if name == "albedo":
                img = np.zeros((res, res, 3))
                img[rows, cols] = np.clip(val @ ACESCG_TO_REC709.T, 0, 1)
                img = _fill_holes(img, filled)
                px = (np.clip(linear_to_srgb(img), 0, 1) * 255 + 0.5).astype(np.uint8)
                im = Image.fromarray(px, "RGB")
            else:
                img = np.zeros((res, res))
                img[rows, cols] = np.clip(val, 0, 1)
                img = _fill_holes(img, filled)
                im = Image.fromarray((img * 65535 + 0.5).astype(np.uint16))
            path = out_dir / f"{prefix}_{name}.{tile}.png"
            im.save(path)
            report["files"][name] = str(out_dir / f"{prefix}_{name}.<UDIM>.png")
    return report
