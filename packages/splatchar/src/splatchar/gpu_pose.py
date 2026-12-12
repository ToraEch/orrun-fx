# SPDX-License-Identifier: GPL-3.0-or-later
"""Splat posing on the GPU (Warp): the same maths as the numpy references, in float32.

* :class:`TrianglePoser` is ``splats.pose`` (splats bound to body triangles, format v0.1 and the
  mesh-bound path of v0.2);
* :class:`SheetPoser` is ``sheet.pose_sheet_splats`` (surfels riding the skin sheet).

Both match their numpy reference to well under the format's 1e-5 m (``tests/test_gpu_pose.py``)
and run on the CPU too, so tests need no GPU. Outputs stay on the device: hand them to gsplat
with ``wp.to_torch``. Quaternions are w, x, y, z.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .sheet import SheetSplats
from .splats import SplatSet, quat_to_matrix, triangle_frames


@wp.func
def polar2(u: wp.vec3, v: wp.vec3):
    """Orthonormal polar factor of the 3x2 matrix [u v]: [u v] G^-1/2 with G = [u v]^T [u v]
    (closed-form 2x2 square root). Equals U V^T of its thin SVD. Returns the two columns."""
    g00 = wp.dot(u, u)
    g01 = wp.dot(u, v)
    g11 = wp.dot(v, v)
    sd = wp.sqrt(wp.max(g00 * g11 - g01 * g01, 0.0))
    tt = wp.sqrt(wp.max(g00 + g11 + 2.0 * sd, 1.0e-30))
    s00 = (g00 + sd) / tt
    s01 = g01 / tt
    s11 = (g11 + sd) / tt
    det = wp.max(s00 * s11 - s01 * s01, 1.0e-30)
    i00 = s11 / det
    i01 = -s01 / det
    i11 = s00 / det
    return u * i00 + v * i01, u * i01 + v * i11


@wp.func
def quat_wxyz(rot: wp.mat33):
    q = wp.quat_from_matrix(rot)  # x, y, z, w
    return wp.vec4(q[3], q[0], q[1], q[2])


@wp.func
def _tangent(v: wp.vec3, n: wp.vec3):
    return v - wp.dot(v, n) * n


@wp.kernel
def pose_kernel(
    x: wp.array(dtype=wp.vec3),  # posed particles
    nx: wp.array(dtype=wp.vec3),  # posed particle normals (field gradient)
    X: wp.array(dtype=wp.vec3),  # rest particles
    nX: wp.array(dtype=wp.vec3),  # rest particle normals
    ids: wp.array2d(dtype=int),
    w: wp.array2d(dtype=float),
    rest_delta: wp.array(dtype=wp.vec3),
    rest_frame: wp.array(dtype=wp.mat33),  # columns: tangent, bitangent, normal
    local_scale: wp.array(dtype=wp.vec2),
    offset: wp.vec3,  # added to x (the solver keeps positions relative to the body centre)
    pos: wp.array(dtype=wp.vec3),
    quat: wp.array(dtype=wp.vec4),  # w, x, y, z (gsplat's order)
    scale: wp.array(dtype=wp.vec3),
):
    """``sheet.pose_sheet_splats`` for one surfel (float32)."""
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
        xc += wk * (x[j] + offset)
    n0 = wp.normalize(n0)
    n1 = wp.normalize(n1)
    # sums of offsets only; the normal term is added after scaling by the spread, so B is well
    # conditioned in float32 (numpy adds n0 n0^T to the raw sums, which F does not depend on)
    A = wp.mat33(0.0)
    B = wp.mat33(0.0)
    spread = float(0.0)  # noqa: UP018
    for k in range(K):
        j = ids[i, k]
        wk = w[i, k]
        dX0 = X[j] - Xc
        dX = _tangent(dX0, n0)
        dx = _tangent(x[j] + offset - xc, n1)
        A += wk * wp.outer(dx, dX)
        B += wk * wp.outer(dX, dX)
        spread += wk * wp.dot(dX0, dX0)
    inv_s = 1.0 / wp.max(spread, 1.0e-20)
    lam = 1.0e-6  # relative ridge, only matters for (nearly) collinear neighbours
    I3 = wp.identity(n=3, dtype=float)
    T0 = I3 - wp.outer(n0, n0)
    T10 = (I3 - wp.outer(n1, n1)) * T0
    F = (A * inv_s + wp.outer(n1, n0) + lam * T10) * wp.inverse(B * inv_s + wp.outer(n0, n0) + lam * T0)
    pos[i] = xc + F * rest_delta[i]
    R0 = rest_frame[i]
    s = local_scale[i]
    # the disc's posed normal: its rest normal carried by F^-T (a disc flat on the sheet gets n1)
    nd = wp.transpose(wp.inverse(F)) * wp.vec3(R0[0, 2], R0[1, 2], R0[2, 2])
    nd = nd / wp.max(wp.length(nd), 1.0e-12)
    if wp.dot(nd, n1) <= 0.05:
        nd = n1
    u = _tangent(F * wp.vec3(R0[0, 0], R0[1, 0], R0[2, 0]) * s[0], nd)
    v = _tangent(F * wp.vec3(R0[0, 1], R0[1, 1], R0[2, 1]) * s[1], nd)
    ax0, ax1 = polar2(u, v)
    nz = wp.cross(ax0, ax1)
    if wp.dot(nz, nd) < 0.0:
        ax1 = -ax1
        nz = -nz
    quat[i] = quat_wxyz(wp.matrix_from_cols(ax0, ax1, nz))
    scale[i] = wp.vec3(wp.length(u), wp.length(v), 0.0)


class SheetPoser:
    """Device copies of a sheet and its surfels, posed with :data:`pose_kernel`."""

    def __init__(self, sheet, s: SheetSplats, device: str):
        dev = self.device = device
        v3 = lambda a: wp.array(np.asarray(a, np.float32), dtype=wp.vec3, device=dev)  # noqa: E731
        self.X = v3(sheet.rest)
        self.nX = v3(sheet.rest_normals)
        self.ids = wp.array(np.asarray(s.particles, np.int32), dtype=int, device=dev)
        self.w = wp.array(np.asarray(s.weights, np.float32), dtype=float, device=dev)
        self.rest_delta = v3(s.rest_delta)
        self.frame = wp.array(quat_to_matrix(s.rest_orientation).astype(np.float32), dtype=wp.mat33, device=dev)
        self.scale0 = wp.array(np.asarray(s.local_scale[:, :2], np.float32), dtype=wp.vec2, device=dev)
        n = len(s)
        self.pos = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.quat = wp.zeros(n, dtype=wp.vec4, device=dev)
        self.scale = wp.zeros(n, dtype=wp.vec3, device=dev)

    def pose(self, x, nx, offset=(0.0, 0.0, 0.0)) -> None:
        wp.launch(
            pose_kernel,
            len(self.pos),
            [x, nx, self.X, self.nX, self.ids, self.w, self.rest_delta, self.frame, self.scale0, wp.vec3(*offset)],
            outputs=[self.pos, self.quat, self.scale],
            device=self.device,
        )


@wp.kernel
def triangle_kernel(
    x: wp.array(dtype=wp.vec3),  # posed body points
    tris: wp.array(dtype=wp.vec3i),
    bary: wp.array(dtype=wp.vec3),
    offset: wp.array(dtype=float),
    inv_e0: wp.array(dtype=wp.mat33),  # per splat: inverse rest edge frame of its triangle
    m0: wp.array(dtype=wp.mat33),  # per splat: rest triangle frame x local orientation x diag(scale)
    surfel: int,
    origin: wp.vec3,  # added to x
    pos: wp.array(dtype=wp.vec3),
    quat: wp.array(dtype=wp.vec4),
    scale: wp.array(dtype=wp.vec3),
    cov: wp.array(dtype=wp.mat33),
    stretch: wp.array(dtype=float),
):
    """``splats.pose`` for one splat (float32)."""
    i = wp.tid()
    t = tris[i]
    p0 = x[t[0]] + origin
    p1 = x[t[1]] + origin
    p2 = x[t[2]] + origin
    e1 = p1 - p0
    e2 = p2 - p0
    c = wp.cross(e1, e2)
    area = wp.length(c)
    n = c / wp.max(area, 1.0e-20)
    b = bary[i]
    pos[i] = b[0] * p0 + b[1] * p1 + b[2] * p2 + offset[i] * n
    F = wp.matrix_from_cols(e1, e2, n) * inv_e0[i]
    M = F * m0[i]
    cov[i] = M * wp.transpose(M)
    # rest area from the rest edges: |det E0| = |e1 x e2| at rest (n is unit)
    stretch[i] = wp.sqrt(area * wp.abs(wp.determinant(inv_e0[i])))
    if surfel != 0:
        u = wp.vec3(M[0, 0], M[1, 0], M[2, 0])
        v = wp.vec3(M[0, 1], M[1, 1], M[2, 1])
        ax0, ax1 = polar2(u, v)
        quat[i] = quat_wxyz(wp.matrix_from_cols(ax0, ax1, wp.cross(ax0, ax1)))
        scale[i] = wp.vec3(wp.length(u), wp.length(v), 0.0)
    else:
        # 3D Gaussians (hair, fuzz): eigenvectors of the covariance (a right-handed basis; the order
        # may differ from numpy's eigh, the covariance does not)
        Q, d = wp.eig3(cov[i])
        quat[i] = quat_wxyz(Q)
        scale[i] = wp.vec3(wp.sqrt(wp.max(d[0], 0.0)), wp.sqrt(wp.max(d[1], 0.0)), wp.sqrt(wp.max(d[2], 0.0)))


class TrianglePoser:
    """Device copies of triangle-bound splats (``SplatSet``), posed with :data:`triangle_kernel`.
    Rest-only work (inverse rest edge frames, rest orientation x scale) is done once here."""

    def __init__(self, rest_points: np.ndarray, s: SplatSet, device: str):
        dev = self.device = device
        tris = np.asarray(s.triangle, np.int64)
        R0, E0 = triangle_frames(rest_points, tris)
        m0 = np.einsum("nij,njk->nik", R0, quat_to_matrix(s.local_orientation)) * s.local_scale[:, None, :]
        self.tris = wp.array(tris.astype(np.int32), dtype=wp.vec3i, device=dev)
        self.bary = wp.array(np.asarray(s.barycentric, np.float32), dtype=wp.vec3, device=dev)
        self.offset = wp.array(np.asarray(s.offset, np.float32), dtype=float, device=dev)
        self.inv_e0 = wp.array(np.linalg.inv(E0).astype(np.float32), dtype=wp.mat33, device=dev)
        self.m0 = wp.array(m0.astype(np.float32), dtype=wp.mat33, device=dev)
        self.surfel = int(s.kernel == "surfel")
        n = len(s)
        self.pos = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.quat = wp.zeros(n, dtype=wp.vec4, device=dev)
        self.scale = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.cov = wp.zeros(n, dtype=wp.mat33, device=dev)
        self.stretch = wp.zeros(n, dtype=float, device=dev)

    def pose(self, x, origin=(0.0, 0.0, 0.0)) -> None:
        """``x``: posed body points as a Warp vec3 array (minus ``origin``) or a numpy array."""
        if not isinstance(x, wp.array):
            x = wp.array(np.asarray(x, np.float32), dtype=wp.vec3, device=self.device)
        wp.launch(
            triangle_kernel,
            len(self.pos),
            [x, self.tris, self.bary, self.offset, self.inv_e0, self.m0, self.surfel, wp.vec3(*origin)],
            outputs=[self.pos, self.quat, self.scale, self.cov, self.stretch],
            device=self.device,
        )
