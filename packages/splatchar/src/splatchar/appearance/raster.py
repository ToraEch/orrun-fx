# SPDX-License-Identifier: GPL-3.0-or-later
"""Reference rasterizers in numpy: surfels (splats) and the body mesh.

The surfel rasterizer is the slow, readable definition of what the gsplat path
computes. It returns the blending weights as a sparse matrix W (pixels x splats):
every rendered image is ``W @ colors``, which makes appearance fitting a
least-squares problem in the splat colours. Each surfel is projected to a 2D
Gaussian with the EWA Jacobian (Zwicker et al. 2002; 3DGS) plus gsplat's 0.3 px
low-pass, sorted by its centre depth and alpha-composited front to back.

That is an approximation of 2DGS's exact ray-surfel intersection, which gsplat's
``rasterization_2dgs`` uses; the two agree to well under a pixel for surfels
that face the camera, which is what appearance fitting needs.

The mesh rasterizer gives depth, normal and coverage maps of the body (z-buffer,
barycentric interpolation): masks for the hole check and condition maps for
image models.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import Camera

LOW_PASS = 0.3  # px^2 added to the projected covariance, as in gsplat (eps2d)
ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.99
MAX_RADIUS = 64  # px; larger splats are clipped (a guard, not a feature)


@dataclass
class SplatRaster:
    """Sparse blend weights of one view: pixel ``pix`` gets ``w * color[splat]``."""

    width: int
    height: int
    pix: np.ndarray  # (E,) flat pixel index
    splat: np.ndarray  # (E,) splat index
    w: np.ndarray  # (E,) alpha * transmittance
    n_splats: int

    @property
    def n_pixels(self) -> int:
        return self.width * self.height

    def apply(self, values: np.ndarray) -> np.ndarray:
        """W @ values: (N,) or (N, C) per splat -> (P,) or (P, C) per pixel."""
        v = np.asarray(values, np.float64)
        if v.ndim == 1:
            return np.bincount(self.pix, self.w * v[self.splat], minlength=self.n_pixels)
        return np.stack(
            [np.bincount(self.pix, self.w * v[self.splat, c], minlength=self.n_pixels) for c in range(v.shape[1])], -1
        )

    def apply_t(self, values: np.ndarray) -> np.ndarray:
        """W^T @ values: per pixel -> per splat."""
        v = np.asarray(values, np.float64)
        if v.ndim == 1:
            return np.bincount(self.splat, self.w * v[self.pix], minlength=self.n_splats)
        return np.stack(
            [np.bincount(self.splat, self.w * v[self.pix, c], minlength=self.n_splats) for c in range(v.shape[1])], -1
        )

    def alpha(self) -> np.ndarray:
        return np.bincount(self.pix, self.w, minlength=self.n_pixels).reshape(self.height, self.width)

    def image(self, colors: np.ndarray, background=None) -> np.ndarray:
        img = self.apply(colors).reshape(self.height, self.width, -1)
        if background is not None:
            img = img + (1 - self.alpha())[..., None] * np.asarray(background, np.float64)
        return img


def rasterize_surfels(
    cam: Camera, means: np.ndarray, rotations: np.ndarray, scales: np.ndarray, opacities: np.ndarray, chunk: int = 4096
) -> SplatRaster:
    """means (N,3), rotations (N,3,3) with the surfel axes as columns, scales (N,3) std devs."""
    N = len(means)
    Wc = cam.world_to_camera[:3, :3]
    mc = cam.to_camera(means)
    z = mc[:, 2]
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    zs = np.where(z > 1e-6, z, 1e-6)
    uv = np.stack([fx * mc[:, 0] / zs + cx, fy * mc[:, 1] / zs + cy], -1)
    J = np.zeros((N, 2, 3))
    J[:, 0, 0] = fx / zs
    J[:, 0, 2] = -fx * mc[:, 0] / zs**2
    J[:, 1, 1] = fy / zs
    J[:, 1, 2] = -fy * mc[:, 1] / zs**2
    M = np.einsum("ij,njk->nik", Wc, rotations * np.asarray(scales)[:, None, :])  # camera-space axes * scale
    JM = np.einsum("nij,njk->nik", J, M)
    cov = np.einsum("nij,nkj->nik", JM, JM) + LOW_PASS * np.eye(2)
    det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2
    inv = np.stack([cov[:, 1, 1], -cov[:, 0, 1], -cov[:, 0, 1], cov[:, 0, 0]], -1).reshape(N, 2, 2) / det[:, None, None]
    lam = 0.5 * (cov[:, 0, 0] + cov[:, 1, 1]) + np.sqrt(
        np.maximum(0.25 * (cov[:, 0, 0] - cov[:, 1, 1]) ** 2 + cov[:, 0, 1] ** 2, 0)
    )
    radius = np.minimum(np.ceil(3 * np.sqrt(lam)), MAX_RADIUS).astype(np.int64)
    visible = (
        (z > 0.01)
        & (np.asarray(opacities) > ALPHA_MIN)
        & (uv[:, 0] + radius >= 0)
        & (uv[:, 0] - radius < cam.width)
        & (uv[:, 1] + radius >= 0)
        & (uv[:, 1] - radius < cam.height)
    )
    idx = np.nonzero(visible)[0]
    idx = idx[np.argsort(radius[idx], kind="stable")]  # chunks of similar size waste little padding
    P_l, S_l, A_l, D_l = [], [], [], []
    for start in range(0, len(idx), chunk):
        ids = idx[start : start + chunk]
        r = int(radius[ids].max())
        off = np.arange(-r, r + 1)
        ox, oy = np.meshgrid(off, off)
        ox, oy = ox.ravel(), oy.ravel()
        px = np.floor(uv[ids, 0])[:, None] + ox[None]
        py = np.floor(uv[ids, 1])[:, None] + oy[None]
        dx, dy = px + 0.5 - uv[ids, 0:1], py + 0.5 - uv[ids, 1:2]
        q = inv[ids]
        power = -0.5 * (q[:, 0, 0, None] * dx * dx + 2 * q[:, 0, 1, None] * dx * dy + q[:, 1, 1, None] * dy * dy)
        a = np.minimum(np.asarray(opacities)[ids, None] * np.exp(power), ALPHA_MAX)
        keep = (a >= ALPHA_MIN) & (px >= 0) & (px < cam.width) & (py >= 0) & (py < cam.height)
        keep &= (np.abs(ox)[None] <= radius[ids, None]) & (np.abs(oy)[None] <= radius[ids, None])
        rows, cols = np.nonzero(keep)
        P_l.append((py[rows, cols] * cam.width + px[rows, cols]).astype(np.int64))
        S_l.append(ids[rows])
        A_l.append(a[rows, cols])
        D_l.append(z[ids[rows]])
    if not P_l:
        e = np.zeros(0, np.int64)
        return SplatRaster(cam.width, cam.height, e, e, np.zeros(0), N)
    pix, spl, alpha, depth = (np.concatenate(x) for x in (P_l, S_l, A_l, D_l))
    order = np.lexsort((spl, depth, pix))
    pix, spl, alpha = pix[order], spl[order], alpha[order]
    # front-to-back transmittance within each pixel: T_k = prod_{j<k} (1 - a_j)
    la = np.log1p(-alpha)
    c = np.cumsum(la)
    first = np.r_[True, pix[1:] != pix[:-1]]
    group_start = np.maximum.accumulate(np.where(first, np.arange(len(c)), 0))
    base = (c - la)[group_start]
    w = alpha * np.exp(c - la - base)
    return SplatRaster(cam.width, cam.height, pix, spl, w, N)


@dataclass
class MeshRaster:
    depth: np.ndarray  # (H, W) camera z, inf where empty
    normal: np.ndarray  # (H, W, 3) world-space unit normal, 0 where empty
    position: np.ndarray  # (H, W, 3) world-space point
    triangle: np.ndarray  # (H, W) triangle index, -1 where empty

    @property
    def mask(self) -> np.ndarray:
        return self.triangle >= 0


def rasterize_mesh(
    cam: Camera, points: np.ndarray, tris: np.ndarray, vertex_normals: np.ndarray | None = None
) -> MeshRaster:
    """Z-buffered triangles (pixel centres), smooth normals if vertex normals are given."""
    H, W = cam.height, cam.width
    depth = np.full(H * W, np.inf)
    tri_id = np.full(H * W, -1, np.int64)
    bary = np.zeros((H * W, 3))
    uv, z = cam.project(points)
    for t, (i0, i1, i2) in enumerate(np.asarray(tris)):
        zz = z[[i0, i1, i2]]
        if (zz <= 0.01).any():
            continue
        a, b, c = uv[i0], uv[i1], uv[i2]
        x0, x1 = int(max(np.floor(min(a[0], b[0], c[0])), 0)), int(min(np.ceil(max(a[0], b[0], c[0])), W - 1))
        y0, y1 = int(max(np.floor(min(a[1], b[1], c[1])), 0)), int(min(np.ceil(max(a[1], b[1], c[1])), H - 1))
        if x0 > x1 or y0 > y1:
            continue
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((b[0] - gx) * (c[1] - gy) - (b[1] - gy) * (c[0] - gx)) / area
        w1 = ((c[0] - gx) * (a[1] - gy) - (c[1] - gy) * (a[0] - gx)) / area
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        # perspective-correct depth
        iz = w0 / zz[0] + w1 / zz[1] + w2 / zz[2]
        zp = 1 / iz
        flat = (gy.astype(np.int64)) * W + gx.astype(np.int64)
        sel = inside & (zp < depth[flat])
        f = flat[sel]
        depth[f] = zp[sel]
        tri_id[f] = t
        pc = np.stack([w0[sel] / zz[0], w1[sel] / zz[1], w2[sel] / zz[2]], -1) * zp[sel][:, None]
        bary[f] = pc
    tris = np.asarray(tris)
    hit = tri_id >= 0
    pos = np.zeros((H * W, 3))
    nrm = np.zeros((H * W, 3))
    tt = tris[tri_id[hit]]
    pos[hit] = np.einsum("nk,nki->ni", bary[hit], np.asarray(points)[tt])
    if vertex_normals is not None:
        nrm[hit] = np.einsum("nk,nki->ni", bary[hit], np.asarray(vertex_normals)[tt])
    else:
        p = np.asarray(points)[tt]
        nrm[hit] = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    nrm[hit] /= np.maximum(np.linalg.norm(nrm[hit], axis=1, keepdims=True), 1e-12)
    return MeshRaster(depth.reshape(H, W), nrm.reshape(H, W, 3), pos.reshape(H, W, 3), tri_id.reshape(H, W))


def vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = np.asarray(points)[tris]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])  # area weighted
    vn = np.zeros_like(np.asarray(points, np.float64))
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def triangulate(face_counts: np.ndarray, face_indices: np.ndarray) -> np.ndarray:
    """Fan-triangulate polygon faces."""
    out, k = [], 0
    for n in np.asarray(face_counts):
        f = face_indices[k : k + n]
        out.extend([f[0], f[i], f[i + 1]] for i in range(1, n - 1))
        k += n
    return np.asarray(out, np.int64).reshape(-1, 3)
