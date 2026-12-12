# SPDX-License-Identifier: GPL-3.0-or-later
"""Painting a polygon mesh: every UDIM texel becomes a paint sample.

``TexelScene`` is a ``PaintScene`` whose samples are the texels of the mesh's UDIM tiles
instead of splats. Each texel gets the surface point it covers, the interpolated normal
and the UV tangent frame, and a flat footprint one texel wide, so it looks to the layer
stack, the masks, the bakes and the brushes exactly like a flat surfel. That is how mesh
and splat painting stay at feature parity: there is one set of layers, masks, generators
and brushes, and two kinds of sample to run them on.

Texture maps come out of ``to_images`` (one image per tile and channel, with the empty
texels round each UV island filled outward so mip maps and filtering do not pull in the
background) and ``write_maps`` (EXR linear, or PNG).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .scene import PaintScene


def udim_tile(u, v) -> np.ndarray:
    """UDIM tile number of uv coordinates (1001 is u, v in [0, 1))."""
    return 1001 + np.floor(np.asarray(u)).astype(np.int64) + 10 * np.floor(np.asarray(v)).astype(np.int64)


def tile_origin(tile: int) -> tuple[int, int]:
    t = int(tile) - 1001
    return t % 10, t // 10


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    from .demo import matrix_to_quat as m2q

    return m2q(R)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, np.float64)
    f = np.asarray(faces, np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # area weighted
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return _unit(n)


def corner_uvs(faces: np.ndarray, uvs: np.ndarray, uv_faces: np.ndarray | None = None) -> np.ndarray:
    """(F, 3, 2) uv per triangle corner from per-vertex uvs, or uvs indexed by uv_faces (seams)."""
    uvs = np.asarray(uvs, np.float64)
    if uvs.ndim == 3:
        return uvs
    idx = np.asarray(faces if uv_faces is None else uv_faces, np.int64)
    return uvs[idx]


@dataclass
class Texels:
    """Where each texel lands on the mesh."""

    tile: np.ndarray  # (N,) UDIM tile number
    row: np.ndarray  # (N,) image row (0 = top)
    col: np.ndarray  # (N,) image column
    tri: np.ndarray  # (N,) triangle index
    bary: np.ndarray  # (N, 3) barycentric weights in that triangle


def rasterize_uv(faces: np.ndarray, uv: np.ndarray, resolution, chunk: int = 20000) -> Texels:
    """Texel centres inside each triangle's uv footprint.

    ``uv`` is (F, 3, 2); ``resolution`` an int, or a dict tile -> int. A triangle belongs to
    the tile its centroid is in (UDIM islands do not cross tile borders)."""
    cent = uv.mean(1)
    tri_tile = udim_tile(cent[:, 0], cent[:, 1])
    res_of = (
        (lambda t: int(resolution.get(int(t), resolution.get(str(int(t)), 1024))))
        if isinstance(resolution, dict)
        else (lambda t: int(resolution))
    )
    out = {k: [] for k in ("tile", "row", "col", "tri", "bary")}
    for tile in np.unique(tri_tile):
        R = res_of(tile)
        ou, ov = tile_origin(tile)
        ids = np.nonzero(tri_tile == tile)[0]
        # texel space: x = (u - ou) * R, y = (v - ov) * R; texel centres at i + 0.5
        p = (uv[ids] - np.array([ou, ov], np.float64)) * R
        lo = np.clip(np.floor(p.min(1) - 0.5).astype(np.int64), 0, R - 1)
        hi = np.clip(np.ceil(p.max(1) - 0.5).astype(np.int64), 0, R - 1)
        for a in range(0, len(ids), chunk):
            s = slice(a, a + chunk)
            wx, wy = hi[s, 0] - lo[s, 0] + 1, hi[s, 1] - lo[s, 1] + 1
            cnt = wx * wy
            rep = np.repeat(np.arange(len(cnt)), cnt)
            k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            ix = lo[s, 0][rep] + k % wx[rep]
            iy = lo[s, 1][rep] + k // wx[rep]
            P = p[s][rep]
            q = np.stack([ix + 0.5, iy + 0.5], 1)
            v0, v1, v2 = P[:, 0], P[:, 1], P[:, 2]
            d = (v1[:, 1] - v2[:, 1]) * (v0[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (v0[:, 1] - v2[:, 1])
            ok_d = np.abs(d) > 1e-12
            d = np.where(ok_d, d, 1.0)
            b0 = ((v1[:, 1] - v2[:, 1]) * (q[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (q[:, 1] - v2[:, 1])) / d
            b1 = ((v2[:, 1] - v0[:, 1]) * (q[:, 0] - v2[:, 0]) + (v0[:, 0] - v2[:, 0]) * (q[:, 1] - v2[:, 1])) / d
            b2 = 1 - b0 - b1
            eps = -1e-7
            inside = ok_d & (b0 >= eps) & (b1 >= eps) & (b2 >= eps)
            out["tile"].append(np.full(inside.sum(), tile))
            out["row"].append(R - 1 - iy[inside])
            out["col"].append(ix[inside])
            out["tri"].append(ids[s][rep][inside])
            out["bary"].append(np.stack([b0, b1, b2], 1)[inside])
    cat = {k: (np.concatenate(v) if v else np.zeros((0, 3) if k == "bary" else 0)) for k, v in out.items()}
    # texels on a shared edge fall in two triangles: keep one
    key = (cat["tile"].astype(np.int64) * 65536 + cat["row"]) * 65536 + cat["col"]
    _, first = np.unique(key, return_index=True)
    first.sort()
    return Texels(**{k: (v[first] if len(v) else v) for k, v in cat.items()})


@dataclass
class TexelScene(PaintScene):
    """A mesh to paint. Samples are UDIM texels; see the module notes."""

    mesh_vertices: np.ndarray | None = None  # (V, 3) rest pose
    mesh_faces: np.ndarray | None = None  # (F, 3)
    mesh_uv: np.ndarray | None = None  # (F, 3, 2) uv per corner
    tiles: dict = field(default_factory=dict)  # tile -> resolution
    texel_tile: np.ndarray | None = None
    texel_row: np.ndarray | None = None
    texel_col: np.ndarray | None = None
    texel_tri: np.ndarray | None = None
    texel_bary: np.ndarray | None = None

    @classmethod
    def from_mesh(
        cls,
        vertices,
        faces,
        uvs,
        uv_faces=None,
        resolution=1024,
        normals=None,
        name: str = "mesh",
    ) -> TexelScene:
        """A paint scene from a triangle mesh with UVs (one texel sample per covered texel)."""
        V = np.asarray(vertices, np.float64)
        Fc = np.asarray(faces, np.int64)
        uv = corner_uvs(Fc, uvs, uv_faces)
        tx = rasterize_uv(Fc, uv, resolution)
        vn = vertex_normals(V, Fc) if normals is None else _unit(np.asarray(normals, np.float64))
        f = Fc[tx.tri]
        b = tx.bary
        pos = np.einsum("nk,nkd->nd", b, V[f])
        nrm = _unit(np.einsum("nk,nkd->nd", b, vn[f]))
        # per-triangle uv tangent frame
        e1, e2 = V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]]
        d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        sgn = np.where(det < 0, -1.0, 1.0)
        det = np.where(np.abs(det) > 1e-20, det, 1e-20)
        T = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
        t = T[tx.tri]
        t = t - (t * nrm).sum(1, keepdims=True) * nrm
        bad = np.linalg.norm(t, axis=1) < 1e-12
        if bad.any():  # degenerate uvs: any tangent
            helper = np.where(np.abs(nrm[bad, 2:3]) < 0.9, [[0.0, 0, 1]], [[1.0, 0, 0]])
            t[bad] = np.cross(helper, nrm[bad])
        t = _unit(t)
        bt = np.cross(nrm, t)  # right-handed frame; mirrored uvs keep their sign in meta
        rot = matrix_to_quat(np.stack([t, bt, nrm], 2))
        # footprint: world size of one texel on its triangle
        area3 = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        res_t = np.array([_res(resolution, tl) for tl in udim_tile(*uv.mean(1).T)], np.float64)
        area_uv = 0.5 * np.abs(det) * res_t**2
        size = np.sqrt(area3 / np.maximum(area_uv, 1e-20))[tx.tri]
        scales = np.stack([0.5 * size, 0.5 * size, np.zeros_like(size)], 1)
        tiles = {int(tl): _res(resolution, tl) for tl in np.unique(tx.tile)}
        sc = cls(
            pos,
            rot,
            scales,
            np.ones(len(pos)),
            meta={"name": name, "kind": "mesh", "domain": "texels", "tiles": {str(k): v for k, v in tiles.items()}},
            mesh_vertices=V,
            mesh_faces=Fc,
            mesh_uv=uv,
            tiles=tiles,
            texel_tile=tx.tile,
            texel_row=tx.row,
            texel_col=tx.col,
            texel_tri=tx.tri,
            texel_bary=b,
        )
        sc.base["normal"] = nrm.copy()
        sc.uv = np.einsum("nk,nkd->nd", b, uv[tx.tri])
        sc.meta["uv_mirrored"] = int((sgn[tx.tri] < 0).sum())
        return sc

    # ------------------------------------------------------------ bakes on the mesh
    def make_bake(self, name: str, **kw) -> np.ndarray:
        """A bake for the texels, made on the mesh vertices and interpolated (fast, smooth).
        curvature, ao, cavity and thickness; position and world_normal are exact per texel."""
        from .bake import bake_ao, bake_curvature

        V, Fc = self.mesh_vertices, self.mesh_faces
        vn = vertex_normals(V, Fc)
        edge = float(kw.get("edge_width", 0.01))
        if name == "position":
            lo, hi = self.positions.min(0), self.positions.max(0)
            return ((self.positions - lo) / np.maximum(hi - lo, 1e-12)).mean(1)
        if name == "world_normal":
            return self.normals[:, 2] * 0.5 + 0.5
        dense = _densify(V, Fc, self.radius)
        P = np.concatenate([V, dense[0]])
        N = np.concatenate([vn, dense[1]])
        if name == "curvature":
            v = bake_curvature(P, N, edge_width=edge)
        elif name == "cavity":
            v = np.maximum(-bake_curvature(P, N, edge_width=float(kw.get("edge_width", 0.003))), 0)
        elif name == "ao":
            v = bake_ao(P, N, distance=kw.get("distance"), rays=int(kw.get("rays", 24)))
        elif name == "thickness":
            # rays into the surface: thin parts (ears, fingers, nostrils) hit the far side quickly
            # 1 = thick, 0 = thin
            ext = float((V.max(0) - V.min(0)).max())
            v = bake_ao(P, -N, distance=kw.get("distance") or 0.05 * ext, rays=int(kw.get("rays", 16)))
        else:
            raise ValueError(f"no mesh bake named {name!r}")
        return np.einsum("nk,nk->n", self.texel_bary, v[: len(V)][Fc[self.texel_tri]])

    # ------------------------------------------------------------ images
    def to_images(self, values: np.ndarray, pad: int = 8, background=0.0) -> dict[int, np.ndarray]:
        """Per-texel values (N,) or (N, C) -> {tile: (R, R[, C]) image}, islands padded by ``pad`` texels."""
        v = np.asarray(values, np.float64)
        out = {}
        for tile, R in self.tiles.items():
            m = self.texel_tile == tile
            shape = (R, R) + v.shape[1:]
            img = np.full(shape, background, np.float64)
            cov = np.zeros((R, R), bool)
            img[self.texel_row[m], self.texel_col[m]] = v[m]
            cov[self.texel_row[m], self.texel_col[m]] = True
            out[tile] = dilate(img, cov, pad)
        return out

    def from_images(self, images: dict) -> np.ndarray:
        """{tile: image} -> per-texel values (texel centres sample their own pixel)."""
        first = next(iter(images.values()))
        first = np.asarray(first)
        out = np.zeros((len(self),) + first.shape[2:])
        for tile, img in images.items():
            img = np.asarray(img, np.float64)
            m = self.texel_tile == int(tile)
            if not m.any():
                continue
            R = self.tiles[int(tile)]
            if img.shape[0] != R:  # other resolution: bilinear at the texel uv
                from .noise import sample_image

                ou, ov = tile_origin(int(tile))
                uvl = np.stack([self.uv[m, 0] - ou, 1 - (self.uv[m, 1] - ov)], 1)
                s = sample_image(img, uvl, wrap=False)
                out[m] = s if out.ndim == 2 else s[:, 0]
            else:
                out[m] = img[self.texel_row[m], self.texel_col[m]]
        return out

    def tangent_normals(self, normals: np.ndarray) -> np.ndarray:
        """World shading normals -> tangent-space normal map values (OpenGL convention, +y up)."""
        R = self.frames
        return np.einsum("nji,nj->ni", R, np.asarray(normals, np.float64))

    def write_maps(
        self,
        out_dir,
        channels: dict[str, np.ndarray] | None = None,
        fmt: str = "exr",
        pattern: str = "{name}_{channel}.{tile}.{ext}",
        pad: int = 8,
    ) -> dict[str, dict[int, str]]:
        """Write every channel as UDIM maps. EXR keeps linear values (albedo in linear ACEScg,
        normal in tangent space). PNG writes albedo in sRGB 8-bit and the rest 16-bit."""
        from .colors import acescg_to_srgb
        from .exr import write_exr
        from .layers import evaluate

        ch = evaluate(self) if channels is None else channels
        out_dir = Path(out_dir)
        written: dict[str, dict[int, str]] = {}
        name = self.meta.get("name", "mesh")
        for cname, vals in ch.items():
            v = np.asarray(vals, np.float64)
            if cname == "normal":
                v = self.tangent_normals(v) * 0.5 + 0.5
            elif cname == "albedo" and fmt == "png":
                v = acescg_to_srgb(np.clip(v, 0, None))
            imgs = self.to_images(v, pad=pad, background=0.5 if cname == "normal" else 0.0)
            written[cname] = {}
            for tile, img in imgs.items():
                p = out_dir / pattern.format(name=name, channel=cname, tile=tile, ext=fmt)
                if fmt == "exr":
                    write_exr(p, img, half=cname != "position")
                else:
                    _write_png(p, img, bits=8 if cname == "albedo" else 16)
                written[cname][tile] = str(p)
        return written

    # ------------------------------------------------------------ project file
    def _extra_arrays(self) -> dict:
        return {
            "texels__mesh_vertices": self.mesh_vertices,
            "texels__mesh_faces": self.mesh_faces,
            "texels__mesh_uv": self.mesh_uv,
            "texels__tile": self.texel_tile,
            "texels__row": self.texel_row,
            "texels__col": self.texel_col,
            "texels__tri": self.texel_tri,
            "texels__bary": self.texel_bary,
        }

    @classmethod
    def _from_extra(cls, sc: PaintScene, extra: dict) -> TexelScene:
        tiles = {int(k): int(v) for k, v in sc.meta.get("tiles", {}).items()}
        t = cls(
            sc.positions,
            sc.rotations,
            sc.scales,
            sc.opacity,
            base=sc.base,
            bakes=sc.bakes,
            layers=sc.layers,
            meta=sc.meta,
            posed_positions=sc.posed_positions,
            posed_rotations=sc.posed_rotations,
            mesh_vertices=extra["mesh_vertices"],
            mesh_faces=extra["mesh_faces"].astype(np.int64),
            mesh_uv=extra["mesh_uv"],
            tiles=tiles,
            texel_tile=extra["tile"].astype(np.int64),
            texel_row=extra["row"].astype(np.int64),
            texel_col=extra["col"].astype(np.int64),
            texel_tri=extra["tri"].astype(np.int64),
            texel_bary=extra["bary"],
        )
        t.uv = sc.uv
        return t


def read_obj(path):
    """(vertices, triangles, uvs, uv triangles) of a Wavefront OBJ (polygons fan-triangulated)."""
    V, VT, F, FT = [], [], [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "v":
                V.append([float(x) for x in t[1:4]])
            elif t[0] == "vt":
                VT.append([float(x) for x in t[1:3]])
            elif t[0] == "f":
                vs = [c.split("/") for c in t[1:]]
                vi = [int(c[0]) for c in vs]
                ti = [int(c[1]) if len(c) > 1 and c[1] else 0 for c in vs]
                for k in range(1, len(vs) - 1):
                    F.append([vi[0], vi[k], vi[k + 1]])
                    FT.append([ti[0], ti[k], ti[k + 1]])
    V, VT = np.asarray(V, np.float64), np.asarray(VT, np.float64)
    F, FT = np.asarray(F, np.int64), np.asarray(FT, np.int64)
    F = np.where(F < 0, F + len(V), F - 1)
    if not len(VT) or (FT == 0).any():
        raise ValueError(f"{path} has faces without uvs; unwrap it first")
    FT = np.where(FT < 0, FT + len(VT), FT - 1)
    return V, F, VT, FT


def _res(resolution, tile) -> int:
    if isinstance(resolution, dict):
        return int(resolution.get(int(tile), resolution.get(str(int(tile)), 1024)))
    return int(resolution)


def _densify(V, Fc, radius, max_points: int = 400_000):
    """Extra points inside large triangles, so voxel bakes see a closed surface."""
    e = np.linalg.norm(V[Fc[:, 1]] - V[Fc[:, 0]], axis=1)
    h = float(np.median(e)) if len(e) else 0.0
    if h <= 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    pts = []
    for b in ((1 / 3, 1 / 3, 1 / 3), (2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3)):
        pts.append(np.einsum("k,fkd->fd", np.asarray(b), V[Fc]))
    fn = _unit(np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]]))
    P = np.concatenate(pts)[:max_points]
    N = np.concatenate([fn] * 4)[:max_points]
    return P, N


def dilate(img: np.ndarray, covered: np.ndarray, passes: int) -> np.ndarray:
    """Grow island colours outward by up to ``passes`` texels (the average of covered neighbours)."""
    img = img.copy()
    cov = covered.copy()
    for _ in range(int(passes)):
        acc = np.zeros_like(img)
        cnt = np.zeros(cov.shape)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            c = np.roll(np.roll(cov, dy, 0), dx, 1)
            v = np.roll(np.roll(img, dy, 0), dx, 1)
            cnt += c
            acc += v * (c[..., None] if img.ndim == 3 else c)
        grow = (~cov) & (cnt > 0)
        if not grow.any():
            break
        img[grow] = (acc / np.maximum(cnt, 1)[..., None] if img.ndim == 3 else acc / np.maximum(cnt, 1))[grow]
        cov |= grow
    return img


def _write_png(path, img: np.ndarray, bits: int = 8):
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = np.clip(np.asarray(img, np.float64), 0, 1)
    if bits == 8 or v.ndim == 3:
        # Pillow has no 16-bit RGB PNG: colour maps are 8-bit, scalar maps 16-bit grey
        a = (v * 255 + 0.5).astype(np.uint8)
        Image.fromarray(a, "RGB" if a.ndim == 3 else "L").save(path)
    else:
        Image.fromarray((v * 65535 + 0.5).astype(np.uint16)).save(path)
    return path
