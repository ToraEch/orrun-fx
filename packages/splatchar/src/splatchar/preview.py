# SPDX-License-Identifier: GPL-3.0-or-later
"""A small CPU rasteriser so people and agents can look at anatomy without a GPU.

It draws bones, muscles (as tubes through their round cones) and the skin with a
z-buffer and two lights, orthographic, and writes PNG with the standard library.
It is a checking tool, not the splat renderer: gsplat does that.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from .muscles import MuscleField, deform_skin, pose_world, triangles, vertex_normals

VIEWS = {  # camera direction (looking along), up
    "front": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "back": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "side": (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "top": (np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])),
}
BONE = np.array([0.93, 0.90, 0.80])
SKIN = np.array([0.86, 0.66, 0.55])
BACKGROUND = np.array([0.13, 0.14, 0.16])


def write_png(path: str | Path, rgb: np.ndarray) -> Path:
    """Write an (H, W, 3) float image in 0..1 as an 8-bit PNG."""
    img = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    path = Path(path)
    path.write_bytes(png)
    return path


def _ring_frame(axis):
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    u = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


def tube_mesh(points: np.ndarray, radii: np.ndarray, sides: int = 16):
    """Triangles of a tube through points with radii, closed by flat caps."""
    pts, tris = [], []
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    for k, (p, r) in enumerate(zip(points, radii, strict=True)):
        ax = points[min(k + 1, len(points) - 1)] - points[max(k - 1, 0)]
        u, v = _ring_frame(ax)
        pts.append(p + r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v))
    pts = np.concatenate(pts)
    n = len(points)
    for k in range(n - 1):
        for s in range(sides):
            a, b = k * sides + s, k * sides + (s + 1) % sides
            tris += [[a, b, b + sides], [a, b + sides, a + sides]]
    c0, c1 = len(pts), len(pts) + 1
    pts = np.vstack([pts, points[0], points[-1]])
    last = (n - 1) * sides
    for s in range(sides):
        tris += [[c0, (s + 1) % sides, s], [c1, last + s, last + (s + 1) % sides]]
    return pts, np.array(tris)


def sphere_mesh(c, r, n=10):
    th = np.linspace(0, np.pi, n)
    ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    pts = np.array([[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)] for t in th for p in ph]) * r + c
    tris = []
    m = 2 * n
    for i in range(n - 1):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            tris += [[a, a + m, b], [b, a + m, b + m]]
    return pts, np.array(tris)


def _muscle_color(name: str) -> np.ndarray:
    h = (sum(map(ord, name)) * 0.618) % 1.0
    return np.array([0.62 + 0.25 * h, 0.16 + 0.16 * (1 - h), 0.16 + 0.12 * h])


def rasterize(meshes, view="front", size: int = 512, center=None, extent: float | None = None):
    """meshes: list of (points, tris, rgb or (T,3) per-triangle colours). Orthographic."""
    fwd, up = VIEWS[view] if isinstance(view, str) else (np.asarray(v, np.float64) for v in view)
    fwd = fwd / np.linalg.norm(fwd)
    up = up - (up @ fwd) * fwd
    up = up / np.linalg.norm(up)
    right = np.cross(fwd, up)
    allp = np.concatenate([m[0] for m in meshes])
    if center is None:
        center = 0.5 * (allp.min(0) + allp.max(0))
    if extent is None:
        q = allp - center
        extent = 1.1 * max(np.abs(q @ right).max(), np.abs(q @ up).max())
    scale = size / (2 * extent)
    zbuf = np.full((size, size), np.inf)
    img = np.tile(BACKGROUND, (size, size, 1)).astype(np.float64)
    light = -fwd * 0.55 + up * 0.6 - right * 0.45
    light /= np.linalg.norm(light)
    for pts, tris, col in meshes:
        q = pts - center
        sx = (q @ right) * scale + size / 2
        sy = size / 2 - (q @ up) * scale
        sz = q @ fwd
        p = pts[tris]
        fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        fn = np.where((fn @ fwd)[:, None] > 0, -fn, fn)  # two-sided
        shade = 0.28 + 0.62 * np.clip(fn @ light, 0, 1) + 0.18 * np.clip(-(fn @ fwd), 0, 1) ** 4
        cols = np.broadcast_to(np.asarray(col, np.float64), (len(tris), 3))
        for t, (i, j, k) in enumerate(tris):
            x0, x1 = int(max(min(sx[i], sx[j], sx[k]), 0)), int(min(max(sx[i], sx[j], sx[k]) + 1, size))
            y0, y1 = int(max(min(sy[i], sy[j], sy[k]), 0)), int(min(max(sy[i], sy[j], sy[k]) + 1, size))
            if x0 >= x1 or y0 >= y1:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            d = (sy[j] - sy[k]) * (sx[i] - sx[k]) + (sx[k] - sx[j]) * (sy[i] - sy[k])
            if abs(d) < 1e-12:
                continue
            a = ((sy[j] - sy[k]) * (X - sx[k]) + (sx[k] - sx[j]) * (Y - sy[k])) / d
            b = ((sy[k] - sy[i]) * (X - sx[k]) + (sx[i] - sx[k]) * (Y - sy[k])) / d
            c = 1 - a - b
            inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
            z = a * sz[i] + b * sz[j] + c * sz[k]
            zb = zbuf[y0:y1, x0:x1]
            hit = inside & (z < zb)
            if hit.any():
                zb[hit] = z[hit]
                img[y0:y1, x0:x1][hit] = cols[t] * shade[t]
    return img


def anatomy_meshes(ch, world=None, activations=None, field: MuscleField | None = None, skin: bool = False):
    field = field or MuscleField(ch)
    f = field.at_pose(world, activations)
    meshes = []
    rows_by_owner: dict[str, list[int]] = {}
    for r, o in enumerate(f.owner):
        rows_by_owner.setdefault(o, []).append(r)
    for owner, rows in rows_by_owner.items():
        if owner.startswith("bone:"):
            for r in rows:
                p, t = tube_mesh(np.stack([f.a[r], f.b[r]]), np.array([f.ra[r], f.rb[r]]), 10)
                meshes.append((p, t, BONE))
                for c, rad in ((f.a[r], f.ra[r]), (f.b[r], f.rb[r])):
                    p, t = sphere_mesh(c, rad * 1.15, 6)
                    meshes.append((p, t, BONE))
        else:
            pts = np.vstack([f.a[rows], f.b[rows[-1]]])
            radii = np.r_[f.ra[rows], f.rb[rows[-1]]]
            p, t = tube_mesh(pts, radii, 16)
            meshes.append((p, t, _muscle_color(owner)))
    if skin:
        posed, _ = deform_skin(ch, f_world(ch, world), activations, field)
        meshes.append((posed, triangles(ch.body), SKIN))
    return meshes


def f_world(ch, world):
    return ch.skeleton.bind if world is None else world


def render_anatomy(
    ch,
    out: str | Path,
    poses: list[dict] | None = None,
    view="front",
    size: int = 384,
    center=None,
    extent: float | None = None,
    heat: bool = True,
) -> Path:
    """One row per pose: muscles and bones on the left, skin on the right.
    Each pose is {"angles": {joint: {dof: deg}}, "activations": {muscle: 0..1}}.
    ``view`` is a name in VIEWS or a (look direction, up) pair of vectors."""
    poses = poses or [{}]
    field = MuscleField(ch)
    rest_pts = np.asarray(ch.body.points)
    if center is None:
        center = 0.5 * (rest_pts.min(0) + rest_pts.max(0))
    if extent is None:
        extent = 0.75 * float(np.max(rest_pts.max(0) - rest_pts.min(0)))
    center = np.asarray(center, np.float64)
    rows = []
    for pose in poses:
        world = pose_world(ch, pose.get("angles"))
        act = pose.get("activations")
        inner = rasterize(anatomy_meshes(ch, world, act, field), view, size, center, extent)
        posed, off = deform_skin(ch, world, act, field)
        tris = triangles(ch.body)
        col = SKIN
        if heat:  # tint where muscles push the skin out (red) or let it in (blue), full at 1 cm
            o = np.clip(off[tris].mean(1) / 0.01, -1, 1)[:, None]
            col = (
                SKIN * (1 - np.abs(o) * 0.55) + np.where(o > 0, [0.95, 0.2, 0.15], [0.2, 0.35, 0.95]) * np.abs(o) * 0.55
            )
        outer = rasterize([(posed, tris, col)], view, size, center, extent)
        rows.append(np.concatenate([inner, outer], 1))
    return write_png(out, np.concatenate(rows, 0))


ORGAN = np.array([0.72, 0.42, 0.55])


def _owner_colors(f, pts, tris):
    """Colour each triangle by the field row nearest its centre."""
    from .muscles import round_cone_rows

    c = pts[tris].mean(1)
    best = np.full(len(c), np.inf)
    arg = np.zeros(len(c), np.int64)
    for r0 in range(0, len(f.ra), 256):  # chunks of rows keep memory small for a full body
        sl = slice(r0, r0 + 256)
        d = round_cone_rows(c, f.a[sl], f.b[sl], f.ra[sl], f.rb[sl])
        j = d.argmin(1)
        dj = d[np.arange(len(c)), j]
        better = dj < best
        best[better], arg[better] = dj[better], j[better] + r0
    owner = np.array(f.owner)[arg]
    cols = np.empty((len(tris), 3))
    for name in set(owner):
        sel = owner == name
        cols[sel] = BONE if name.startswith("bone:") else ORGAN if name.startswith("organ:") else _muscle_color(name)
    return cols


def render_field_body(
    ch,
    out,
    poses: list[dict] | None = None,
    view="front",
    size: int = 384,
    voxel: float = 0.006,
    center=None,
    extent=None,
    cutaway: bool = True,
) -> Path:
    """The field body, one row per pose: inside (bones, organs, muscles coloured by part)
    on the left, the skin surface on the right. ``cutaway`` hides the near half of the skin."""
    from .body import BodyField

    poses = poses or [{}]
    bf = BodyField(ch)
    rows = []
    for pose in poses:
        b = bf.at_pose(pose_world(ch, pose.get("angles")), pose.get("activations"))
        ip, iq = b.mesh(voxel, inner=True, project=False)
        op, oq = b.mesh(voxel)
        itri = np.concatenate([iq[:, [0, 1, 2]], iq[:, [0, 2, 3]]])
        otri = np.concatenate([oq[:, [0, 1, 2]], oq[:, [0, 2, 3]]])
        if center is None:
            center = 0.5 * (op.min(0) + op.max(0))
        if extent is None:
            extent = 0.55 * float(np.max(op.max(0) - op.min(0)))
        inner = rasterize([(ip, itri, _owner_colors(b.inner, ip, itri))], view, size, center, extent)
        outer = rasterize([(op, otri, SKIN)], view, size, center, extent)
        rows.append(np.concatenate([inner, outer], 1))
    return write_png(out, np.concatenate(rows, 0))


__all__ = ["render_anatomy", "render_field_body", "rasterize", "write_png", "vertex_normals"]
