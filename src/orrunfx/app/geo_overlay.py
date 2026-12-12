# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewport draws for the displayed node and template nodes (the display and template flags).

Pure NumPy, shared by the GPU and the software viewport: polygon faces as triangles, edges as line
segments, loose points as small crosses, and objects (points with a ``scale`` attribute and no faces)
as wire boxes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.geometry import Geometry

MAX_DRAW_POINTS = 2_000_000
MAX_CROSSES = 200_000


@dataclass
class OverlayMesh:
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint32))
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # pairs of points
    crosses: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # loose point positions
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # box edges, pairs
    label: str = ""


def _box_edges() -> np.ndarray:
    c = [np.array([x, y, z], np.float32) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    out = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(c[i] != c[j]) == 1:
                out += [c[i], c[j]]
    return np.array(out, np.float32)


BOX_EDGES = _box_edges()  # 12 edges of the unit cube [-1, 1]^3 as 24 points


def build(geo: Geometry | None, label: str = "") -> OverlayMesh | None:
    """The drawable pieces of a geometry, or None when there is nothing to draw."""
    if geo is None or geo.count("point") == 0:
        return None
    m = OverlayMesh(label=label)
    P = np.ascontiguousarray(geo.P[:MAX_DRAW_POINTS], np.float32)
    m.points = P
    if geo.count("prim"):
        tris, _ = geo.triangles()
        tris = tris[(tris < len(P)).all(axis=1)] if len(tris) else tris
        m.tris = np.ascontiguousarray(tris, np.uint32)
        m.edges = prim_edges(geo, len(P))
    used = np.zeros(geo.count("point"), dtype=bool)
    if len(geo.vertex_point):
        used[geo.vertex_point] = True
    loose = np.nonzero(~used[:len(P)])[0]
    if geo.has_attrib("point", "scale") and geo.attrib("point", "scale").shape[1:] == (3,):
        s = np.asarray(geo.attrib("point", "scale")[loose], np.float32)
        c = P[loose]
        m.boxes = (BOX_EDGES[None, :, :] * s[:, None, :] + c[:, None, :]).reshape(-1, 3)[:MAX_CROSSES * 24]
    else:
        m.crosses = P[loose][:MAX_CROSSES]
    return m


def prim_edges(geo: Geometry, npts: int) -> np.ndarray:
    """Each polygon's and polyline's edges once, as pairs of positions."""
    starts, ends = geo.prim_start[:-1], geo.prim_start[1:]
    sizes = ends - starts
    a_list, b_list = [], []
    vp = geo.vertex_point
    for k in np.unique(sizes):
        if k < 2:
            continue
        prims = np.nonzero(sizes == k)[0]
        idx = vp[starts[prims][:, None] + np.arange(k)]  # (m, k)
        a, b = idx[:, :-1], idx[:, 1:]
        closed = geo.prim_closed[prims]
        a_list.append(a.ravel())
        b_list.append(b.ravel())
        if closed.any() and k > 2:
            a_list.append(idx[closed, -1])
            b_list.append(idx[closed, 0])
    if not a_list:
        return np.zeros((0, 3), np.float32)
    a, b = np.concatenate(a_list), np.concatenate(b_list)
    pairs = np.unique(np.sort(np.stack([a, b], axis=1), axis=1), axis=0)
    pairs = pairs[(pairs < npts).all(axis=1)]
    return np.ascontiguousarray(geo.P[pairs.ravel()], np.float32)


def crosses(points: np.ndarray, size: float) -> np.ndarray:
    """Three short axis lines through each point (line pairs), ``size`` long."""
    if not len(points):
        return np.zeros((0, 3), np.float32)
    h = size / 2
    offs = np.array([[-h, 0, 0], [h, 0, 0], [0, -h, 0], [0, h, 0], [0, 0, -h], [0, 0, h]], np.float32)
    return (points[:, None, :] + offs[None, :, :]).reshape(-1, 3).astype(np.float32)


def thick_line_tris(vp: np.ndarray, pts: np.ndarray, width_px: float, w_px: float, h_px: float) -> np.ndarray:
    """Screen-space thick lines: each segment (pairs in ``pts``) becomes two triangles ``width_px`` wide in
    device pixels, as NDC positions (x, y, z) to draw with an identity view-projection. Core-profile OpenGL
    only promises 1 px lines, far too thin on a 4K screen, so handles and overlays are drawn this way.
    Segments crossing the camera plane are cut at it; segments fully behind it are dropped."""
    if len(pts) < 2:
        return np.zeros((0, 3), np.float32)
    p = np.asarray(pts, np.float64).reshape(-1, 2, 3)
    h4 = np.concatenate([p, np.ones((*p.shape[:2], 1))], axis=2) @ vp.T  # clip space (n, 2, 4)
    near = 1e-5
    a, b = h4[:, 0], h4[:, 1]
    keep = (a[:, 3] > near) | (b[:, 3] > near)
    a, b = a[keep], b[keep]
    for x, y in ((a, b), (b, a)):  # pull the end behind the camera onto the near plane
        behind = x[:, 3] <= near
        if behind.any():
            t = (near - x[behind, 3]) / (y[behind, 3] - x[behind, 3])
            x[behind] = x[behind] + (y[behind] - x[behind]) * t[:, None]
    na, nb = a[:, :3] / a[:, 3:4], b[:, :3] / b[:, 3:4]
    d = (nb[:, :2] - na[:, :2]) * np.array([w_px, h_px]) / 2  # direction in pixels
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    d = np.where(ln > 1e-9, d / np.where(ln > 1e-9, ln, 1), np.array([1.0, 0.0]))
    n = np.stack([-d[:, 1], d[:, 0]], axis=1) * (width_px / 2)  # half width, pixels
    off = np.concatenate([n * 2 / np.array([w_px, h_px]), np.zeros((len(n), 1))], axis=1)
    ext = np.concatenate([d * (width_px / 2) * 2 / np.array([w_px, h_px]), np.zeros((len(n), 1))], axis=1)
    na, nb = na - ext, nb + ext  # square caps, so joints of a box have no notches
    q = np.stack([na - off, na + off, nb + off, na - off, nb + off, nb - off], axis=1)
    return np.ascontiguousarray(q.reshape(-1, 3), np.float32)
