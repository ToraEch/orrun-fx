# SPDX-License-Identifier: GPL-3.0-or-later
"""Brushes: screen-space painting onto the splats under the cursor.

A view is a 4x4 clip matrix (OpenGL style, as Blender's ``region_3d.perspective_matrix``)
plus the viewport size and the eye. Pixels have their origin at the bottom left,
y up (Blender region coordinates). Images are arrays with row 0 at the top.

Only visible splats are painted: the brush splats every splat's depth into a
coarse depth buffer and keeps the splats within a small tolerance of the nearest
surface there, and that face the camera. No proxy mesh is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .noise import sample_image


@dataclass
class ViewCam:
    clip_from_world: np.ndarray  # (4, 4)
    width: int
    height: int
    origin: np.ndarray  # (3,) eye position (any point on the view axis for orthographic)
    forward: np.ndarray  # (3,) unit view direction
    ortho: bool = False

    def __post_init__(self):
        self.clip_from_world = np.asarray(self.clip_from_world, np.float64)
        self.origin = np.asarray(self.origin, np.float64)
        f = np.asarray(self.forward, np.float64)
        self.forward = f / max(np.linalg.norm(f), 1e-12)

    @classmethod
    def from_opencv(cls, K, world_to_camera, width: int, height: int) -> ViewCam:
        """From an OpenCV camera (x right, y down, z forward), as captures.json uses."""
        K, w2c = np.asarray(K, np.float64), np.asarray(world_to_camera, np.float64)
        if w2c.shape == (3, 4):
            w2c = np.vstack([w2c, [0, 0, 0, 1]])
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        P = np.array(
            [
                [2 * fx / width, 0, 2 * cx / width - 1, 0],
                [0, -2 * fy / height, 1 - 2 * cy / height, 0],
                [0, 0, 1, -0.01],
                [0, 0, 1, 0],
            ]
        )
        R, t = w2c[:3, :3], w2c[:3, 3]
        return cls(P @ w2c, width, height, -R.T @ t, R[2])

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(pixels (N, 2) bottom-left origin, depth along the view axis (N,), in front (N,) bool)."""
        p = np.asarray(points, np.float64)
        c = p @ self.clip_from_world[:3, :3].T + self.clip_from_world[:3, 3]
        w = p @ self.clip_from_world[3, :3] + self.clip_from_world[3, 3]
        ok = w > 1e-9
        ws = np.where(ok, w, 1.0)
        px = np.stack([(c[:, 0] / ws + 1) * 0.5 * self.width, (c[:, 1] / ws + 1) * 0.5 * self.height], 1)
        depth = (p - self.origin) @ self.forward
        return px, depth, ok & (depth > 0 if not self.ortho else True)

    def to_viewer(self, points: np.ndarray) -> np.ndarray:
        if self.ortho:
            return np.tile(-self.forward, (len(points), 1))
        d = self.origin - np.asarray(points, np.float64)
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)

    def pixel_size(self, depth: np.ndarray) -> np.ndarray:
        """World size of one pixel at a depth (approximate)."""
        fx = 0.5 * self.width * np.linalg.norm(self.clip_from_world[0, :3])
        if self.ortho:
            return np.full(np.shape(depth), 1.0 / max(fx, 1e-12))
        return np.asarray(depth) / max(fx, 1e-12)


def visible_splats(scene, cam: ViewCam, cell: int = 4, tol: float | None = None) -> np.ndarray:
    """Bool (N,): splats on screen, facing the camera and not hidden behind other splats."""
    pos = scene.draw_positions
    px, depth, front = cam.project(pos)
    on = front & (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
    nrm = scene.draw_normals
    facing = np.einsum("ni,ni->n", nrm, cam.to_viewer(pos)) > 0.0
    cand = on & facing
    if not cand.any():
        return cand
    gw, gh = cam.width // cell + 1, cam.height // cell + 1
    buf = np.full(gw * gh, np.inf)
    idx = np.nonzero(on & (scene.opacity > 0.1))[0]
    # each splat covers its footprint in cells (at least its own cell)
    r_cells = np.clip(scene.radius[idx] / cam.pixel_size(depth[idx]) / cell, 0, 3).astype(np.int64)
    gx, gy = (px[idx, 0] // cell).astype(np.int64), (px[idx, 1] // cell).astype(np.int64)
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            m = (np.abs(dx) <= r_cells) & (np.abs(dy) <= r_cells)
            x, y = gx[m] + dx, gy[m] + dy
            ok = (x >= 0) & (x < gw) & (y >= 0) & (y < gh)
            np.minimum.at(buf, (y[ok] * gw + x[ok]), depth[idx][m][ok])
    j = np.nonzero(cand)[0]
    near = buf[(px[j, 1] // cell).astype(np.int64) * gw + (px[j, 0] // cell).astype(np.int64)]
    if tol is None:
        # surfaces seen at a slant change depth across a cell: allow for that slope
        c = np.clip(np.einsum("ni,ni->n", nrm[j], cam.to_viewer(pos[j])), 0.05, 1.0)
        cell_w = cell * cam.pixel_size(depth[j])
        t = 3.0 * scene.radius[j] + 1e-3 * depth[j] + np.minimum(2.0 * cell_w * np.sqrt(1 - c * c) / c, 20 * cell_w)
    else:
        t = tol
    out = np.zeros(len(scene), bool)
    out[j] = depth[j] <= near + t
    return out


def rest_from_draw(scene, vectors: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Directions at the drawn (posed) placement of splats idx, carried back to rest space."""
    if not scene.is_posed:
        return vectors
    from .scene import quat_to_matrix

    R0, R1 = quat_to_matrix(scene.rotations[idx]), quat_to_matrix(scene.posed_rotations[idx])
    return np.einsum("nij,nj->ni", R0, np.einsum("nji,nj->ni", R1, vectors))


def falloff(t: np.ndarray, hardness: float = 0.5) -> np.ndarray:
    """1 inside ``hardness`` of the radius, smooth to 0 at the rim."""
    h = min(max(float(hardness), 0.0), 0.999)
    x = np.clip((np.asarray(t) - h) / (1 - h), 0, 1)
    return 1 - x * x * (3 - 2 * x)


def brush_weights(
    scene,
    cam: ViewCam,
    center_px,
    radius_px: float,
    strength: float = 1.0,
    hardness: float = 0.5,
    visible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(splat indices, weights) of one brush dab at a pixel."""
    vis = visible_splats(scene, cam) if visible is None else visible
    px, _, _ = cam.project(scene.draw_positions)
    d = np.linalg.norm(px - np.asarray(center_px, np.float64), axis=1) / max(float(radius_px), 1e-6)
    idx = np.nonzero(vis & (d < 1.0))[0]
    return idx, float(strength) * falloff(d[idx], hardness)


def paint_dab(layer, scene, channel: str, value, idx: np.ndarray, w: np.ndarray, erase: bool = False):
    """Paint ``value`` (scalar, RGB or per-splat array for idx) into a paint layer's channel."""
    v = np.asarray(value, np.float64)
    if channel in ("albedo", "normal"):
        width = 3
    elif channel in layer.painted:
        width = 1 if layer.painted[channel].ndim == 1 else layer.painted[channel].shape[1]
    else:
        width = 3 if v.ndim >= 1 and v.shape[-1] == 3 and v.shape != (len(idx),) else 1
    layer.ensure_paint_channel(channel, len(scene), width)
    a = layer.alpha[channel]
    if erase:
        a[idx] *= 1 - w
        return
    v = np.broadcast_to(v, (len(idx), width) if width > 1 else (len(idx),))
    old = layer.painted[channel][idx]
    a_old = a[idx]
    a_new = a_old + w * (1 - a_old)
    keep = a_old * (1 - w) / np.maximum(a_new, 1e-12)
    kw = keep[:, None] if old.ndim == 2 else keep
    layer.painted[channel][idx] = old * kw + v * (1 - kw)
    if channel == "normal":
        p = layer.painted[channel][idx]
        p = np.where(np.linalg.norm(p, axis=1, keepdims=True) > 1e-9, p, scene.normals[idx])
        layer.painted[channel][idx] = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    a[idx] = a_new


def paint_mask_dab(mask, n: int, idx: np.ndarray, w: np.ndarray, erase: bool = False):
    """Paint a paint mask toward 1 (or toward 0 when erasing)."""
    if mask.values is None:
        mask.values = np.zeros(n)
    target = 0.0 if erase else 1.0
    mask.values[idx] += w * (target - mask.values[idx])


def stencil_values(scene, cam: ViewCam, image: np.ndarray, idx: np.ndarray, rect=None) -> np.ndarray:
    """Colours under splats idx from an image laid over the viewport (stencil / projection brush).
    rect = (x0, y0, x1, y1) in pixels (bottom-left origin); default the whole viewport."""
    px, _, _ = cam.project(scene.draw_positions[idx])
    x0, y0, x1, y1 = rect if rect is not None else (0, 0, cam.width, cam.height)
    uv = np.stack([(px[:, 0] - x0) / max(x1 - x0, 1e-9), 1 - (px[:, 1] - y0) / max(y1 - y0, 1e-9)], 1)
    return sample_image(image, uv, wrap=False)


def project_image(
    scene,
    cam: ViewCam,
    image: np.ndarray,
    layer,
    channel: str = "albedo",
    alpha: np.ndarray | None = None,
    min_facing: float = 0.15,
    power: float = 2.0,
    visible: np.ndarray | None = None,
) -> int:
    """Project a whole image through the view onto every visible splat (concept painting).

    Splats that face the camera squarely take the image fully; grazing ones only
    partly, so a later view from their side wins. ``alpha`` (H, W) limits it to a
    cut-out. Returns the number of splats painted."""
    vis = visible_splats(scene, cam) if visible is None else visible
    pos = scene.draw_positions
    px, _, _ = cam.project(pos)
    inside = (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
    idx = np.nonzero(vis & inside)[0]
    facing = np.einsum("ni,ni->n", scene.draw_normals[idx], cam.to_viewer(pos[idx]))
    w = np.clip((facing - min_facing) / (1 - min_facing), 0, 1) ** power
    uv = np.stack([px[idx, 0] / cam.width, 1 - px[idx, 1] / cam.height], 1)
    if alpha is not None:
        w = w * sample_image(alpha, uv, wrap=False)[:, 0]
    keep = w > 1e-4
    idx, w, uv = idx[keep], w[keep], uv[keep]
    vals = sample_image(image, uv, wrap=False)
    vals = vals[:, :3] if channel == "albedo" or channel == "normal" else vals[:, :3].mean(1)
    if channel == "normal":  # a normal map seen from this view: carry it back to the rest pose
        vals = rest_from_draw(scene, vals, idx)
    paint_dab(layer, scene, channel, vals, idx, w)
    return int(len(idx))
