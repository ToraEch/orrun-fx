# SPDX-License-Identifier: GPL-3.0-or-later
"""See a field model with no GPU: sphere-trace the exact field, and pick what is under a ray.

``render`` draws the exact surface (true sharp edges, no mesh) with two lights, optionally
tinting each shape so a person or an agent can see which cage, primitive or cutter made
which part. ``pick`` answers "what is under this pixel": the shape behind the point a ray
hits, which is how the click-the-result editing works.
"""

from __future__ import annotations

import numpy as np

from ..preview import write_png

VIEWS = {  # direction the camera looks along, up vector
    "front": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "bottom": ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    "three_quarter": ((-0.55, 0.7, -0.45), (0.0, 0.0, 1.0)),
}
BACKGROUND = np.array([0.012, 0.014, 0.018])
PALETTE = np.array(
    [[0.80, 0.80, 0.82], [0.85, 0.55, 0.35], [0.40, 0.62, 0.85], [0.55, 0.78, 0.45], [0.85, 0.75, 0.35],
     [0.70, 0.50, 0.80], [0.45, 0.80, 0.78], [0.88, 0.45, 0.50]]
)  # fmt: skip


def camera(view, lo, hi, size: int, zoom: float = 1.0):
    fwd, up = VIEWS[view] if isinstance(view, str) else view
    fwd = np.asarray(fwd, np.float64)
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(up, np.float64)
    up = up - (up @ fwd) * fwd
    up /= np.linalg.norm(up)
    right = np.cross(fwd, up)
    center = 0.5 * (np.asarray(lo) + np.asarray(hi))
    radius = 0.5 * float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
    extent = radius / zoom
    return fwd, up, right, center, radius, extent


def rays(view, lo, hi, size: int, zoom: float = 1.0):
    fwd, up, right, center, radius, extent = camera(view, lo, hi, size, zoom)
    s = (np.arange(size) + 0.5) / size * 2 - 1
    xx, yy = np.meshgrid(s, -s)
    o = center + extent * (xx.reshape(-1, 1) * right + yy.reshape(-1, 1) * up) - 2.0 * radius * fwd
    d = np.broadcast_to(fwd, o.shape).copy()
    return o, d, 4.0 * radius


def trace(recipe, o, d, far: float, steps: int = 200, eps: float = 2e-5):
    """Sphere tracing that stays safe on fields that overestimate distance: steps are divided by the
    recipe's Lipschitz bound (round and chamfer blends reach sqrt 2, displacement more), and a step
    that lands inside the solid is bisected back to the surface instead of tunnelling through."""
    L = recipe.lipschitz()
    t = np.zeros(len(o))
    t_prev = np.zeros(len(o))
    alive = np.ones(len(o), bool)
    hit = np.zeros(len(o), bool)
    for _ in range(steps):
        idx = np.nonzero(alive)[0]
        if len(idx) == 0:
            break
        f = recipe.distance(o[idx] + t[idx, None] * d[idx])
        inside = f < -eps * (1 + t[idx])
        if inside.any():  # overshot: bisect between the last outside point and here
            ii = idx[inside]
            a, b = t_prev[ii].copy(), t[ii].copy()
            for _ in range(24):
                m = 0.5 * (a + b)
                fm = recipe.distance(o[ii] + m[:, None] * d[ii])
                a = np.where(fm > 0, m, a)
                b = np.where(fm > 0, b, m)
            t[ii] = 0.5 * (a + b)
            hit[ii] = True
            alive[ii] = False
        rest = ~inside
        jj = idx[rest]
        fr = f[rest]
        h = np.abs(fr) < eps * (1 + t[jj])
        hit[jj[h]] = True
        t_prev[jj] = t[jj]
        t[jj] += np.maximum(fr, 0.0) / L
        gone = h | (t[jj] > far)
        alive[jj[gone]] = False
    return t, hit


def render(
    recipe, path=None, view="three_quarter", size: int = 512, zoom: float = 1.0, by_shape: bool = False,
    color=(0.78, 0.79, 0.82), supersample: int = 1, gpu: bool = False, frame=None,
) -> np.ndarray:  # fmt: skip
    """gpu=True traces and shades with the Warp field (model.gpu); same image within float32."""
    if supersample > 1:
        big = render(recipe, None, view, size * supersample, zoom, by_shape, color, gpu=gpu, frame=frame)
        img = big.reshape(size, supersample, size, supersample, 3).mean((1, 3))
        if path:
            write_png(path, img ** (1 / 2.2))
        return img
    lo, hi = frame_of(recipe, frame)
    o, d, far = rays(view, lo, hi, size, zoom)
    field = None
    if gpu:
        from .gpu import GpuField

        field = GpuField(recipe)
        t, hit = field.trace(o, d, far)
    else:
        t, hit = trace(recipe, o, d, far)
    img = np.tile(BACKGROUND, (size * size, 1))
    if hit.any():
        p = o[hit] + t[hit, None] * d[hit]
        n = field.gradient(p) if field else recipe.gradient(p)
        fwd = d[0]
        _, up, right, *_ = camera(view, lo, hi, size, zoom)
        key = -fwd * 0.5 + up * 0.65 - right * 0.55
        key /= np.linalg.norm(key)
        fill = -fwd * 0.6 - up * 0.2 + right * 0.75
        fill /= np.linalg.norm(fill)
        diff = 0.22 + 0.62 * np.clip(n @ key, 0, 1) + 0.18 * np.clip(n @ fill, 0, 1)
        h = key - fwd
        h /= np.linalg.norm(h)
        spec = 0.35 * np.clip(n @ h, 0, 1) ** 60
        rim = 0.12 * np.clip(1 + n @ fwd, 0, 1) ** 3
        if by_shape:
            base = PALETTE[recipe.evaluate(p)[1] % len(PALETTE)]
        else:
            base = np.broadcast_to(np.asarray(color, np.float64), (len(p), 3))
        img[hit] = base * diff[:, None] + spec[:, None] + rim[:, None]
    img = img.reshape(size, size, 3)
    if path:
        write_png(path, img ** (1 / 2.2))
    return img


def pick(recipe, origin, direction) -> dict:
    """The shape under a ray: {hit, point, normal, shape, distance}."""
    o = np.asarray(origin, np.float64).reshape(1, 3)
    d = np.asarray(direction, np.float64).reshape(1, 3)
    d = d / np.linalg.norm(d)
    lo, hi = recipe.bounds()
    far = float(np.linalg.norm(o[0] - 0.5 * (lo + hi))) + float(np.linalg.norm(hi - lo))
    t, hit = trace(recipe, o, d, far, steps=400, eps=1e-6)
    if not hit[0]:
        return {"hit": False}
    p = o + t[:, None] * d
    shape = recipe.shape_ids()[int(recipe.evaluate(p)[1][0])]
    return {
        "hit": True,
        "point": p[0].round(6).tolist(),
        "normal": recipe.gradient(p)[0].round(6).tolist(),
        "shape": shape,
        "distance": float(t[0]),
    }


def frame_of(recipe, frame=None):
    """The box a view is fitted to: ``frame`` ([lo, hi], as ``render`` reports it) or the model's bounds.
    Passing a render's frame back keeps pixel coordinates valid after edits change the bounds."""
    if frame is not None:
        lo, hi = np.asarray(frame[0], np.float64), np.asarray(frame[1], np.float64)
        return lo, hi
    return recipe.bounds()


def pick_pixel(
    recipe, x: float, y: float, view="three_quarter", size: int = 512, zoom: float = 1.0, frame=None
) -> dict:
    """Pick at pixel (x, y) of a ``render`` with the same view, size, zoom (and frame)."""
    lo, hi = frame_of(recipe, frame)
    fwd, up, right, center, radius, extent = camera(view, lo, hi, size, zoom)
    sx = (x + 0.5) / size * 2 - 1
    sy = -((y + 0.5) / size * 2 - 1)
    o = center + extent * (sx * right + sy * up) - 2.0 * radius * fwd
    return pick(recipe, o, fwd)


def render_surfels(
    s, path=None, view="three_quarter", size: int = 512, center=None, extent=None, color=(0.78, 0.79, 0.82)
):
    """CPU 2D-Gaussian surfel renderer (orthographic): each pixel ray meets each surfel's plane and the
    Gaussian is evaluated there, composited back to front. For checking edges, not for speed."""
    fwd, up = VIEWS[view] if isinstance(view, str) else view
    fwd = np.asarray(fwd, np.float64) / np.linalg.norm(fwd)
    up = np.asarray(up, np.float64)
    up = up - (up @ fwd) * fwd
    up /= np.linalg.norm(up)
    right = np.cross(fwd, up)
    c = s.center
    if center is None:
        center = 0.5 * (c.min(0) + c.max(0))
    center = np.asarray(center, np.float64)
    if extent is None:
        q = c - center
        extent = 1.1 * max(np.abs(q @ right).max(), np.abs(q @ up).max())
    px = 2 * extent / size
    img = np.tile(BACKGROUND, (size, size, 1))
    key = -fwd * 0.5 + up * 0.65 - right * 0.55
    key /= np.linalg.norm(key)
    shade = 0.22 + 0.62 * np.clip(s.normal @ key, 0, 1)
    rel = c - center
    sx = rel @ right / px + size / 2
    sy = size / 2 - rel @ up / px
    depth = rel @ fwd
    reach = 3.0 * s.scale.max(1) / px + 1
    vis = (sx + reach > 0) & (sx - reach < size) & (sy + reach > 0) & (sy - reach < size)
    vis &= np.abs(s.normal @ fwd) > 0.05
    order = np.nonzero(vis)[0][np.argsort(-depth[vis])]
    bt = s.bitangent
    col = np.asarray(color, np.float64)
    for i in order:
        x0, x1 = int(max(sx[i] - reach[i], 0)), int(min(sx[i] + reach[i] + 1, size))
        y0, y1 = int(max(sy[i] - reach[i], 0)), int(min(sy[i] + reach[i] + 1, size))
        if x1 <= x0 or y1 <= y0:
            continue
        xs = (np.arange(x0, x1) + 0.5 - size / 2) * px
        ys = (size / 2 - (np.arange(y0, y1) + 0.5)) * px
        P = center + xs[None, :, None] * right + ys[:, None, None] * up  # points on the image plane
        n = s.normal[i]
        t = ((c[i] - P) @ n) / (fwd @ n)
        X = P + t[..., None] * fwd - c[i]
        u = (X @ s.tangent[i]) / s.scale[i, 0]
        v = (X @ bt[i]) / s.scale[i, 1]
        a = s.opacity[i] * np.exp(-0.5 * (u * u + v * v))
        a = np.where(u * u + v * v < 9.0, a, 0.0)[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + (col * shade[i]) * a
    if path:
        write_png(path, img ** (1 / 2.2))
    return img
