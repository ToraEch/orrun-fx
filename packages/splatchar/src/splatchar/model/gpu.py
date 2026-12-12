# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluate a field model on the GPU with Warp (experiment 5: live speed).

The recipe tree is compiled to a flat program for a small stack machine that every GPU thread runs
for its own point: push a shape's distance, combine the top two with a boolean, shell or offset the
top, push or pop a point transform (transforms on operations, mirror, unrolled array and radial).
Distances match ``Recipe.distance`` (float32 on the GPU); owner tracking and picking stay on the CPU.

Supported: box, sphere, cylinder, torus, capsule, cone, union / intersect / subtract with every
blend, shell, offset, mirror, array, radial, and transforms anywhere. Cages, profiles, groove and
displace raise ``NotImplementedError`` so callers fall back to the CPU.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from . import sdf
from .recipe import BOOLEANS, SHAPES, Recipe

wp.config.log_level = 30  # keep Warp's banner off stdout (JSON CLI / MCP)
wp.config.quiet = True

STACK = 32
vecS = wp.types.vector(length=STACK, dtype=wp.float32)
vecP = wp.types.vector(length=8, dtype=wp.float32)

OP_SHAPE, OP_BOOL, OP_SHELL, OP_OFFSET, OP_XPUSH, OP_XPOP, OP_MIRROR = range(7)
SHAPE_IDS = {"box": 0, "sphere": 1, "cylinder": 2, "torus": 3, "capsule": 4, "cone": 5, "halfspace": 6}
BOOL_IDS = {"union": 0, "intersect": 1, "subtract": 2}
BLEND_IDS = {"sharp": 0, "smooth": 1, "round": 2, "chamfer": 3}


class Program:
    """Flat program: per instruction an int4 (op, a, b, 0), 8 float params, a rotation (applied as
    q = R^T (p - t) / s), a translation and a scale."""

    def __init__(self):
        self.code, self.params, self.rot, self.trans, self.scale = [], [], [], [], []
        self.depth = 0
        self.max_depth = 0
        self.xdepth = 0
        self.max_xdepth = 0

    def emit(self, op, a=0, b=0, params=(), R=None, t=None, s=1.0, push=0, xpush=0):
        p = np.zeros(8, np.float32)
        p[: len(params)] = params
        self.code.append((op, a, b, 0))
        self.params.append(p)
        self.rot.append(np.eye(3) if R is None else np.asarray(R, np.float64))
        self.trans.append(np.zeros(3) if t is None else np.asarray(t, np.float64))
        self.scale.append(float(s))
        self.depth += push
        self.max_depth = max(self.max_depth, self.depth)
        self.xdepth += xpush
        self.max_xdepth = max(self.max_xdepth, self.xdepth)

    def arrays(self, device):
        return (
            wp.array(np.asarray(self.code, np.int32), dtype=wp.vec4i, device=device),
            wp.array(np.asarray(self.params, np.float32), dtype=vecP, device=device),
            wp.array(np.asarray(self.rot, np.float32), dtype=wp.mat33, device=device),
            wp.array(np.asarray(self.trans, np.float32), dtype=wp.vec3, device=device),
            wp.array(np.asarray(self.scale, np.float32), dtype=wp.float32, device=device),
        )


def _xform(t: dict | None):
    if not t:
        return None
    R = sdf.rotation_matrix(t["rotate"]) if "rotate" in t else np.eye(3)
    return R, np.asarray(t.get("translate", (0, 0, 0)), np.float64), float(t.get("scale", 1.0))


def compile_recipe(r: Recipe) -> Program:
    if r.root is None:
        raise ValueError("empty model")
    prog = Program()
    _compile(r, r.root, prog)
    if prog.max_depth > STACK or prog.max_xdepth > 8:
        raise NotImplementedError(
            f"model too deep for the GPU stack ({prog.max_depth} values, {prog.max_xdepth} frames)"
        )
    return prog


def _compile(r: Recipe, nid: str, prog: Program) -> None:
    n = r.nodes[nid]
    k = n["kind"]
    if k in SHAPES:
        if k not in SHAPE_IDS:
            raise NotImplementedError(f"{k} is not on the GPU yet")
        x = _xform(n.get("transform"))
        R, t, s = x if x else (None, None, 1.0)
        prog.emit(OP_SHAPE, SHAPE_IDS[k], 0, _shape_params(n), R, t, s, push=1)
        return
    x = _xform(n.get("transform"))
    if x:
        prog.emit(OP_XPUSH, 0, 0, (), x[0], x[1], x[2], xpush=1)
    if k in BOOLEANS:
        ch = n["children"]
        blend = BLEND_IDS[n.get("blend", "sharp")]
        r_ = float(n.get("radius", 0.0))
        if r_ <= 0:
            blend = 0
        _compile(r, ch[0], prog)
        for c in ch[1:]:
            _compile(r, c, prog)
            prog.emit(OP_BOOL, BOOL_IDS[k], blend, (r_,), push=-1)
    elif k in ("shell", "offset"):
        _compile(r, n["child"], prog)
        if k == "shell":
            prog.emit(OP_SHELL, params=(0.5 * float(n["thickness"]),))
        else:
            prog.emit(OP_OFFSET, params=(float(n["amount"]),))
    elif k == "mirror":
        prog.emit(OP_MIRROR, int(n.get("axis", 0)), xpush=1)
        _compile(r, n["child"], prog)
        prog.emit(OP_XPOP, xpush=-1)
    elif k in ("array", "radial"):
        count = int(n["count"])
        for i in range(count):
            if k == "array":
                R, t = np.eye(3), i * np.asarray(n["step"], np.float64)
            else:
                ang = [0.0, 0.0, 0.0]
                ang[int(n.get("axis", 2))] = -360.0 * i / count
                R, t = sdf.rotation_matrix(ang).T, np.zeros(3)  # R^T p == Rm p
            prog.emit(OP_XPUSH, 0, 0, (), R, t, 1.0, xpush=1)
            _compile(r, n["child"], prog)
            prog.emit(OP_XPOP, xpush=-1)
            if i:
                prog.emit(OP_BOOL, 0, 0, (0.0,), push=-1)
    else:
        raise NotImplementedError(f"{k} is not on the GPU yet")
    if x:
        prog.emit(OP_XPOP, xpush=-1)


def _shape_params(n: dict) -> tuple:
    k = n["kind"]
    if k == "box":
        return (*n["size"], float(n.get("round", 0.0)))
    if k == "sphere":
        return (float(n["radius"]),)
    if k == "cylinder":
        return (float(n["radius"]), float(n["height"]), float(n.get("round", 0.0)))
    if k == "torus":
        return (float(n["major"]), float(n["minor"]))
    if k == "capsule":
        return (*n["a"], *n["b"], float(n["radius"]))
    if k == "cone":
        return (float(n["radius1"]), float(n["radius2"]), float(n["height"]))
    if k == "halfspace":
        nn = np.asarray(n["normal"], np.float64)
        return (*(nn / np.linalg.norm(nn)), float(n.get("offset", 0.0)))
    raise NotImplementedError(k)


# ---------------------------------------------------------------- device code


@wp.func
def _shape(kind: int, q: wp.vec3, p: vecP) -> float:
    if kind == 0:  # box
        rr = wp.min(p[3], wp.min(0.5 * p[0], wp.min(0.5 * p[1], 0.5 * p[2])))
        h = wp.vec3(0.5 * p[0] - rr, 0.5 * p[1] - rr, 0.5 * p[2] - rr)
        d = wp.vec3(wp.abs(q[0]) - h[0], wp.abs(q[1]) - h[1], wp.abs(q[2]) - h[2])
        o = wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))
        return wp.length(o) + wp.min(wp.max(d[0], wp.max(d[1], d[2])), 0.0) - rr
    if kind == 1:  # sphere
        return wp.length(q) - p[0]
    if kind == 2:  # cylinder along z
        rr = wp.min(p[2], wp.min(p[0], 0.5 * p[1]))
        dx = wp.sqrt(q[0] * q[0] + q[1] * q[1]) - (p[0] - rr)
        dz = wp.abs(q[2]) - (0.5 * p[1] - rr)
        ox = wp.max(dx, 0.0)
        oz = wp.max(dz, 0.0)
        return wp.min(wp.max(dx, dz), 0.0) + wp.sqrt(ox * ox + oz * oz) - rr
    if kind == 3:  # torus in xy
        ring = wp.sqrt(q[0] * q[0] + q[1] * q[1]) - p[0]
        return wp.sqrt(ring * ring + q[2] * q[2]) - p[1]
    if kind == 4:  # capsule
        ca = wp.vec3(p[0], p[1], p[2])
        ba = wp.vec3(p[3], p[4], p[5]) - ca
        pa = q - ca
        hc = wp.clamp(wp.dot(pa, ba) / wp.max(wp.dot(ba, ba), 1.0e-18), 0.0, 1.0)
        return wp.length(pa - hc * ba) - p[6]
    if kind == 6:  # half-space: below the plane dot(q, n) = offset
        return q[0] * p[0] + q[1] * p[1] + q[2] * p[2] - p[3]
    # cone, radius1 at -z, radius2 at +z (Quilez)
    r1 = p[0]
    r2 = p[1]
    hh = 0.5 * p[2]
    qx = wp.sqrt(q[0] * q[0] + q[1] * q[1])
    qy = q[2]
    rsel = r2
    if qy < 0.0:
        rsel = r1
    cax = qx - wp.min(qx, rsel)
    cay = wp.abs(qy) - hh
    k2x = r2 - r1
    k2y = 2.0 * hh
    t = wp.clamp(((r2 - qx) * k2x + (hh - qy) * k2y) / (k2x * k2x + k2y * k2y), 0.0, 1.0)
    cbx = qx - r2 + t * k2x
    cby = qy - hh + t * k2y
    s = wp.float32(1.0)
    if cbx < 0.0 and cay < 0.0:
        s = -1.0
    return s * wp.sqrt(wp.min(cax * cax + cay * cay, cbx * cbx + cby * cby))


@wp.func
def _bool(kind: int, blend: int, a: float, b: float, r: float) -> float:
    if kind == 2:  # subtract = intersect(a, -b)
        b = -b
    if kind == 0:  # union
        if blend == 1:
            h = wp.max(r - wp.abs(a - b), 0.0) / r
            return wp.min(a, b) - h * h * r * 0.25
        if blend == 2:
            ux = wp.max(r - a, 0.0)
            uy = wp.max(r - b, 0.0)
            return wp.max(r, wp.min(a, b)) - wp.sqrt(ux * ux + uy * uy)
        if blend == 3:
            return wp.min(wp.min(a, b), (a - r + b) * 0.70710678118654752)
        return wp.min(a, b)
    if blend == 1:
        h = wp.max(r - wp.abs(a - b), 0.0) / r
        return wp.max(a, b) + h * h * r * 0.25
    if blend == 2:
        ux = wp.max(r + a, 0.0)
        uy = wp.max(r + b, 0.0)
        return wp.min(-r, wp.max(a, b)) + wp.sqrt(ux * ux + uy * uy)
    if blend == 3:
        return wp.max(wp.max(a, b), (a + r + b) * 0.70710678118654752)
    return wp.max(a, b)


@wp.func
def field(
    x: wp.vec3,
    code: wp.array(dtype=wp.vec4i),
    params: wp.array(dtype=vecP),
    rot: wp.array(dtype=wp.mat33),
    trans: wp.array(dtype=wp.vec3),
    scale: wp.array(dtype=wp.float32),
) -> float:
    st = vecS()
    sp = wp.int32(0)
    px = vecP()
    py = vecP()
    pz = vecP()
    ps = vecP()
    fp = wp.int32(0)
    p = x
    for i in range(code.shape[0]):
        c = code[i]
        op = c[0]
        if op == 0:  # shape
            q = wp.transpose(rot[i]) * (p - trans[i]) / scale[i]
            st[sp] = _shape(c[1], q, params[i]) * scale[i]
            sp += 1
        elif op == 1:  # boolean of the top two
            st[sp - 2] = _bool(c[1], c[2], st[sp - 2], st[sp - 1], params[i][0])
            sp -= 1
        elif op == 2:  # shell
            st[sp - 1] = wp.abs(st[sp - 1]) - params[i][0]
        elif op == 3:  # offset
            st[sp - 1] = st[sp - 1] - params[i][0]
        elif op == 4:  # push a frame
            px[fp] = p[0]
            py[fp] = p[1]
            pz[fp] = p[2]
            ps[fp] = scale[i]
            fp += 1
            p = wp.transpose(rot[i]) * (p - trans[i]) / scale[i]
        elif op == 5:  # pop a frame: distances in it were in its units
            fp -= 1
            p = wp.vec3(px[fp], py[fp], pz[fp])
            st[sp - 1] = st[sp - 1] * ps[fp]
        else:  # mirror
            px[fp] = p[0]
            py[fp] = p[1]
            pz[fp] = p[2]
            ps[fp] = 1.0
            fp += 1
            p = wp.vec3(p[0], p[1], p[2])
            if c[1] == 0:
                p = wp.vec3(wp.abs(p[0]), p[1], p[2])
            elif c[1] == 1:
                p = wp.vec3(p[0], wp.abs(p[1]), p[2])
            else:
                p = wp.vec3(p[0], p[1], wp.abs(p[2]))
    return st[0]


@wp.kernel
def _eval_kernel(
    pts: wp.array(dtype=wp.vec3),
    code: wp.array(dtype=wp.vec4i),
    params: wp.array(dtype=vecP),
    rot: wp.array(dtype=wp.mat33),
    trans: wp.array(dtype=wp.vec3),
    scale: wp.array(dtype=wp.float32),
    out: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    out[i] = field(pts[i], code, params, rot, trans, scale)


@wp.kernel
def _trace_kernel(
    origin: wp.array(dtype=wp.vec3),
    direction: wp.vec3,
    far: float,
    lip: float,
    eps: float,
    steps: int,
    code: wp.array(dtype=wp.vec4i),
    params: wp.array(dtype=vecP),
    rot: wp.array(dtype=wp.mat33),
    trans: wp.array(dtype=wp.vec3),
    scale: wp.array(dtype=wp.float32),
    t_out: wp.array(dtype=wp.float32),
    hit_out: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    o = origin[i]
    t = wp.float32(0.0)
    tp = wp.float32(0.0)
    hit = wp.int32(0)
    for _ in range(steps):
        f = field(o + t * direction, code, params, rot, trans, scale)
        tol = eps * (1.0 + t)
        if f < -tol:  # overshot: bisect back to the surface
            a = tp
            b = t
            for _k in range(24):
                m = 0.5 * (a + b)
                if field(o + m * direction, code, params, rot, trans, scale) > 0.0:
                    a = m
                else:
                    b = m
            t = 0.5 * (a + b)
            hit = 1
            break
        if wp.abs(f) < tol:
            hit = 1
            break
        tp = t
        t += wp.max(f, 0.0) / lip
        if t > far:
            break
    t_out[i] = t
    hit_out[i] = hit


class GpuField:
    """A compiled recipe on a Warp device. ``distance`` and ``gradient`` take and return numpy."""

    def __init__(self, recipe: Recipe, device: str | None = None):
        wp.init()
        self.recipe = recipe
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.program = compile_recipe(recipe)
        self.arrays = self.program.arrays(self.device)

    def distance(self, p: np.ndarray) -> np.ndarray:
        pts = wp.array(np.asarray(p, np.float32), dtype=wp.vec3, device=self.device)
        out = wp.empty(len(p), dtype=wp.float32, device=self.device)
        wp.launch(_eval_kernel, len(p), [pts, *self.arrays, out], device=self.device)
        return out.numpy().astype(np.float64)

    def gradient(self, p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
        p = np.asarray(p, np.float64)
        d = self.distance((p[None] + eps * k[:, None]).reshape(-1, 3)).reshape(4, len(p))
        g = np.einsum("kn,kj->nj", d, k)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)

    def trace(self, o: np.ndarray, d: np.ndarray, far: float, steps: int = 200, eps: float = 2e-5):
        """Same algorithm as ``view.trace``; every ray shares one direction (orthographic views)."""
        n = len(o)
        t = wp.empty(n, dtype=wp.float32, device=self.device)
        h = wp.empty(n, dtype=wp.int32, device=self.device)
        wp.launch(
            _trace_kernel,
            n,
            [
                wp.array(np.asarray(o, np.float32), dtype=wp.vec3, device=self.device),
                wp.vec3(*np.asarray(d[0], np.float32)),
                float(far),
                float(self.recipe.lipschitz()),
                float(eps),
                int(steps),
                *self.arrays,
                t,
                h,
            ],
            device=self.device,
        )
        return t.numpy().astype(np.float64), h.numpy().astype(bool)
