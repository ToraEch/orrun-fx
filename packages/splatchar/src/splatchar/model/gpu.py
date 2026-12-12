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
SHAPE_IDS = {"box": 0, "sphere": 1, "cylinder": 2, "torus": 3, "capsule": 4, "cone": 5, "halfspace": 6, "edge": 7}
SHAPE_RIM = 8  # an edge node on a cylinder's rim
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
        if k == "edge":
            kind, params, R, t = _edge_params(r, n)
            prog.emit(OP_SHAPE, kind, 0, params, R, t, 1.0, push=1)
            return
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


def _edge_params(r: Recipe, n: dict):
    """An edge node, resolved against the faces it follows as they are now, in its own frame."""
    rad_ = float(n["radius"])
    blend = BLEND_IDS[n.get("mode", "round")]
    convex = 1.0 if n.get("convex", True) else 0.0
    rim = r.rim_geometry(n)
    if rim is not None:
        plane, wall, centre, axis, rad, n0, p0 = rim
        R = _frame_z(axis)
        c = centre + ((p0 - centre) @ axis) * axis
        sw = -1.0 if wall.get("inside") else 1.0
        return SHAPE_RIM, (float(np.sign(n0 @ axis)), rad, sw, rad_, blend, convex), R, c
    E, d, n0, n1, s0, s1 = r.edge_geometry(n)
    inward = -(n0 + n1) if convex else n0 + n1
    inward = inward / np.linalg.norm(inward)
    R = np.stack([d, inward, np.cross(d, inward)], 1)
    a0, a1 = R.T @ n0, R.T @ n1
    t = E + 0.5 * (s0 + s1) * d
    return SHAPE_IDS["edge"], (a0[1], a0[2], a1[1], a1[2], max(s1 - s0, 1e-9), rad_, blend, convex), R, t


def _frame_z(z: np.ndarray) -> np.ndarray:
    z = z / np.linalg.norm(z)
    x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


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
def _edge_profile(h0: float, h1: float, blend: int, r: float, convex: float) -> float:
    if convex > 0.5:  # material to take away: inside both faces, outside their blended intersection
        return wp.max(wp.max(h0, h1), -_bool(1, blend, h0, h1, r))
    return wp.max(_bool(0, blend, h0, h1, r), -wp.min(h0, h1))  # material to add in the corner


@wp.func
def _box_sd(q: wp.vec3, h: wp.vec3) -> float:
    d = wp.vec3(wp.abs(q[0]) - h[0], wp.abs(q[1]) - h[1], wp.abs(q[2]) - h[2])
    o = wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))
    return wp.length(o) + wp.min(wp.max(d[0], wp.max(d[1], d[2])), 0.0)


@wp.func
def _shape(kind: int, q: wp.vec3, p: vecP) -> float:
    if kind == 7:  # straight edge in its frame (x along the edge)
        h0 = q[1] * p[0] + q[2] * p[1]
        h1 = q[1] * p[2] + q[2] * p[3]
        body = _edge_profile(h0, h1, wp.int32(p[6]), p[5], p[7])
        return wp.max(body, _box_sd(q, wp.vec3(0.5 * p[4], 2.0 * p[5], 2.0 * p[5])))
    if kind == 8:  # circular rim in the cylinder's frame (z along its axis, origin on the flat face)
        h0 = q[2] * p[0]
        dr = wp.sqrt(q[0] * q[0] + q[1] * q[1]) - p[1]
        body = _edge_profile(h0, dr * p[2], wp.int32(p[4]), p[3], p[5])
        return wp.max(body, wp.sqrt(h0 * h0 + dr * dr) - 2.5 * p[3])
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
            n_bisect = wp.int32(24)  # runtime bound: no unrolling of the inlined field
            for _k in range(n_bisect):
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


# ---------------------------------------------------------------- dual contouring on the GPU


@wp.kernel
def _grid_kernel(
    origin: wp.vec3,
    voxel: float,
    ny: int,
    nz: int,
    code: wp.array(dtype=wp.vec4i),
    params: wp.array(dtype=vecP),
    rot: wp.array(dtype=wp.mat33),
    trans: wp.array(dtype=wp.vec3),
    scale: wp.array(dtype=wp.float32),
    out: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    ix = i // (ny * nz)
    iy = (i // nz) % ny
    iz = i % nz
    x = origin + voxel * wp.vec3(float(ix), float(iy), float(iz))
    out[i] = field(x, code, params, rot, trans, scale)


@wp.func
def _corner(D: wp.array(dtype=wp.float32), ix: int, iy: int, iz: int, ny: int, nz: int) -> float:
    return D[(ix * ny + iy) * nz + iz]


@wp.kernel
def _active_kernel(D: wp.array(dtype=wp.float32), ny: int, nz: int, active: wp.array(dtype=wp.int8)):
    """Cell (cx, cy, cz) of an (nx-1)(ny-1)(nz-1) grid is active when its corners change sign."""
    c = wp.tid()
    cy_n = ny - 1
    cz_n = nz - 1
    cx = c // (cy_n * cz_n)
    cy = (c // cz_n) % cy_n
    cz = c % cz_n
    n_in = wp.int32(0)
    for k in range(8):
        if _corner(D, cx + (k & 1), cy + ((k >> 1) & 1), cz + ((k >> 2) & 1), ny, nz) < 0.0:
            n_in += 1
    if n_in > 0 and n_in < 8:
        active[c] = wp.int8(1)


@wp.kernel
def _vertex_kernel(
    cells: wp.array(dtype=wp.int32),
    D: wp.array(dtype=wp.float32),
    ny: int,
    nz: int,
    origin: wp.vec3,
    voxel: float,
    sharp: int,
    svd_tol: float,
    code: wp.array(dtype=wp.vec4i),
    params: wp.array(dtype=vecP),
    rot: wp.array(dtype=wp.mat33),
    trans: wp.array(dtype=wp.vec3),
    scale: wp.array(dtype=wp.float32),
    verts: wp.array(dtype=wp.vec3),
):
    """One vertex per active cell: exact zero crossings on its sign-changing edges (bisection on the
    field), normals by finite differences, then the QEF minimiser with a truncated SVD around the mass
    point, clamped to the (slightly padded) cell. Same as model.contour, in float32."""
    t = wp.tid()
    c = cells[t]
    cy_n = ny - 1
    cz_n = nz - 1
    cx = c // (cy_n * cz_n)
    cy = (c // cz_n) % cy_n
    cz = c % cz_n
    base = origin + voxel * wp.vec3(float(cx), float(cy), float(cz))
    A = wp.mat33(0.0)
    bb = wp.vec3(0.0)
    msum = wp.vec3(0.0)
    cnt = wp.float32(0.0)
    e = wp.float32(1.0e-5)
    n_edges = wp.int32(12)  # a runtime bound keeps Warp from unrolling (and inlining the field 200 times)
    n_bisect = wp.int32(12)
    for edge in range(n_edges):
        axis = edge // 4
        u = edge % 4
        a0 = wp.vec3i(0, 0, 0)
        o1 = (axis + 1) % 3
        o2 = (axis + 2) % 3
        a0[o1] = u & 1
        a0[o2] = (u >> 1) & 1
        a1 = wp.vec3i(a0[0], a0[1], a0[2])
        a1[axis] = 1
        fa = _corner(D, cx + a0[0], cy + a0[1], cz + a0[2], ny, nz)
        fb = _corner(D, cx + a1[0], cy + a1[1], cz + a1[2], ny, nz)
        if (fa < 0.0) == (fb < 0.0):
            continue
        pa = base + voxel * wp.vec3(float(a0[0]), float(a0[1]), float(a0[2]))
        step = wp.vec3(0.0)
        step[axis] = voxel
        t0 = wp.float32(0.0)
        t1 = wp.float32(1.0)
        f0 = fa
        for _k in range(n_bisect):
            tm = 0.5 * (t0 + t1)
            fm = field(pa + tm * step, code, params, rot, trans, scale)
            if (fm < 0.0) == (f0 < 0.0):
                t0 = tm
                f0 = fm
            else:
                t1 = tm
        x = pa + (0.5 * (t0 + t1)) * step
        d0 = field(x + e * wp.vec3(1.0, -1.0, -1.0), code, params, rot, trans, scale)
        d1 = field(x + e * wp.vec3(-1.0, -1.0, 1.0), code, params, rot, trans, scale)
        d2 = field(x + e * wp.vec3(-1.0, 1.0, -1.0), code, params, rot, trans, scale)
        d3 = field(x + e * wp.vec3(1.0, 1.0, 1.0), code, params, rot, trans, scale)
        g = d0 * wp.vec3(1.0, -1.0, -1.0) + d1 * wp.vec3(-1.0, -1.0, 1.0)
        g = g + d2 * wp.vec3(-1.0, 1.0, -1.0) + d3 * wp.vec3(1.0, 1.0, 1.0)
        n = wp.normalize(g)
        A = A + wp.outer(n, n)
        bb = bb + n * wp.dot(n, x)
        msum = msum + x
        cnt += 1.0
    mass = msum / wp.max(cnt, 1.0)
    v = mass
    if sharp == 1:
        rhs = bb - A * mass
        U = wp.mat33()
        s = wp.vec3()
        V = wp.mat33()
        wp.svd3(A, U, s, V)
        smax = wp.max(s[0], wp.max(s[1], s[2]))
        inv = wp.vec3(0.0)
        for k in range(3):
            if s[k] > svd_tol * smax:
                inv[k] = 1.0 / s[k]
        ut = wp.transpose(U) * rhs
        dx = V * wp.vec3(ut[0] * inv[0], ut[1] * inv[1], ut[2] * inv[2])
        v = mass + dx
        lo = base - 0.5 * voxel * wp.vec3(1.0, 1.0, 1.0)
        hi = base + 1.5 * voxel * wp.vec3(1.0, 1.0, 1.0)
        v = wp.vec3(wp.clamp(v[0], lo[0], hi[0]), wp.clamp(v[1], lo[1], hi[1]), wp.clamp(v[2], lo[2], hi[2]))
    verts[t] = v


def contour_gpu(
    g: GpuField, lo, hi, voxel: float, mode: str = "sharp", svd_tol: float = 0.1, max_cells: int = 400_000_000
) -> tuple[np.ndarray, np.ndarray]:
    """``model.contour`` on the GPU: the grid, the active cells and every vertex are computed in Warp;
    only the quad list is assembled on the CPU. Memory is per grid point (4 bytes) and per cell (1 byte),
    plus per active cell, so grids far past the CPU limit fit."""
    from .contour import grid_for

    origin, (nx, ny, nz) = grid_for(lo, hi, voxel)
    if nx * ny * nz > max_cells:
        raise ValueError(
            f"voxel {voxel * 1000:.3g} mm needs {nx * ny * nz / 1e6:.0f}M grid points; use a coarser voxel"
        )
    dev = g.device
    D = wp.empty(nx * ny * nz, dtype=wp.float32, device=dev)
    wp.launch(_grid_kernel, nx * ny * nz, [wp.vec3(*origin.astype(np.float32)), float(voxel), ny, nz, *g.arrays, D],
              device=dev)  # fmt: skip
    ncell = (nx - 1) * (ny - 1) * (nz - 1)
    act = wp.zeros(ncell, dtype=wp.int8, device=dev)
    wp.launch(_active_kernel, ncell, [D, ny, nz, act], device=dev)
    cells = np.flatnonzero(act.numpy()).astype(np.int32)
    if len(cells) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    verts_d = wp.empty(len(cells), dtype=wp.vec3, device=dev)
    wp.launch(_vertex_kernel, len(cells), [
        wp.array(cells, dtype=wp.int32, device=dev), D, ny, nz, wp.vec3(*origin.astype(np.float32)), float(voxel),
        1 if mode == "sharp" else 0, float(svd_tol), *g.arrays, verts_d,
    ], device=dev)  # fmt: skip
    verts = verts_d.numpy().astype(np.float64)
    inside = (D.numpy() < 0).reshape(nx, ny, nz)
    # cell id -> vertex index, as a sorted lookup (no dense per-cell array)
    quads = []
    cdims = np.array([nx - 1, ny - 1, nz - 1])
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        s0 = inside[tuple(sl0)]
        cross = s0 != inside[tuple(sl1)]
        idx = np.argwhere(cross)
        if len(idx) == 0:
            continue
        o1, o2 = [a for a in range(3) if a != axis]
        ring = []
        for d1, d2 in ((0, 0), (-1, 0), (-1, -1), (0, -1)):
            c = idx.copy()
            c[:, o1] += d1
            c[:, o2] += d2
            ring.append(c)
        valid = np.ones(len(idx), bool)
        for c in ring:
            valid &= (c >= 0).all(1) & (c < cdims).all(1)
        ids = np.stack([(c[valid][:, 0] * cdims[1] + c[valid][:, 1]) * cdims[2] + c[valid][:, 2] for c in ring], 1)
        q = np.searchsorted(cells, ids)
        flip = s0[tuple(idx[valid].T)] ^ (axis == 1)
        quads.append(np.where(flip[:, None], q, q[:, ::-1]))
    if not quads:
        return verts, np.zeros((0, 3), np.int64)
    from .contour import _split_quads

    q = np.concatenate(quads)
    tris = _split_quads(q, verts, g.distance)
    used, tris = np.unique(tris, return_inverse=True)  # cells reached only by edges on the grid border
    return verts[used], tris.reshape(-1, 3)
