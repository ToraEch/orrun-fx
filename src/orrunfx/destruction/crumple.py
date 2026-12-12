# SPDX-License-Identifier: GPL-3.0-or-later
"""Plastic metal crumple (D4): thin sheet steel, aluminium and titanium plates that dent, fold and tear.

A plate is a triangle mesh of its mid-surface. Each step (XPBD, Müller et al. 2020; Gauss-Seidel over colour
groups, so runs repeat exactly):

* **Stretch** keeps every edge at its rest length with the membrane stiffness ``E t``. Past the yield strain
  ``sigma_y / E`` the rest length grows with it (the sheet stretches for good), and the yield strain rises with
  the plastic strain (linear work hardening up to ``ultimate`` at ``tear_strain``), so a dent spreads out
  instead of drawing into a tight cup.
* **Bend** keeps the angle across every inner edge at its rest angle with the plate's bending stiffness
  ``D = E t^3 / 12 (1 - nu^2)`` (discrete shells: ``k = 3 |e|^2 D / (A1 + A2)``). Past the yield angle
  ``theta_y = kappa_y h_e`` (yield curvature ``kappa_y = 2 sigma_y / (E t)``, ``h_e = (A1 + A2) / 3|e|``) the
  rest angle follows: the dent stays when the load goes (perfectly plastic in bending).
* **Welds** hold chosen edge vertices to the world (a plate welded into its frame). Each weld point holds
  ``weld_strength`` (N per metre of seam) times its share of the seam and lets go past it, so a hard hit
  tears the plate out of its frame weld by weld.
* **Contact** with the ground and with colliders from other solvers (rigid boxes and pieces, through the
  coupler), with friction; the push on each collider is summed for two-way coupling.

Real steel is far stiffer than any explicit step can follow; XPBD's compliance form stays stable at any
stiffness, and the substep count sets how closely the plate follows it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp


@dataclass
class SheetMaterial:
    name: str
    density: float  # kg/m^3
    youngs: float  # Pa
    poisson: float
    yield_stress: float  # Pa
    tear_strain: float  # stretch at which a weld or the sheet itself gives
    sound: str
    ultimate: float = 0.0  # Pa, stress at tear_strain (linear strain hardening from yield to here)


SHEETS = {
    "sheet_steel": SheetMaterial("sheet_steel", 7850.0, 200e9, 0.29, 250e6, 0.25, "steel", 400e6),
    "aluminium": SheetMaterial("aluminium", 2700.0, 69e9, 0.33, 95e6, 0.15, "aluminium", 110e6),
    "titanium": SheetMaterial("titanium", 4500.0, 110e9, 0.34, 830e6, 0.20, "titanium", 900e6),
}


def sheet_material(name: str) -> SheetMaterial:
    try:
        return SHEETS[name]
    except KeyError:
        raise ValueError(f"metal sheet material must be one of {list(SHEETS)}") from None


# ---------------------------------------------------------------------------------------------------- kernels
@wp.kernel
def _predict(x: wp.array[wp.vec3], v: wp.array[wp.vec3], x_prev: wp.array[wp.vec3], inv_m: wp.array[float],
             g: wp.vec3, dt: float):
    i = wp.tid()
    x_prev[i] = x[i]
    if inv_m[i] == 0.0:
        return
    v[i] = v[i] + g * dt
    x[i] = x[i] + v[i] * dt


@wp.kernel
def _stretch(ids: wp.array[wp.int32], ea: wp.array[wp.int32], eb: wp.array[wp.int32], rest: wp.array[float],
             comp: wp.array[float], lam: wp.array[float], x: wp.array[wp.vec3], inv_m: wp.array[float], dt: float):
    t = wp.tid()
    e = ids[t]
    a = ea[e]
    b = eb[e]
    w = inv_m[a] + inv_m[b]
    if w == 0.0:
        return
    d = x[a] - x[b]
    ln = wp.length(d)
    if ln < 1.0e-12:
        return
    n = d / ln
    c = ln - rest[e]
    at = comp[e] / (dt * dt)
    dl = (-c - at * lam[e]) / (w + at)
    lam[e] = lam[e] + dl
    x[a] = x[a] + n * (dl * inv_m[a])
    x[b] = x[b] - n * (dl * inv_m[b])


@wp.func
def _dihedral(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3):
    e = x1 - x0
    n1 = wp.cross(x2 - x0, x2 - x1)
    n2 = wp.cross(x3 - x1, x3 - x0)
    l1 = wp.length(n1)
    l2 = wp.length(n2)
    le = wp.length(e)
    if l1 < 1.0e-14 or l2 < 1.0e-14 or le < 1.0e-12:
        return 0.0
    m1 = n1 / l1
    m2 = n2 / l2
    return wp.atan2(wp.dot(wp.cross(m1, m2), e / le), wp.dot(m1, m2))


@wp.kernel
def _bend(ids: wp.array[wp.int32], quad: wp.array[wp.vec4i], rest: wp.array[float], comp: wp.array[float],
          lam: wp.array[float], x: wp.array[wp.vec3], inv_m: wp.array[float], dt: float):
    t = wp.tid()
    h = ids[t]
    q = quad[h]
    x0 = x[q[0]]
    x1 = x[q[1]]
    x2 = x[q[2]]
    x3 = x[q[3]]
    e = x1 - x0
    le = wp.length(e)
    n1 = wp.cross(x2 - x0, x2 - x1)
    n2 = wp.cross(x3 - x1, x3 - x0)
    s1 = wp.dot(n1, n1)
    s2 = wp.dot(n2, n2)
    if le < 1.0e-12 or s1 < 1.0e-24 or s2 < 1.0e-24:
        return
    a = n1 / s1
    b = n2 / s2
    # gradients of the dihedral angle (Bridson et al. 2003, sign checked against finite differences)
    g2 = -le * a
    g3 = -le * b
    g0 = -(wp.dot(x2 - x1, e) / le * a + wp.dot(x3 - x1, e) / le * b)
    g1 = wp.dot(x2 - x0, e) / le * a + wp.dot(x3 - x0, e) / le * b
    th = _dihedral(x0, x1, x2, x3)
    c = th - rest[h]
    if c > 3.14159265:
        c = c - 6.2831853
    if c < -3.14159265:
        c = c + 6.2831853
    w = (inv_m[q[0]] * wp.dot(g0, g0) + inv_m[q[1]] * wp.dot(g1, g1) + inv_m[q[2]] * wp.dot(g2, g2)
         + inv_m[q[3]] * wp.dot(g3, g3))
    at = comp[h] / (dt * dt)
    if w + at < 1.0e-20:
        return
    dl = (-c - at * lam[h]) / (w + at)
    lam[h] = lam[h] + dl
    x[q[0]] = x0 + g0 * (dl * inv_m[q[0]])
    x[q[1]] = x1 + g1 * (dl * inv_m[q[1]])
    x[q[2]] = x2 + g2 * (dl * inv_m[q[2]])
    x[q[3]] = x3 + g3 * (dl * inv_m[q[3]])


@wp.kernel
def _welds(vid: wp.array[wp.int32], target: wp.array[wp.vec3], limit: wp.array[float], broken: wp.array[wp.int32],
           x: wp.array[wp.vec3], inv_m: wp.array[float], dt: float, force: wp.array[float],
           events: wp.array[wp.int32], step: int):
    k = wp.tid()
    if broken[k] != 0:
        return
    i = vid[k]
    d = x[i] - target[k]
    # the force it takes to hold the vertex here this substep: m |d| / dt^2
    f = force[k] + wp.length(d) / (wp.max(inv_m[i], 1.0e-12) * dt * dt)  # summed over this substep's passes
    force[k] = f
    if f > limit[k]:
        broken[k] = 1
        events[k] = step
        return
    x[i] = target[k]


@wp.func
def _hull_push(p: wp.vec3, xf: wp.transform, planes: wp.array[wp.vec4], pr: wp.vec2i, pad: float):
    """(push out of the padded convex solid, along its outward normal) for a point inside it, else zero. The
    solid is its face planes n . q <= d in its own frame (boxes are six planes)."""
    q = wp.transform_point(wp.transform_inverse(xf), p)
    depth = float(-1.0e30)
    nl = wp.vec3(0.0, 0.0, 1.0)
    for k in range(pr[1]):
        pl = planes[pr[0] + k]
        nk = wp.vec3(pl[0], pl[1], pl[2])
        dk = wp.dot(nk, q) - pl[3] - pad
        if dk > depth:
            depth = dk
            nl = nk
    if depth >= 0.0:
        return wp.vec3(0.0)
    return wp.quat_rotate(wp.transform_get_rotation(xf), nl * (-depth))


@wp.kernel
def _collide(x: wp.array[wp.vec3], x_prev: wp.array[wp.vec3], inv_m: wp.array[float], origin: wp.vec3, floor: float,
             pad: float,
             mu: float, n_box: int, box_q: wp.array[wp.transform], planes: wp.array[wp.vec4], prange: wp.array[wp.vec2i],
             box_qd: wp.array[wp.spatial_vector], dt: float, acc_f: wp.array[wp.vec3], acc_t: wp.array[wp.vec3]):
    i = wp.tid()
    if inv_m[i] == 0.0:
        return
    p = x[i]
    # ground
    if p[2] < floor + pad:
        move = p - x_prev[i]
        tang = wp.vec3(move[0], move[1], 0.0)
        pen = floor + pad - p[2]
        tl = wp.length(tang)
        if tl > 0.0:
            tang = tang * (wp.max(tl - mu * pen, 0.0) / tl)
        p = wp.vec3(x_prev[i][0] + tang[0], x_prev[i][1] + tang[1], floor + pad)
    for k in range(n_box):
        push = _hull_push(p + origin, box_q[k], planes, prange[k], pad)
        pl = wp.length(push)
        if pl > 0.0:
            n = push / pl
            # move with the box's surface (friction) and out of it
            r = p + origin - wp.transform_get_translation(box_q[k])
            vb = wp.spatial_top(box_qd[k]) + wp.cross(wp.spatial_bottom(box_qd[k]), r)
            rel = (p - x_prev[i]) - vb * dt
            rt = rel - wp.dot(rel, n) * n
            rtl = wp.length(rt)
            fric = wp.vec3(0.0)
            if rtl > 0.0:
                fric = -rt * (wp.min(mu * pl, rtl) / rtl)
            dp = push + fric
            p = p + dp
            # the sheet's push back on the box: momentum the vertex took, as a force over this substep
            fb = -dp / (inv_m[i] * dt * dt)
            wp.atomic_add(acc_f, k, fb)
            wp.atomic_add(acc_t, k, wp.cross(r, fb))
    x[i] = p


@wp.kernel
def _velocity(x: wp.array[wp.vec3], x_prev: wp.array[wp.vec3], v: wp.array[wp.vec3], inv_m: wp.array[float],
              inv_dt: float, damp: float):
    i = wp.tid()
    if inv_m[i] == 0.0:
        v[i] = wp.vec3(0.0)
        return
    v[i] = (x[i] - x_prev[i]) * inv_dt * damp


@wp.kernel
def _yield_stretch(ea: wp.array[wp.int32], eb: wp.array[wp.int32], rest: wp.array[float], x: wp.array[wp.vec3],
                   strain_y0: wp.array[float], hardening: wp.array[float], plastic: wp.array[float]):
    e = wp.tid()
    ln = wp.length(x[ea[e]] - x[eb[e]])
    r = rest[e]
    s = ln / r - 1.0
    strain_y = strain_y0[e] + hardening[e] * plastic[e]  # work hardening: the more it has flowed, the harder
    if s > strain_y:
        nr = ln / (1.0 + strain_y)
        plastic[e] = plastic[e] + (nr - r) / r
        rest[e] = nr
    elif s < -strain_y:
        nr = ln / (1.0 - strain_y)
        plastic[e] = plastic[e] + (r - nr) / r
        rest[e] = nr


@wp.kernel
def _yield_bend(quad: wp.array[wp.vec4i], rest: wp.array[float], theta_y: wp.array[float], x: wp.array[wp.vec3],
                plastic: wp.array[float], work: wp.array[float], moment_y: wp.array[float]):
    h = wp.tid()
    q = quad[h]
    th = _dihedral(x[q[0]], x[q[1]], x[q[2]], x[q[3]])
    c = th - rest[h]
    if c > 3.14159265:
        c = c - 6.2831853
    if c < -3.14159265:
        c = c + 6.2831853
    ty = theta_y[h]
    if c > ty:
        d = c - ty
        rest[h] = rest[h] + d
        plastic[h] = plastic[h] + d
        work[h] = work[h] + moment_y[h] * d
    elif c < -ty:
        d = -c - ty
        rest[h] = rest[h] - d
        plastic[h] = plastic[h] + d
        work[h] = work[h] + moment_y[h] * d


# ---------------------------------------------------------------------------------------------------- meshes
def plate_mesh(width: float, height: float, resolution: float) -> tuple[np.ndarray, np.ndarray]:
    """A flat plate in its own x-y plane, centred, as triangles about ``resolution`` across (alternating
    diagonals, so it has no built-in fold direction)."""
    nx = max(2, int(math.ceil(width / resolution)))
    ny = max(2, int(math.ceil(height / resolution)))
    xs = np.linspace(-width / 2, width / 2, nx + 1)
    ys = np.linspace(-height / 2, height / 2, ny + 1)
    v = np.array([[x, y, 0.0] for y in ys for x in xs])
    f = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i, (j + 1) * (nx + 1) + i + 1
            if (i + j) % 2 == 0:
                f += [(a, b, d), (a, d, c)]
            else:
                f += [(a, b, c), (b, d, c)]
    return v, np.array(f, np.int64)


def edges_and_hinges(f: np.ndarray):
    """Unique edges (E, 2) and, for every inner edge, the hinge quad (x0, x1, x2, x3): its two ends and the
    opposite corners of its two triangles."""
    opp: dict[tuple[int, int], list[int]] = {}
    for tri in f:
        for k in range(3):
            a, b, c = int(tri[k]), int(tri[(k + 1) % 3]), int(tri[(k + 2) % 3])
            opp.setdefault((min(a, b), max(a, b)), []).append((a, b, c))
    edges = np.array(list(opp.keys()), np.int64)
    quads = []
    for (_a, _b), sides in opp.items():
        if len(sides) == 2:
            (a, b, c), (_, _, d) = sides
            quads.append((a, b, c, d))  # triangle (a, b, c) and its neighbour with corner d
    return edges, np.array(quads, np.int64).reshape(-1, 4)


def colour(pairs: np.ndarray, n_vertices: int) -> list[np.ndarray]:
    """Greedy colouring of constraints (rows of vertex ids) so that no two of one colour share a vertex."""
    groups: list[list[int]] = []
    used: list[set[int]] = []
    for i, row in enumerate(pairs):
        s = {int(v) for v in row}
        for g, u in zip(groups, used, strict=True):
            if not (s & u):
                g.append(i)
                u |= s
                break
        else:
            groups.append([i])
            used.append(set(s))
    return [np.array(g, np.int32) for g in groups]


# ---------------------------------------------------------------------------------------------------- the sheet
class CrumpleSheets:
    """All metal sheets of one solver, on the device."""

    def __init__(self, sheets: list[dict], device: str, floor_z: float, gravity, stretch_yield: float = 0.0,
                 iterations: int = 12, friction: float = 0.4, damping: float = 0.0):
        """``sheets``: dicts with name, vertices (world, (n, 3)), faces, thickness, material (SheetMaterial),
        welds (vertex ids held to the world), weld_strength (N/m; 0 = never lets go), velocity."""
        self.device = device
        self.iterations = iterations
        self.floor = float(floor_z)
        self.g = wp.vec3(*[float(v) for v in gravity])
        self.friction = float(friction)
        self.damping = float(damping)
        self.stretch_yield = float(stretch_yield)
        xs, fs, inv_m, v0 = [], [], [], []
        edges, quads, e_comp, b_comp, b_ty, b_my = [], [], [], [], [], []
        e_y0, e_hard = [], []
        weld_v, weld_lim = [], []
        self.ranges: dict[str, tuple[int, int, int, int]] = {}  # name -> (first vertex, count, first face, faces)
        self.thickness: dict[str, float] = {}
        self.materials: dict[str, SheetMaterial] = {}
        n0 = f0 = 0
        for sh in sheets:
            v = np.asarray(sh["vertices"], float)
            f = np.asarray(sh["faces"], np.int64)
            mat: SheetMaterial = sh["material"]
            t = float(sh["thickness"])
            area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
            m = np.zeros(len(v))
            for k in range(3):
                np.add.at(m, f[:, k], area * mat.density * t / 3.0)
            im = np.where(m > 0, 1.0 / np.maximum(m, 1e-12), 0.0)
            e, q = edges_and_hinges(f)
            ln = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
            k_mem = mat.youngs * t  # N/m per edge (membrane)
            e_comp += list(1.0 / np.full(len(e), k_mem))
            ey = max(mat.yield_stress / mat.youngs, self.stretch_yield)
            e_y0 += [ey] * len(e)
            e_hard += [max(mat.ultimate - mat.yield_stress, 0.0) / max(mat.tear_strain, 1e-6) / mat.youngs] * len(e)
            D = mat.youngs * t ** 3 / (12.0 * (1.0 - mat.poisson ** 2))
            kappa_y = 2.0 * mat.yield_stress / (mat.youngs * t)
            m_y = mat.yield_stress * t * t / 4.0  # plastic moment per metre of hinge (rectangular section)
            kb, per_curv = _calibrated_hinges(v, f, q, D)
            for j, (a, b, _c, _d) in enumerate(q):
                le = np.linalg.norm(v[b] - v[a])
                b_comp.append(1.0 / kb[j])
                b_ty.append(kappa_y * per_curv[j])  # the hinge yields when the plate reaches its yield curvature
                b_my.append(m_y * le)
            edges.append(e + n0)
            quads.append(q + n0)
            xs.append(v)
            fs.append(f + n0)
            inv_m.append(im)
            v0.append(np.tile(np.asarray(sh.get("velocity", (0, 0, 0)), float), (len(v), 1)))
            welds = np.asarray(sh.get("welds", []), np.int64)
            if len(welds):
                seam = float(sh.get("weld_spacing", 0.0)) or float(np.mean(ln))
                lim = sh.get("weld_strength", 0.0) * seam
                weld_v += list(welds + n0)
                weld_lim += [lim if lim > 0 else 1e30] * len(welds)
            self.ranges[sh["name"]] = (n0, len(v), f0, len(f))
            self.thickness[sh["name"]] = t
            self.materials[sh["name"]] = mat
            n0 += len(v)
            f0 += len(f)
        self.count = n0
        x = np.vstack(xs) if xs else np.zeros((0, 3))
        # positions are stored about the sheets' middle: float32 keeps sub-micron steps there (a substep moves a
        # vertex by g dt^2 ~ 0.5 um, below float32's step at a few metres from the world origin)
        self.origin = x.mean(axis=0) if len(x) else np.zeros(3)
        x = x - self.origin
        self.floor_local = self.floor - float(self.origin[2])
        self.faces = np.vstack(fs) if fs else np.zeros((0, 3), np.int64)
        self.edges = np.vstack(edges) if edges else np.zeros((0, 2), np.int64)
        self.quads = np.vstack(quads) if quads else np.zeros((0, 4), np.int64)
        self._x0 = x.copy()
        self._v0 = np.vstack(v0) if v0 else np.zeros((0, 3))
        self._rest_len = np.linalg.norm(x[self.edges[:, 0]] - x[self.edges[:, 1]], axis=1)
        self._rest_ang = np.array([_dihedral_np(*x[q]) for q in self.quads])

        def arr(a, dtype):
            np_t = np.int32 if dtype in (wp.int32, wp.vec4i) else np.float32
            return wp.array(np.asarray(a, np_t), dtype=dtype, device=device)

        self.x = arr(x, wp.vec3)
        self.x_prev = arr(x, wp.vec3)
        self.v = arr(self._v0, wp.vec3)
        im_all = np.concatenate(inv_m) if inv_m else np.zeros(0)
        self.inv_m = arr(im_all, float)
        self.ea = arr(self.edges[:, 0], wp.int32)
        self.eb = arr(self.edges[:, 1], wp.int32)
        self.rest_len = arr(self._rest_len, float)
        self.e_comp = arr(e_comp, float)
        self.e_y0 = arr(e_y0, float)
        self.e_hard = arr(e_hard, float)
        self.quad = arr(self.quads, wp.vec4i)
        self.rest_ang = arr(self._rest_ang, float)
        self.b_comp = arr(b_comp, float)
        self.theta_y = arr(b_ty, float)
        self.moment_y = arr(b_my, float)
        self.e_lam = wp.zeros(len(self.edges), dtype=float, device=device)
        self.b_lam = wp.zeros(len(self.quads), dtype=float, device=device)
        self.e_plastic = wp.zeros(len(self.edges), dtype=float, device=device)
        self.b_plastic = wp.zeros(len(self.quads), dtype=float, device=device)
        self.b_work = wp.zeros(len(self.quads), dtype=float, device=device)
        self.e_colours = [wp.array(c, dtype=wp.int32, device=device) for c in colour(self.edges, n0)]
        self.b_colours = [wp.array(c, dtype=wp.int32, device=device) for c in colour(self.quads, n0)]
        self.weld_v = arr(weld_v, wp.int32)
        self.weld_target = arr(x[np.asarray(weld_v, np.int64)] if weld_v else np.zeros((0, 3)), wp.vec3)
        self.weld_limit = arr(weld_lim, float)
        self.weld_broken = wp.zeros(len(weld_v), dtype=wp.int32, device=device)
        self.weld_force = wp.zeros(len(weld_v), dtype=float, device=device)
        self.weld_event = wp.full(len(weld_v), -1, dtype=wp.int32, device=device)
        self.step_count = 0
        self.set_boxes(None)

    # -- colliders --------------------------------------------------------------------------------------
    def set_boxes(self, colliders) -> None:
        """Colliders from other solvers: boxes, or convex solids when they carry face planes (fracture pieces)."""
        dev = self.device
        to = lambda a: a if a.device == dev else a.to(dev)  # noqa: E731
        if colliders is None or colliders.count == 0:
            self.n_box = 0
            self.box_q = wp.zeros(1, dtype=wp.transform, device=dev)
            self.box_qd = wp.zeros(1, dtype=wp.spatial_vector, device=dev)
            self.planes = wp.zeros(1, dtype=wp.vec4, device=dev)
            self.prange = wp.zeros(1, dtype=wp.vec2i, device=dev)
        else:
            self.n_box = colliders.count
            self.box_q, self.box_qd = to(colliders.transform), to(colliders.velocity)
            if colliders.planes is not None:
                self.planes, self.prange = to(colliders.planes), to(colliders.plane_range)
            else:
                from ..coupling.interfaces import box_planes

                half = colliders.half_extents.numpy()
                key = half.tobytes()
                if getattr(self, "_box_key", None) != key:
                    flat = [pl for h in half for pl in box_planes(h)]
                    self._box_planes = (wp.array(np.asarray(flat, np.float32), dtype=wp.vec4, device=dev),
                                        wp.array(np.array([(6 * k, 6) for k in range(len(half))], np.int32),
                                                 dtype=wp.vec2i, device=dev))
                    self._box_key = key
                self.planes, self.prange = self._box_planes
        n = max(self.n_box, 1)
        if getattr(self, "acc_f", None) is None or self.acc_f.shape[0] != n:
            self.acc_f = wp.zeros(n, dtype=wp.vec3, device=dev)
            self.acc_t = wp.zeros(n, dtype=wp.vec3, device=dev)
            self.acc_steps = 0

    def reset(self) -> None:
        self.x.assign(self._x0.astype(np.float32))
        self.x_prev.assign(self._x0.astype(np.float32))
        self.v.assign(self._v0.astype(np.float32))
        self.rest_len.assign(self._rest_len.astype(np.float32))
        self.rest_ang.assign(self._rest_ang.astype(np.float32))
        for a in (self.e_plastic, self.b_plastic, self.b_work, self.weld_broken, self.weld_force, self.acc_f, self.acc_t):
            a.zero_()
        self.weld_event.fill_(-1)
        self.step_count = 0
        self.acc_steps = 0

    # -- stepping ---------------------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        if not self.count:
            return
        d = self.device
        wp.launch(_predict, self.count, [self.x, self.v, self.x_prev, self.inv_m, self.g, dt], device=d)
        pad = 0.5 * min(self.thickness.values()) + 1e-4
        self.weld_force.zero_()
        self.e_lam.zero_()
        self.b_lam.zero_()
        for _ in range(self.iterations):
            for col in self.b_colours:
                wp.launch(_bend, col.shape[0], [col, self.quad, self.rest_ang, self.b_comp, self.b_lam, self.x, self.inv_m, dt],
                          device=d)
            for col in self.e_colours:
                wp.launch(_stretch, col.shape[0], [col, self.ea, self.eb, self.rest_len, self.e_comp, self.e_lam,
                                                    self.x, self.inv_m, dt], device=d)
            if self.weld_v.shape[0]:
                wp.launch(_welds, self.weld_v.shape[0], [self.weld_v, self.weld_target, self.weld_limit,
                                                         self.weld_broken, self.x, self.inv_m, dt, self.weld_force,
                                                         self.weld_event, self.step_count], device=d)
        wp.launch(_collide, self.count, [self.x, self.x_prev, self.inv_m, wp.vec3(*[float(c) for c in self.origin]),
                                         self.floor_local, pad, self.friction, self.n_box,
                                         self.box_q, self.planes, self.prange, self.box_qd, dt, self.acc_f, self.acc_t],
                   device=d)
        if len(self.quads):
            wp.launch(_yield_bend, len(self.quads), [self.quad, self.rest_ang, self.theta_y, self.x, self.b_plastic,
                                                     self.b_work, self.moment_y], device=d)
        wp.launch(_yield_stretch, len(self.edges), [self.ea, self.eb, self.rest_len, self.x, self.e_y0, self.e_hard,
                                                    self.e_plastic], device=d)
        wp.launch(_velocity, self.count, [self.x, self.x_prev, self.v, self.inv_m, 1.0 / dt,
                                          math.exp(-self.damping * dt)], device=d)
        self.step_count += 1
        self.acc_steps += 1

    # -- reading --------------------------------------------------------------------------------------------
    def positions(self, name: str | None = None) -> np.ndarray:
        """World positions (float64)."""
        x = self.x.numpy().astype(float) + self.origin
        if name is None:
            return x
        a, n, _, _ = self.ranges[name]
        return x[a:a + n]

    def triangles(self, name: str) -> np.ndarray:
        a, _, f0, nf = self.ranges[name]
        return self.faces[f0:f0 + nf] - a

    def dent(self, name: str) -> dict:
        """How bent the sheet is for good: the largest and summed plastic hinge rotation (rad), plastic stretch,
        energy that went into bending (J), and how far it now sits from flat (m)."""
        a, n, _, _ = self.ranges[name]
        qmask = (self.quads[:, 0] >= a) & (self.quads[:, 0] < a + n)
        emask = (self.edges[:, 0] >= a) & (self.edges[:, 0] < a + n)
        bp = self.b_plastic.numpy()[qmask]
        x = self.positions(name)
        c = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - c, full_matrices=False)
        off = np.abs((x - c) @ vt[2])
        return {"max_fold": float(bp.max(initial=0.0)), "total_fold": float(bp.sum()),
                "plastic_stretch": float(self.e_plastic.numpy()[emask].max(initial=0.0)),
                "bend_energy": float(self.b_work.numpy()[qmask].sum()), "out_of_plane": float(off.max())}

    def welds_broken(self) -> int:
        return int(self.weld_broken.numpy().sum())

    def reaction(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean force and torque the sheets pushed on each collider since the last call, then cleared."""
        s = max(self.acc_steps, 1)
        f, t = self.acc_f.numpy()[: self.n_box] / s, self.acc_t.numpy()[: self.n_box] / s
        self.acc_f.zero_()
        self.acc_t.zero_()
        self.acc_steps = 0
        return f, t


def _calibrated_hinges(v: np.ndarray, f: np.ndarray, q: np.ndarray, D: float) -> tuple[np.ndarray, np.ndarray]:
    """Bending stiffness per hinge, and hinge angle per unit curvature, measured on the mesh itself.

    The discrete-shells stiffness ``3 |e|^2 D / (A1 + A2)`` overcounts on real triangulations (2.75 to 2.9 x on
    a grid with alternating diagonals), so each sheet is bent onto cylinders across three directions and the
    stiffnesses are scaled until the mesh stores the plate's own energy ``D kappa^2 A / 2``. The same bends
    give each hinge's angle per unit curvature, which sets where it yields."""
    if not len(q):
        return np.zeros(0), np.zeros(0)
    a, b, c, d = q.T
    le = np.linalg.norm(v[b] - v[a], axis=1)
    a1 = 0.5 * np.linalg.norm(np.cross(v[b] - v[a], v[c] - v[a]), axis=1)
    a2 = 0.5 * np.linalg.norm(np.cross(v[b] - v[a], v[d] - v[a]), axis=1)
    k = 3.0 * le * le * D / np.maximum(a1 + a2, 1e-12)
    centre = v.mean(axis=0)
    _, sv, vt = np.linalg.svd(v - centre, full_matrices=False)
    size = float(np.ptp(v, axis=0).max())
    if sv[2] > 1e-3 * size * np.sqrt(len(v)):  # not flat: no cylinder to compare against; use the usual factor
        return k / 2.8, (a1 + a2) * 2.0 / (3.0 * np.maximum(le, 1e-12))
    loc = (v - centre) @ vt.T
    area = float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())
    kappa = 0.2 / size
    per = np.zeros(len(q))
    energy = 0.0
    for ang in (0.0, np.pi / 4, np.pi / 2):
        u = loc[:, 0] * np.cos(ang) + loc[:, 1] * np.sin(ang)
        w = loc.copy()
        r = 1.0 / kappa
        w[:, 0] = loc[:, 0] + (r * np.sin(u / r) - u) * np.cos(ang)
        w[:, 1] = loc[:, 1] + (r * np.sin(u / r) - u) * np.sin(ang)
        w[:, 2] = r * (1.0 - np.cos(u / r))
        th = np.array([_dihedral_np(*w[i]) for i in q])
        per = np.maximum(per, np.abs(th) / kappa)
        energy += float(0.5 * (k * th * th).sum()) / (0.5 * D * kappa * kappa * area)
    return k / (energy / 3.0), per


def _dihedral_np(x0, x1, x2, x3) -> float:
    e = x1 - x0
    n1 = np.cross(x2 - x0, x2 - x1)
    n2 = np.cross(x3 - x1, x3 - x0)
    l1, l2, le = np.linalg.norm(n1), np.linalg.norm(n2), np.linalg.norm(e)
    if l1 < 1e-14 or l2 < 1e-14 or le < 1e-12:
        return 0.0
    m1, m2 = n1 / l1, n2 / l2
    return float(np.arctan2(np.dot(np.cross(m1, m2), e / le), np.dot(m1, m2)))
