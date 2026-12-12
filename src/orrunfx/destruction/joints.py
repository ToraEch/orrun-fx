# SPDX-License-Identifier: GPL-3.0-or-later
"""Constraint networks: a scene's Joints turned into breakable bonds between rigid bodies (D2).

A joint names two parts (rigid boxes or breakables, or "world"). It is joined where the parts meet:

* weld: a seam of bonds every ``spacing`` along where the parts touch, each holding ``force_per_metre``
  times its share of the seam, so a seam tears open bond by bond from where it is loaded;
* bolt, nail: ``fasteners`` points spread along the contact, each with ``break_force``: they pop one by one;
* glue, fixed: bonded faces, ``break_force`` split over the bonds;
* hinge, ball, slider, spring: one bond at ``point`` (default: the middle of the contact).

A breakable takes part through its pieces nearest each bond, so a welded panel tears off with the piece
the weld held."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..scene.scene import Joint
from .glue import KINDS, UNBREAKABLE, Bond

JOINT_KINDS = ("weld", "bolt", "nail", "glue", "fixed", "hinge", "ball", "slider", "spring")
SEAM_KINDS = ("weld", "bolt", "nail", "glue", "fixed")
WORLD = "world"

# Stiffness of one fastener or weld bond (N/m): steel bolts and welds are far stiffer than the solver can
# take, so these are softened per joint like glue (glue.solver_stiffness); only their ratio matters.
FASTENER_STIFFNESS = 2.0e8
WELD_STIFFNESS_PER_M = 2.0e10
FASTENER_AREA = np.pi * 0.006 ** 2  # an M12 bolt: sets how a single fastener resists bending
WELD_THROAT = 0.005  # m


@dataclass
class Part:
    """One rigid body as the joints see it: its index in the solver and its outline in world space."""

    body: int
    points: np.ndarray  # (N, 3) hull vertices at rest
    normals: np.ndarray  # (F, 3) outward face planes of its convex hull
    offsets: np.ndarray  # (F,)

    def distance(self, x: np.ndarray) -> np.ndarray:
        """Distance from points (M, 3) to the hull (negative inside, exact on faces, fine near the hull)."""
        return (np.atleast_2d(x) @ self.normals.T - self.offsets).max(axis=1)


def hull_part(body: int, points: np.ndarray) -> Part:
    from scipy.spatial import ConvexHull

    pts = np.asarray(points, dtype=float)
    h = ConvexHull(pts)
    eq = h.equations  # n.x + d <= 0 inside
    return Part(body, pts, eq[:, :3], -eq[:, 3])


def box_part(body: int, centre, half) -> Part:
    c, h = np.asarray(centre, dtype=float), np.asarray(half, dtype=float)
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
    n = np.vstack([np.eye(3), -np.eye(3)])
    return Part(body, corners, n, np.concatenate([c + h, -(c - h)]))


def _surface_samples(part: Part, spacing: float) -> np.ndarray:
    """Points on the hull's faces about ``spacing`` apart (its vertices, edges and a face grid)."""
    from scipy.spatial import ConvexHull

    h = ConvexHull(part.points)
    out = [part.points]
    for tri in h.simplices:
        a, b, c = part.points[tri]
        n = int(np.clip(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b))
                                / max(spacing, 1e-6)), 1, 24))
        u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        keep = (u + v) <= n
        u, v = u[keep] / n, v[keep] / n
        out.append(a + u[:, None] * (b - a) + v[:, None] * (c - a))
    return np.vstack(out)


def _parts_of(name: str, parts: dict[str, list[Part]]) -> list[Part]:
    base, _, piece = name.partition("/")
    if base not in parts:
        raise ValueError(f"joint: no rigid part named {base!r}")
    found = parts[base]
    if piece:
        idx = int(piece)
        if not 0 <= idx < len(found):
            raise ValueError(f"joint: {base!r} has no piece {idx} (it has {len(found)})")
        return [found[idx]]
    return found


def _nearest(parts: list[Part], x: np.ndarray) -> Part:
    d = [float(p.distance(x)[0]) for p in parts]
    return parts[int(np.argmin(d))]


def contact(a: list[Part], b: list[Part] | None, floor_z: float, tol: float, spacing: float) -> np.ndarray:
    """Points of ``a``'s surface within ``tol`` of ``b`` (or of the floor when ``b`` is the world)."""
    pts = np.vstack([_surface_samples(p, spacing) for p in a])
    if b is None:
        return pts[np.abs(pts[:, 2] - floor_z) <= tol]
    d = np.min(np.stack([p.distance(pts) for p in b]), axis=0)
    return pts[d <= tol]


def _spread(points: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    """``n`` points spread evenly along the contact's longest direction, and the contact's length."""
    c = points.mean(axis=0)
    if len(points) < 2:
        return np.repeat(c[None], n, axis=0), 0.0
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    t = (points - c) @ vt[0]
    lo, hi = float(t.min()), float(t.max())
    length = hi - lo
    if n == 1 or length <= 0:
        return np.repeat(c[None], n, axis=0), length
    targets = lo + (np.arange(n) + 0.5) / n * length
    out = []
    for tt in targets:  # the contact point nearest each station (stays on the real seam, even a curved one)
        out.append(points[int(np.argmin(np.abs(t - tt) + 1e-3 * np.linalg.norm(points - c - tt * vt[0], axis=1)))])
    return np.array(out), length


def _strength(x: float) -> float:
    return float(x) if x and x > 0 else UNBREAKABLE


def check(j: Joint) -> None:
    if j.kind not in JOINT_KINDS:
        raise ValueError(f"joint {j.name!r}: kind must be one of {list(JOINT_KINDS)}")
    if j.a == WORLD:
        raise ValueError(f"joint {j.name!r}: put the world as b, not a")
    if j.a.split("/")[0] == j.b.split("/")[0]:
        raise ValueError(f"joint {j.name!r}: a and b must be different parts")
    for v in (j.break_force, j.break_torque, j.force_per_metre, j.spacing, j.stiffness):
        if not np.isfinite(v) or v < 0:
            raise ValueError(f"joint {j.name!r}: strengths, spacing and stiffness must be 0 or more")
    if j.fasteners < 0 or j.fasteners > 10000:
        raise ValueError(f"joint {j.name!r}: fasteners must be from 0 to 10000")
    if j.kind == "spring" and j.stiffness <= 0:
        raise ValueError(f"joint {j.name!r}: a spring needs a stiffness (N/m)")
    if np.linalg.norm(np.asarray(j.axis, dtype=float)) < 1e-9:
        raise ValueError(f"joint {j.name!r}: axis must not be zero")


def joint_bonds(j: Joint, parts: dict[str, list[Part]], floor_z: float) -> list[Bond]:
    """The bonds that make one joint (``parts``: name -> rigid parts, a breakable's in piece order)."""
    check(j)
    pa = _parts_of(j.a, parts)
    pb = None if j.b == WORLD else _parts_of(j.b, parts)
    size = float(np.max(np.ptp(np.vstack([p.points for p in pa]), axis=0)))
    tol = max(2e-3, 0.01 * size) + 0.004  # breakable pieces are pulled in by their 2 mm padding
    axis = np.asarray(j.axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    kind = KINDS[j.kind]

    def ends(x):
        a = _nearest(pa, x).body
        b = -1 if pb is None else _nearest(pb, x).body
        return a, b

    def normal_at(x, a_body):
        """From part a towards part b: a's outward face normal where the joint sits."""
        p = next(p for p in pa if p.body == a_body)
        return p.normals[int(np.argmax(p.normals @ x - p.offsets))].copy()

    if j.kind not in SEAM_KINDS:
        if j.point is not None:
            x = np.asarray(j.point, dtype=float)
        else:
            c = contact(pa, pb, floor_z, tol, size / 12)
            if not len(c):
                raise ValueError(f"joint {j.name!r}: {j.a!r} and {j.b!r} do not touch; give it a point")
            x = c.mean(axis=0)
        a, b = ends(x)
        f = _strength(j.break_force)
        return [Bond(a, b, x, normal_at(x, a), tension=f, compression=f, shear=f, torque=_strength(j.break_torque),
                     kind=kind, axis=axis, stiffness=j.stiffness if j.kind == "spring" else 0.0, group=j.name)]

    # seams and fasteners
    if j.point is not None:
        c = np.asarray(j.point, dtype=float)[None]
    else:
        c = contact(pa, pb, floor_z, tol, size / 24)
        if not len(c):
            raise ValueError(f"joint {j.name!r}: {j.a!r} and {j.b!r} do not touch; move them together or give a point")
    _, length = _spread(c, 1)
    if j.kind in ("bolt", "nail"):
        n = j.fasteners or (int(np.clip(round(length / j.spacing), 1, 10000)) if j.spacing > 0 else 4)
    else:
        step = j.spacing if j.spacing > 0 else max(length / 12.0, 1e-3)
        n = int(np.clip(np.ceil(length / step), 1, 10000))
    if len(c) == 1:
        n = 1
    pts, length = _spread(c, n)
    seg = max(length / n, 1e-3)
    out = []
    for x in pts:
        a, b = ends(x)
        nrm = normal_at(x, a)
        if j.kind == "weld":
            f = _strength(j.force_per_metre * seg) if j.force_per_metre > 0 else _strength(j.break_force / n)
            area = seg * WELD_THROAT
            k = WELD_STIFFNESS_PER_M * seg
            t = f * WELD_THROAT if f < UNBREAKABLE else UNBREAKABLE
        elif j.kind in ("bolt", "nail"):
            f = _strength(j.break_force)
            area = FASTENER_AREA
            k = FASTENER_STIFFNESS * (0.4 if j.kind == "nail" else 1.0)
            t = _strength(j.break_torque) if j.break_torque > 0 else (f * 0.006 if f < UNBREAKABLE else UNBREAKABLE)
        else:  # glue, fixed
            f = _strength(j.break_force / n) if j.break_force > 0 else UNBREAKABLE
            area = seg * seg
            k = WELD_STIFFNESS_PER_M * seg
            t = _strength(j.break_torque / n) if j.break_torque > 0 else (f * seg / 6 if f < UNBREAKABLE else UNBREAKABLE)
        if n == 1:  # a single bond is the whole joint: hold rigidly (no other bond shares its load)
            k, area = 0.0, 0.0
        out.append(Bond(a, b, x, nrm, tension=f, compression=UNBREAKABLE if j.kind != "glue" else f * 10, shear=f,
                        torque=t, kind=kind, axis=axis, group=j.name, material_stiffness=k, area=area))
    return out


def network_bonds(joints: list[Joint], parts: dict[str, list[Part]], floor_z: float) -> tuple[list[Bond], dict]:
    """Bonds of every joint, and per joint its range in the returned list."""
    bonds: list[Bond] = []
    ranges: dict[str, range] = {}
    for j in joints:
        new = joint_bonds(j, parts, floor_z)
        ranges[j.name] = range(len(bonds), len(bonds) + len(new))
        bonds += new
    return bonds, ranges
