# SPDX-License-Identifier: GPL-3.0-or-later
"""Distance-field "clay" muscles: the numpy reference for the anatomy core.

Each muscle is a chain of round cones (tapered capsules) along its path: the
polyline from its posed origin through any via points to its posed insertion. Its radius profile changes with
length so the volume stays ``rest_volume``: a shorter muscle gets thicker, and
because the tendon ends keep their radius, the belly does all the bulging.
Activation (0..1) pulls more of the volume into the belly, the way a flexed
muscle firms up and rounds out even when it does not shorten.

The whole field is one signed distance function: every muscle segment and every
bone capsule is a row, folded together in row order with a polynomial smooth
minimum. ``PosedField.primitives()`` hands those rows out as flat arrays, so a
GPU kernel (the fat and skin sim) can evaluate exactly the same field.

Organs (lungs, heart, liver...) are chains of round cones fixed in one joint's
frame; their rows come after the bones and before the muscles.

Bones are capsules from each joint to its children (plus any extra segments the
joint spec gives, such as a scapula blade). The skeleton's parentless root has no
bone: it is a placement node, not anatomy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .anatomy import Muscle
from .skinning import axis_angle, lbs, rotate_about_joint, world_transforms

SEGMENTS = 10  # round cones per muscle
SAMPLES = 64  # integration samples along a muscle
ACTIVATION_GAIN = 0.35  # how far activation pulls the profile into the belly
INNER_K = 1e-6  # blend between segments of one muscle: effectively a hard min
BONE_K = 0.002  # blend of bones with what came before them
MIN_RADIUS_SCALE = 0.15


# ---------------------------------------------------------------- distance functions
def round_cone_sdf(p: np.ndarray, a: np.ndarray, b: np.ndarray, ra: float, rb: float) -> np.ndarray:
    """Exact signed distance from points (N, 3) to a round cone (Inigo Quilez's formula)."""
    p = np.asarray(p, np.float64)
    ba = b - a
    l2 = float(ba @ ba)
    rr = ra - rb
    a2 = l2 - rr * rr
    if l2 < 1e-16 or a2 <= 1e-16:  # degenerate: one sphere swallows the other
        if ra >= rb:
            return np.linalg.norm(p - a, axis=1) - ra
        return np.linalg.norm(p - b, axis=1) - rb
    il2 = 1.0 / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    q = pa * l2 - y[:, None] * ba
    x2 = np.einsum("ij,ij->i", q, q)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d_b = np.sqrt(x2 + z2) * il2 - rb
    d_a = np.sqrt(x2 + y2) * il2 - ra
    d_s = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra
    return np.where(np.sign(z) * a2 * z2 > k, d_b, np.where(np.sign(y) * a2 * y2 < k, d_a, d_s))


def round_cone_rows(p: np.ndarray, a: np.ndarray, b: np.ndarray, ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """``round_cone_sdf`` for many rows at once: (N, M) distances from N points to M round cones."""
    p = np.asarray(p, np.float64).reshape(-1, 1, 3)
    a, b = np.asarray(a, np.float64)[None], np.asarray(b, np.float64)[None]
    ra, rb = np.asarray(ra, np.float64)[None], np.asarray(rb, np.float64)[None]
    ba = b - a
    l2 = np.einsum("...k,...k->...", ba, ba)
    rr = ra - rb
    a2 = l2 - rr * rr
    degenerate = (l2 < 1e-16) | (a2 <= 1e-16)
    l2s = np.where(degenerate, 1.0, l2)
    il2 = 1.0 / l2s
    pa = p - a
    y = np.einsum("nmk,nmk->nm", pa, np.broadcast_to(ba, pa.shape))
    z = y - l2
    q = pa * l2[..., None] - y[..., None] * ba
    x2 = np.einsum("nmk,nmk->nm", q, q)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d_b = np.sqrt(x2 + z2) * il2 - rb
    d_a = np.sqrt(x2 + y2) * il2 - ra
    d_s = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - ra
    d = np.where(np.sign(z) * a2 * z2 > k, d_b, np.where(np.sign(y) * a2 * y2 < k, d_a, d_s))
    if degenerate.any():
        big = np.where(ra >= rb, np.linalg.norm(p - a, axis=2) - ra, np.linalg.norm(p - b, axis=2) - rb)
        d = np.where(degenerate, big, d)
    return d


def smin(d: np.ndarray, di: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum; the same formula the Warp kernel uses."""
    h = np.clip(0.5 + 0.5 * (d - di) / k, 0.0, 1.0)
    return d + (di - d) * h - k * h * (1.0 - h)


# ---------------------------------------------------------------- muscle shape
def _profile(radii: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.interp(t, np.linspace(0.0, 1.0, len(radii)), radii)


def belly_weight(t: np.ndarray, tendon_fraction: float) -> np.ndarray:
    """0 on the tendons at each end, a smooth bump peaking mid-belly."""
    half = tendon_fraction / 2
    u = np.clip((t - half) / max(1.0 - tendon_fraction, 1e-6), 0.0, 1.0)
    return np.sin(np.pi * u) ** 2


def shaped_radii(m: Muscle, length: float, rest_volume: float, activation: float = 0.0, t=None) -> np.ndarray:
    """Radius profile at ``t`` (default SEGMENTS+1 even samples) for a muscle of the
    given origin-insertion length, keeping ``rest_volume``."""
    ts = np.linspace(0.0, 1.0, SAMPLES)
    r = _profile(m.radii, ts)
    w = belly_weight(ts, m.tendon_fraction)
    if activation:
        wbar = float(np.sum(r * r * w) / max(np.sum(r * r), 1e-12))
        r = r * np.maximum(1.0 + ACTIVATION_GAIN * float(activation) * (w - wbar), MIN_RADIUS_SCALE)
    x = volume_scale(r, w, length, rest_volume)
    t = np.linspace(0.0, 1.0, SEGMENTS + 1) if t is None else np.asarray(t, np.float64)
    r_t = _profile(m.radii, t)
    w_t = belly_weight(t, m.tendon_fraction)
    if activation:
        r_t = r_t * np.maximum(1.0 + ACTIVATION_GAIN * float(activation) * (w_t - wbar), MIN_RADIUS_SCALE)
    return r_t * np.maximum(1.0 + x * w_t, MIN_RADIUS_SCALE)


def _trapz(y: np.ndarray) -> float:
    return float(np.sum(y[1:] + y[:-1]) / (2 * (len(y) - 1)))


def profile_volume(r: np.ndarray, length: float) -> float:
    """Volume of an evenly sampled radius profile swept over a straight length."""
    return float(np.pi * length * _trapz(r * r))


def volume_scale(r: np.ndarray, w: np.ndarray, length: float, volume: float) -> float:
    """x such that the profile r * (1 + x w) over ``length`` has ``volume`` (exact quadratic)."""
    A, B, Cc = _trapz(r * r), _trapz(r * r * w), _trapz(r * r * w * w)
    target = volume / (np.pi * max(length, 1e-9))
    if Cc < 1e-18:
        return 0.0
    disc = B * B - Cc * (A - target)
    x = (-B + np.sqrt(max(disc, 0.0))) / Cc
    return float(max(x, MIN_RADIUS_SCALE - 1.0))


# ---------------------------------------------------------------- skeleton helpers
def path_points(sk, m: Muscle, world: np.ndarray) -> np.ndarray:
    """Posed path polyline (origin, via points..., insertion), (K, 3).
    Offsets are in each joint's bind frame."""
    chain = [(m.origin_joint, m.origin_offset), *m.via, (m.insertion_joint, m.insertion_offset)]
    return np.array([(world[sk.index(j)] @ np.r_[off, 1.0])[:3] for j, off in chain])


def path_length(pts: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def resample_path(pts: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Points at arc-length fractions t along a polyline."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    s /= max(s[-1], 1e-12)
    return np.stack([np.interp(t, s, pts[:, c]) for c in range(3)], 1)


def muscle_length(sk, m: Muscle, world: np.ndarray) -> float:
    return path_length(path_points(sk, m, world))


def pose_world(ch, angles: dict[str, dict[str, float]] | None = None) -> np.ndarray:
    """World joint matrices for {joint: {dof name: degrees}}, using the joint specs' axes.
    Degrees are relative to the rest pose; DOFs apply in the spec's order."""
    sk = ch.skeleton
    rots = {}
    for joint, dofs in (angles or {}).items():
        spec = ch.joint_spec(joint)
        if spec is None:
            raise KeyError(f"no joint spec for {joint!r}")
        by = {d.name: d for d in spec.dofs}
        R = np.eye(3)
        for d in spec.dofs:
            if d.name in dofs:
                R = R @ axis_angle(d.axis, np.radians(float(dofs[d.name])))
        unknown = set(dofs) - set(by)
        if unknown:
            raise KeyError(f"{joint!r} has no dof {', '.join(sorted(unknown))}")
        rots[joint] = R
    return world_transforms(sk, rotate_about_joint(sk, rots))


def bone_radius(length: float) -> float:
    """Rough cortical bone radius from bone length (long bones are about 1/12 as wide as long)."""
    return float(np.clip(0.042 * length, 0.004, 0.025))


def bone_segments(ch) -> list[tuple[str, int, np.ndarray, np.ndarray, float, float]]:
    """(owner, joint index, rest a, rest b, radius at a, radius at b) for every bone row."""
    sk = ch.skeleton
    pos = sk.bind[:, :3, 3]
    out = []
    for j, name in enumerate(sk.joints):
        if sk.parents[j] < 0:
            continue
        spec = ch.joint_spec(name)
        segs = []
        if spec and spec.bone_chains:
            for pts, rad in spec.bone_chains:
                world = pts @ sk.bind[j][:3, :3].T + sk.bind[j][:3, 3]
                if len(world) == 1:
                    world, rad = np.vstack([world, world]), np.r_[rad, rad]
                segs += [(world[i], world[i + 1], rad[i], rad[i + 1]) for i in range(len(world) - 1)]
        else:
            children = [c for c, p in enumerate(sk.parents) if p == j]
            sticks = [(pos[j], pos[c]) for c in children if np.linalg.norm(pos[c] - pos[j]) > 1e-4]
            for a, b in sticks:
                r = spec.bone_radius if spec and spec.bone_radius else bone_radius(float(np.linalg.norm(b - a)))
                segs.append((a, b, r, r))
        for a, b in spec.extra_segments if spec else []:
            a, b = (sk.bind[j] @ np.r_[a, 1.0])[:3], (sk.bind[j] @ np.r_[b, 1.0])[:3]
            r = spec.bone_radius if spec.bone_radius else bone_radius(float(np.linalg.norm(b - a)))
            segs.append((a, b, r, r))
        for a, b, ra, rb in segs:
            out.append((f"bone:{name}", j, np.asarray(a, np.float64), np.asarray(b, np.float64), float(ra), float(rb)))
    return out


# ---------------------------------------------------------------- the field
@dataclass
class MuscleState:
    name: str
    length: float  # origin to insertion, metres
    rest_length: float
    belly_ratio: float  # belly length / rest belly length
    radius_scale: float  # peak radius / rest peak radius
    volume: float  # of the drawn shape, should equal rest_volume


class MuscleField:
    """Rest data of a character's muscles and bones; ``at_pose`` gives a posed field."""

    def __init__(self, ch, include_bones: bool = True):
        self.ch = ch
        sk = ch.skeleton
        self.rest_world = sk.bind.copy()
        self.rest_length = {}
        self.rest_volume = {}
        for m in ch.muscles:
            L0 = muscle_length(sk, m, self.rest_world)
            self.rest_length[m.name] = L0
            ts = np.linspace(0.0, 1.0, SAMPLES)
            geom = profile_volume(_profile(m.radii, ts), L0)
            self.rest_volume[m.name] = float(m.rest_volume) if m.rest_volume else geom
        self.bones = bone_segments(ch) if include_bones else []

    def at_pose(self, world: np.ndarray | None = None, activations: dict[str, float] | None = None) -> PosedField:
        sk = self.ch.skeleton
        world = self.rest_world if world is None else np.asarray(world, np.float64)
        activations = activations or {}
        rows_a, rows_b, ra, rb, ks, owner = [], [], [], [], [], []
        states = {}
        skin = np.einsum("jab,jbc->jac", world, np.linalg.inv(sk.bind))
        for _, j, a, b, r0, r1 in self.bones:
            rows_a.append((skin[j] @ np.r_[a, 1.0])[:3])
            rows_b.append((skin[j] @ np.r_[b, 1.0])[:3])
            ra.append(r0)
            rb.append(r1)
            ks.append(BONE_K)
            owner.append(f"bone:{sk.joints[j]}")
        for o in getattr(self.ch, "organs", []):
            j = sk.index(o.joint)
            pts = np.array([(world[j] @ np.r_[p, 1.0])[:3] for p in o.points])
            if len(pts) == 1:
                pts = np.vstack([pts, pts])
                rads = np.r_[o.radii, o.radii]
            else:
                rads = o.radii
            for s in range(len(pts) - 1):
                rows_a.append(pts[s])
                rows_b.append(pts[s + 1])
                ra.append(float(rads[s]))
                rb.append(float(rads[s + 1]))
                ks.append(o.blend_radius if s == 0 else INNER_K)
                owner.append(f"organ:{o.name}")
        for m in self.ch.muscles:
            path = path_points(sk, m, world)
            L = path_length(path)
            L0 = self.rest_length[m.name]
            act = float(np.clip(activations.get(m.name, 0.0), 0.0, 1.0))
            r = shaped_radii(m, L, self.rest_volume[m.name], act)
            t = np.linspace(0.0, 1.0, SEGMENTS + 1)
            pts = resample_path(path, t)
            for s in range(SEGMENTS):
                rows_a.append(pts[s])
                rows_b.append(pts[s + 1])
                ra.append(r[s])
                rb.append(r[s + 1])
                ks.append(m.blend_radius if s == 0 else INNER_K)
                owner.append(m.name)
            T = m.tendon_fraction * L0
            rest_r = _profile(m.radii, t)
            ts = np.linspace(0.0, 1.0, SAMPLES)
            states[m.name] = MuscleState(
                m.name,
                L,
                L0,
                (L - T) / max(L0 - T, 1e-9),
                float(r.max() / rest_r.max()),
                profile_volume(shaped_radii(m, L, self.rest_volume[m.name], act, ts), L),
            )
        return PosedField(
            np.array(rows_a).reshape(-1, 3),
            np.array(rows_b).reshape(-1, 3),
            np.array(ra, np.float64),
            np.array(rb, np.float64),
            np.array(ks, np.float64),
            owner,
            states,
        )


@dataclass
class PosedField:
    a: np.ndarray  # (M, 3)
    b: np.ndarray  # (M, 3)
    ra: np.ndarray  # (M,)
    rb: np.ndarray  # (M,)
    k: np.ndarray  # (M,) smooth-union radius with everything before the row
    owner: list[str]  # muscle name or "bone:<joint>" per row
    muscles: dict[str, MuscleState]

    def primitives(self) -> dict:
        """The rows as flat arrays, for GPU kernels: d = +inf; for each row, d = smin(d, round_cone, k)."""
        return {"a": self.a, "b": self.b, "ra": self.ra, "rb": self.rb, "k": self.k, "owner": list(self.owner)}

    def row_distances(self, points: np.ndarray) -> np.ndarray:
        """(M, N) exact distance to each row on its own."""
        p = np.asarray(points, np.float64).reshape(-1, 3)
        return np.stack([round_cone_sdf(p, self.a[r], self.b[r], self.ra[r], self.rb[r]) for r in range(len(self.ra))])

    def sdf(self, points: np.ndarray, owners: set[str] | None = None) -> np.ndarray:
        """Signed distance to the smooth union (negative inside). ``owners`` limits the rows."""
        p = np.asarray(points, np.float64).reshape(-1, 3)
        d = np.full(len(p), np.inf)
        for r in range(len(self.ra)):
            if owners is not None and self.owner[r] not in owners:
                continue
            di = round_cone_sdf(p, self.a[r], self.b[r], self.ra[r], self.rb[r])
            d = di if np.isinf(d).all() else smin(d, di, self.k[r])
        return d

    def gradient(self, points: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        p = np.asarray(points, np.float64).reshape(-1, 3)
        g = np.stack([self.sdf(p + e) - self.sdf(p - e) for e in np.eye(3) * eps], 1) / (2 * eps)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)

    def nearest_owner(self, points: np.ndarray) -> list[str]:
        d = self.row_distances(points)
        return [self.owner[r] for r in d.argmin(0)]


# ---------------------------------------------------------------- skin over the field
def triangles(body) -> np.ndarray:
    """Fan-triangulated faces of a body mesh, (T, 3)."""
    out, at = [], 0
    idx = np.asarray(body.face_indices)
    for c in np.asarray(body.face_counts):
        f = idx[at : at + c]
        out.extend([f[0], f[q], f[q + 1]] for q in range(1, c - 1))
        at += c
    return np.array(out, np.int64)


def vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = points[tris]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = np.zeros_like(points)
    for c in range(3):
        np.add.at(n, tris[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


SKIN_BAND = 0.02  # metres of tissue over which a muscle's change of shape still reaches the skin


def deform_skin(ch, world: np.ndarray, activations: dict[str, float] | None = None, field: MuscleField | None = None):
    """Skinned body points pushed out where muscles bulge and let in where they thin.

    The rest body already contains its muscles, so only the change matters. Fat
    passes a muscle's change of shape to the skin: a point moves by the change in
    its distance to the field, fully when the muscle lies right under the fat
    layer and fading to nothing ``SKIN_BAND`` deeper. Wherever the field would come
    closer to the skin than half the fat layer, the skin is pushed out regardless.
    This is the phase 2 stand-in for the simulated fat and sliding skin of phase 3.
    Returns (points, outward offset per point).
    """
    b = ch.body
    field = field or MuscleField(ch)
    tris = triangles(b)
    rest = np.asarray(b.points, np.float64)
    posed = lbs(rest, ch.skeleton, b.joint_indices, b.joint_weights, world)
    fat = np.full(len(rest), 0.005) if b.fat_thickness is None else np.asarray(b.fat_thickness, np.float64)
    d0 = field.at_pose(None).sdf(rest)
    d1 = field.at_pose(world, activations).sdf(posed)
    reach = np.clip(1.0 - (d0 - fat) / SKIN_BAND, 0.0, 1.0)
    follow = reach * np.clip(d0 - d1, -0.01, 0.02)
    floor = np.minimum(0.5 * fat, d0) - d1  # never closer than half the fat layer (or than at rest)
    off = np.maximum(follow, np.minimum(floor, 0.03))
    off = np.where(np.abs(off) < 1e-9, 0.0, off)
    n1 = vertex_normals(posed, tris)
    return posed + n1 * off[:, None], off
