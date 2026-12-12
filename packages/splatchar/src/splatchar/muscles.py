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
    u = np.clip((t - half) / np.maximum(1.0 - tendon_fraction, 1e-6), 0.0, 1.0)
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
    """Rest data of a character's muscles and bones; ``at_pose`` gives a posed field.
    The muscles, organs and bones are read once, at the first ``at_pose``: after editing
    them, make a new field."""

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
        self.segments = int(getattr(ch, "muscle_segments", SEGMENTS) or SEGMENTS)
        self.tolerance = float(getattr(ch, "muscle_tolerance", 0.0) or 0.0)

    def _prepare(self):
        """Pose-independent arrays, so ``at_pose`` runs as a few array operations (a full body
        has over 2,000 muscles)."""
        sk = self.ch.skeleton
        bones = self.bones
        self._b_j = np.array([j for _, j, *_ in bones], np.int64)
        self._b_a = np.array([np.r_[a, 1.0] for _, _, a, *_ in bones]).reshape(-1, 4)
        self._b_b = np.array([np.r_[b, 1.0] for _, _, _, b, *_ in bones]).reshape(-1, 4)
        self._b_r = np.array([[r0, r1] for *_, r0, r1 in bones], np.float64).reshape(-1, 2)
        self._b_owner = [f"bone:{sk.joints[j]}" for j in self._b_j]
        # organs: chains of points on one joint
        oj, op, ora, orb, ok, oo, ia, ib = [], [], [], [], [], [], [], []
        n = 0
        for o in getattr(self.ch, "organs", []):
            pts = np.asarray(o.points, np.float64).reshape(-1, 3)
            rads = np.asarray(o.radii, np.float64)
            if len(pts) == 1:
                pts, rads = np.vstack([pts, pts]), np.r_[rads, rads]
            j = sk.index(o.joint)
            oj += [j] * len(pts)
            op.append(np.c_[pts, np.ones(len(pts))])
            for s_ in range(len(pts) - 1):
                ia.append(n + s_)
                ib.append(n + s_ + 1)
                ora.append(float(rads[s_]))
                orb.append(float(rads[s_ + 1]))
                ok.append(o.blend_radius if s_ == 0 else INNER_K)
                oo.append(f"organ:{o.name}")
            n += len(pts)
        self._o_j = np.array(oj, np.int64)
        self._o_p = np.vstack(op) if op else np.zeros((0, 4))
        self._o_ia, self._o_ib = np.array(ia, np.int64), np.array(ib, np.int64)
        self._o_ra, self._o_rb, self._o_k = np.array(ora), np.array(orb), np.array(ok)
        self._o_owner = oo
        # muscles: padded path chains and rest profiles
        ms = self.ch.muscles
        K = max((len(m.via) + 2 for m in ms), default=2)
        M = len(ms)
        self._m_j = np.zeros((M, K), np.int64)
        self._m_off = np.zeros((M, K, 4))
        self._m_n = np.zeros(M, np.int64)
        for i, m in enumerate(ms):
            chain = [(m.origin_joint, m.origin_offset), *m.via, (m.insertion_joint, m.insertion_offset)]
            self._m_n[i] = len(chain)
            for c, (j, off) in enumerate(chain):
                self._m_j[i, c] = sk.index(j)
                self._m_off[i, c] = np.r_[off, 1.0]
            self._m_j[i, len(chain) :] = self._m_j[i, len(chain) - 1]  # pad by repeating the end
            self._m_off[i, len(chain) :] = self._m_off[i, len(chain) - 1]
        S = self.segments
        ts = np.linspace(0.0, 1.0, SAMPLES)
        tf = np.array([m.tendon_fraction for m in ms])[:, None]
        # where each muscle's round cones start and end, as arc-length fractions: S even steps,
        # or (with a tolerance) as few steps as keep the rest shape within it
        knots = [np.linspace(0.0, 1.0, S + 1)] * M
        if self.tolerance > 0:
            knots = [self._knots(m) for m in ms]
        Kt = max((len(k) for k in knots), default=2)
        self._m_t = np.ones((M, Kt))
        self._m_valid = np.zeros((M, Kt - 1), bool)
        for i, k in enumerate(knots):
            self._m_t[i, : len(k)] = k
            self._m_valid[i, : len(k) - 1] = True
        self._m_rS = np.array([_profile(m.radii, ts) for m in ms]).reshape(M, SAMPLES)
        self._m_rT = np.array([_profile(m.radii, t) for m, t in zip(ms, self._m_t, strict=True)]).reshape(M, Kt)
        self._m_wS = belly_weight(ts[None], tf) if M else np.zeros((0, SAMPLES))
        self._m_wT = belly_weight(self._m_t, tf) if M else np.zeros((0, Kt))
        self._m_L0 = np.array([self.rest_length[m.name] for m in ms])
        self._m_V = np.array([self.rest_volume[m.name] for m in ms])
        self._m_tf = tf[:, 0] if M else np.zeros(0)
        k_all = np.full((M, Kt - 1), INNER_K)
        if M:
            k_all[:, 0] = [m.blend_radius for m in ms]
        self._m_k = k_all[self._m_valid]
        self._m_owner = [m.name for i, m in enumerate(ms) for _ in range(int(self._m_valid[i].sum()))]

    def _knots(self, m) -> np.ndarray:
        """Arc-length fractions of as few round cones as keep the rest muscle within the tolerance.
        Via points are candidate knots, so a routed path keeps a corner where cutting it would show."""
        sk = self.ch.skeleton
        path = path_points(sk, m, self.rest_world)
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        corners = np.r_[0.0, np.cumsum(seg)] / max(seg.sum(), 1e-12)
        t = np.unique(np.r_[np.linspace(0.0, 1.0, 2 * SEGMENTS + 1), corners])
        r = shaped_radii(m, seg.sum(), self.rest_volume[m.name], 0.0, t)
        keep = simplify_chain_indices(resample_path(path, t), r, self.tolerance)
        return t[keep]

    def at_pose(self, world: np.ndarray | None = None, activations: dict[str, float] | None = None) -> PosedField:
        sk = self.ch.skeleton
        world = self.rest_world if world is None else np.asarray(world, np.float64)
        activations = activations or {}
        if not hasattr(self, "_m_j"):
            self._prepare()
        ms = self.ch.muscles
        # bones ride their joint's skinning matrix
        skin = np.einsum("jab,jbc->jac", world, np.linalg.inv(sk.bind))
        ba = np.einsum("nab,nb->na", skin[self._b_j], self._b_a)[:, :3]
        bb = np.einsum("nab,nb->na", skin[self._b_j], self._b_b)[:, :3]
        # organs ride their joint's world matrix
        op = np.einsum("nab,nb->na", world[self._o_j], self._o_p)[:, :3] if len(self._o_j) else np.zeros((0, 3))
        # muscles
        M = len(ms)
        path = np.einsum("mkab,mkb->mka", world[self._m_j], self._m_off)[..., :3]  # (M, K, 3)
        seg = np.linalg.norm(np.diff(path, axis=1), axis=2)  # padded segments have length 0
        L = seg.sum(1)
        cum = np.concatenate([np.zeros((M, 1)), np.cumsum(seg, 1)], 1) / np.maximum(L, 1e-12)[:, None]
        t = self._m_t  # (M, T) arc-length fractions of the round-cone ends
        # arc-length resampling: segment index and fraction for every t
        Kseg = path.shape[1] - 1
        idx = np.clip((cum[:, None, :] <= t[:, :, None]).sum(2) - 1, 0, max(Kseg - 1, 0))  # (M, T)
        # step past zero-length padding: use the last real segment for t at the end
        last = np.maximum(self._m_n - 2, 0)[:, None]
        idx = np.minimum(idx, last)
        rows = np.arange(M)[:, None]
        c0, c1 = cum[rows, idx], cum[rows, idx + 1]
        f = np.clip((t - c0) / np.maximum(c1 - c0, 1e-15), 0.0, 1.0)
        pts = path[rows, idx] + f[..., None] * (path[rows, idx + 1] - path[rows, idx])  # (M, T, 3)
        act = (
            np.array([float(np.clip(activations.get(m.name, 0.0), 0.0, 1.0)) for m in ms])
            if activations
            else np.zeros(M)
        )
        rS, wS, rT, wT = self._m_rS, self._m_wS, self._m_rT, self._m_wT
        wbar = (rS * rS * wS).sum(1) / np.maximum((rS * rS).sum(1), 1e-12)
        gS = np.maximum(1.0 + ACTIVATION_GAIN * act[:, None] * (wS - wbar[:, None]), MIN_RADIUS_SCALE)
        gT = np.maximum(1.0 + ACTIVATION_GAIN * act[:, None] * (wT - wbar[:, None]), MIN_RADIUS_SCALE)
        r = rS * gS
        x = _volume_scale_rows(r, wS, L, self._m_V)
        r_t = rT * gT * np.maximum(1.0 + x[:, None] * wT, MIN_RADIUS_SCALE)  # (M, T)
        r_s = r * np.maximum(1.0 + x[:, None] * wS, MIN_RADIUS_SCALE)
        vol = np.pi * L * _trapz_rows(r_s * r_s)
        T_len = self._m_tf * self._m_L0
        belly = (L - T_len) / np.maximum(self._m_L0 - T_len, 1e-9)
        rscale = _profile_peak(r_t, self._m_valid) / np.maximum(_profile_peak(rT, self._m_valid), 1e-12)
        states = {
            m.name: MuscleState(
                m.name, float(L[i]), float(self._m_L0[i]), float(belly[i]), float(rscale[i]), float(vol[i])
            )
            for i, m in enumerate(ms)
        }
        v = self._m_valid
        a = np.concatenate([ba, op[self._o_ia], pts[:, :-1][v]])
        b = np.concatenate([bb, op[self._o_ib], pts[:, 1:][v]])
        ra = np.concatenate([self._b_r[:, 0], self._o_ra, r_t[:, :-1][v]])
        rb = np.concatenate([self._b_r[:, 1], self._o_rb, r_t[:, 1:][v]])
        ks = np.concatenate([np.full(len(ba), BONE_K), self._o_k, self._m_k])
        return PosedField(
            a.reshape(-1, 3), b.reshape(-1, 3), ra, rb, ks, self._b_owner + self._o_owner + self._m_owner, states
        )


def _profile_peak(r: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Largest radius at the knots of each muscle (padding knots repeat the last one)."""
    return r.max(1) if valid.all() else np.where(np.c_[valid, valid[:, -1:]], r, 0.0).max(1)


def simplify_chain_indices(points: np.ndarray, radii: np.ndarray, tol: float, fixed=None) -> list[int]:
    """Indices of the points of a round-cone chain to keep: drop points (greedy, smallest error
    first) while the cones without them stay within ``tol`` of every dropped point's sphere.
    Ends and ``fixed`` points are kept."""
    p, r = np.asarray(points, np.float64), np.asarray(radii, np.float64)
    fixed = np.zeros(len(p), bool) if fixed is None else np.asarray(fixed, bool)
    keep = list(range(len(p)))

    def err(i0, i1):
        if i1 - i0 < 2:
            return 0.0
        q = p[i0 + 1 : i1]
        return float(np.abs(round_cone_sdf(q, p[i0], p[i1], r[i0], r[i1]) + r[i0 + 1 : i1]).max())

    while len(keep) > 2:
        costs = [np.inf if fixed[keep[k]] else err(keep[k - 1], keep[k + 1]) for k in range(1, len(keep) - 1)]
        k = int(np.argmin(costs))
        if costs[k] > tol:
            break
        del keep[k + 1]
    return keep


def _trapz_rows(y: np.ndarray) -> np.ndarray:
    return (y[:, 1:] + y[:, :-1]).sum(1) / (2 * (y.shape[1] - 1))


def _volume_scale_rows(r: np.ndarray, w: np.ndarray, length: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """``volume_scale`` for many muscles at once."""
    A, B, Cc = _trapz_rows(r * r), _trapz_rows(r * r * w), _trapz_rows(r * r * w * w)
    target = volume / (np.pi * np.maximum(length, 1e-9))
    disc = np.maximum(B * B - Cc * (A - target), 0.0)
    x = (-B + np.sqrt(disc)) / np.where(Cc < 1e-18, 1.0, Cc)
    return np.where(Cc < 1e-18, 0.0, np.maximum(x, MIN_RADIUS_SCALE - 1.0))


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
