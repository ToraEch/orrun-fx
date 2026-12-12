# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit the field body to a target shape by sizing muscles and fat.

The target is any surface with outward normals: points sampled from an MHR mesh,
a scan, or another field body. The fit changes two kinds of parameter:

* the size of each muscle (a scale on its radius profile, so its volume grows with
  the square), clamped to 0.5x-2x, and
* the fat thickness over every segment of each bone, organ and muscle, clamped
  to 1-80 mm, so fat can vary along a limb (a prior keeps it smooth in space).

Bones and organs keep their size: the skeleton comes from the body model, and
organs are filled in by anatomy, not by the silhouette.

The residuals ask the outer field to behave like the target's distance function
near the target surface: zero on the surface, plus delta at delta outside, and
minus delta at delta inside. That pins down the surface position and penalises
bulges the target does not have. Levenberg-Marquardt; the Jacobian comes from one
reverse pass through the smooth minima over cached per-row distances, plus weak priors that keep
unobservable parameters (deep muscles, fat under other fat) at their defaults.

This follows the idea of fitting internal tissue layers to an outer body shape
(as in HIT, CVPR 2024), written from scratch: HIT's code and data are research-only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .anatomy import FatLayer
from .body import BodyField
from .muscles import round_cone_rows

SCALE_RANGE = (0.5, 2.0)
FAT_RANGE = (0.001, 0.08)
SMOOTH_RADIUS = 0.05  # metres
ACTIVE_MARGIN = 0.01  # rows whose skin lies within this of the outer surface (beyond the blend) are fitted


def _row_distances(p, a, b, ra, rb, chunk: int = 256, dtype=np.float32) -> np.ndarray:
    """(N, R) distances from N points to R round cones."""
    out = np.empty((len(p), len(a)), dtype)
    for i in range(0, len(a), chunk):
        out[:, i : i + chunk] = round_cone_rows(
            p, a[i : i + chunk], b[i : i + chunk], ra[i : i + chunk], rb[i : i + chunk]
        )
    return out


@dataclass
class FitResult:
    scales: dict[str, float]  # muscle name -> radius scale
    fat: dict[str, float]  # owner -> mean fat thickness, metres
    rms_before: float  # metres, distance of target points from the field surface
    rms_after: float
    iterations: int
    history: list[float] = field(default_factory=list)


def _fold(D: np.ndarray, fat: np.ndarray, k: float, grad: bool = False):
    """Outer field from per-row distances (R, N) and per-row fat; with ``grad`` also
    d(field)/d(row distance) for every row, from one reverse pass over the smooth minima."""
    d = D[0] - fat[0]
    hs = []
    for r in range(1, len(D)):
        di = D[r] - fat[r]
        h = np.clip(0.5 + 0.5 * (d - di) / k, 0.0, 1.0)
        d = d + (di - d) * h - k * h * (1.0 - h)
        hs.append(h)
    if not grad:
        return d
    W = np.empty_like(D)
    g = np.ones(D.shape[1])
    for r in range(len(D) - 1, 0, -1):
        h = hs[r - 1]
        W[r] = g * h  # d smin / d di = h
        g = g * (1.0 - h)  # d smin / d d = 1 - h
    W[0] = g
    return d, W


def fit_body(ch, target_points: np.ndarray, target_normals: np.ndarray, iterations: int = 20, **kw):
    """Fit in two passes and return (fitted copy, FitResult); the character is not changed.

    An outer surface alone cannot tell a bigger muscle from more fat over it. The
    first pass therefore fits muscle sizes with one fat thickness per part: a muscle
    changes the surface's shape along its length (a belly), while even fat cannot.
    The second pass keeps the muscles and lets fat vary along each part to take up
    what is left."""
    first, r1 = fit_pass(ch, target_points, target_normals, fat_mode="owner", iterations=iterations, **kw)
    second, r2 = fit_pass(
        first, target_points, target_normals, fit_muscles=False, fat_mode="row", iterations=iterations, **kw
    )
    return second, FitResult(r1.scales, r2.fat, r1.rms_before, r2.rms_after, r1.iterations + r2.iterations,
                             r1.history + r2.history)  # fmt: skip


def fit_pass(
    ch,
    target_points: np.ndarray,
    target_normals: np.ndarray,
    fit_muscles: bool = True,
    fit_fat: bool = True,
    fat_mode: str = "owner",  # "owner": one thickness per part; "row": per field row
    iterations: int = 20,
    delta: float = 0.005,
    scale_prior: float = 0.005,  # metres of residual per unit log scale: weak, keeps unseen muscles at 1x
    fat_prior: float = 0.05,  # residual per metre of fat change: weak, keeps unseen fat at its default
    smooth_prior: float = 0.3,  # residual per metre of fat difference between rows within SMOOTH_RADIUS
    max_points: int = 3000,
    seed: int = 0,
):
    """Return (fitted copy of the character, FitResult). The character is not changed."""
    rng = np.random.default_rng(seed)
    x = np.asarray(target_points, np.float64)
    n = np.asarray(target_normals, np.float64)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if len(x) > max_points:
        pick = rng.choice(len(x), max_points, replace=False)
        x, n = x[pick], n[pick]
    probes = np.concatenate([x, x + delta * n, x - delta * n])
    want = np.concatenate([np.zeros(len(x)), np.full(len(x), delta), np.full(len(x), -delta)])

    bf = BodyField(ch)
    b = bf.at_pose()
    f = b.inner
    k = b.skin_k
    all_owners = list(f.owner)
    all_rows_of: dict[str, list[int]] = {}
    for r, o in enumerate(all_owners):
        all_rows_of.setdefault(o, []).append(r)
    # only rows that can shape the surface near the target are fitted; the rest are folded once
    # into one fixed row (a full body has ~10,000 rows, most of them deep inside)
    fat0 = b.fat
    Dall = _row_distances(probes, f.a, f.b, f.ra, f.rb)  # (N, R) float32
    reach = Dall - fat0[None]
    dmin = reach.min(1, keepdims=True)
    act = np.nonzero((reach < dmin + 2 * k + ACTIVE_MARGIN).any(0))[0]
    inactive = np.setdiff1d(np.arange(len(all_owners)), act)
    fixed = None
    if len(inactive):
        fixed = _fold(Dall[:, inactive].T.astype(np.float64), fat0[inactive], k)
    del reach
    owners = [all_owners[r] for r in act]
    rows_of: dict[str, list[int]] = {}
    for r, o in enumerate(owners):
        rows_of.setdefault(o, []).append(r)
    muscles = [m.name for m in ch.muscles if m.name in rows_of] if fit_muscles else []
    R = len(owners)
    # parts with zero fat in the layer are buried under other tissue (ribs inside the body wall):
    # giving them fat would ripple the skin, so they are not fitted
    buried = {o for o in rows_of if bf.fat_layer.thickness(o) <= 0.0}
    free = [r for r in range(R) if owners[r] not in buried]
    groups = [o for o in rows_of if o not in buried]
    if not fit_fat:
        nf = 0
    elif fat_mode == "row":
        nf = len(free)
    elif fat_mode == "owner":
        nf = len(groups)
    else:
        raise ValueError("fat_mode must be 'owner' or 'row'")
    # fat parameter -> rows, as (row, parameter) pairs (each row has at most one parameter)
    if fat_mode == "row":
        par_of_row = np.full(R, -1)
        par_of_row[free] = np.arange(nf)
    else:
        gi = {o: i for i, o in enumerate(groups)}
        par_of_row = np.array([gi.get(o, -1) for o in owners]) if nf else np.full(R, -1)
    has_par = par_of_row >= 0
    P = len(muscles) + nf
    if P == 0:
        raise ValueError("nothing to fit")

    ra_a, rb_a = f.ra[act], f.rb[act]
    base_ra, base_rb = ra_a.copy(), rb_a.copy()
    fa, fb = f.a[act], f.b[act]
    log_s = np.zeros(len(muscles))
    fat_base = fat0[act].copy()
    # parameters: per-part (or per-row) offsets added to the current fat of each row
    fat_p = np.zeros(nf)
    # fat is smooth in space: rows whose centres lie within SMOOTH_RADIUS should carry similar fat (row mode)
    pairs = np.zeros((0, 2), np.int64)
    if fat_mode == "row" and nf:
        c = (0.5 * (fa + fb))[free]
        pi, pj = [], []
        for i0 in range(0, len(c), 512):
            dist = np.linalg.norm(c[i0 : i0 + 512, None] - c[None], axis=2)
            ii, jj = np.nonzero(dist < SMOOTH_RADIUS)
            keep = ii + i0 < jj
            pi.append(ii[keep] + i0)
            pj.append(jj[keep])
        pairs = np.stack([np.concatenate(pi), np.concatenate(pj)], 1)  # indices into free rows = fat params

    def M_dot(fp):
        out = np.zeros(R)
        out[has_par] = fp[par_of_row[has_par]]
        return out

    def rowfat(fp):
        out = np.clip(fat_base + M_dot(fp), *FAT_RANGE)
        for o in buried:
            out[rows_of[o]] = 0.0
        return out

    def row_dist(rows, s_):
        return _row_distances(probes, fa[rows], fb[rows], base_ra[rows] * s_, base_rb[rows] * s_, dtype=np.float64).T

    D = Dall[:, act].T.astype(np.float64)
    del Dall
    if fixed is not None:  # the folded deep rows go first, with no fat of their own
        D = np.vstack([fixed[None], D])

    def full_fat(fp):
        rf = rowfat(fp)
        return np.r_[0.0, rf] if fixed is not None else rf

    off = 1 if fixed is not None else 0

    def priors(fp, ls):
        out = [ls * scale_prior]
        if nf:
            out.append(fp * fat_prior)
            if len(pairs):
                out.append((fp[pairs[:, 0]] - fp[pairs[:, 1]]) * smooth_prior)
        return np.concatenate(out)

    def prior_normal(fp, ls):
        """J_p^T J_p and J_p^T p for the priors, without forming the (large) prior Jacobian."""
        A = np.zeros((P, P))
        g = np.zeros(P)
        nm = len(muscles)
        A[np.arange(nm), np.arange(nm)] = scale_prior**2
        g[:nm] = ls * scale_prior**2
        if nf:
            idx = nm + np.arange(nf)
            A[idx, idx] += fat_prior**2
            g[nm:] += fp * fat_prior**2
            if len(pairs):
                i, j = pairs[:, 0] + nm, pairs[:, 1] + nm
                w = smooth_prior**2
                np.add.at(A, (i, i), w)
                np.add.at(A, (j, j), w)
                np.add.at(A, (i, j), -w)
                np.add.at(A, (j, i), -w)
                diff = (fp[pairs[:, 0]] - fp[pairs[:, 1]]) * w
                np.add.at(g, i, diff)
                np.add.at(g, j, -diff)
        return A, g

    def cost(D_, fp, ls):
        r = _fold(D_, full_fat(fp), k) - want
        pr = priors(fp, ls)
        return float(r @ r + pr @ pr)

    r0 = _fold(D, full_fat(fat_p), k) - want
    rms_before = float(np.sqrt(np.mean(r0[: len(x)] ** 2)))
    lam = 1e-3
    history = [cost(D, fat_p, log_s)]
    done = 0
    h = 1e-3
    for done in range(1, iterations + 1):  # noqa: B007 (read after the loop)
        dd, W = _fold(D, full_fat(fat_p), k, grad=True)
        W = W[off:]
        r = dd - want
        J = np.zeros((len(r), P))
        for i, m in enumerate(muscles):
            rows = rows_of[m]
            dD = (row_dist(rows, np.exp(log_s[i] + h)) - D[off:][rows]) / h
            J[:, i] = (W[rows] * dD).sum(0)
        if nf:
            Jf = np.zeros((len(r), nf))
            np.add.at(Jf.T, par_of_row[has_par], -W[has_par])
            J[:, len(muscles) :] = Jf
        Ap, gp = prior_normal(fat_p, log_s)
        A = J.T @ J + Ap
        g = J.T @ r + gp
        improved = False
        for _ in range(8):
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            ls_new = np.clip(log_s + step[: len(muscles)], *np.log(SCALE_RANGE))
            fp_new = fat_p + step[len(muscles) :]
            D_new = D.copy()
            for i, m in enumerate(muscles):
                if ls_new[i] != log_s[i]:
                    D_new[np.asarray(rows_of[m]) + off] = row_dist(rows_of[m], np.exp(ls_new[i]))
            c_new = cost(D_new, fp_new, ls_new)
            if c_new < history[-1]:
                log_s, fat_p, D = ls_new, fp_new, D_new
                history.append(c_new)
                lam = max(lam / 3, 1e-7)
                improved = True
                break
            lam *= 4
        if not improved or (len(history) > 2 and history[-2] - history[-1] < 1e-5 * history[-2]):
            break

    final_fat = rowfat(fat_p)
    r1 = _fold(D, full_fat(fat_p), k) - want
    scales = {m: float(np.exp(log_s[i])) for i, m in enumerate(muscles)}
    out = copy.deepcopy(ch)
    for m in out.muscles:
        if m.name in scales:
            m.radii = m.radii * scales[m.name]
            m.rest_volume = None
    old = bf.fat_layer
    by = dict(old.by_owner)
    by_rows = dict(old.by_row)
    fats = {}
    for o, rows in rows_of.items():
        if o in buried:
            continue
        vals = final_fat[rows]
        if len(rows) != len(all_rows_of[o]):  # part of it is deep: keep the deep rows' fat
            full = fat0[all_rows_of[o]].copy()
            pos = {r: i for i, r in enumerate(all_rows_of[o])}
            for r_local, v in zip(rows, vals, strict=True):
                full[pos[act[r_local]]] = v
            vals = full
        fats[o] = float(vals.mean())
        by[o] = fats[o]
        if np.ptp(vals) > 1e-4:
            by_rows[o] = [float(v) for v in vals]
        else:
            by_rows.pop(o, None)
    out.fat_layer = FatLayer(default=old.default, by_owner=by, skin_blend=old.skin_blend, by_row=by_rows)
    return out, FitResult(scales, fats, rms_before, float(np.sqrt(np.mean(r1[: len(x)] ** 2))), done, history)


def surface_distance(ch, points: np.ndarray) -> np.ndarray:
    """Signed distance of points from a character's field-body surface."""
    return BodyField(ch).at_pose().sdf(points)
