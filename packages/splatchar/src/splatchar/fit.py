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
from .muscles import round_cone_sdf

SCALE_RANGE = (0.5, 2.0)
FAT_RANGE = (0.001, 0.08)
SMOOTH_RADIUS = 0.05  # metres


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
    owners = list(f.owner)
    rows_of: dict[str, list[int]] = {}
    for r, o in enumerate(owners):
        rows_of.setdefault(o, []).append(r)
    muscles = [m.name for m in ch.muscles if m.name in rows_of] if fit_muscles else []
    R = len(owners)
    # parts with zero fat in the layer are buried under other tissue (ribs inside the body wall):
    # giving them fat would ripple the skin, so they are not fitted
    buried = {o for o in rows_of if bf.fat_layer.thickness(o) <= 0.0}
    free = [r for r in range(R) if owners[r] not in buried]
    if not fit_fat:
        M = np.zeros((R, 0))
    elif fat_mode == "row":
        M = np.eye(R)[:, free]
    elif fat_mode == "owner":
        groups = [o for o in rows_of if o not in buried]
        M = np.zeros((R, len(groups)))
        for gi, o in enumerate(groups):
            M[rows_of[o], gi] = 1.0
    else:
        raise ValueError("fat_mode must be 'owner' or 'row'")
    nf = M.shape[1]
    P = len(muscles) + nf
    if P == 0:
        raise ValueError("nothing to fit")

    base_ra, base_rb = f.ra.copy(), f.rb.copy()
    log_s = np.zeros(len(muscles))
    fat_base = b.fat.copy()
    # parameters: per-part (or per-row) offsets added to the current fat of each row
    fat_p = np.zeros(nf)
    k = b.skin_k
    # fat is smooth in space: rows whose centres lie within SMOOTH_RADIUS should carry similar fat (row mode)
    pairs = np.zeros((0, 2), np.int64)
    if fat_mode == "row":
        c = 0.5 * (f.a + f.b)
        dist = np.linalg.norm(c[:, None] - c[None], axis=2)
        near = np.triu(dist < SMOOTH_RADIUS, 1)[np.ix_(free, free)]
        i, j = np.nonzero(near)
        pairs = np.stack([i, j], 1)  # indices into the free rows

    def rowfat(fp):
        out = np.clip(fat_base + M @ fp, *FAT_RANGE)
        for o in buried:
            out[rows_of[o]] = 0.0
        return out

    def row_dist(rows, s_):
        return np.stack([round_cone_sdf(probes, f.a[r], f.b[r], base_ra[r] * s_, base_rb[r] * s_) for r in rows])

    D = np.stack([round_cone_sdf(probes, f.a[r], f.b[r], f.ra[r], f.rb[r]) for r in range(R)])

    def priors(fp, ls):
        out = [ls * scale_prior]
        if nf:
            rf = (fat_base + M @ fp)[free]
            out += [fp * fat_prior, (rf[pairs[:, 0]] - rf[pairs[:, 1]]) * smooth_prior]
        return np.concatenate(out)

    def prior_jac():
        rows = [np.c_[np.eye(len(muscles)) * scale_prior, np.zeros((len(muscles), nf))]]
        if nf:
            rows.append(np.c_[np.zeros((nf, len(muscles))), np.eye(nf) * fat_prior])
            Mf = M[free]
            S = (Mf[pairs[:, 0]] - Mf[pairs[:, 1]]) * smooth_prior
            rows.append(np.c_[np.zeros((len(pairs), len(muscles))), S])
        return np.vstack(rows)

    Jp = prior_jac()

    def cost(D_, fp, ls):
        r = _fold(D_, rowfat(fp), k) - want
        pr = priors(fp, ls)
        return float(r @ r + pr @ pr)

    r0 = _fold(D, rowfat(fat_p), k) - want
    rms_before = float(np.sqrt(np.mean(r0[: len(x)] ** 2)))
    lam = 1e-3
    history = [cost(D, fat_p, log_s)]
    done = 0
    h = 1e-3
    for done in range(1, iterations + 1):  # noqa: B007 (read after the loop)
        dd, W = _fold(D, rowfat(fat_p), k, grad=True)
        r = dd - want
        J = np.zeros((len(r), P))
        for i, m in enumerate(muscles):
            rows = rows_of[m]
            dD = (row_dist(rows, np.exp(log_s[i] + h)) - D[rows]) / h
            J[:, i] = (W[rows] * dD).sum(0)
        if nf:
            J[:, len(muscles) :] = -W.T @ M
        pr = priors(fat_p, log_s)
        A = J.T @ J + Jp.T @ Jp
        g = J.T @ r + Jp.T @ pr
        improved = False
        for _ in range(8):
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            ls_new = np.clip(log_s + step[: len(muscles)], *np.log(SCALE_RANGE))
            fp_new = fat_p + step[len(muscles) :]
            D_new = D.copy()
            for i, m in enumerate(muscles):
                if ls_new[i] != log_s[i]:
                    D_new[rows_of[m]] = row_dist(rows_of[m], np.exp(ls_new[i]))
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
    r1 = _fold(D, final_fat, k) - want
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
