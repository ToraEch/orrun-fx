# SPDX-License-Identifier: GPL-3.0-or-later
"""Spare skin over joints: elbows, knees, knuckles.

Real skin over the back of an elbow or a knuckle is loose (the olecranon skin): at rest
it lies in folds, and bending the joint unfolds it instead of stretching it. A skin sheet
with plain rest lengths has to stretch about 3x there instead.

How much spare skin there is grows with age (``slack_for_age``), but it never exceeds
what the joint's full bend needs, and never ``SLACK_LIMIT``: folds, not loose flaps.

``edge_slack`` finds that spare skin from the rig: it bends each hinge-like joint to the
ends of its range of motion, measures how far every sheet edge would have to stretch,
and gives each edge up to that much extra length (``max_slack``). In the solver an
edge's rest length then follows its rig-only stretch up to the slack (``slack_rest_kernel``),
so bending unfolds the spare skin instead of stretching it, without the chatter a free
dead zone would bring. ``FleshSolver.particle_strain`` measures length against the fully
unfolded length: below 1 the skin is loose and folded (phase 4 draws that as wrinkles),
about 1 when the joint is fully bent.

For splats, slack is skin area that is folded away at rest: ``particle_slack`` is the
per-particle factor (linear), so surfel density at rest can be ``slack**2`` higher there,
and stretch measured against the rest pose is divided by it.
"""

from __future__ import annotations

import numpy as np

from ..skinning import axis_angle, lbs, rotate_about_joint, world_transforms

# joints whose skin gets spare length: hinges and the knuckles
SLACK_ROLES = ("elbow", "knee", "finger", "toe", "wrist")

# never more than this: spare skin that lies in folds, never loose flaps
SLACK_LIMIT = 2.0


def slack_for_age(age: float) -> float:
    """Most spare skin over a joint (a rest-length factor) at this age in years. Skin
    loses elasticity with age, so more of a bend is taken up by unfolding: about 1.4 at
    20, 1.7 at 50, and at most ``SLACK_LIMIT`` (2.0, from 80 on). Young skin covers the
    rest of the bend by stretching."""
    return float(np.clip(1.4 + 0.01 * (float(age) - 20.0), 1.3, SLACK_LIMIT))


def range_of_motion_poses(ch, roles: tuple[str, ...] = SLACK_ROLES, flex_axis=None) -> list[np.ndarray]:
    """Joint world matrices with one joint at a time at either end of each degree of
    freedom (from the character's joint specs). A character without specs (the stub arm)
    gets its elbow-like joints flexed 145 degrees (``flex_axis``). Returns (joint, world) pairs."""
    sk = ch.skeleton
    out = []
    specs = [j for j in (getattr(ch, "joint_specs", None) or []) if j.role in roles and j.dofs]
    for js in specs:
        for d in js.dofs:
            for deg in (d.min_deg, d.max_deg):
                ang = np.radians(deg - d.rest_deg)
                if abs(ang) < 1e-3:
                    continue
                out.append(
                    (js.joint, world_transforms(sk, rotate_about_joint(sk, {js.joint: axis_angle(d.axis, ang)})))
                )
    if not specs:
        if flex_axis is None:
            from .gate import FLEX_AXIS as flex_axis  # the stub arm's elbow flexion
        for j in sk.joints:
            if any(k in j.lower() for k in ("lowerarm", "lowarm", "forearm", "lowleg", "knee", "shin")):
                rot = {j: axis_angle(flex_axis, np.radians(145.0))}
                out.append((j, world_transforms(sk, rotate_about_joint(sk, rot))))
    return out


def edge_slack(
    ch,
    rest: np.ndarray,
    edges: np.ndarray,
    joint_indices: np.ndarray,
    joint_weights: np.ndarray,
    poses: list[tuple[str, np.ndarray]] | None = None,
    max_slack: float = 1.7,
    threshold: float = 1.1,
) -> np.ndarray:
    """(E,) rest-length factor per edge, >= 1: how far the edge stretches at the worst
    range-of-motion pose (skinned; ``poses`` are (moved joint, world) pairs), capped at
    ``max_slack``; 1 where it stretches less than ``threshold``."""
    rest = np.asarray(rest, np.float64)
    e = np.asarray(edges, np.int64)
    ji, jw = np.asarray(joint_indices), np.asarray(joint_weights, np.float64)
    sk = ch.skeleton
    l0 = np.maximum(np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1), 1e-9)
    worst = np.ones(len(e))
    for joint, world in range_of_motion_poses(ch) if poses is None else poses:
        # only edges that straddle the moving part change length: skin wholly on one side
        # of the joint moves rigidly (or not at all)
        moved = np.zeros(len(sk.joints), bool)
        moved[sk.index(joint)] = True
        for c in range(len(sk.joints)):
            if sk.parents[c] >= 0 and moved[sk.parents[c]]:
                moved[c] = True
        wm = (jw * moved[ji]).sum(axis=1)
        sel = np.flatnonzero(
            (np.abs(wm[e[:, 0]] - wm[e[:, 1]]) > 1e-9) | ((wm[e[:, 0]] > 1e-9) & (wm[e[:, 0]] < 1 - 1e-9))
        )
        if not len(sel):
            continue
        pts, inv = np.unique(e[sel].ravel(), return_inverse=True)
        p = lbs(rest[pts], sk, ji[pts], jw[pts], world)
        ij = inv.reshape(-1, 2)
        worst[sel] = np.maximum(worst[sel], np.linalg.norm(p[ij[:, 0]] - p[ij[:, 1]], axis=1) / l0[sel])
    cap = min(float(max_slack), SLACK_LIMIT)
    return np.where(worst >= threshold, np.minimum(worst, cap), 1.0)


def particle_slack(n_particles: int, edges: np.ndarray, slack: np.ndarray) -> np.ndarray:
    """(P,) mean slack of each particle's edges (1 = no spare skin)."""
    e = np.asarray(edges, np.int64)
    acc = np.zeros(n_particles)
    cnt = np.zeros(n_particles)
    for c in (0, 1):
        np.add.at(acc, e[:, c], slack)
        np.add.at(cnt, e[:, c], 1.0)
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), 1.0)


def sheet_slack(ch, sheet, age: float = 30.0, max_slack: float = 0.0) -> np.ndarray:
    """(P,) spare skin per particle of a skin sheet, for splats (the same numbers the
    solver uses with ``skin_age`` / ``max_slack``; ``max_slack`` 0 = from the age)."""
    e = np.unique(np.sort(np.asarray(sheet.edges, np.int64), axis=1), axis=0)
    jw = np.asarray(sheet.joint_weights, np.float64)
    jw = jw / np.maximum(jw.sum(axis=1, keepdims=True), 1e-12)
    cap = max_slack or slack_for_age(age)
    s = edge_slack(ch, sheet.rest, e, sheet.joint_indices, jw, max_slack=cap) if cap > 1.0 else np.ones(len(e))
    return particle_slack(len(sheet.rest), e, s)
