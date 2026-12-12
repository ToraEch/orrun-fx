# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a family member into a character: its body, a skeleton refitted to it, and (for MHR) identity weights."""

from __future__ import annotations

import numpy as np


def refit_joints(bind: np.ndarray, parents: list[int], joint_indices, joint_weights, rest_from, rest_to) -> np.ndarray:
    """Move each joint by the skin-weighted mean displacement of the points it drives.

    Rotations stay; joints that drive no point (end nulls) move with their parent. Works for
    any change of shape on the same topology, including a child scaled to two thirds height."""
    bind = np.array(bind, np.float64)
    ji = np.asarray(joint_indices, np.int64)
    jw = np.asarray(joint_weights, np.float64)
    disp = np.asarray(rest_to, np.float64) - np.asarray(rest_from, np.float64)
    J = len(bind)
    num = np.zeros((J, 3))
    den = np.zeros(J)
    for k in range(ji.shape[1]):
        np.add.at(num, ji[:, k], jw[:, k, None] * disp)
        np.add.at(den, ji[:, k], jw[:, k])
    d = np.zeros((J, 3))
    for j in range(J):  # parents come first in MHR and Anny rigs; fall back to a second pass otherwise
        if den[j] > 1e-6:
            d[j] = num[j] / den[j]
        elif parents[j] >= 0:
            d[j] = d[parents[j]]
    bind[:, :3, 3] += d
    return bind


def member_character(family, mid: str, name: str = ""):
    """A ``splatchar.package.Character`` for a member (body, refitted skeleton, skin weights)."""
    from ..package import Body, Character
    from ..skeleton import Skeleton

    sp = family.species
    if sp.rig is None:
        raise ValueError(f"the {sp.name} species has no rig, so its members can only be exported as meshes")
    pts = family.body(mid)
    rig = sp.rig
    bind = refit_joints(rig["bind"], rig["parents"], rig["joint_indices"], rig["joint_weights"], sp.base, pts)
    w = rig["joint_weights"] / np.maximum(rig["joint_weights"].sum(1, keepdims=True), 1e-12)
    body = Body(
        points=pts,
        face_counts=np.full(len(sp.faces), 3),
        face_indices=sp.faces.ravel(),
        joint_indices=rig["joint_indices"],
        joint_weights=w,
    )
    height = float(pts[:, 2].max() - pts[:, 2].min())
    m = family.members[mid]
    lineage = "founder" if m.founder else "child of " + " and ".join(m.parents)
    return Character(
        name or m.name or mid,
        body,
        Skeleton(list(rig["joints"]), list(rig["parents"]), bind),
        [],
        body_model="mhr" if sp.meta.get("topology") == "mhr" or sp.meta.get("mesh") == "mhr" else "custom",
        measurements={"height_cm": round(height * 100, 2)},
        source=f"family '{family.name}', member '{mid}' ({lineage}); species {sp.name}: {sp.source}",
    )


def fit_identity(species, points: np.ndarray) -> dict:
    """Least-squares MHR identity weights for a body (plus a free translation), and what they miss.

    Region blending can leave the identity space, so ``residual_mm`` says how far the closest
    identity body is (RMS); the exported mesh keeps the exact shape either way."""
    if species.modes is None:
        raise ValueError("this species has no identity shapes (load it with the MHR assets)")
    V = len(species.base)
    A = np.concatenate([species.modes.reshape(len(species.modes), -1).T, np.tile(np.eye(3), (V, 1))], 1)
    b = (np.asarray(points, np.float64) - species.base).ravel()
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = A @ x - b
    return {
        "identity": x[: len(species.modes)].tolist(),
        "residual_mm": round(1000 * float(np.sqrt((r.reshape(V, 3) ** 2).sum(1).mean())), 3),
    }
