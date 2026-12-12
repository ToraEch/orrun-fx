# SPDX-License-Identifier: GPL-3.0-or-later
"""Reshape a loaded character to new identity coefficients, in memory, without republishing.

Orrun FX keeps a character's identity on its scene object; the character solver calls
``reshape`` on the package it read and simulates the result. The body points become the basis'
body for those coefficients, the skeleton is refitted to them, the skin sheet (when there is one)
is carried along by its nearest body points, and surfels follow by themselves: triangle-bound ones
sit on the reshaped triangles, sheet-bound ones on the carried sheet.
"""

from __future__ import annotations

import copy
import os

import numpy as np

from .identity import IdentityBasis, _bundled_cached, load_basis

SHEET_NEIGHBOURS = 4


def basis_for_body(points: int, assets: str = "") -> IdentityBasis | None:
    """The identity basis on a body's topology (by point count): the bundled body, or the MHR LOD
    with that many points when the assets are there. None when nothing matches."""
    b = _bundled_cached()
    if len(b.base) == points:
        return b
    if assets or os.environ.get("MHR_ASSETS"):
        for lod in range(7):
            try:
                m = load_basis(assets, lod)
            except FileNotFoundError:
                continue
            if len(m.base) == points:
                return m
    return None


def reshape(ch, identity, assets: str = "", basis: IdentityBasis | None = None):
    """A copy of package character ``ch`` with the body of ``identity`` (empty: ``ch`` unchanged)."""
    if identity is None or len(identity) == 0:
        return ch
    from ..family.export import refit_joints
    from ..skeleton import Skeleton

    n = len(ch.body.points)
    basis = basis or basis_for_body(n, assets)
    if basis is None:
        raise ValueError(
            f"{ch.name}: no identity shape space matches its {n}-point body (MHR bodies need the MHR assets "
            "for their LOD; set MHR_ASSETS)"
        )
    if len(basis.base) != n:
        raise ValueError(f"{ch.name}: the {basis.key} shape space has {len(basis.base)} points, the body has {n}")
    old = np.asarray(ch.body.points, np.float64)
    new = basis.points(identity)
    out = copy.copy(ch)
    out.body = copy.copy(ch.body)
    out.body.points = new
    sk = ch.skeleton
    ji = ch.body.joint_indices if ch.body.joint_indices is not None else basis.species.rig["joint_indices"]
    jw = ch.body.joint_weights if ch.body.joint_weights is not None else basis.species.rig["joint_weights"]
    out.skeleton = Skeleton(list(sk.joints), list(sk.parents), refit_joints(sk.bind, sk.parents, ji, jw, old, new))
    out.measurements = {**ch.measurements, "height_cm": round(float(new[:, 2].max() - new[:, 2].min()) * 100, 2)}
    if getattr(ch, "sheet", None) is not None:
        out.sheet = carry_sheet(ch.sheet, old, new)
    return out


def carry_sheet(sheet, old: np.ndarray, new: np.ndarray):
    """Move a skin sheet's rest particles with the body: each by its nearest body points' displacement."""
    from scipy.spatial import cKDTree

    rest = np.asarray(sheet.rest, np.float64)
    d, i = cKDTree(old).query(rest, k=SHEET_NEIGHBOURS)
    w = 1.0 / np.maximum(d, 1e-5)
    w /= w.sum(1, keepdims=True)
    disp = np.asarray(new, np.float64) - old
    out = copy.copy(sheet)
    out.rest = rest + np.einsum("pk,pkc->pc", w, disp[i])
    return out
