# SPDX-License-Identifier: GPL-3.0-or-later
"""The surface the fat and skin layer rides on: phase 2's field body, as rows for Warp.

By default the skin rides the body's outer surface (``BodyField``: bones, organs and
muscles grown by their fat), so subcutaneous fat fills the hollows between muscles.

:class:`splatchar.muscles.MuscleField` owns the anatomy (bones, volume-keeping muscles,
activation). Its ``PosedField.primitives()`` gives round-cone rows folded in row order
with a polynomial smooth minimum; this module packs them for the solver and gives the
numpy reference of what the Warp kernel computes: the same exact round-cone distance
(Inigo Quilez's formula, as ``muscles.round_cone_sdf``) plus its analytic gradient,
blended through the smooth minimum exactly (the gradient of smin is the h-weighted
mix of the two gradients).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..body import BodyField
from ..muscles import MuscleField, round_cone_sdf, smin
from ..package import Character
from ..skinning import rotate_about_joint, world_transforms


@dataclass
class Primitives:
    """Round cones a -> b with radii ra -> rb, smooth-unioned in row order with radius k."""

    a: np.ndarray  # (M, 3)
    b: np.ndarray  # (M, 3)
    ra: np.ndarray  # (M,)
    rb: np.ndarray  # (M,)
    k: np.ndarray  # (M,) blend radius with everything before the row, metres
    owner: list[str]  # muscle name or "bone:<joint>" per row

    def __len__(self) -> int:
        return len(self.a)

    @classmethod
    def from_rows(cls, rows: dict) -> Primitives:
        f = lambda key: np.asarray(rows[key], np.float64)  # noqa: E731
        return cls(f("a").reshape(-1, 3), f("b").reshape(-1, 3), f("ra"), f("rb"), f("k"), list(rows["owner"]))

    def subset(self, mask: np.ndarray) -> Primitives:
        m = np.asarray(mask, bool)
        owner = [o for o, keep in zip(self.owner, m, strict=True) if keep]
        return Primitives(self.a[m], self.b[m], self.ra[m], self.rb[m], self.k[m], owner)


def make_field(ch: Character, surface: str = "body") -> BodyField | MuscleField:
    """``"body"``: the outer surface of phase 2's field body (rows grown by their fat,
    blended with ``skin_k``), which is the skin itself. ``"muscle"``: bones and muscles
    only, under the fat."""
    if surface == "body":
        return BodyField(ch)
    if surface == "muscle":
        return MuscleField(ch)
    raise ValueError(f"surface must be 'body' or 'muscle', not {surface!r}")


def posed_primitives(
    ch: Character | MuscleField | BodyField,
    world: np.ndarray | None = None,
    activation: dict[str, float] | None = None,
) -> Primitives:
    """Field rows for the skeleton posed by ``world`` (J, 4, 4); rest pose if None.
    A character gets the muscle field (see :func:`make_field` for the body surface)."""
    field = ch if isinstance(ch, MuscleField | BodyField) else MuscleField(ch)
    return Primitives.from_rows(field.at_pose(world, activation).primitives())


def posed_from_rotations(ch: Character, rotations: dict[str, np.ndarray]) -> np.ndarray:
    return world_transforms(ch.skeleton, rotate_about_joint(ch.skeleton, rotations))


def round_cone_gradient(p: np.ndarray, a, b, ra: float, rb: float) -> np.ndarray:
    """Unit gradient of the exact round-cone distance (the regions of Quilez's formula)."""
    p = np.asarray(p, np.float64)
    ba = b - a
    l2 = float(ba @ ba)
    rr = ra - rb
    a2 = l2 - rr * rr

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    if l2 < 1e-16 or a2 <= 1e-16:
        return unit(p - (a if ra >= rb else b))
    pa = p - a
    y = pa @ ba
    z = y - l2
    q = pa * l2 - y[:, None] * ba
    x2 = np.einsum("ij,ij->i", q, q)
    k = np.sign(rr) * rr * rr * x2
    ln = np.sqrt(l2)
    radial = unit(q)  # (p - axis point), perpendicular to the axis
    side = radial * (np.sqrt(a2) / ln) + (ba / ln) * (rr / ln)
    g = np.where(
        (np.sign(z) * a2 * z * z * l2 > k)[:, None],
        unit(p - b),
        np.where((np.sign(y) * a2 * y * y * l2 < k)[:, None], unit(pa), side),
    )
    return g


def sdf(prims: Primitives, x: np.ndarray, normal_blend: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance (P,) and unit normal (P, 3) at points x: what the Warp kernel computes.

    The distance is exactly the muscle field's. The normal blends rows over at least
    ``normal_blend`` metres (the solver's ``FleshSettings.normal_blend``); 0 gives the
    exact gradient."""
    x = np.asarray(x, np.float64).reshape(-1, 3)
    for m in range(len(prims)):
        a, b, ra, rb, k = prims.a[m], prims.b[m], prims.ra[m], prims.rb[m], prims.k[m]
        di = round_cone_sdf(x, a, b, ra, rb)
        gi = round_cone_gradient(x, a, b, ra, rb)
        if m == 0:
            d, dg, g = di, di.copy(), gi
            continue
        kg = max(k, normal_blend)
        hg = np.clip(0.5 + 0.5 * (dg - di) / kg, 0.0, 1.0)
        d = smin(d, di, k)
        dg = smin(dg, di, kg)
        g = g * (1 - hg)[:, None] + gi * hg[:, None]
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    return d, g
