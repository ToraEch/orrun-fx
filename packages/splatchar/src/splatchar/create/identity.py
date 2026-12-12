# SPDX-License-Identifier: GPL-3.0-or-later
"""The shape space a new character is made in: a base body plus linear identity modes.

With the MHR assets the modes are MHR's 45 identity shapes (20 body, 20 head, 5 hands), so a
character is just 45 numbers and changes live without republishing. Without them (the cloud, tests,
a fresh install before the download) the bundled LOD 4 neutral body gets synthetic modes with the
same three blocks: per body part stretches for the body and hands, and per face region resizes
for the head. Sliders and presets work the same on both.

Everything here is in the package frame: metres, Z up, feet on Z = 0, the face looks down -Y.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

# MHR's identity layout: blocks of the 45 coefficients (a "proportions" block follows them: see proportion_modes)
MHR_BLOCKS = {"body": (0, 20), "head": (20, 40), "hands": (40, 45)}


@dataclass
class IdentityBasis:
    """``points(c) = base + sum_k c_k * modes[k]``. One unit of a coefficient is about one population sigma."""

    base: np.ndarray  # (V, 3)
    modes: np.ndarray  # (K, V, 3)
    faces: np.ndarray  # (F, 3)
    blocks: dict[str, tuple[int, int]]  # block name -> [start, stop) in the coefficients
    species: object  # splatchar.family.Species on the same topology (masks and body-part groups)
    source: str = ""
    key: str = ""  # "mhr:lod1" or "bundled": stored with a character so its numbers keep their meaning
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.base = np.asarray(self.base, np.float64)
        self.modes = np.asarray(self.modes, np.float64)
        if self.modes.shape[1:] != self.base.shape:
            raise ValueError(f"modes {self.modes.shape} do not match the base {self.base.shape}")

    @property
    def size(self) -> int:
        return len(self.modes)

    def block_of(self, k: int) -> str:
        return next(n for n, (a, b) in self.blocks.items() if a <= k < b)

    def indices(self, blocks) -> np.ndarray:
        """Coefficient indices of the named blocks (all of them for None)."""
        names = list(self.blocks) if blocks is None else [blocks] if isinstance(blocks, str) else list(blocks)
        unknown = set(names) - set(self.blocks)
        if unknown:
            raise ValueError(f"unknown identity blocks {sorted(unknown)}; known: {list(self.blocks)}")
        return np.concatenate([np.arange(*self.blocks[n]) for n in names]) if names else np.zeros(0, np.int64)

    def coefficients(self, identity) -> np.ndarray:
        """A full coefficient vector from a list that may be empty or shorter (missing = 0)."""
        c = np.zeros(self.size)
        if identity is not None and len(identity):
            v = np.asarray(identity, np.float64).ravel()
            if len(v) > self.size:
                raise ValueError(f"{len(v)} identity coefficients; this basis has {self.size}")
            if not np.all(np.isfinite(v)):
                raise ValueError("identity coefficients must be finite")
            c[: len(v)] = v
        return c

    def points(self, identity=None, ground: bool = True) -> np.ndarray:
        """The rest body for some coefficients, feet on the ground."""
        p = self.base + (self.coefficients(identity) @ self.modes.reshape(self.size, -1)).reshape(self.base.shape)
        if ground:
            p[:, 2] -= p[:, 2].min()
        return p

    def to_json(self) -> dict:
        return {
            "key": self.key,
            "source": self.source,
            "points": len(self.base),
            "coefficients": self.size,
            "blocks": {n: list(v) for n, v in self.blocks.items()},
        }


def mhr_basis(model) -> IdentityBasis:
    """MHR's own identity shapes on any LOD (``model`` is a loaded ``splatchar.mhr.MHRModel``)."""
    from ..family.species import human_species

    sp = human_species(model)
    props = proportion_modes(sp)
    n = len(sp.modes)
    return IdentityBasis(
        sp.base,
        np.concatenate([sp.modes, np.stack(props)]),
        sp.faces,
        {**MHR_BLOCKS, "proportions": (n, n + len(props))},
        sp,
        source=sp.source,
        key=f"mhr:lod{model.lod}",
        meta={"lod": model.lod},
    )


def _stretch(points: np.ndarray, w: np.ndarray, axis: int, amount: float) -> np.ndarray:
    """Displacement that stretches the part weighted by ``w`` along one axis about its centre."""
    c = (points * w[:, None]).sum(0) / max(w.sum(), 1e-12)
    d = np.zeros_like(points)
    d[:, axis] = (points[:, axis] - c[axis]) * amount
    return w[:, None] * d


def proportion_modes(species) -> list[np.ndarray]:
    """Height, arm length and leg length as modes (one population sigma each).

    MHR keeps these in its skeleton's scale parameters, not in its identity shapes (one sigma of its
    identity shapes moves height by about 6 mm), so both bases get them as an extra
    ``proportions`` block after the identity shapes."""
    p = species.base
    g = {n: species.groups[i] for i, n in enumerate(species.group_names)}
    out: list[np.ndarray] = []
    c = np.array([p[:, 0].mean(), p[:, 1].mean(), p[:, 2].min()])
    h = (p - c) * np.array([0.015, 0.015, 0.042])  # height: 4.2 % (about 7 cm), a little broader too
    out.append(h)
    # limb lengths: stretch along the limb from its root, carrying the hand or foot along
    for limb, end in (("arm", "hand"), ("leg", "foot")):
        d = np.zeros_like(p)
        for side in ("l", "r"):
            w = g[f"{side}_{limb}"]
            q = p[w > 0.5]
            u = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]
            t = (q - q.mean(0)) @ u
            root = q[np.argmin(t)] if limb == "arm" else q[np.argmax(q[:, 2])]
            if (q.mean(0) - root) @ u < 0:
                u = -u
            along = np.clip((p - root) @ u, 0.0, None)
            reach = (q - root) @ u
            far = np.where(g[f"{side}_{end}"] > 0, reach.max(), along)
            amount = np.minimum(along, far) * 0.06
            d += ((w + g[f"{side}_{end}"]) * amount)[:, None] * u
        out.append(d)
    return out


def bundled_basis() -> IdentityBasis:
    """The bundled neutral body with synthetic modes in MHR's three blocks (works with no download).

    Body: girths of the torso, arms, legs and neck, neck length, shoulders, chest, waist, belly and
    hips; head: a resize of every face region on its three axes (mirrored); hands:
    hand length and width; proportions: height, arm and leg length. Each mode is sized to about one population sigma."""
    from ..family.demo import region_edit
    from ..family.species import human_species

    sp = human_species(None)
    p = sp.base
    g = {n: sp.groups[i] for i, n in enumerate(sp.group_names)}
    body: list[np.ndarray] = []
    for parts, axis_len, s in (
        (("torso",), 2, 0.05),
        (("l_arm", "r_arm"), 0, 0.06),
        (("l_leg", "r_leg"), 2, 0.05),
        (("neck",), 2, 0.12),
    ):
        girth = sum(_stretch(p, g[n], a, s * 1.4) for n in parts for a in (0, 1, 2) if a != axis_len)
        body.append(girth)
    body.append(_stretch(p, g["neck"], 2, 0.12))  # neck length
    torso = g["torso"]
    top = p[:, 2].max()

    def band(f, s=0.06):
        return torso * np.exp(-0.5 * ((p[:, 2] - f * top) / (s * top)) ** 2)

    body.append(_stretch(p, band(0.80) + g["l_arm"] + g["r_arm"], 0, 0.05))  # shoulders
    body.append(_stretch(p, band(0.72), 0, 0.06) + _stretch(p, band(0.72), 1, 0.06))  # chest
    body.append(_stretch(p, band(0.61, 0.04), 0, 0.10))  # waist
    body.append(_stretch(p, band(0.61, 0.05), 1, 0.14))  # belly
    hip = band(0.51, 0.05) + g["l_leg"] * np.exp(-0.5 * ((p[:, 2] - 0.48 * top) / (0.05 * top)) ** 2)
    body.append(_stretch(p, hip + g["r_leg"] * np.exp(-0.5 * ((p[:, 2] - 0.48 * top) / (0.05 * top)) ** 2), 0, 0.07))
    head: list[np.ndarray] = []
    for region in sp.shape_traits():
        if region == "build":
            continue
        for axis in range(3):
            s = [1.0, 1.0, 1.0]
            s[axis] = 1.12
            head.append(region_edit(sp, p, region, s) - p)
        for axis in (1, 2):  # move the region back/forward and up/down (mirrored pairs move together)
            o = [0.0, 0.0, 0.0]
            o[axis] = 0.004
            head.append(region_edit(sp, p, region, (1.0, 1.0, 1.0), o) - p)
    hand = g["l_hand"] + g["r_hand"]
    hands = [_stretch(p, hand, 2, 0.08) + _stretch(p, hand, 0, 0.03), _stretch(p, hand, 1, 0.08)]
    props = proportion_modes(sp)
    modes = np.stack(body + head + hands + props)
    nb, nh, nn = len(body), len(head), len(hands)
    return IdentityBasis(
        p,
        modes,
        sp.faces,
        {
            "body": (0, nb),
            "head": (nb, nb + nh),
            "hands": (nb + nh, nb + nh + nn),
            "proportions": (nb + nh + nn, nb + nh + nn + len(props)),
        },
        sp,
        source="MHR neutral body, LOD 4 (bundled), synthetic identity modes",
        key="bundled",
        meta={"lod": 4},
    )


_CACHE: dict[tuple, IdentityBasis] = {}


def load_basis(assets: str = "", lod: int = 0) -> IdentityBasis:
    """MHR's identity shapes when the assets are there (``assets`` or MHR_ASSETS, LOD ``lod`` or 1),
    else the bundled basis. Cached per process: sliders call this on every drag."""
    folder = assets or os.environ.get("MHR_ASSETS", "")
    key = (folder, int(lod))
    if key not in _CACHE:
        basis = None
        if folder or lod:
            from ..mhr import MHRModel

            try:
                basis = mhr_basis(MHRModel.load(folder or None, int(lod) or 1))
            except FileNotFoundError:
                if lod:  # asked for MHR by LOD: say so instead of quietly using the small body
                    raise
        _CACHE[key] = basis or _bundled_cached()
    return _CACHE[key]


def basis_for_key(key: str, assets: str = "") -> IdentityBasis:
    """The basis a stored character's coefficients belong to ("bundled" or "mhr:lod<N>")."""
    if not key or key == "bundled":
        return _bundled_cached()
    if key.startswith("mhr:lod"):
        return load_basis(assets, int(key[7:]))
    raise ValueError(f"unknown identity basis {key!r}; expected 'bundled' or 'mhr:lod<N>'")


def _bundled_cached() -> IdentityBasis:
    key = ("<bundled>", 0)
    if key not in _CACHE:
        _CACHE[key] = bundled_basis()
    return _CACHE[key]
