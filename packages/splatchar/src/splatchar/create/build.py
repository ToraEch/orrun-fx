# SPDX-License-Identifier: GPL-3.0-or-later
"""Character specs: the few numbers a new character is, and turning them into a package character.

A spec is plain JSON, small enough to keep on a scene object and in undo history::

    {"name": "Bg003", "basis": "mhr:lod1", "identity": [45 numbers], "tier": "background",
     "outputs": {}, "seed": 1003, "ranges": {...}, "family": {"path": ..., "member": ...}}

``identity`` means the same body at every MHR LOD, so a background character built at LOD 3 and
later promoted to hero at LOD 1 keeps its face. A family member (``family`` set) takes its exact
body from the family; ``identity`` then holds the closest fit, for sliders and previews.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .identity import IdentityBasis, basis_for_key, load_basis
from .tiers import OutputSettings, resolve

SPEC_KEYS = ("name", "basis", "identity", "tier", "outputs", "seed", "ranges", "family", "sliders")


def make_spec(name: str, basis: IdentityBasis, identity, tier: str = "hero", **extra) -> dict:
    resolve(tier, extra.get("outputs"))  # validates the tier and overrides
    spec = {
        "name": name,
        "basis": basis.key,
        "identity": [round(float(x), 6) for x in basis.coefficients(identity)],
        "tier": tier,
        "outputs": dict(extra.pop("outputs", None) or {}),
    }
    for k, v in extra.items():
        if k not in SPEC_KEYS:
            raise ValueError(f"unknown spec key {k!r}")
        if v is not None:
            spec[k] = v
    return spec


def read_spec(path: str | Path) -> dict:
    spec = json.loads(Path(path).read_text())
    for k in ("name", "identity", "tier"):
        if k not in spec:
            raise ValueError(f"{path}: not a character spec (no {k!r})")
    resolve(spec["tier"], spec.get("outputs"))
    return spec


def write_spec(path: str | Path, spec: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec, indent=1))
    return p


def output_basis(spec: dict, settings: OutputSettings, assets: str = "") -> IdentityBasis:
    """The basis to build at the tier's mesh LOD: MHR at that LOD when the spec is an MHR body and the
    assets are there; otherwise the spec's own basis (the bundled body has one LOD)."""
    key = spec.get("basis") or "bundled"
    if key.startswith("mhr:"):
        try:
            return load_basis(assets, settings.mesh_lod)
        except FileNotFoundError:
            pass
    return basis_for_key(key, assets)


def body_points(spec: dict, basis: IdentityBasis) -> np.ndarray:
    """The spec's rest body on ``basis`` (a family member's exact body when it has one there)."""
    fam = spec.get("family")
    if fam:
        from ..family.tree import Family

        f = Family.load(fam["path"])
        if len(f.species.base) == len(basis.base):
            return f.body(fam["member"])
    return basis.points(spec.get("identity"))


def build_character(spec: dict, assets: str = "", settings: OutputSettings | None = None):
    """A ``splatchar.package.Character`` for a spec at its tier: body, refitted skeleton, surfels."""
    from ..family.export import refit_joints
    from ..package import Body, Character
    from ..skeleton import Skeleton
    from ..surfels import seed_surfels

    settings = settings or resolve(spec["tier"], spec.get("outputs"))
    basis = output_basis(spec, settings, assets)
    rig = basis.species.rig
    pts = body_points(spec, basis)
    bind = refit_joints(rig["bind"], rig["parents"], rig["joint_indices"], rig["joint_weights"], basis.base, pts)
    w = rig["joint_weights"] / np.maximum(rig["joint_weights"].sum(1, keepdims=True), 1e-12)
    body = Body(
        points=pts,
        face_counts=np.full(len(basis.faces), 3),
        face_indices=basis.faces.ravel(),
        joint_indices=rig["joint_indices"],
        joint_weights=w,
    )
    height = float(pts[:, 2].max() - pts[:, 2].min())
    ch = Character(
        spec["name"],
        body,
        Skeleton(list(rig["joints"]), list(rig["parents"]), bind),
        [],
        body_model="mhr",
        measurements={"height_cm": round(height * 100, 2)},
        source=f"made in Orrun FX: {basis.source}; tier {spec['tier']}",
    )
    if settings.surfels > 0:
        ch.splats = seed_surfels(pts, basis.faces, settings.surfels, seed=int(spec.get("seed", 0)))
        if settings.binding == "sheet":
            from ..sheet import bind_to_sheet, seed_sheet
            from ..splats import quat_to_matrix, rest_world

            ch.sheet = seed_sheet(pts, basis.faces, 0.008, ch.body.joint_indices, ch.body.joint_weights)
            pos, quat, scale = rest_world(pts, ch.splats)
            s = ch.splats
            ch.splats = bind_to_sheet(
                ch.sheet,
                pos,
                quat_to_matrix(quat)[:, :, 2],
                scale,
                s.opacity,
                s.albedo,
                roughness=s.roughness,
                specular=s.specular,
            )
    return ch


def publish_spec(spec: dict, out_dir: str | Path, assets: str = "", note: str = "") -> dict:
    """Publish a spec as a new package version at its tier's settings."""
    from ..package import publish

    settings = resolve(spec["tier"], spec.get("outputs"))
    ch = build_character(spec, assets, settings)
    pub = publish(ch, out_dir, note=note or f"made in Orrun FX ({spec['tier']})")
    return {
        "path": str(pub.path),
        "version": pub.version,
        "points": len(ch.body.points),
        "surfels": len(ch.splats) if ch.splats is not None else 0,
        "binding": settings.binding if ch.splats is not None else "",
        "height_cm": ch.measurements["height_cm"],
        "settings": settings.to_dict(),
    }
