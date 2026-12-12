# SPDX-License-Identifier: GPL-3.0-or-later
"""Family traits commands (CLI, MCP and the family-tree tab all use these).

A family is a folder holding ``family.json`` and ``values.npz``; every command takes its path,
loads it, changes it, saves it and answers in JSON. Trait values: numbers for height (metres)
and scalars, [L, a, b] for colours, a string for choices, an integer for seeds. Shape traits
(face regions, build, proportions) take a body: an OBJ on the species topology.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..commands import command
from .tree import Family


def _load(path: str) -> Family:
    return Family.load(path)


def _body_from(fam: Family, mesh: str, demo_seed: int, height: float) -> np.ndarray | None:
    if mesh:
        from ..commands import read_obj

        pts, _ = read_obj(mesh)
        return np.asarray(pts, np.float64)
    if demo_seed >= 0:
        from .demo import demo_body

        return demo_body(fam.species, demo_seed, height or None)
    return None


def _traits(fam: Family, traits) -> dict:
    from ..commands import _json

    t = _json(traits, {})
    unknown = set(t) - set(fam.species.traits)
    if unknown:
        raise ValueError(f"unknown traits {sorted(unknown)}; known: {sorted(fam.species.traits)}")
    return t


@command
def family_create(path: str, name: str = "Family", species: str = "human", assets: str = "", lod: int = 0) -> dict:
    """Start an empty family in folder ``path``. species "human" uses MHR topology: the bundled LOD 4 body,
    or MHR's own LOD with its identity shapes when ``lod`` (and ``assets`` or MHR_ASSETS) is given. Any
    other species: the path of its ``species.json`` (see docs/characters/family-traits.md)."""
    import os

    from .tree import _species_from_json

    if species == "human":
        ref = {"kind": "human"}
        if lod:
            ref.update(lod=int(lod), assets=assets)
    else:
        sfile = Path(species).resolve()
        fdir = Path(path).resolve()
        try:
            rel = os.path.relpath(sfile, fdir)
        except ValueError:  # another drive on Windows
            rel = str(sfile)
        ref = {"kind": "file", "path": rel.replace(os.sep, "/")}
    fam = Family(_species_from_json(ref, Path(path).resolve()), name, ref)
    out = fam.save(path)
    return {"path": str(out), "species": fam.species.to_json()}


@command
def family_species(path: str) -> dict:
    """The family's species: every trait with its kind, heritability, label, crossover sharpness and range,
    and the age, sex and health sliders with their ranges."""
    sp = _load(path).species
    return {**sp.to_json(), "sliders": sp.sliders().to_json() if sp.has_sliders() else {}}


@command
def family_add_founder(
    path: str,
    member: str,
    name: str = "",
    mesh: str = "",
    traits: dict | None = None,
    demo_seed: int = -1,
    height: float = 0.0,
    modifiers: dict | None = None,
) -> dict:
    """Add a hand-made member. ``mesh``: an OBJ of its rest body on the species topology (default the
    species base; ``demo_seed`` >= 0 makes a random demo face instead). ``traits``: {trait: value} for
    colours, numbers, choices and seeds, e.g. {"skin_tone": [62, 14, 20], "eye_colour": [35, 6, 22]}.
    ``modifiers``: how old, which sex and how healthy the body and colours given are, e.g. {"age": 70,
    "sex": 1, "weight": 0.5}; they are taken off so children inherit the neutral adult."""
    from ..commands import _json

    fam = _load(path)
    t = _traits(fam, traits)
    if height:
        t["height"] = height
    fam.add_founder(member, _body_from(fam, mesh, demo_seed, height), name, _json(modifiers, {}), **t)
    fam.save(path)
    return fam.summary(member)


@command
def family_add_child(
    path: str,
    member: str,
    parents: str,
    name: str = "",
    weights: list | None = None,
    resemblance: float = 0.5,
    variation: float = 0.35,
    seed: int = 0,
) -> dict:
    """Add a member born of ``parents`` (list or comma-separated). ``resemblance``: 0 unrelated, 0.5
    natural, 1 a pure blend. ``weights``: per-parent share. ``variation``: sibling spread; ``seed``
    picks which sibling."""
    fam = _load(path)
    ps = [p.strip() for p in parents.split(",")] if isinstance(parents, str) else list(parents)
    fam.add_child(member, ps, name, weights, resemblance, variation, seed)
    fam.save(path)
    return {**fam.summary(member), "likeness": fam.likeness(member)}


@command
def family_set_member(
    path: str,
    member: str,
    resemblance: float = -1.0,
    variation: float = -1.0,
    seed: int = -1,
    weights: list | None = None,
    name: str = "",
) -> dict:
    """Change a child's resemblance, variation, seed, parent weights or name (negative = keep). Returns
    every relative whose traits changed with it (descendants follow live)."""
    fam = _load(path)
    before = fam.resolve()
    kw = {}
    if resemblance >= 0:
        kw["resemblance"] = float(resemblance)
    if variation >= 0:
        kw["variation"] = float(variation)
    if seed >= 0:
        kw["seed"] = int(seed)
    if weights:
        kw["weights"] = [float(w) for w in weights]
    if name:
        kw["name"] = name
    fam.set_member(member, **kw)
    changed = fam.changes(before)
    fam.save(path)
    return {"member": fam.summary(member), "changed": changed}


@command
def family_set_modifiers(
    path: str,
    member: str,
    age: float = -1.0,
    sex: float = -9.0,
    weight: float = -9.0,
    fitness: float = -9.0,
    frailty: float = -1.0,
) -> dict:
    """Age, sex and health sliders for one member, applied on top of what it inherited (never passed on).
    age 0..100 years, sex -1 female .. +1 male, weight and fitness -1 .. +1, frailty 0 .. 1 (ill health).
    Omitted sliders keep their value. Returns the member's standing height and colours as they look."""
    fam = _load(path)
    mods = {"age": age, "sex": sex, "weight": weight, "fitness": fitness, "frailty": frailty}
    keep = {"age": -1.0, "sex": -9.0, "weight": -9.0, "fitness": -9.0, "frailty": -1.0}
    fam.set_modifiers(member, **{k: v for k, v in mods.items() if v != keep[k]})
    fam.save(path)
    return fam.summary(member)


@command
def family_set_trait(
    path: str, member: str, trait: str, mode: str = "override", parent: str = "", value=None, mesh: str = ""
) -> dict:
    """Control one trait of one member. mode: "inherit" (default rule), "pin" (copy ``parent``'s trait,
    e.g. always mum's nose; follows her live), "freeze" (keep today's value), "override" (``value``, or
    for shape traits the region from ``mesh``). Overriding a founder's trait is how a family trait is
    edited: the answer lists every relative that changed with it."""
    from ..commands import _json

    fam = _load(path)
    before = fam.resolve()
    if mode == "override" and fam.species.traits[trait].kind in ("shape", "proportions", "height") and mesh:
        dec = fam.species.decompose(_body_from(fam, mesh, -1, 0.0))
        kind = fam.species.traits[trait].kind
        value = dec["detail"] if kind == "shape" else dec[kind]
    elif isinstance(value, str) and value[:1] in "[{0123456789-.":
        value = _json(value, None)
    fam.set_control(member, trait, mode, parent, value)
    changed = fam.changes(before)
    fam.save(path)
    return {"member": member, "trait": trait, "status": fam.resolve()[member]["status"][trait], "changed": changed}


@command
def family_set_signature(path: str, trait: str, source: str = "") -> dict:
    """Make ``trait`` a family signature: every descendant of ``source`` shares it (empty source clears)."""
    fam = _load(path)
    before = fam.resolve()
    fam.set_signature(trait, source)
    changed = fam.changes(before)
    fam.save(path)
    return {"signature": fam.signature, "changed": changed}


@command
def family_resolve(path: str, member: str = "") -> dict:
    """Every member (or one): controls, colour and number values, and where each trait came from
    (own, inherit + picked parent, pin, signature, freeze, override, mutation) for the UI's badges."""
    fam = _load(path)
    if member:
        return {**fam.summary(member), "likeness": fam.likeness(member) if fam.members[member].parents else {}}
    return fam.to_json()


@command
def family_export_member(path: str, member: str, out_obj: str = "", out_dir: str = "", note: str = "") -> dict:
    """Write a member's rest body as an OBJ (``out_obj``) and/or publish it as a character package version
    in ``out_dir`` (body, skeleton refitted to it, skin weights). Humans on MHR's own LOD also report
    their closest MHR identity weights."""
    from ..commands import write_obj

    fam = _load(path)
    out: dict = {"member": member}
    pts = fam.body(member)
    out["height_m"] = round(float(pts[:, 2].max() - pts[:, 2].min()), 4)
    if out_obj:
        write_obj(out_obj, pts, fam.species.faces)
        out["obj"] = str(Path(out_obj))
    if out_dir:
        from ..package import publish
        from .export import member_character

        ch = member_character(fam, member)
        pub = publish(ch, out_dir, note=note or f"family {fam.name}: {member}")
        out.update(path=str(pub.path), version=pub.version)
    if fam.species.modes is not None:
        from .export import fit_identity

        out["mhr_identity"] = fit_identity(fam.species, pts)
    return out


@command
def family_render(path: str, out_png: str, members: str = "", view: str = "head", size: int = 256) -> dict:
    """Contact sheet: one row per member, front and side, in each member's skin tone (view "head" or "body")."""
    from .demo import render_sheet

    fam = _load(path)
    ids = [m.strip() for m in members.split(",") if m.strip()] if isinstance(members, str) else list(members)
    return render_sheet(fam, out_png, ids or None, size=size, region="body" if view == "body" else "head")
