# SPDX-License-Identifier: GPL-3.0-or-later
"""Hand edits for the app's Body, Face and Family panels: region sliders, presets, background batches,
and a cached mesh call fast enough for a live viewport.

* ``shape_edit`` resizes and moves one region of a member. On a founder it reshapes the founder (and
  everyone who inherited that region follows); on anyone else it becomes an override of that region.
  Edits act on the neutral adult, so age, sex and health sliders still apply on top.
* Presets (``data/family_presets.json``) are named sets of region edits and sliders.
* ``add_batch`` makes background characters: siblings from given parents, or unrelated founders drawn
  from the species' variation, with sliders drawn from ranges. Member ``i`` gets seed ``seed + i``.
* ``member_mesh`` returns a member's rest mesh from a per-process cache of loaded families and species,
  so a slider drag doesn't reload MHR's assets or the family file each time.
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from pathlib import Path

import numpy as np

from .modifiers import NEUTRAL, RANGES
from .tree import Family


def _neutral_body(fam: Family, mid: str) -> np.ndarray:
    v = fam.resolve()[mid]["values"]
    sp = fam.species
    return sp.compose(float(v["height"][0]), v["proportions"], {n: v[n] for n in sp.shape_traits()})


def shape_edit(fam: Family, mid: str, region: str, scale=(1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0)) -> list[dict]:
    """Resize (per axis, about the region's centre) and move one shape region; returns the relatives that changed.

    The displacement goes into that region's own detail field, so exactly that region changes (feathered by
    its mask) and nothing else about the member does."""
    sp = fam.species
    if region not in sp.masks:
        raise ValueError(f"unknown region {region!r}; regions: {sp.shape_traits()}")
    s = np.asarray(scale, np.float64).reshape(3)
    if np.any(s <= 0.2) or np.any(s >= 5.0):
        raise ValueError("scale must be between 0.2 and 5 on every axis")
    before = fam.resolve()
    body = _neutral_body(fam, mid)
    w = sp.masks[region]
    c = (body * w[:, None]).sum(0) / max(float(w.sum()), 1e-12)
    d = (body - c) * (s - 1.0) + np.asarray(offset, np.float64).reshape(3)
    h = float(before[mid]["values"]["height"][0])
    value = before[mid]["values"][region] + d * (sp.base_height / h)
    if fam.members[mid].founder:
        fam.values[f"{mid}/{region}"] = value
        fam._touch()
    else:
        fam.set_control(mid, region, "override", value=value)
    return fam.changes(before)


@cache
def presets() -> dict:
    return json.loads(resources.files("splatchar").joinpath("data/family_presets.json").read_text())["presets"]


def apply_preset(fam: Family, mid: str, name: str, amount: float = 1.0) -> list[dict]:
    """Apply a preset's region edits and add its sliders (times ``amount``)."""
    if name not in presets():
        raise ValueError(f"unknown preset {name!r}; presets: {sorted(presets())}")
    p = presets()[name]
    before = fam.resolve()
    a = float(amount)
    for e in p.get("edits", []):
        if e["region"] not in fam.species.masks:
            raise ValueError(f"preset {name!r} edits {e['region']!r}, which the {fam.species.name} species lacks")
        scale = np.asarray(e.get("scale", (1, 1, 1)), np.float64) ** a
        offset = np.asarray(e.get("offset", (0, 0, 0)), np.float64) * a
        shape_edit(fam, mid, e["region"], scale, offset)
    if p.get("sliders"):
        cur = {**NEUTRAL, **fam.members[mid].modifiers}
        new = {k: float(np.clip(cur[k] + a * v, *RANGES[k])) for k, v in p["sliders"].items()}
        fam.set_modifiers(mid, **new)
    return fam.changes(before)


def _draw(rng: np.random.Generator, spec):
    if isinstance(spec, str):
        if spec == "either":
            return float(rng.choice([-1.0, 1.0]))
        raise ValueError(f"unknown range {spec!r}")
    lo, hi = (float(x) for x in spec)
    return float(rng.uniform(lo, hi))


def add_batch(
    fam: Family,
    count: int,
    seed: int = 0,
    parents: list[str] | None = None,
    ranges: dict | None = None,
    prefix: str = "bg",
    variation: float = 0.6,
) -> list[str]:
    """``count`` background members. With ``parents``: siblings. Without: unrelated founders drawn from the
    species' variation (height from ``ranges["height"]`` in metres, or the species' height spread).
    ``ranges`` may also hold slider ranges ([low, high]; sex may be "either" for -1 or +1)."""
    sp = fam.species
    ranges = dict(ranges or {})
    unknown = set(ranges) - set(NEUTRAL) - {"height"}
    if unknown:
        raise ValueError(f"unknown ranges {sorted(unknown)}; use height and {sorted(NEUTRAL)}")
    names, i = [], 0
    det, props = sp.population()
    while len(names) < int(count):
        mid = f"{prefix}{i + 1:03d}"
        i += 1
        if mid in fam.members:
            continue
        rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, len(names), 0xBA7C])
        mods = {k: _draw(rng, v) for k, v in ranges.items() if k != "height"}
        if parents:
            fam.add_child(mid, list(parents), weights=None, variation=variation, seed=int(seed) + len(names))
            if "height" in ranges:
                fam.set_control(mid, "height", "override", value=_draw(rng, ranges["height"]))
        else:
            z = rng.standard_normal(len(det))
            ht = sp.traits["height"]
            h = (
                _draw(rng, ranges["height"])
                if "height" in ranges
                else float(ht.clamp(ht.mean + ht.sigma * rng.standard_normal()))
            )
            body = sp.compose(h, np.tensordot(z, props, 1), {n: np.tensordot(z, det, 1) for n in sp.shape_traits()})
            traits = {}
            for tname, t in sp.traits.items():
                if t.kind in ("scalar", "color"):
                    mean = np.asarray(t.mean, np.float64).reshape(-1)
                    traits[tname] = t.clamp(
                        mean + np.asarray(t.sigma, np.float64).reshape(-1) * rng.standard_normal(len(mean))
                    )
                elif t.kind == "choice":
                    traits[tname] = t.options[int(rng.integers(len(t.options)))]
                elif t.kind == "seed":
                    traits[tname] = int(rng.integers(1, 2**31 - 1))
            fam.add_founder(mid, body, **traits)
        if mods:
            fam.set_modifiers(mid, **mods)
        names.append(mid)
    return names


# ------------------------------------------------------------------ live mesh
_FAMILIES: dict[str, tuple[float, Family]] = {}
_SPECIES: dict[str, object] = {}


def _cached_family(path: str | Path) -> Family:
    d = Family._dir(path).resolve()
    f = d / "family.json"
    npz = d / "values.npz"
    stamp = f.stat().st_mtime_ns + (npz.stat().st_mtime_ns if npz.exists() else 0)
    hit = _FAMILIES.get(str(d))
    if hit and hit[0] == stamp:
        return hit[1]
    ref = json.loads(f.read_text())["species"]
    key = json.dumps(ref, sort_keys=True) + "|" + (str(d) if ref.get("kind") == "file" else "")
    sp = _SPECIES.get(key)
    fam = Family.load(d, species=sp)
    _SPECIES[key] = fam.species
    _FAMILIES[str(d)] = (stamp, fam)
    return fam


def member_mesh(path: str | Path, member: str) -> dict:
    """A member's rest mesh as numpy: points (V, 3) metres (package frame), faces (F, 3), the same faces
    for every member and edit. Loaded families and species are cached per process."""
    fam = _cached_family(path)
    return {"points": fam.body(member), "faces": fam.species.faces}
