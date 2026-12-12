# SPDX-License-Identifier: GPL-3.0-or-later
"""Many background characters at once: from slider ranges or from a family, with seeded rerolls.

A batch is a folder of specs (``<name>.json``) plus ``batch.json`` listing them. Member ``i`` gets
seed ``seed + i``; the same seed always gives the same body, so a batch is reproducible from its
settings alone. Rerolling one member picks a new seed and redraws only that member. Promoting a
member sets its tier to hero (dropping per-character output overrides) and can publish it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .build import make_spec, read_spec, write_spec
from .identity import IdentityBasis
from .sliders import SliderSet

MAX_BATCH = 500
REROLL_STRIDE = 100_003  # a reroll's seed: far from every other member's seed


def _ranges(sliders: SliderSet, ranges: dict | None) -> dict[str, list[float]]:
    out = {}
    for sid, r in (ranges or {}).items():
        if sid not in sliders.ids:
            raise ValueError(f"unknown slider {sid!r} in ranges; known: {sliders.ids}")
        lo, hi = float(r[0]), float(r[1])
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi:
            raise ValueError(f"range for {sid} must be [low, high] with low <= high")
        out[sid] = [lo, hi]
    return out


def draw(sliders: SliderSet, seed: int, ranges: dict | None, spread: float) -> np.ndarray:
    """One member's coefficients from its seed."""
    return sliders.sample(np.random.default_rng(int(seed)), _ranges(sliders, ranges), spread)


def fit_identity(basis: IdentityBasis, points: np.ndarray) -> tuple[np.ndarray, float]:
    """Closest coefficients to a body on the basis' topology (plus a free translation); RMS miss in mm."""
    V = len(basis.base)
    A = np.concatenate([basis.modes.reshape(basis.size, -1).T, np.tile(np.eye(3), (V, 1))], 1)
    b = (np.asarray(points, np.float64) - basis.base).ravel()
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = A @ x - b
    return x[: basis.size], 1000 * float(np.sqrt((r.reshape(V, 3) ** 2).sum(1).mean()))


def _summary(sliders: SliderSet, spec: dict) -> dict:
    pts_h = (
        sliders.measure(sliders.basis.coefficients(spec["identity"]))[sliders.ids.index("height")]
        if "height" in sliders.ids
        else None
    )
    out = {
        "name": spec["name"],
        "seed": spec.get("seed"),
        "tier": spec["tier"],
        "sliders": sliders.read(spec["identity"]),
    }
    if pts_h is not None:
        out["height_cm"] = round(float(pts_h) * 100, 1)
    if spec.get("family"):
        out["family"] = spec["family"]
    return out


def make_batch(
    out_dir: str | Path,
    sliders: SliderSet,
    count: int,
    seed: int = 0,
    ranges: dict | None = None,
    spread: float = 1.0,
    tier: str = "background",
    prefix: str = "bg",
    family: str = "",
    parents: str = "",
    family_ranges: dict | None = None,
) -> dict:
    """Write ``count`` specs to ``out_dir``. With ``family`` (a family folder) the members come from
    its ``family_batch`` (siblings of ``parents``, or unrelated founders) and keep their exact bodies;
    otherwise each is a population draw with the slider ``ranges`` enforced."""
    count = int(count)
    if not 1 <= count <= MAX_BATCH:
        raise ValueError(f"count must be 1..{MAX_BATCH}")
    if not prefix or not prefix.replace("_", "").isalnum():
        raise ValueError("prefix must be letters, digits and underscores")
    out = Path(out_dir)
    basis = sliders.basis
    specs = []
    if family:
        specs = _family_specs(sliders, family, count, seed, parents, family_ranges, prefix, tier)
    else:
        rng_ranges = _ranges(sliders, ranges)
        width = max(3, len(str(count)))
        for i in range(count):
            s = int(seed) + i
            c = draw(sliders, s, rng_ranges, spread)
            specs.append(
                make_spec(
                    f"{prefix}{i + 1:0{width}d}",
                    basis,
                    c,
                    tier,
                    seed=s,
                    ranges={"sliders": rng_ranges, "spread": float(spread)},
                )
            )
    for spec in specs:
        write_spec(out / f"{spec['name']}.json", spec)
    index = {
        "count": len(specs),
        "seed": int(seed),
        "tier": tier,
        "prefix": prefix,
        "basis": basis.key,
        "family": family or None,
        "members": [s["name"] for s in specs],
    }
    (out / "batch.json").write_text(json.dumps(index, indent=1))
    return {"path": str(out), "members": index["members"], "summaries": [_summary(sliders, s) for s in specs]}


def _family_specs(sliders, family, count, seed, parents, family_ranges, prefix, tier) -> list[dict]:
    from ..family.commands import family_batch
    from ..family.tree import Family

    res = family_batch(
        path=family, count=int(count), seed=int(seed), parents=parents, ranges=family_ranges or {}, prefix=prefix
    )
    fam = Family.load(family)
    specs = []
    for name, summ in zip(res["members"], res.get("summaries") or [{}] * len(res["members"]), strict=True):
        pts = fam.body(name)
        if len(pts) == len(sliders.basis.base):
            c, miss = fit_identity(sliders.basis, pts)
        else:
            c, miss = np.zeros(sliders.basis.size), float("nan")
        specs.append(
            make_spec(
                name,
                sliders.basis,
                c,
                tier,
                seed=summ.get("seed"),
                family={"path": str(family), "member": name, "fit_mm": round(miss, 3)},
            )
        )
    return specs


def reroll(spec_path: str | Path, sliders: SliderSet, seed: int | None = None) -> dict:
    """Redraw one member with a new seed (same ranges, same name). Family members are redrawn by the
    family (``family_set_member`` with the new seed)."""
    spec = read_spec(spec_path)
    new_seed = int(seed) if seed is not None and seed >= 0 else int(spec.get("seed") or 0) + REROLL_STRIDE
    fam = spec.get("family")
    if fam:
        from ..family.commands import family_set_member
        from ..family.tree import Family

        if Family.load(fam["path"]).members[fam["member"]].founder:
            raise ValueError(f"{fam['member']} is a family founder: make a new batch to redraw founders")
        family_set_member(path=fam["path"], member=fam["member"], seed=new_seed)
        pts = Family.load(fam["path"]).body(fam["member"])
        c, miss = (
            fit_identity(sliders.basis, pts)
            if len(pts) == len(sliders.basis.base)
            else (np.zeros(sliders.basis.size), float("nan"))
        )
        fam = {**fam, "fit_mm": round(miss, 3)}
    else:
        r = spec.get("ranges") or {}
        c = draw(sliders, new_seed, r.get("sliders"), r.get("spread", 1.0))
    spec = make_spec(
        spec["name"],
        sliders.basis,
        c,
        spec["tier"],
        outputs=spec.get("outputs"),
        seed=new_seed,
        ranges=spec.get("ranges"),
        family=fam,
    )
    write_spec(spec_path, spec)
    return _summary(sliders, spec)


def promote(spec_path: str | Path, sliders: SliderSet, tier: str = "hero") -> dict:
    """Move a member to another tier (hero by default); per-character output overrides are dropped."""
    spec = read_spec(spec_path)
    spec = {**spec, "tier": tier, "outputs": {}}
    make_spec(spec["name"], sliders.basis, spec["identity"], tier)  # validates the tier
    write_spec(spec_path, spec)
    return _summary(sliders, spec)
