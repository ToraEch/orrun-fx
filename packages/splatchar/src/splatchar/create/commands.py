# SPDX-License-Identifier: GPL-3.0-or-later
"""create_* commands (CLI, MCP and the Orrun FX Character tab): sliders, presets, tiers, batches.

Identity coefficients travel as JSON lists. ``assets``/``lod`` pick MHR's identity shapes (or set
MHR_ASSETS); without them the bundled body with synthetic modes is used, so every command works
on a fresh install. Slider values are population sigmas (0 = average)."""

from __future__ import annotations

from ..commands import _json, command
from . import batch as B
from . import presets as P
from .build import make_spec, publish_spec, read_spec, write_spec
from .identity import basis_for_key, load_basis
from .sliders import slider_set
from .tiers import describe_tiers, resolve


def _sliders(assets: str = "", lod: int = 0, key: str = ""):
    basis = basis_for_key(key, assets) if key else load_basis(assets, int(lod))
    return slider_set(basis)


def _identity(v):
    return [float(x) for x in _json(v, [])]


@command
def create_sliders(identity: str = "", assets: str = "", lod: int = 0) -> dict:
    """Every body and face slider (id, label, panel, min, max, default, value, cm) for some identity
    coefficients (empty = the average body), plus the shape space they live in."""
    s = _sliders(assets, lod)
    return {"basis": s.basis.to_json(), "sliders": s.describe(_identity(identity))}


@command
def create_set_sliders(values: str, identity: str = "", assets: str = "", lod: int = 0) -> dict:
    """Move sliders ({id: sigmas}) and keep the rest still. Returns the new identity coefficients,
    every slider's achieved value and the largest miss (sigmas)."""
    s = _sliders(assets, lod)
    targets = {k: float(v) for k, v in _json(values, {}).items()}
    return {"basis": s.basis.key, **s.solve(_identity(identity), targets)}


@command
def create_presets(panel: str = "", user_file: str = "") -> dict:
    """Bundled and user body/face presets (panel "body", "face" or both)."""
    return {"presets": P.list_presets(user_file or None, panel)}


@command
def create_apply_preset(
    preset: str, identity: str = "", amount: float = 1.0, user_file: str = "", assets: str = "", lod: int = 0
) -> dict:
    """Apply a preset (amount 0..1 blends from the current body); its sliders move, the rest hold."""
    s = _sliders(assets, lod)
    ident = _identity(identity)
    targets = P.preset_targets(P.get_preset(preset, user_file or None), s.read(ident), amount)
    return {"basis": s.basis.key, "preset": preset, **s.solve(ident, targets)}


@command
def create_save_preset(
    user_file: str,
    preset: str,
    panel: str,
    identity: str = "",
    sliders: str = "",
    label: str = "",
    assets: str = "",
    lod: int = 0,
) -> dict:
    """Save a user preset: the given slider values, or the panel's current slider values of ``identity``."""
    vals = {k: float(v) for k, v in _json(sliders, {}).items()}
    if not vals:
        s = _sliders(assets, lod)
        now = s.read(_identity(identity))
        vals = {sp["id"]: now[sp["id"]] for sp in s.specs if sp.get("panel", "body") == panel}
    return P.save_preset(user_file, preset, label, panel, vals)


@command
def create_tiers() -> dict:
    """Output settings per tier (hero, background, crowd, far): mesh LOD, surfels, binding, sim level."""
    return {"tiers": describe_tiers()}


@command
def create_new(
    out_spec: str,
    name: str,
    tier: str = "hero",
    identity: str = "",
    preset: str = "",
    seed: int = -1,
    spread: float = 1.0,
    outputs: str = "",
    assets: str = "",
    lod: int = 0,
) -> dict:
    """Write a new character spec: given coefficients, a random draw (seed >= 0), or the average body,
    then an optional preset."""
    s = _sliders(assets, lod)
    import numpy as np

    c = _identity(identity)
    if not c and seed >= 0:
        c = s.sample(np.random.default_rng(int(seed)), None, spread).tolist()
    if preset:
        c = s.solve(c, P.preset_targets(P.get_preset(preset), s.read(c)))["identity"]
    spec = make_spec(name, s.basis, c, tier, outputs=_json(outputs, {}), seed=int(seed) if seed >= 0 else None)
    write_spec(out_spec, spec)
    return {"path": out_spec, "spec": spec, "settings": resolve(tier, spec["outputs"]).to_dict()}


@command
def create_batch(
    out_dir: str,
    count: int,
    seed: int = 0,
    ranges: str = "",
    spread: float = 1.0,
    tier: str = "background",
    prefix: str = "bg",
    family: str = "",
    parents: str = "",
    family_ranges: str = "",
    assets: str = "",
    lod: int = 0,
) -> dict:
    """Make ``count`` background characters as specs in ``out_dir``: population draws with slider
    ``ranges`` ({id: [lo, hi]} sigmas), or siblings/founders from a ``family`` folder (family_batch).
    Member i gets seed seed+i. Returns the names and a summary per member."""
    s = _sliders(assets, lod)
    return B.make_batch(
        out_dir, s, count, seed, _json(ranges, {}), spread, tier, prefix, family, parents, _json(family_ranges, {})
    )


@command
def create_reroll(spec: str, seed: int = -1, assets: str = "") -> dict:
    """Redraw one batch member with a new seed (or the given one); keeps its name, tier and ranges."""
    key = read_spec(spec).get("basis", "")
    return B.reroll(spec, _sliders(assets, key=key), None if seed < 0 else seed)


@command
def create_promote(spec: str, tier: str = "hero", out_dir: str = "", assets: str = "", note: str = "") -> dict:
    """Move a character to another tier (hero by default); with ``out_dir`` also publish it there at
    that tier's settings."""
    key = read_spec(spec).get("basis", "")
    out = B.promote(spec, _sliders(assets, key=key), tier)
    if out_dir:
        out["published"] = publish_spec(read_spec(spec), out_dir, assets, note)
    return out


@command
def create_publish(spec: str, out_dir: str, assets: str = "", note: str = "") -> dict:
    """Publish a character spec as a new package version at its tier's output settings."""
    return publish_spec(read_spec(spec), out_dir, assets, note)
