# SPDX-License-Identifier: GPL-3.0-or-later
"""What a character turns into at each tier: mesh LOD, surfel count, surfel binding and flesh sim level.

The tiers are the flesh solver's levels (``FleshSettings.preset``): ``hero`` for close-ups,
``background`` for mid-ground people, ``crowd`` and ``far`` for the rest. A character keeps its
tier and an optional ``outputs`` dict that overrides single settings; ``resolve`` merges them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

BINDINGS = ("sheet", "triangle")


@dataclass(frozen=True)
class OutputSettings:
    mesh_lod: int  # MHR LOD of the body mesh (0 densest .. 6 lightest); the bundled body is LOD 4
    surfels: int  # skin surfels for the splat output (0: mesh only)
    binding: str  # "sheet" (surfels ride the sliding skin sheet) or "triangle" (glued to mesh triangles)
    sim: str  # flesh sim level: hero | background | crowd | far
    label: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


TIERS: dict[str, OutputSettings] = {
    "hero": OutputSettings(
        1,
        200_000,
        "sheet",
        "hero",
        "Hero",
        "close-ups: dense mesh, sliding skin, full flesh dynamics (about 93 ms/frame on a 4090)",
    ),
    "background": OutputSettings(
        3,
        40_000,
        "triangle",
        "background",
        "Background",
        "mid-ground: lighter mesh, surfels glued to triangles, half the flesh substeps",
    ),
    "crowd": OutputSettings(
        5, 8_000, "triangle", "crowd", "Crowd", "far mid-ground: skinned flesh field only, no dynamics"
    ),
    "far": OutputSettings(6, 0, "triangle", "far", "Far", "distant: plain skinning, mesh only"),
}

SETTABLE = ("mesh_lod", "surfels", "binding", "sim")


def check_outputs(outputs: dict) -> dict:
    """Validate an overrides dict (any of mesh_lod, surfels, binding, sim); returns it cleaned."""
    if not isinstance(outputs, dict):
        raise ValueError("outputs must be a dict")
    bad = set(outputs) - set(SETTABLE)
    if bad:
        raise ValueError(f"unknown output settings {sorted(bad)}; settable: {list(SETTABLE)}")
    out = dict(outputs)
    if "mesh_lod" in out:
        if isinstance(out["mesh_lod"], bool) or not isinstance(out["mesh_lod"], int) or not 0 <= out["mesh_lod"] <= 6:
            raise ValueError("mesh_lod must be an integer 0..6")
    if "surfels" in out:
        if (
            isinstance(out["surfels"], bool)
            or not isinstance(out["surfels"], int)
            or not 0 <= out["surfels"] <= 2_000_000
        ):
            raise ValueError("surfels must be an integer 0..2,000,000")
    if "binding" in out and out["binding"] not in BINDINGS:
        raise ValueError(f"binding must be one of {BINDINGS}")
    if "sim" in out and out["sim"] not in TIERS:
        raise ValueError(f"sim must be one of {list(TIERS)}")
    return out


def resolve(tier: str, outputs: dict | None = None) -> OutputSettings:
    """A tier's settings with a character's overrides applied."""
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {list(TIERS)}, not {tier!r}")
    base = TIERS[tier]
    over = check_outputs(outputs or {})
    return OutputSettings(**{**{f.name: getattr(base, f.name) for f in fields(base)}, **over})


def describe_tiers() -> list[dict]:
    """Every tier's settings, for the Character tab's tier picker."""
    return [{"tier": k, **v.to_dict()} for k, v in TIERS.items()]
