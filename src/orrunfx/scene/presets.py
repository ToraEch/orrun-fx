# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made scenes, including the phase-1 gate."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .scene import FluidBlock, RigidBox, Scene, Settings, Tank


def fluid_tank_gate(spacing: float = 0.04, seed: int = 0, device: str | None = None) -> Scene:
    """Phase-1 gate: three boxes (light, neutral, heavy) dropped into a fluid tank."""
    s = Scene(settings=Settings(fps=24.0, seed=seed, device=device), tank=Tank((0.0, 0.0, 0.0), (1.2, 0.6, 1.0)))
    s.fluids.append(FluidBlock("water", (0.0, 0.0, 0.0), (1.2, 0.6, 0.4), spacing=spacing, density=1000.0))
    he = (0.08, 0.08, 0.08)
    s.rigid_boxes += [
        RigidBox("light", (0.25, 0.3, 0.6), he, density=400.0),
        RigidBox("neutral", (0.6, 0.3, 0.6), he, density=1000.0),
        RigidBox("heavy", (0.95, 0.3, 0.6), he, density=3000.0),
    ]
    s.coupling.append({"source": "rigid", "target": "fluid", "mode": "lagged"})
    return s


def dam_break(spacing: float = 0.04, seed: int = 0, device: str | None = None) -> Scene:
    """A column of water released against one wall of a long tank."""
    s = Scene(settings=Settings(fps=24.0, seed=seed, device=device), tank=Tank((0.0, 0.0, 0.0), (1.6, 0.5, 0.9)))
    s.fluids.append(FluidBlock("water", (0.0, 0.0, 0.0), (0.5, 0.5, 0.6), spacing=spacing, density=1000.0))
    return s


def heavy_splash(spacing: float = 0.04, seed: int = 0, device: str | None = None) -> Scene:
    """A dense block thrown down into a shallow pool."""
    s = Scene(settings=Settings(fps=24.0, seed=seed, device=device), tank=Tank((0.0, 0.0, 0.0), (1.2, 0.6, 1.0)))
    s.fluids.append(FluidBlock("water", (0.0, 0.0, 0.0), (1.2, 0.6, 0.3), spacing=spacing, density=1000.0))
    s.rigid_boxes.append(RigidBox("block", (0.6, 0.3, 0.8), (0.12, 0.1, 0.06), density=2500.0, velocity=(0.0, 0.0, -2.5)))
    s.coupling.append({"source": "rigid", "target": "fluid", "mode": "lagged"})
    return s


def tunic_panels(
    width: float = 0.6, height: float = 0.6, neck: float = 0.2, neck_depth: float = 0.06, shoulder_drop: float = 0.06
):
    """Outline of a simple tunic panel, bottom-left corner at the origin.

    Edges: 0 hem, 1 right side, 2 right shoulder, 3-4 neckline, 5 left shoulder, 6 left side.
    The shoulders slope down by ``shoulder_drop`` towards the sides, as on a
    real pattern; square shoulders on a sloped or boxy body stand up in "ears".
    """
    a, b = (width - neck) / 2, (width + neck) / 2
    hs = height - shoulder_drop
    return [(0.0, 0.0), (width, 0.0), (width, hs), (b, height), (width / 2, height - neck_depth), (a, height), (0.0, hs)]


def cloth_gate(
    resolution: float = 0.03,
    seed: int = 0,
    device: str | None = None,
    motion: bool = True,
    width: float = 0.6,
    spacing: float | None = None,
) -> Scene:
    """Phase-2 cloth gate. ``spacing`` (as the other presets name it) sets the mesh resolution.

    A two-panel tunic is sewn from flat patterns around a torso stand-in that
    then sways and turns. Two leather straps hang from the torso's sides, each
    ending in a buckle: brass (heavy) on the right, plastic (light) on the left.
    """
    from .scene import AnimatedBox, Attachment, Garment, Hardware, Keyframe, Panel, Seam, Strap

    resolution = spacing or resolution
    s = Scene(settings=Settings(fps=24.0, seed=seed, device=device))
    torso_he = (0.16, 0.10, 0.30)
    z0 = 1.2
    keys = [Keyframe(0.0, (0.0, 0.0, z0))]
    if motion:
        keys += [
            Keyframe(0.8, (0.0, 0.0, z0)),
            Keyframe(1.3, (0.25, 0.0, z0 + 0.05), (0.0, 0.0, 10.0)),
            Keyframe(1.9, (-0.10, 0.0, z0), (0.0, 0.0, -8.0)),
            Keyframe(2.3, (0.0, 0.0, z0), (0.0, 0.0, 0.0)),
        ]
    s.animated_boxes.append(AnimatedBox("torso", torso_he, keys))
    neck_he = (0.045, 0.045, 0.08)
    dz = torso_he[2] + neck_he[2]
    s.animated_boxes.append(
        AnimatedBox("neck", neck_he, [Keyframe(k.time, (k.position[0], k.position[1], k.position[2] + dz), k.rotation) for k in keys])
    )

    w, h = width, 0.6
    outline = tunic_panels(w, h, neck=0.24, neck_depth=0.09)
    top = z0 + torso_he[2] + 0.04  # panel tops just above the shoulders
    gap = torso_he[1] + 0.04
    front = Panel("front", outline, position=(-w / 2, -gap, top - h), rotation=(90.0, 0.0, 0.0), material="cotton")
    back = Panel("back", outline, position=(w / 2, gap, top - h), rotation=(90.0, 0.0, 180.0), material="cotton")
    seams = [
        Seam("front", 2, "back", 5),  # right shoulder
        Seam("front", 5, "back", 2),  # left shoulder
        Seam("front", 1, "back", 6),  # right side
        Seam("front", 6, "back", 1),  # left side
    ]
    s.garments.append(Garment("tunic", [front, back], seams, resolution=resolution))

    # straps start on the torso's sides at hip height and stick out sideways
    L = 0.25
    zs = z0 - 0.15
    for side, sign, mat in (("right", 1.0, "brass"), ("left", -1.0, "plastic")):
        x0 = sign * (torso_he[0] + 0.005)
        x1 = x0 + sign * L
        s.straps.append(Strap(f"strap_{side}", (x0, -torso_he[1] - 0.01, zs), (x1, -torso_he[1] - 0.01, zs),
                              width=0.025, material="leather", resolution=0.0125))  # fmt: skip
        # the buckle's near face sits 2 mm past the strap's end: the strap is held on it, not pushed through it
        bx = x1 + sign * (0.025 + 0.002)
        s.hardware.append(Hardware(f"buckle_{side}", (bx, -torso_he[1] - 0.01, zs), (0.025, 0.02, 0.004), material=mat))
        s.attachments += [
            Attachment(f"strap_{side}", "start", "torso", length=0.02),  # riveted patch
            Attachment(f"strap_{side}", "end", f"buckle_{side}"),
        ]
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    return s


def destruction_gate(resolution: float = 0.05, seed: int = 0, device: str | None = None,
                     spacing: float | None = None) -> Scene:
    """Destruction gate (docs/DESTRUCTION.md, D5): a section of a ship's hull is hit.

    A steel slug breaks a glass partition into shards, which fly into a hanging cloth curtain behind it; a
    heavier block dents a hull plate welded into its frame. ``spacing`` (as the other presets name it) sets the
    cloth and plate mesh size."""
    from .scene import Attachment, Breakable, Garment, MetalSheet, Panel

    res = spacing or resolution
    s = Scene(settings=Settings(fps=24.0, seed=seed, device=device))
    # glass partition standing on the deck, glued to it, broken round where the slug hits
    s.breakables.append(Breakable("partition", (0.0, 0.0, 0.4), (0.35, 0.01, 0.4), material="glass", pieces=40,
                                  seed=seed, impact=(0.0, -0.01, 0.45), impact_focus=1.0, anchored=True,
                                  strength=0.1))  # plain annealed pane: its flaws break it at a tenth of glass's strength
    # (slower than a bullet: the rigid solver's 24 substeps a frame must not let it skip through the pane)
    s.rigid_boxes.append(RigidBox("slug", (0.0, -0.4, 0.45), (0.05, 0.05, 0.05), density=7800.0,
                                  velocity=(0.0, 10.0, 0.0)))
    # the curtain hangs from its top edge 0.45 m behind the glass and catches the shards
    w = 0.7
    outline = [(0.0, 0.0), (w, 0.0), (w, 0.6), (0.0, 0.6)]
    s.garments.append(Garment("curtain", [Panel("p", outline, position=(-w / 2, 0.45, 0.25), rotation=(90.0, 0.0, 0.0),
                                                material="cotton")], resolution=max(res, 0.03), sew_time=0.0))
    s.attachments.append(Attachment("curtain", "p:2"))
    s.coupling.append({"source": "rigid", "target": "cloth", "mode": "lagged"})
    # a hull plate standing upright, welded all round, struck square by a 31 kg block
    s.metal_sheets.append(MetalSheet("hull_plate", position=(1.6, 0.0, 0.6), size=(0.8, 0.8), rotation=(90.0, 0.0, 0.0),
                                     thickness=0.002, resolution=max(res, 0.04), welded="all", weld_strength=0.0))
    s.rigid_boxes.append(RigidBox("block", (1.6, -0.45, 0.6), (0.1, 0.1, 0.1), density=3900.0,
                                  velocity=(0.0, 9.0, 0.0)))
    return s


@dataclass(frozen=True)
class Preset:
    label: str
    description: str
    build: Callable[..., Scene]


# Display order is the order of the preset strip.
PRESETS: dict[str, Preset] = {
    "fluid_tank_gate": Preset("Floating boxes", "Light, neutral and heavy boxes dropped into a tank", fluid_tank_gate),
    "dam_break": Preset("Dam break", "A column of water collapses along a long tank", dam_break),
    "heavy_splash": Preset("Heavy splash", "A dense block thrown into a shallow pool", heavy_splash),
    "cloth_gate": Preset("Tunic and buckles", "A tunic sewn onto a moving body, straps carrying heavy and light buckles", cloth_gate),
    "destruction_gate": Preset("Hull hit", "A slug shatters glass into a curtain; a block dents a welded hull plate",
                               destruction_gate),
}
