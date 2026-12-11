# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made scenes, including the phase-1 gate."""

from __future__ import annotations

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
    resolution: float = 0.03, seed: int = 0, device: str | None = None, motion: bool = True, width: float = 0.6
) -> Scene:
    """Phase-2 cloth gate.

    A two-panel tunic is sewn from flat patterns around a torso stand-in that
    then sways and turns. Two leather straps hang from the torso's sides, each
    ending in a buckle: brass (heavy) on the right, plastic (light) on the left.
    """
    from .scene import AnimatedBox, Attachment, Garment, Hardware, Keyframe, Panel, Seam, Strap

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
        s.hardware.append(Hardware(f"buckle_{side}", (x1 + sign * 0.02, -torso_he[1] - 0.01, zs), (0.025, 0.02, 0.004), material=mat))
        s.attachments += [
            Attachment(f"strap_{side}", "start", "torso", length=0.02),  # riveted patch
            Attachment(f"strap_{side}", "end", f"buckle_{side}"),
        ]
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    return s
