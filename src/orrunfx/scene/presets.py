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
