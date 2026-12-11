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
}
