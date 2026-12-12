# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the light core ends and the extras begin.

Orrun FX (the frozen app, its MCP server and its solvers) imports only the modules in
``CORE_MODULES``. They need numpy, Warp and USD and nothing else: no torch, gsplat, scipy, mcp
or Pillow at import time, and none of the extras packages below. The extras keep their heavy
imports inside the functions that use them, so every module still imports when those are missing
and only the call that needs one fails. ``tests/test_core_split.py`` checks all of this with the
heavy packages blocked.
"""

from __future__ import annotations

# anatomy field, skeleton and MHR loader, skin sheet, flesh solver, implants, validator,
# package reader and writer, surfels on the sheet, GPU posing
CORE_MODULES: tuple[str, ...] = (
    "splatchar",
    "splatchar.core",
    "splatchar.anatomy",
    "splatchar.anatomy_rules",
    "splatchar.arm",
    "splatchar.body",
    "splatchar.conventions",
    "splatchar.fit",
    "splatchar.full_body",
    "splatchar.gpu_pose",
    "splatchar.issues",
    "splatchar.mhr",
    "splatchar.muscles",
    "splatchar.package",
    "splatchar.sheet",
    "splatchar.skeleton",
    "splatchar.skinning",
    "splatchar.splats",
    "splatchar.stub",
    "splatchar.surfels",
    "splatchar.validate",
    "splatchar.flesh",
    "splatchar.flesh.field",
    "splatchar.flesh.gate",
    "splatchar.flesh.implants",
    "splatchar.flesh.pose",
    "splatchar.flesh.slack",
    "splatchar.flesh.solver",
    # family traits: inherit shape and look between characters (numpy only)
    "splatchar.family",
    "splatchar.family.demo",
    "splatchar.family.edit",
    "splatchar.family.export",
    "splatchar.family.inherit",
    "splatchar.family.modifiers",
    "splatchar.family.species",
    "splatchar.family.tree",
)

# extras: the pyproject extras each one's lazy imports need. Any module not in CORE_MODULES counts as
# an extra; this list documents the known ones.
# None of them is ever loaded by the core.
EXTRAS: dict[str, tuple[str, ...]] = {
    "splatchar.appearance": ("look", "splat", "spike"),  # Pillow; torch and gsplat for GPU fitting; scipy
    "splatchar.paint": ("look", "spike"),  # Splat Painter: Pillow, scipy
    "splatchar.model": ("spike",),  # field modeling: scipy for some fits
    "splatchar.mcp_server": ("mcp",),  # standalone MCP server
    "splatchar.render": ("splat", "spike"),  # our gsplat preview renderer
    "splatchar.bench": ("splat",),
    "splatchar.spike": (),
    "splatchar.preview": (),
    "splatchar.cli": (),
    "splatchar.commands": ("splat",),  # registers every command; the heavy ones import on use
    "splatchar.cloud": (),
}

# never imported at module level anywhere in the package
HEAVY_IMPORTS: tuple[str, ...] = ("torch", "torchvision", "gsplat", "scipy", "mcp", "PIL", "mhr")


def is_core(module: str) -> bool:
    return module in CORE_MODULES
