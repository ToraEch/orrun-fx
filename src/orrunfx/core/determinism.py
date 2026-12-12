# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast or repeatable simulation.

Repeatable runs give bit-identical results run to run, which film caches and regression tests need.
On CUDA, Warp makes atomics repeatable by recording every scatter and reading a count back to the host
after each launch, so the CPU waits for the GPU about a thousand times a frame: profiled on an RTX 4090
the gate scene ran 4.2x faster in fast mode (and on the CPU the two modes are the same speed).

So: fast while working, repeatable for caches, renders and tests. ``Settings.repeatable`` chooses;
``use()`` applies it to Warp's global default and to every orrun-fx solver module before solvers build.
"""

from __future__ import annotations

import sys

import warp as wp

# Modules that define kernels with float atomics. Module options are fixed per module, so each is set.
SOLVER_MODULES = (
    "orrunfx.solvers.rigid_newton",
    "orrunfx.solvers.sph_fluid",
    "orrunfx.solvers.cloth_vbd",
    "orrunfx.coupling.coupler",
    "orrunfx.destruction.glue",
    "orrunfx.destruction.debris",
    "orrunfx.destruction.crumple",
)

_repeatable = True


def mode(repeatable: bool | None = None) -> wp.DeterministicMode:
    r = _repeatable if repeatable is None else repeatable
    return wp.DeterministicMode.RUN_TO_RUN if r else wp.DeterministicMode.NOT_GUARANTEED


def use(repeatable: bool) -> None:
    """Make every solver built from now on fast or repeatable. Kernels recompile once per mode (cached)."""
    global _repeatable
    _repeatable = bool(repeatable)
    m = mode()
    wp.config.deterministic = m
    for name in SOLVER_MODULES:
        module = sys.modules.get(name)
        if module is not None:
            wp.set_module_options({"deterministic": m}, module=module)


def is_repeatable() -> bool:
    return _repeatable
