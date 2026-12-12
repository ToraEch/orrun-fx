# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical characters in Orrun FX: the adapter to the character core (``packages/splatchar``).

- ``commands``: every splatchar command as an Engine command (and MCP tool) named ``char_*``, in the
  ``char_body``, ``char_look`` and ``char_model`` groups, plus scene-level character commands.
- ``orrunfx.scene.scene.Character``: a character in the scene (package, pose keys, level of detail).
- ``orrunfx.solvers.character``: the solver that runs its fat and skin sim with the other solvers.

Orrun FX imports only splatchar's light core here (numpy, Warp, USD; see ``splatchar.core``). The
look tools that need torch or gsplat import them when called, and say so if they are missing.
"""

from __future__ import annotations

import importlib.util


def available() -> bool:
    """Whether the character core is installed (``pip install ./packages/splatchar``)."""
    return importlib.util.find_spec("splatchar") is not None
