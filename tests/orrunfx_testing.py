# SPDX-License-Identifier: GPL-3.0-or-later
"""Helpers shared by test modules (imported by name; a conftest.py cannot be, since there are several)."""

from __future__ import annotations

import os

FUZZ_SCALE = float(os.environ.get("ORRUNFX_FUZZ_SCALE", "1"))


def examples(n: int) -> int:
    """Scale a test's Hypothesis example count by ORRUNFX_FUZZ_SCALE."""
    return max(1, int(n * FUZZ_SCALE))


def cuda_device() -> str | None:
    import warp as wp

    wp.init()
    return "cuda:0" if wp.is_cuda_available() else None
