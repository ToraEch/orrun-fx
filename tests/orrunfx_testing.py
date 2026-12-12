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


# Wall-clock limits fail only where the machine is ours alone: nightly runs and ORRUNFX_STRICT_TIMING=1.
# On pull requests, shared CI runners run other jobs beside ours, so a slow run is a warning, not a red X
# (a correctness check never goes through here). tests/cloud/test_ci_health.py rejects raw `assert time...`.
STRICT_TIMING = any(os.environ.get(v, "") not in ("", "0") for v in ("ORRUNFX_STRICT_TIMING", "ORRUNFX_NIGHTLY"))


def check_speed(ok: bool, message: str) -> None:
    """A speed/time limit: fails on strict (nightly) runs, warns on pull-request runs."""
    if ok:
        return
    if STRICT_TIMING:
        raise AssertionError(message)
    import warnings

    warnings.warn(f"speed limit missed (fails only nightly): {message}", stacklevel=2)


def assert_fast(seconds: float, limit: float, what: str = "it") -> None:
    check_speed(seconds < limit, f"{what} took {seconds:.2f} s (limit {limit:g} s)")
