# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas tests build their grids on the CPU. Make that Warp's default device too, so a launch or array that
forgets ``device=`` doesn't land on cuda:0 on the GPU runners (CPU arrays in a CUDA kernel crash the context)."""

import pytest
import warp as wp


@pytest.fixture(autouse=True)
def _cpu_by_default():
    with wp.ScopedDevice("cpu"):
        yield
