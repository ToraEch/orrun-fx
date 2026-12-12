# SPDX-License-Identifier: GPL-3.0-or-later
"""The destruction gate (D5): glass shatters into a curtain, a block dents a welded hull plate (docs/DESTRUCTION.md)."""

import asyncio

import pytest

from orrunfx.destruction.gate import check, run_gate


def _gate(seconds, device):
    engine, stats, track, _ = asyncio.run(run_gate(seconds, device, 0.05))
    failed = [(name, detail) for name, ok, detail in check(engine, stats, track) if not ok]
    assert not failed, failed


@pytest.mark.slow
def test_destruction_gate_on_cpu():
    _gate(0.75, "cpu")


@pytest.mark.gpu
def test_destruction_gate_on_gpu():
    from orrunfx_testing import cuda_device

    _gate(1.5, cuda_device())
