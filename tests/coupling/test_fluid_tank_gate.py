# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase-1 gate as a regression test. Every later phase must keep this passing."""

import asyncio

import numpy as np
import pytest
import warp as wp

from orrunfx.gate import check, run_gate

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def gate_run(tmp_path_factory):
    usd = tmp_path_factory.mktemp("cache") / "gate.usda"
    engine, stats, _ = asyncio.run(run_gate(seconds=3.0, device="cpu", usd=str(usd)))
    return engine, stats, usd


@pytest.mark.parametrize("idx", range(7))
def test_gate_check(gate_run, idx):
    engine, stats, _ = gate_run
    name, passed, detail = check(engine, stats)[idx]
    assert passed, f"{name}: {detail}"


def test_cache_written(gate_run):
    *_, usd = gate_run
    text = usd.read_text(encoding="utf-8")
    assert text.startswith("#usda 1.0") and 'def Points "water"' in text


DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_repeatable(device):
    from orrunfx.core.commands import Engine

    runs = []
    for _ in range(2):
        e = Engine()
        e.new_scene("fluid_tank_gate", spacing=0.05, device=device)
        e.set_settings(repeatable=True)
        e.step(24)
        runs.append((e.sim.solvers["fluid"].positions(), e.sim.solvers["rigid"].body_transforms()))
    assert np.array_equal(runs[0][0], runs[1][0])
    assert np.array_equal(runs[0][1], runs[1][1])
