# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase-2 cloth gate as a regression test. Every later phase must keep this passing."""

import asyncio

import pytest

from orrunfx.cloth.gate import check, run_gate

pytestmark = pytest.mark.slow
CHECKS = 10


@pytest.fixture(scope="module")
def gate_run():
    engine, stats, track, _ = asyncio.run(run_gate(seconds=3.5, device="cpu", resolution=0.04))
    return engine, stats, track


def test_check_count(gate_run):
    assert len(check(*gate_run)) == CHECKS


@pytest.mark.parametrize("idx", range(CHECKS))
def test_cloth_gate_check(gate_run, idx):
    name, passed, detail = check(*gate_run)[idx]
    assert passed, f"{name}: {detail}"


def test_cloth_and_rigid_two_way():
    """A sheet dropped on a rigid crate through the coupler rests on it, and the crate stays put."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import Garment, Panel, RigidBox, Scene, Settings

    s = Scene(settings=Settings(device="cpu"))
    s.rigid_boxes.append(RigidBox("crate", (0, 0, 0.2), (0.2, 0.2, 0.2), density=300.0))
    s.garments.append(Garment("sheet", [Panel("p", [(-0.15, -0.15), (0.15, -0.15), (0.15, 0.15), (-0.15, 0.15)],
                                              position=(0, 0, 0.45), material="denim")], resolution=0.05, sew_time=0.0))  # fmt: skip
    s.coupling.append({"source": "rigid", "target": "cloth", "mode": "lagged"})
    sim = Simulation(s, cloth_substeps=24, substeps=48)
    sim.step(24)
    cloth = sim.solvers["cloth"]
    assert cloth.positions("sheet")[:, 2].min() > 0.4 - 0.005
    assert sim.stats()["rigid"]["bodies"]["crate"]["position"][2] == pytest.approx(0.2, abs=0.01)
