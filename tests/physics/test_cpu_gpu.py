# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU and GPU must agree. Runs on the RTX 4090 (pytest --gpu).

Rigid bodies alone are nearly deterministic across devices, so they must match
to a millimetre. With fluid, float rounding differs between CPU and GPU and
SPH is chaotic, so particles diverge, but everything a shot depends on (where
the boxes end up, the water level, the fluid volume) must still agree.
"""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx_testing import cuda_device
from orrunfx.core.commands import Engine

pytestmark = pytest.mark.gpu


def _run(preset_or_fn, device, frames, repeatable=False):
    e = Engine()
    if isinstance(preset_or_fn, str):
        e.new_scene(preset_or_fn, spacing=0.05, device=device)
    else:
        preset_or_fn(e)
    e.set_settings(device=device, repeatable=repeatable)
    e.step(frames)
    return e


@pytest.fixture(scope="module")
def gpu():
    return cuda_device() or pytest.skip("no CUDA device")


def _boxes(e):
    e.set_tank([0, 0, 0], [1, 1, 1])
    e.create_object("rigid_box", "a", position=[0.3, 0.5, 0.5], half_extents=[0.1, 0.1, 0.1], velocity=[1, 0, 0])
    e.create_object("rigid_box", "b", position=[0.7, 0.5, 0.3], half_extents=[0.08, 0.1, 0.05], density=300.0)


def test_rigid_bodies_agree(gpu):
    c, g = _run(_boxes, "cpu", 48), _run(_boxes, gpu, 48)
    pc, pg = c.sim.solvers["rigid"].body_transforms(), g.sim.solvers["rigid"].body_transforms()
    assert np.abs(pc[:, :3] - pg[:, :3]).max() < 1e-3


@pytest.mark.parametrize("preset", ["fluid_tank_gate", "heavy_splash", "dam_break"])
def test_fluid_shots_agree(gpu, preset):
    frames = 48
    c, g = _run(preset, "cpu", frames), _run(preset, gpu, frames)
    sc, sg = c.get_scene_stats(), g.get_scene_stats()
    assert sc["fluid"]["particles"] == sg["fluid"]["particles"]
    assert abs(sc["fluid"]["mean_density"] - sg["fluid"]["mean_density"]) / sc["fluid"]["mean_density"] < 0.01
    assert abs(sc["fluid"]["surface_height"] - sg["fluid"]["surface_height"]) < 0.02
    for name, body in sc.get("rigid", {}).get("bodies", {}).items():
        d = np.linalg.norm(np.subtract(body["position"], sg["rigid"]["bodies"][name]["position"]))
        assert d < 0.03, f"{name} ends {d * 100:.1f} cm apart on CPU and GPU"
    xc, xg = c.sim.solvers["fluid"].positions(), g.sim.solvers["fluid"].positions()
    assert abs(np.median(xc[:, 2]) - np.median(xg[:, 2])) < 0.02


def test_gpu_runs_repeat_bit_for_bit(gpu):
    """Repeatable mode (for caches and renders) must give identical runs; fast mode (the default) need not."""
    a, b = _run("heavy_splash", gpu, 12, True), _run("heavy_splash", gpu, 12, True)
    assert np.array_equal(a.sim.solvers["fluid"].positions(), b.sim.solvers["fluid"].positions())
    assert np.array_equal(a.sim.solvers["rigid"].body_transforms(), b.sim.solvers["rigid"].body_transforms())
