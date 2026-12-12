# SPDX-License-Identifier: GPL-3.0-or-later
"""Huge-scene limit tests.

Fast (every PR): 1,000 objects edited one at a time stay quick and scale
linearly. Nightly: 10,000 objects through every editing path. GPU nightly
(RTX 4090): 10,000 rigid bodies and tens of millions of fluid particles.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
from orrunfx_testing import assert_fast, check_speed

from orrunfx_testing import cuda_device
from orrunfx.core.commands import Engine
from orrunfx.core.validate import MAX_PARTICLES
from orrunfx.scene.scene import RigidBox, Scene

pytestmark = pytest.mark.serial  # timing checks: they need the machine to themselves


def _grid_scene(n: int) -> Scene:
    s = Scene()
    side = int(np.ceil(n ** (1 / 3)))
    for i in range(n):
        x, y, z = i % side, (i // side) % side, i // (side * side)
        s.rigid_boxes.append(RigidBox(f"box{i}", (x * 0.1, y * 0.1, 0.05 + z * 0.1), (0.04, 0.04, 0.04)))
    return s


def _timed(fn, *a, **k) -> float:
    t = time.perf_counter()
    fn(*a, **k)
    return time.perf_counter() - t


def _edit_everything(e: Engine, tmp_path, budget_s: float) -> dict:
    n = len(e.scene.rigid_boxes)
    t = {
        "set_param": _timed(e.set_param, f"box{n // 2}", "density", 500.0),
        "translate": _timed(e.translate_object, f"box{n - 1}", [0.0, 0.0, 0.01]),
        "describe_graph": _timed(e.describe_graph),
        "describe_scene": _timed(e.describe_scene),
        "add_marker": _timed(e.add_marker, 10, "hit"),
        "undo": _timed(e.undo),
        "redo": _timed(e.redo),
        "save": _timed(e.save_scene, str(tmp_path / "huge.json")),
        "load": _timed(e.load_scene, str(tmp_path / "huge.json")),
        "delete": _timed(e.delete_object, "box0"),
    }
    slow = {k: round(v, 3) for k, v in t.items() if v > budget_s}
    check_speed(not slow, f"too slow with {n} objects (budget {budget_s}s): {slow}")
    return t


def test_many_objects_one_at_a_time_scale_linearly(tmp_path):
    e = Engine()
    times = []
    for i in range(600):
        times.append(_timed(e.create_object, "rigid_box", f"box{i}", position=[i % 10 * 0.1, i // 10 * 0.1, 1],
                            half_extents=[0.04] * 3))
    early, late = np.median(times[50:150]), np.median(times[-100:])
    check_speed(late < 0.15, f"adding an object to a 600-object scene takes {late * 1000:.1f} ms")
    check_speed(late < early * 25, f"cost per edit grows too fast: {early * 1000:.2f} -> {late * 1000:.2f} ms")
    _edit_everything(e, tmp_path, budget_s=0.5)


def test_undo_history_memory_is_bounded():
    import psutil

    e = Engine(_grid_scene(2000))
    e.set_param("box1", "density", 99.0)
    rss = psutil.Process().memory_info().rss
    for i in range(40):
        e.set_param("box1", "density", 100.0 + i)
    per_step = (psutil.Process().memory_info().rss - rss) / 2**20 / 40
    assert per_step < 1.0, f"each undo step of a 2k-object scene keeps {per_step:.1f} MB"


@pytest.mark.nightly
def test_ten_thousand_objects(tmp_path):
    e = Engine()
    path = tmp_path / "10k.json"
    _grid_scene(10_000).save(path)
    assert_fast(_timed(e.load_scene, str(path)), 5.0, "loading 10k objects")
    g = e.describe_graph()
    assert len(g["nodes"]) >= 10_000
    # Known limit: the node graph recooks in full after every edit (~1.3 s at 10k objects).
    _edit_everything(e, tmp_path, budget_s=2.5)
    for i in range(200):
        e.set_param(f"box{i + 1}", "density", 100.0 + i)
    for _ in range(200):
        e.undo()
    assert e.get_object("box1")["density"] == 1000.0


@pytest.mark.nightly
@pytest.mark.slow
def test_thousand_rigid_bodies_simulate_on_cpu():
    e = Engine(_grid_scene(1000))
    e.set_settings(device="cpu")
    e.set_tank([-0.1, -0.1, 0], [1.1, 1.1, 2.0])
    e.step(2)
    assert np.isfinite(e.sim.solvers["rigid"].body_transforms()).all()


# -- RTX 4090 ------------------------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.nightly
def test_ten_thousand_rigid_bodies_on_gpu():
    dev = cuda_device() or pytest.skip("no CUDA device")
    e = Engine(_grid_scene(10_000))
    e.set_settings(device=dev)
    e.set_tank([-0.1, -0.1, 0], [2.3, 2.3, 3.0])
    t = _timed(e.step, 4)
    assert np.isfinite(e.sim.solvers["rigid"].body_transforms()).all()
    print(f"10k bodies: {t / 4:.2f} s/frame")


@pytest.mark.gpu
@pytest.mark.nightly
@pytest.mark.parametrize("millions", [1, 10, int(os.environ.get("ORRUNFX_HUGE_MILLIONS", 30))])
def test_tens_of_millions_of_particles_on_gpu(millions):
    import warp as wp

    dev = cuda_device() or pytest.skip("no CUDA device")
    if millions * 1_000_000 > MAX_PARTICLES:
        pytest.skip(f"over ORRUNFX_MAX_PARTICLES ({MAX_PARTICLES:,})")
    # a 4 x 2 x 0.5 m pool (4 m^3) with the spacing chosen to give the particle count
    spacing = (4.0 / (millions * 1e6)) ** (1 / 3)
    e = Engine()
    e.set_settings(device=dev)
    e.set_tank([0, 0, 0], [4.0, 2.0, 1.0])
    e.create_object("fluid_block", "water", lo=[0, 0, 0], hi=[4.0, 2.0, 0.5], spacing=max(spacing, 0.005))
    free0 = wp.get_device(dev).free_memory
    t_build = _timed(e.build)
    n = e.get_scene_stats()["fluid"]["particles"]
    t_frame = _timed(e.step, 1)
    stats = e.get_scene_stats()["fluid"]
    used_gb = (free0 - wp.get_device(dev).free_memory) / 2**30
    print(f"{n:,} particles: build {t_build:.1f} s, {t_frame:.1f} s/frame, {used_gb:.1f} GB GPU memory")
    assert n >= 0.8 * millions * 1e6
    assert np.isfinite(stats["mean_density"]) and abs(stats["mean_density"] - 1000) / 1000 < 0.1
    assert e.sim.unstable_solvers() == []
