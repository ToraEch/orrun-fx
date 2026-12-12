# SPDX-License-Identifier: GPL-3.0-or-later
"""Soak tests: keep the engine busy for a long time and watch for leaks and slowdowns.

Every cycle does what a long session does: switch scenes, edit, simulate,
reset, undo and redo, record and export a cache, save and load. Memory (process
RSS, Python objects, GPU memory) and step time are sampled every cycle.

    ORRUNFX_SOAK_MINUTES=120 pytest tests/soak --nightly   # the nightly run on the 4090
Every PR runs a 20-second version.
"""

from __future__ import annotations

import gc
import os
import random
import time

import numpy as np
import pytest

from orrunfx_testing import check_speed, cuda_device
from orrunfx.core.commands import Engine

pytestmark = pytest.mark.serial  # timing checks: they need the machine to themselves

PRESETS = ["fluid_tank_gate", "dam_break", "heavy_splash"]


def _cycle(e: Engine, rng: random.Random, tmp, device: str, preset: str) -> float:
    e.new_scene(preset, spacing=0.1, device=device)
    if e.scene.rigid_boxes:
        e.set_param(e.scene.rigid_boxes[0].name, "density", rng.uniform(200, 3000))
    e.start_recording()
    t = time.perf_counter()
    e.step(4)
    step_s = (time.perf_counter() - t) / 4
    e.export_cache(str(tmp / "cache.usda"))
    e.reset()
    e.step(1)
    e.undo()
    e.redo()
    e.add_marker(rng.randrange(100), "m")
    e.save_scene(str(tmp / "s.json"))
    e.load_scene(str(tmp / "s.json"))
    e.recorder = None
    return step_s


def _soak(seconds: float, tmp, device: str = "cpu") -> dict:
    import psutil

    proc = psutil.Process()
    rng = random.Random(0)
    e = Engine()
    gpu = device.startswith("cuda")
    if gpu:
        import warp as wp

        dev = wp.get_device(device)
    samples = []  # (elapsed, rss MB, python objects, gpu used MB, step s)
    start = time.monotonic()
    while True:
        # Presets take turns so step times are compared like for like.
        step_s = _cycle(e, rng, tmp, device, PRESETS[len(samples) % len(PRESETS)])
        gc.collect()
        gpu_mb = (dev.total_memory - dev.free_memory) / 2**20 if gpu else 0.0
        samples.append((time.monotonic() - start, proc.memory_info().rss / 2**20, len(gc.get_objects()), gpu_mb, step_s))
        if samples[-1][0] > seconds and len(samples) >= 5 * len(PRESETS):
            break
    a = np.array(samples)
    warm = a[len(a) // 4 :]  # ignore warm-up (kernel compiles, caches filling)
    hours = max((warm[-1, 0] - warm[0, 0]) / 3600, 1e-9)
    return {
        "cycles": len(a),
        "rss_growth_mb": float(warm[-1, 1] - warm[0, 1]),
        "rss_slope_mb_per_h": float(np.polyfit(warm[:, 0] / 3600, warm[:, 1], 1)[0]) if len(warm) > 2 else 0.0,
        "object_growth": int(warm[-1, 2] - warm[0, 2]),
        "gpu_growth_mb": float(warm[-1, 3] - warm[0, 3]),
        "slowdown": _slowdown(a[:, 4]),
        "hours": hours,
    }


def _slowdown(step_s: np.ndarray) -> float:
    """Worst ratio of late to early step time, per preset, after each preset's first run (kernel compiles)."""
    worst = 0.0
    for k in range(len(PRESETS)):
        t = step_s[k :: len(PRESETS)][1:]
        n = max(2, len(t) // 4)
        worst = max(worst, float(np.median(t[-n:]) / np.median(t[:n])))
    return worst


def _check(r: dict, long: bool) -> None:
    print(r)
    assert r["object_growth"] < 2000, f"Python objects keep piling up: {r}"
    assert r["rss_growth_mb"] < (200 if long else 150), f"memory keeps growing: {r}"
    if long:
        assert r["rss_slope_mb_per_h"] < 50, f"memory leak: {r}"
        assert r["gpu_growth_mb"] < 200, f"GPU memory leak: {r}"
    check_speed(r["slowdown"] < 1.5, f"steps got slower over time: {r}")


def test_short_soak(tmp_path):
    _check(_soak(20, tmp_path), long=False)


@pytest.mark.nightly
def test_long_soak_cpu(tmp_path):
    _check(_soak(float(os.environ.get("ORRUNFX_SOAK_MINUTES", 30)) * 60, tmp_path), long=True)


@pytest.mark.nightly
@pytest.mark.gpu
def test_long_soak_gpu(tmp_path):
    dev = cuda_device() or pytest.skip("no CUDA device")
    _check(_soak(float(os.environ.get("ORRUNFX_SOAK_MINUTES", 30)) * 60, tmp_path, dev), long=True)
