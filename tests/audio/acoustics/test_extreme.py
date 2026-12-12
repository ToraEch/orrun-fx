"""Extreme inputs: random and broken geometry, huge scenes, odd endpoints. Nothing may crash, hang or give NaN."""

import os
import time

import numpy as np
import pytest
from orrunfx_testing import assert_fast

from orrunfx.audio.acoustics import estimate, metrics
from orrunfx.audio.acoustics.geometry import AcousticScene, Endpoint, SceneError

SCALE = int(os.environ.get("ORRUNFX_FUZZ_SCALE", "1"))


def random_scene(rng, n_tris):
    v = rng.uniform(-5, 5, (n_tris * 3, 3))
    if rng.random() < 0.3:
        v[rng.integers(0, len(v), 5)] = v[0]  # repeated vertices
    t = np.arange(n_tris * 3).reshape(-1, 3)
    labels = ["concrete", "Material.001", "glass", "foliage"]
    s = AcousticScene(v, t, labels, rng.integers(0, 4, n_tris))
    s.sources.append(Endpoint("s", tuple(rng.uniform(-4, 4, 3))))
    s.listeners.append(Endpoint("l", tuple(rng.uniform(-4, 4, 3))))
    return s


@pytest.mark.parametrize("seed", range(10 * SCALE))
def test_triangle_soup_estimates_without_crashing(seed):
    rng = np.random.default_rng(seed)
    s = random_scene(rng, int(rng.integers(1, 300)))
    s.clean()
    r = estimate.room(s)
    for k in ("sabine_s", "eyring_s"):
        if r[k] is not None:
            assert all(x >= 0 for x in r[k])
    assert isinstance(s.summary()["closed"], bool)


@pytest.mark.steam
@pytest.mark.parametrize("seed", range(5 * SCALE))
def test_triangle_soup_bakes_finite(seed):
    from orrunfx.audio.acoustics.bake import Baker, BakeSettings

    rng = np.random.default_rng(100 + seed)
    s = random_scene(rng, int(rng.integers(1, 2000)))
    s.clean()
    if not len(s.triangles):
        return
    with Baker(s, BakeSettings(duration=0.25, rays=1024)) as b:
        ir = b.bake(formats=("mono", "stereo", "binaural", "ambix"))[0]
    for v in ir.decodes.values():
        assert np.all(np.isfinite(v))


def test_degenerate_only_scene():
    s = AcousticScene(np.zeros((3, 3)), [[0, 1, 2]], ["x"], [0])
    assert s.clean() == {"degenerate": 1} and len(s.triangles) == 0
    assert estimate.room(s)["eyring_s"] is None


def test_tiny_and_enormous_rooms():
    tiny = AcousticScene.box((0, 0, 0), (0.05, 0.05, 0.05), "metal")
    tiny.listeners.append(Endpoint("l", (0.025, 0.025, 0.025)))
    r = estimate.room(tiny)
    assert r["closed"] and r["volume_m3"] == pytest.approx(1.25e-4, rel=0.5)
    huge = AcousticScene.box((0, 0, 0), (2000, 2000, 300), "rock")  # a cavern
    huge.listeners.append(Endpoint("l", (1000, 1000, 150)))
    t = time.time()
    r = estimate.room(huge)
    assert r["volume_m3"] == pytest.approx(1.2e9, rel=0.05)
    assert_fast(time.time() - t, 30, "a cavern estimate")


def test_far_off_coordinates_keep_precision():
    s = AcousticScene.box((1e5, 1e5, 0), (1e5 + 8, 1e5 + 6, 3), "brick")
    s.listeners.append(Endpoint("l", (1e5 + 4, 1e5 + 3, 1.5)))
    assert estimate.room(s)["volume_m3"] == pytest.approx(144, rel=0.05)


def test_triangle_limit():
    from orrunfx.audio.acoustics import geometry

    old = geometry.MAX_TRIANGLES
    geometry.MAX_TRIANGLES = 10
    try:
        with pytest.raises(SceneError, match="limit"):
            AcousticScene.box((0, 0, 0), (1, 1, 1))  # 12 triangles
    finally:
        geometry.MAX_TRIANGLES = old


@pytest.mark.slow
def test_a_million_triangles_estimate_in_reasonable_time():
    rng = np.random.default_rng(0)
    s = AcousticScene.box((0, 0, 0), (30, 20, 8), "concrete")
    # a cloud of small props: 1M triangles
    n = 1_000_000 // 12
    centres = rng.uniform((1, 1, 0.5), (29, 19, 6), (n, 3))
    base = AcousticScene.box((0, 0, 0), (0.05, 0.05, 0.05))
    v = (base.vertices[None] + centres[:, None]).reshape(-1, 3)
    t = (base.triangles[None] + 8 * np.arange(n)[:, None, None]).reshape(-1, 3)
    s.add_mesh(v, t, "wood")
    s.listeners.append(Endpoint("l", (15.02, 10.02, 7.5)))
    t0 = time.time()
    r = estimate.room(s)
    assert r["closed"]
    assert_fast(time.time() - t0, 120, "a million-triangle estimate")


@pytest.mark.steam
@pytest.mark.slow
def test_a_million_triangle_bake():
    from orrunfx.audio.acoustics.bake import Baker, BakeSettings

    rng = np.random.default_rng(1)
    s = AcousticScene.box((0, 0, 0), (30, 20, 8), "concrete")
    n = 1_000_000 // 12
    centres = rng.uniform((1, 1, 0.5), (29, 19, 6), (n, 3))
    base = AcousticScene.box((0, 0, 0), (0.05, 0.05, 0.05))
    s.add_mesh((base.vertices[None] + centres[:, None]).reshape(-1, 3),
               (base.triangles[None] + 8 * np.arange(n)[:, None, None]).reshape(-1, 3), "wood")
    s.sources.append(Endpoint("s", (3, 3, 7.5)))
    s.listeners.append(Endpoint("l", (27, 17, 7.5)))
    t0 = time.time()
    with Baker(s, BakeSettings(duration=1.0, rays=8192)) as b:
        ir = b.bake()[0]
    assert np.all(np.isfinite(ir.mono))
    assert_fast(time.time() - t0, 300, "a million-triangle bake")


def test_metrics_on_garbage():
    for x in (np.zeros(1), np.ones(10), np.full(1000, 1e-30), np.random.default_rng(0).standard_normal(48000)):
        r = metrics.report(x, 48000)
        assert set(r) == {"broadband", "octaves"}
