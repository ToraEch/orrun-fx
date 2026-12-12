# SPDX-License-Identifier: GPL-3.0-or-later
"""Our OpenVDB writer and reader agree with each other (the OpenVDB library check is in tests/render)."""

import numpy as np
import pytest

from orrunfx.gas.vdb import VdbGrid, read_vdb, vdb_bytes, write_vdb


def random_grid(rng, name="density", vector=False, n=40):
    tiles = np.unique(rng.integers(-70, 70, size=(n, 3)), axis=0)  # negative coordinates and several roots
    shape = (len(tiles), 8, 8, 8) + ((3,) if vector else ())
    blocks = rng.random(shape).astype(np.float32)
    blocks[rng.random(shape[:4]) < 0.6] = 0.0  # mostly empty, like smoke
    return VdbGrid(name, tiles, blocks, 0.03, (1.0, -2.0, 0.5))


def dense_of(tiles, blocks):
    return {tuple(t): b for t, b in zip(tiles, blocks, strict=True) if np.any(b)}


@pytest.mark.parametrize("vector", [False, True])
def test_round_trip(tmp_path, vector):
    rng = np.random.default_rng(5)
    g = random_grid(rng, "velocity" if vector else "density", vector)
    out = read_vdb(write_vdb(tmp_path / "a.vdb", [g]))
    got = out[g.name]
    assert got["voxel_size"] == pytest.approx(0.03)
    assert got["translation"] == pytest.approx((1.0, -2.0, 0.5))
    want = dense_of(g.tiles, g.blocks)
    have = dense_of(got["tiles"], got["blocks"])
    assert want.keys() == have.keys()
    for k in want:
        np.testing.assert_array_equal(want[k], have[k])
    nonzero = (np.linalg.norm(g.blocks, axis=-1) if vector else g.blocks) != 0
    assert got["metadata"]["file_voxel_count"] == int(nonzero.sum())


def test_several_grids_in_one_file(tmp_path):
    rng = np.random.default_rng(9)
    grids = [random_grid(rng, "density"), random_grid(rng, "temperature"), random_grid(rng, "velocity", True)]
    out = read_vdb(write_vdb(tmp_path / "b.vdb", grids))
    assert list(out) == ["density", "temperature", "velocity"]
    assert out["density"]["metadata"]["class"] == "fog volume"


def test_threshold_and_empty_tiles(tmp_path):
    blocks = np.zeros((2, 8, 8, 8), np.float32)
    blocks[0, 1, 2, 3] = 1e-7
    blocks[1, 7, 7, 7] = 0.5
    g = VdbGrid("density", np.array([[0, 0, 0], [3, 0, 0]]), blocks, 0.1, threshold=1e-6)
    out = read_vdb(write_vdb(tmp_path / "c.vdb", [g]))["density"]
    assert [tuple(t) for t in out["tiles"]] == [(3, 0, 0)]  # the tile with only a tiny value is dropped
    assert out["blocks"][0, 7, 7, 7] == 0.5


def test_bytes_are_repeatable_and_names_unique():
    rng = np.random.default_rng(1)
    g = random_grid(rng)
    assert vdb_bytes([g]) == vdb_bytes([g])
    with pytest.raises(ValueError):
        vdb_bytes([g, g])
