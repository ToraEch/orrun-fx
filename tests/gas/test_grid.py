# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparse tile grid: tiles wake and sleep without losing or leaking values."""

import numpy as np
import pytest
import warp as wp

from orrunfx.gas.grid import TileGrid

wp.config.quiet = True


def grid(**kw):
    return TileGrid((0, 0, 0), (1.0, 0.5, 0.75), 1 / 32, device="cpu", capacity=2, **kw)


def test_shape_and_tiles():
    g = grid()
    assert g.shape == (32, 16, 24)
    assert g.tiles_shape == (4, 2, 3)
    assert g.n_active == 0
    t = g.tiles_in_box((0.3, 0.1, 0.1), (0.35, 0.12, 0.2))
    assert {tuple(x) for x in t} == {(1, 0, 0)}
    assert len(g.tiles_in_box((5, 5, 5), (6, 6, 6))) == 0


def test_values_survive_and_new_tiles_start_empty():
    g = grid()
    g.add_field("a")
    m = np.zeros(g.tiles_shape, bool)
    m[0, 0, 0] = m[3, 1, 2] = True
    g.set_tiles(m)
    data = np.random.default_rng(1).random(g.shape).astype(np.float32)
    g.set_dense("a", data)
    m2 = m.copy()
    m2[1:3, :, :] = True  # grows past the capacity of 2
    info = g.set_tiles(m2)
    assert info["added"] == 12 and info["removed"] == 0 and g.capacity >= 14
    d = g.dense("a")
    np.testing.assert_array_equal(d[0:8, 0:8, 0:8], data[0:8, 0:8, 0:8])
    np.testing.assert_array_equal(d[24:32, 8:16, 16:24], data[24:32, 8:16, 16:24])
    assert not d[8:24].any()  # new tiles are zero


def test_freed_slots_are_zeroed_before_reuse():
    g = grid()
    g.add_field("a")
    m = np.zeros(g.tiles_shape, bool)
    m[0, 0, 0] = True
    g.set_tiles(m)
    g.set_dense("a", np.ones(g.shape, np.float32))
    m[0, 0, 0] = False
    m[2, 1, 1] = True
    g.set_tiles(m)  # takes the freed slot
    assert g.dense("a").sum() == 0.0


def test_slot_order_is_domain_order():
    g = grid()
    m = np.zeros(g.tiles_shape, bool)
    m[3, 1, 2] = m[0, 1, 0] = m[2, 0, 1] = True
    g.set_tiles(m)
    assert [tuple(t) for t in g.active_tiles()] == [(0, 1, 0), (2, 0, 1), (3, 1, 2)]


def test_rejects_bad_boxes():
    with pytest.raises(ValueError):
        TileGrid((0, 0, 0), (1, 1, 0), 0.1)
    with pytest.raises(ValueError):
        TileGrid((0, 0, 0), (1, 1, 1), 0.0)
