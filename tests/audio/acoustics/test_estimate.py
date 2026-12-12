import math

import numpy as np
import pytest

from orrunfx.audio.acoustics import estimate as E
from orrunfx.audio.acoustics.geometry import AcousticScene, Endpoint


def test_sabine_matches_the_hand_calculation():
    s = AcousticScene.box((0, 0, 0), (10, 5, 4), "concrete")  # alpha mid = 0.07 everywhere
    r = E.room(s, air=False)
    V, S = 200.0, 2 * (50 + 40 + 20)
    assert r["sabine_s"][1] == pytest.approx(0.161 * V / (S * 0.07), rel=2e-3)
    assert r["eyring_s"][1] == pytest.approx(0.161 * V / (-S * math.log(1 - 0.07)), rel=2e-3)
    assert all(e < s for e, s in zip(r["eyring_s"], r["sabine_s"], strict=True))  # Eyring is always shorter


def test_air_absorption_shortens_high_band_most():
    s = AcousticScene.box((0, 0, 0), (30, 20, 12), "concrete")
    dry, wet = E.room(s, air=False), E.room(s, air=True)
    ratio = [w / d for w, d in zip(wet["eyring_s"], dry["eyring_s"], strict=True)]
    assert ratio[0] > ratio[1] > ratio[2] and ratio[2] < 0.5


def test_dead_room_is_short_and_open_air_is_zero():
    s = AcousticScene.box((0, 0, 0), (4, 4, 3), "acoustic_foam")
    assert E.room(s)["eyring_s"][1] < 0.15
    o = AcousticScene.box((0, 0, 0), (4, 4, 3), "open_air")
    assert E.room(o)["eyring_s"][1] == pytest.approx(0.0, abs=0.01)


def with_listener(s, p=None):
    lo, hi = s.bounds()
    s.listeners.append(Endpoint("cam", p or tuple((np.add(lo, hi) / 2).tolist())))
    return s


def test_air_volume_of_a_shoebox():
    s = with_listener(AcousticScene.box((0, 0, 0), (8, 6, 3)))
    r = E.room(s)
    assert r["closed"] and r["volume_m3"] == pytest.approx(144, rel=0.04)
    assert r["surface_m2"] == pytest.approx(180, rel=1e-6)


def test_thick_walls_count_only_the_inner_face():
    s = AcousticScene.box((0, 0, 0), (8, 6, 3), "plaster")
    s.add_box((-0.3, -0.3, -0.3), (8.3, 6.3, 3.3), "brick")
    r = E.room(with_listener(s))
    assert r["surface_m2"] == pytest.approx(180, rel=1e-6) and r["volume_m3"] == pytest.approx(144, rel=0.04)


def test_props_inside_add_surface_and_take_volume():
    s = AcousticScene.box((0, 0, 0), (8, 6, 3), "plaster")
    s.add_box((1, 1, 0), (3, 2, 1), "upholstery")  # a sofa sitting on the floor
    r = E.room(with_listener(s, (5, 4, 1.5)))
    assert r["volume_m3"] == pytest.approx(142, rel=0.04)
    assert r["surface_m2"] > 180 + 4


def test_a_room_with_no_ceiling_is_open():
    s = AcousticScene.box((0, 0, 0), (8, 6, 3))
    keep = np.ones(len(s.triangles), bool)
    keep[2:4] = False  # the ceiling
    s.triangles, s.label_index = s.triangles[keep], s.label_index[keep]
    r = E.room(with_listener(s))
    assert not r["closed"] and r["eyring_s"] is None and "not closed" in r["note"]


def test_l_shaped_room():
    s = AcousticScene.empty()
    s.add_box((0, 0, 0), (4, 4, 3), "plaster")
    s.add_box((4, 0, 0), (10, 4, 3), "plaster")
    s.add_box((0, 4, 0), (4, 10, 3), "plaster")
    p = s.vertices[s.triangles]
    inner_x = np.all(np.isclose(p[:, :, 0], 4.0), axis=1) & np.all(p[:, :, 1] <= 4 + 1e-9, axis=1)
    inner_y = np.all(np.isclose(p[:, :, 1], 4.0), axis=1) & np.all(p[:, :, 0] <= 4 + 1e-9, axis=1)
    keep = ~(inner_x | inner_y)
    s.triangles, s.label_index = s.triangles[keep], s.label_index[keep]
    r = E.room(with_listener(s, (2, 2, 1.5)))
    assert r["closed"] and r["volume_m3"] == pytest.approx(3 * (40 + 24), rel=0.05)


def test_listener_outside_the_bounds_is_open():
    s = with_listener(AcousticScene.box((0, 0, 0), (2, 2, 2)), (50, 50, 50))
    assert not E.room(s)["closed"]


def test_listener_touching_a_wall_still_works():
    s = with_listener(AcousticScene.box((0, 0, 0), (4, 4, 3)), (0.001, 2, 1.5))
    assert E.room(s)["volume_m3"] == pytest.approx(48, rel=0.05)


def test_suggested_duration_is_bounded():
    live = AcousticScene.box((0, 0, 0), (40, 30, 20), "ceramic")
    assert E.suggested_duration(live) == 8.0
    dead = AcousticScene.box((0, 0, 0), (2, 2, 2), "acoustic_foam")
    assert E.suggested_duration(dead) == 0.5
