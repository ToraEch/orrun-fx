# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring a character's body from its mesh (cloth/fit.py)."""

import math

import pytest
from figures import POLY, figure, tube

from orrunfx.cloth.fit import measure, sections, tape


def test_a_cut_through_a_tube_is_one_loop_of_its_girth():
    p, t = tube((0, 0, 0), (0, 0, 1), lambda s: (0.1, 0.1))
    loops = sections(p, t, 0.5)
    assert len(loops) == 1
    assert tape(loops[0]) == pytest.approx(2 * math.pi * 0.1 * POLY, rel=1e-6)
    assert sections(p, t, 2.0) == []


def test_measuring_a_figure_finds_its_girths_and_arm_angle():
    want = {"height": 1.7, "chest": 0.92, "waist": 0.74, "hips": 0.98}
    p, t = figure(**want, arm_angle=40.0)
    m = measure(p, t)
    assert m["height"] == pytest.approx(1.7, abs=1e-6)
    # the torso is elliptic, so the tape reads a little more than the round profile it was built from
    for k in ("chest", "waist", "hips"):
        assert m[k] == pytest.approx(want[k], rel=0.03), k
    assert m["arm_angle"] == pytest.approx(40.0, abs=3.0)
    assert m["position"] == pytest.approx([0.0, 0.0], abs=1e-6)
    lv = m["levels"]
    assert lv["hips"] < lv["waist"] < lv["chest"] <= lv["armpits"]


def test_too_small_a_body_is_refused():
    p, t = tube((0, 0, 0), (0, 0, 0.1), lambda s: (0.1, 0.1))
    with pytest.raises(ValueError, match="standing figure"):
        measure(p, t)
