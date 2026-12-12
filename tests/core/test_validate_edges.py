# SPDX-License-Identifier: GPL-3.0-or-later
"""Edge cases for core.validate that mutation testing showed were not pinned down.

Each test kills mutants that survived the first mutmut run: the code was run by
other tests, but nothing checked the exact answer or message."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from orrunfx.core import params as P
from orrunfx.core import validate as V


@pytest.mark.parametrize("v", [0, 1, -3, 0.5, -1e300, 1e300])
def test_is_number_accepts_finite_numbers(v):
    assert V.is_number(v) is True


@pytest.mark.parametrize("v", [True, False, math.nan, math.inf, -math.inf, "1", None, [1], 1j])
def test_is_number_refuses_bools_text_and_non_finite(v):
    assert V.is_number(v) is False


def test_check_vec_default_is_three_and_message_names_the_field():
    assert V.check_vec([1, 2, 3], "pos") == (1.0, 2.0, 3.0)
    assert V.check_vec((1, 2), "pos", 2) == (1.0, 2.0)
    for bad in ([1, 2], [1, 2, 3, 4], [1, True, 3], [1, math.nan, 3], "123", None):
        with pytest.raises(ValueError, match=r"pos needs 3 finite numbers"):
            V.check_vec(bad, "pos")


def test_check_vec_returns_floats():
    out = V.check_vec([1, 2, 3], "p")
    assert all(type(x) is float for x in out)


def test_check_choice_name_int_device_messages():
    assert V.check_choice("rigid", V.SOLVERS, "solver") == "rigid"
    with pytest.raises(ValueError, match=r"unknown solver 'x'; choose from \['anim', 'character', 'cloth', 'fluid', 'gas', 'metal', 'rigid'\]"):
        V.check_choice("x", V.SOLVERS, "solver")
    with pytest.raises(ValueError, match="unknown solver"):
        V.check_choice(1, V.SOLVERS, "solver")
    assert V.check_name("a" * V.MAX_NAME) == "a" * V.MAX_NAME
    with pytest.raises(ValueError, match=f"at most {V.MAX_NAME} characters"):
        V.check_name("a" * (V.MAX_NAME + 1))
    for bad in ("", "  ", None, 3):
        with pytest.raises(ValueError, match="a name must be non-empty text"):
            V.check_name(bad)
    for bad in ("a\x00b", "a\x1fb", "a\x7fb", "tab\there"):
        with pytest.raises(ValueError, match="control characters"):
            V.check_name(bad)
    assert V.check_name("a b ~") == "a b ~"
    assert V.check_int(0, "n", 0, 5) == 0 and V.check_int(5, "n", 0, 5) == 5
    for bad in (-1, 6, True, 1.0, "1"):
        with pytest.raises(ValueError, match=r"n must be a whole number from 0 to 5"):
            V.check_int(bad, "n", 0, 5)
    for ok in (None, "cpu", "cuda", "cuda:0", "cuda:12"):
        assert V.check_device(ok) == ok
    for bad in ("gpu", "cuda:", "cuda:123", "CPU", " cpu", 0):
        with pytest.raises(ValueError, match="device must be 'cpu', 'cuda', 'cuda:N' or null"):
            V.check_device(bad)


def test_check_box_checks_both_corners_and_every_axis():
    V.check_box((0, 0, 0), (1, 1, 1), "tank")
    with pytest.raises(ValueError, match="10000"):
        V.check_box((0, 0, 0), (1, 1, 20_000), "tank")  # hi out of range
    with pytest.raises(ValueError, match="10000"):
        V.check_box((-20_000, 0, 0), (1, 1, 1), "tank")  # lo out of range
    for axis in range(3):
        hi = [1.0, 1.0, 1.0]
        hi[axis] = 0.0
        with pytest.raises(ValueError, match=r"tank: hi .* must be above lo .* on every axis"):
            V.check_box((0, 0, 0), tuple(hi), "tank")


def test_check_object_params_names_the_bad_key_and_checks_values():
    V.check_object_params("rigid_box", {"density": 500.0})
    with pytest.raises(ValueError, match=r"rigid_box has no parameter 'mass'; valid: \['density', 'half_extents', 'position', 'sound_material', 'velocity'\]"):
        V.check_object_params("rigid_box", {"mass": 1.0})
    with pytest.raises(ValueError):
        V.check_object_params("rigid_box", {"density": 0.0})


def test_params_validate_refuses_an_unknown_kind():
    with pytest.raises(KeyError):
        P.validate("fluid_blok", "lo", (0, 0, 0))
    P.validate("fluid_block", "not_a_param", object())  # unknown params of a known kind pass


@pytest.mark.parametrize(("lo", "hi", "spacing", "n"), [
    ((0, 0, 0), (0.1, 0.1, 0.1), 0.1, 1),
    ((0, 0, 0), (0.2, 0.1, 0.1), 0.1, 2),
    ((0, 0, 0), (0.3, 0.2, 0.1), 0.1, 6),
    ((0, 0, 0), (0.05, 1, 1), 0.1, 0),
    ((0, 0, 0), (0.29999, 0.1, 0.1), 0.1, 2),
    ((1, 2, -3), (1.3, 2.2, -2.9), 0.1, 6),  # lo away from the origin: only the size counts
])
def test_particle_estimate_matches_the_lattice(lo, hi, spacing, n):
    assert V.particle_estimate(SimpleNamespace(lo=lo, hi=hi, spacing=spacing)) == n
