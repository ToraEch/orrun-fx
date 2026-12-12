# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuzz cloth simulations: random garments, straps and buckles on a moving body, built through the
command API and stepped on the CPU (Newton VBD). Contract: the engine either refuses the setup with a
CommandError, or it runs with finite numbers and nothing flung away. Never a crash, never NaN.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from orrunfx_testing import examples
from orrunfx.core.commands import CommandError, Engine, InternalError

SHEETS = ["silk", "cotton", "linen", "wool", "canvas", "denim", "spandex", "nylon_webbing", "leather", "rubber"]
RIGID = ["steel", "brass", "aluminium", "titanium", "plastic", "wood"]
FAST = 40.0  # m/s: nothing on a walking body moves this fast; faster means the solve blew up


def _v(draw, lo, hi, n=3):
    return [draw(st.floats(lo, hi)) for _ in range(n)]


@st.composite
def cloth_scenes(draw):
    e = Engine()
    e.set_settings(device="cpu", fps=draw(st.sampled_from([24.0, 30.0, 60.0])), cloth_backend="vbd")
    keys = [{"time": 0.0, "position": [0, 0, 1.0]}]
    if draw(st.booleans()):  # the body moves: walk, turn, or jerk
        keys.append({"time": draw(st.floats(0.1, 1.0)), "position": _v(draw, -0.4, 0.4)[:2] + [1.0],
                     "rotation": [0, 0, draw(st.floats(-90, 90))]})
    e.create_object("animated_box", "body", half_extents=_v(draw, 0.05, 0.2), keys=keys)
    w, h = draw(st.floats(0.08, 0.5)), draw(st.floats(0.08, 0.5))
    outline = [[0, 0], [w, 0], [w, h], [0, h]] if draw(st.booleans()) else [[0, 0], [w, 0], [w / 2, h]]
    e.create_object("garment", "cape", resolution=draw(st.floats(0.04, 0.08)), panels=[{
        "name": "p", "outline": outline, "position": [-w / 2, -0.25, 0.8], "rotation": [90, 0, 0],
        "material": draw(st.sampled_from(SHEETS))}])  # fmt: skip
    e.attach("cape", "p:2", "body", stiffness=draw(st.one_of(st.none(), st.floats(50.0, 5000.0))))
    if draw(st.booleans()):
        e.create_object("strap", "strap", start=[0.25, 0, 1.0], end=[0.25 + draw(st.floats(0.05, 0.4)), 0, 1.0],
                        material=draw(st.sampled_from(SHEETS)), width=draw(st.floats(0.01, 0.05)))
        e.attach("strap", "start", "body", length=draw(st.floats(0.0, 0.03)))
        if draw(st.booleans()):
            he = _v(draw, 0.004, 0.04)
            e.create_object("hardware", "buckle", position=[0.7, 0, 1.0], half_extents=he,
                            material=draw(st.sampled_from(RIGID)))
            e.attach("strap", "end", "buckle")
    e.set_coupling("anim", "cloth", "one_way")
    return e


@settings(max_examples=examples(6))
@given(cloth_scenes())
def test_random_cloth_runs_clean(e):
    try:
        e.step(6)
    except CommandError as err:  # refusing a setup is fine; going unstable (NaN) or crashing is a bug
        assert not isinstance(err, InternalError) and "unstable" not in str(err), err
        return
    cloth = e.sim.solvers["cloth"]
    x = cloth.positions()
    v = cloth.state_0.particle_qd.numpy()
    assert np.isfinite(x).all() and np.isfinite(v).all()
    assert np.linalg.norm(v, axis=1).max() < FAST, "cloth flung"
    assert np.abs(x).max() < 20.0, "cloth left the scene"
