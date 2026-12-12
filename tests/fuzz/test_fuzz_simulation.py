# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuzz whole simulations: random scenes anywhere inside the parameter limits
are built and stepped. Contract: the run either works with finite numbers
everywhere, or the scene is refused with a CommandError. Never a crash, never NaN.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from orrunfx_strategies import in_range

from orrunfx_testing import examples
from orrunfx.core import params as P
from orrunfx.core.commands import CommandError, Engine, InternalError

R = P.SPECS["rigid_box"]
F = P.SPECS["fluid_block"]


@st.composite
def scenes(draw):
    e = Engine()
    e.set_settings(device="cpu", fps=draw(st.floats(6, 240)), gravity=draw(in_range(P.SPECS["settings"]["gravity"])),
                   seed=draw(st.integers(0, 2**32 - 1)))
    size = draw(st.lists(st.floats(0.3, 1.2), min_size=3, max_size=3))
    if draw(st.booleans()):
        e.set_tank([0, 0, 0], size)
    if e.scene.tank is not None and draw(st.booleans()):
        depth = draw(st.floats(0.2, 0.8))
        e.create_object("fluid_block", "water", lo=[0, 0, 0], hi=[size[0], size[1], size[2] * depth],
                        spacing=draw(st.floats(0.08, 0.15)), density=draw(in_range(F["density"])),
                        viscosity=draw(in_range(F["viscosity"])))
    for i in range(draw(st.integers(0 if e.scene.fluids else 1, 4))):
        e.create_object("rigid_box", f"box{i}",
                        position=[draw(st.floats(0.1, s - 0.1)) for s in size],
                        half_extents=[draw(st.floats(0.005, 0.2)) for _ in range(3)],
                        density=draw(in_range(R["density"])),
                        velocity=draw(st.lists(st.floats(-20, 20), min_size=3, max_size=3)))
    if e.scene.fluids and e.scene.rigid_boxes:
        e.set_coupling("rigid", "fluid", draw(st.sampled_from(["one_way", "lagged"])))
    return e


@settings(max_examples=examples(8))
@given(scenes())
def test_random_scenes_run_clean(e):
    try:
        e.step(4)
    except CommandError as err:  # refusing a scene is fine; going unstable (NaN) or crashing is a bug
        assert not isinstance(err, InternalError) and "unstable" not in str(err), err
        return
    sim = e.sim
    if "fluid" in sim.solvers:
        assert np.isfinite(sim.solvers["fluid"].positions()).all()
        assert np.isfinite(sim.solvers["fluid"].v.numpy()).all()
    if "rigid" in sim.solvers:
        assert np.isfinite(sim.solvers["rigid"].body_transforms()).all()
        assert np.isfinite(sim.solvers["rigid"].state_0.body_qd.numpy()).all()
