# SPDX-License-Identifier: GPL-3.0-or-later
"""Physics sanity: conservation laws, analytic cases, and nothing explodes at
the extreme ends of every parameter's limits."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import params as P
from orrunfx.core.commands import Engine

G = 9.81


def _rigid(e: Engine):
    r = e.sim.solvers["rigid"]
    return r.state_0.body_q.numpy(), r.state_0.body_qd.numpy()


# -- analytic cases ------------------------------------------------------------------------------
def test_free_fall_matches_analytic():
    e = Engine()
    e.set_settings(device="cpu")
    e.create_object("rigid_box", "b", position=[0, 0, 10], half_extents=[0.1, 0.1, 0.1])
    e.step(12)  # 0.5 s
    z = e.get_scene_stats()["rigid"]["bodies"]["b"]["position"][2]
    assert z == pytest.approx(10 - 0.5 * G * 0.5**2, abs=0.01)


def test_momentum_is_conserved_without_gravity():
    e = Engine()
    e.set_settings(device="cpu", gravity=[0, 0, 0])
    e.create_object("rigid_box", "b", position=[0, 0, 10], half_extents=[0.1, 0.1, 0.1], velocity=[1, 2, 0])
    e.step(24)
    assert e.get_scene_stats()["rigid"]["bodies"]["b"]["position"] == pytest.approx([1, 2, 10], abs=1e-3)


def test_energy_never_grows_for_a_bouncing_box():
    e = Engine()
    e.set_settings(device="cpu")
    e.set_tank([0, 0, 0], [1, 1, 1])
    e.create_object("rigid_box", "b", position=[0.5, 0.5, 0.8], half_extents=[0.1, 0.1, 0.1], velocity=[0.5, 0.2, 0])
    m = 1000 * 0.2**3
    e0 = m * G * 0.8 + 0.5 * m * (0.5**2 + 0.2**2)
    for _ in range(48):
        e.step(1)
        q, qd = _rigid(e)
        energy = m * G * q[0, 2] + 0.5 * m * float((qd[0, :3] ** 2).sum())
        assert energy <= e0 * 1.005, f"energy grew to {energy:.3f} J from {e0:.3f} J"


def test_fluid_at_rest_stays_at_rest_and_keeps_its_mass():
    e = Engine()
    e.set_settings(device="cpu")
    e.set_tank([0, 0, 0], [0.6, 0.6, 0.6])
    e.create_object("fluid_block", "w", lo=[0, 0, 0], hi=[0.6, 0.6, 0.3], spacing=0.06)
    n0 = e.build()["fluid"]["particles"]
    ke = []
    for _ in range(48):
        e.step(1)
        v = e.sim.solvers["fluid"].v.numpy()
        ke.append(float((v**2).sum(1).mean()))
    stats = e.get_scene_stats()["fluid"]
    assert stats["particles"] == n0, "particles were created or lost"
    assert np.abs(e.sim.solvers["fluid"].v.numpy()).max() < 0.5, "a still pool started moving"
    assert ke[-1] < max(ke), "kinetic energy did not settle"
    assert abs(stats["mean_density"] - 1000.0) / 1000.0 < 0.02, "volume drifted"


def test_runs_repeat_bit_for_bit():
    def run():
        e = Engine()
        e.new_scene("heavy_splash", spacing=0.1, device="cpu")
        e.step(6)
        return e.sim.solvers["fluid"].positions(), e.sim.solvers["rigid"].body_transforms()

    (x1, b1), (x2, b2) = run(), run()
    assert np.array_equal(x1, x2) and np.array_equal(b1, b2)


# -- nothing explodes -------------------------------------------------------------------------------
LIMIT = {k: (s.min, s.max) for k, s in P.SPECS["rigid_box"].items()}
EXTREMES = [
    ("baseline", {}),
    ("lightest box", {"density": LIMIT["density"][0]}),
    ("densest box", {"density": LIMIT["density"][1]}),
    ("tiniest box", {"half_extents": [LIMIT["half_extents"][0]] * 3}),
    ("box larger than the pool", {"half_extents": [0.5, 0.25, 0.2]}),
    ("fastest box down", {"velocity": [0, 0, LIMIT["velocity"][0]]}),
    ("fastest box sideways", {"velocity": [LIMIT["velocity"][1], 0, 0]}),
    ("strongest gravity", {"gravity": [0, 0, -100.0]}),
    ("gravity upwards", {"gravity": [0, 0, 100.0]}),
    ("gravity sideways", {"gravity": [100.0, 0, 0]}),
    ("no gravity", {"gravity": [0, 0, 0]}),
    ("1 fps", {"fps": 1.0}),
    ("1000 fps", {"fps": 1000.0}),
    ("syrup", {"w_viscosity": 10.0}),
    ("lightest water", {"w_density": 1.0}),
    ("densest water", {"w_density": 50000.0}),
]


@pytest.mark.slow
@pytest.mark.parametrize("label, changes", EXTREMES, ids=[x[0] for x in EXTREMES])
def test_extreme_settings_never_explode(label, changes):
    e = Engine()
    e.new_scene("heavy_splash", spacing=0.1, device="cpu")
    for k, v in changes.items():
        if k in ("gravity", "fps"):
            e.set_settings(**{k: v})
        elif k.startswith("w_"):
            e.set_param("water", k[2:], v)
        else:
            e.set_param("block", k, v)
    s = e.scene.settings
    frames = 3 if s.fps <= 1 else 12
    e.step(frames)
    t = frames / s.fps
    fluid = e.sim.solvers["fluid"]
    x, v = fluid.positions(), fluid.v.numpy()
    q, qd = _rigid(e)
    assert np.isfinite(x).all() and np.isfinite(v).all() and np.isfinite(q).all() and np.isfinite(qd).all()
    lo, hi = np.array(e.scene.tank.lo), np.array(e.scene.tank.hi)
    assert (x >= lo - 1e-3).all() and (x[:, :2] <= hi[:2] + 1e-3).all(), "fluid went through a tank wall"
    assert np.linalg.norm(v, axis=1).max() <= fluid.vmax * 1.001, "a particle beat the speed limit"
    g = float(np.linalg.norm(s.gravity))
    v0 = float(np.linalg.norm(e.scene.rigid_boxes[0].velocity))
    bound = v0 + g * t + 20.0  # nothing in the scene can push harder than this
    assert np.linalg.norm(qd[0, :3]) <= bound, f"box flung at {np.linalg.norm(qd[0, :3]):.1f} m/s"
    assert np.linalg.norm(qd[0, 3:]) <= 200.0, f"box spinning at {np.linalg.norm(qd[0, 3:]):.0f} rad/s"


def test_fluid_block_that_seeds_no_particles_is_harmless():
    """A block thinner than the particle spacing seeds nothing; stepping and stats must still work."""
    e = Engine()
    e.new_scene("dam_break", spacing=0.1, device="cpu")
    f = e.scene.fluids[0]
    e.set_param(f.name, "hi", [f.lo[0] + 0.01, f.lo[1] + 0.01, f.lo[2] + 0.01])
    e.step(2)
    stats = e.get_scene_stats()
    assert stats["fluid"]["particles"] == 0, stats


def test_reset_after_a_coupled_run_matches_a_fresh_run():
    """Reset must clear everything a run leaves behind (positions, velocities, pending reaction forces)."""
    def run(e):
        e.step(6)
        return e.sim.solvers["fluid"].positions().copy(), _rigid(e)[0].copy()

    a = Engine()
    a.new_scene("heavy_splash", spacing=0.1, device="cpu")
    a.set_settings(repeatable=True)
    first = run(a)
    a.reset()
    again = run(a)
    b = Engine()
    b.new_scene("heavy_splash", spacing=0.1, device="cpu")
    b.set_settings(repeatable=True)
    fresh = run(b)
    for x, y, z in zip(first, again, fresh, strict=True):
        assert np.array_equal(x, z) and np.array_equal(y, z)
