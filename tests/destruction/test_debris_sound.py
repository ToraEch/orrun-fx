# SPDX-License-Identifier: GPL-3.0-or-later
"""Debris and dust come out where glue breaks, land and settle; breaking pieces make sound."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Breakable, RigidBox, Scene


def _wall(material="concrete", debris=1.0, dust=1.0, pieces=20, speed=9.0):
    s = Scene()
    s.breakables.append(Breakable("wall", position=(0, 0, 0.5), half_extents=(0.6, 0.1, 0.5), material=material,
                                  pieces=pieces, detail=0.0, impact=(0, -0.1, 0.6), debris=debris, dust=dust))
    s.rigid_boxes.append(RigidBox("ram", (0, -0.5, 0.6), (0.15, 0.15, 0.15), density=7800, velocity=(0, speed, 0)))
    return s


def test_breaks_throw_debris_and_dust_that_land_and_settle():
    sim = Simulation(_wall())
    r = sim.solvers["rigid"]
    sim.step(2)
    breaks = len(r.glue.break_events())
    st = r.stats()["debris"]
    assert breaks > 0 and st["chunks"] == 3 * breaks  # three chunks per break
    assert st["dust"] == 24 * breaks  # concrete: the usual dust
    x, rad, v = r.debris.chunks()
    assert (rad > 0).all() and (rad < 0.05).all()
    sim.step(46)
    x, rad, v = r.debris.chunks()
    assert (x[:, 2] >= rad - 1e-4).all()  # on or above the ground
    assert r.stats()["debris"]["resting"] > 0.6 * len(x)  # most have come to rest after 2 s
    dust, age = r.debris.dust()
    assert len(dust) and (age >= 0).all() and (age <= 1).all()
    sim.reset()
    assert r.stats()["debris"] == {"chunks": 0, "resting": 0, "dust": 0}


def test_debris_follows_the_material_and_its_settings():
    glass = Simulation(_wall("glass"))
    glass.step(2)
    assert glass.solvers["rigid"].stats()["debris"]["dust"] == 0  # glass shatters clean
    none = Simulation(_wall(debris=0.0, dust=0.0))
    assert none.solvers["rigid"].debris is None
    more = Simulation(_wall(debris=2.0))
    more.step(2)
    r = more.solvers["rigid"]
    assert r.stats()["debris"]["chunks"] == 6 * len(r.glue.break_events())


def test_debris_is_the_same_every_run():
    # contacts sum with atomics, so on a GPU only repeatable mode (the cache/render setting) gives bit-equal runs
    sa, sb = _wall(), _wall()
    sa.settings.repeatable = sb.settings.repeatable = True
    a, b = Simulation(sa), Simulation(sb)
    a.step(6)
    b.step(6)
    xa, xb = a.solvers["rigid"].debris.chunks()[0], b.solvers["rigid"].debris.chunks()[0]
    assert np.allclose(xa, xb)


def test_debris_and_dust_go_into_the_cache(tmp_path):
    pxr = pytest.importorskip("pxr")
    e = Engine()
    e.new_scene()
    e.create_object("breakable", "wall", position=[0, 0, 0.5], half_extents=[0.6, 0.1, 0.5], pieces=12)
    e.create_object("rigid_box", "ram", position=[0, -0.6, 0.6], half_extents=[0.15, 0.15, 0.15], density=7800,
                    velocity=[0, 10, 0])
    e.start_recording()
    e.step(6)
    e.export_cache(str(tmp_path / "c.usda"))
    from pxr import Usd, UsdGeom

    st = Usd.Stage.Open(str(tmp_path / "c.usda"))
    deb = UsdGeom.Points(st.GetPrimAtPath("/World/breakDebris"))
    assert len(deb.GetPointsAttr().Get(6)) == len(deb.GetWidthsAttr().Get(6)) > 0
    assert len(UsdGeom.Points(st.GetPrimAtPath("/World/breakDust")).GetPointsAttr().Get(6)) > 0


@pytest.mark.slow
def test_a_breaking_wall_makes_sound_from_its_pieces(tmp_path):
    e = Engine()
    e.new_scene()
    e.create_object("breakable", "wall", position=[0, 0, 0.5], half_extents=[0.5, 0.1, 0.4], pieces=6, detail=0.0,
                    strength=0.1)
    e.create_object("rigid_box", "ram", position=[0, -0.5, 0.5], half_extents=[0.12, 0.12, 0.12], density=7800,
                    velocity=[0, 9, 0])
    rep = e.destruction_sound(1.0, str(tmp_path), max_modes=8)
    assert rep["breaks"] > 0 and rep["impacts"] > 0
    assert any(k.startswith("wall/") for k in rep["stems"])  # pieces ring with their own stems
    assert rep["materials"]["wall/0"] == "concrete" and rep["materials"]["ram"] == "steel"
    assert (tmp_path / "mix.wav").exists()
    with pytest.raises(CommandError, match="seconds"):
        e.destruction_sound(0)
