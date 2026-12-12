# SPDX-License-Identifier: GPL-3.0-or-later
"""Metal sheets (D4): plate bending against theory, dents that stay, welds that tear, two-way hits, the app path."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.destruction.crumple import CrumpleSheets, plate_mesh, sheet_material
from orrunfx.scene.scene import MetalSheet, RigidBox, Scene
from orrunfx.solvers.metal_shell import check_sheet, sheet_mesh, welded_edges


def test_cantilever_sags_like_a_plate():
    """A steel strip clamped at one end sags under its own weight as plate theory says (within 60 %)."""
    L, W, t = 0.5, 0.1, 0.002
    v, f = plate_mesh(L, W, 0.05)
    v[:, 0] += L / 2
    mat = sheet_material("sheet_steel")
    welds = np.nonzero(v[:, 0] <= 0.051)[0]
    s = CrumpleSheets([{"name": "s", "vertices": v, "faces": f, "thickness": t, "material": mat, "welds": welds}],
                      "cpu", -10.0, (0, 0, -9.81), iterations=16)
    dt = 1.0 / (24 * 192)
    for _ in range(192 * 12):
        s.step(dt)
    tip = -s.positions("s")[:, 2].min()
    D = mat.youngs * t ** 3 / (12 * (1 - mat.poisson ** 2))
    q = mat.density * t * 9.81
    theory = q * L ** 4 / (8 * D)
    assert 0.6 * theory < tip < 1.6 * theory
    assert s.dent("s")["max_fold"] == 0.0  # its own weight never yields steel


def test_welded_edges_and_mesh():
    assert welded_edges("all") == {"left", "right", "top", "bottom"}
    assert welded_edges("none") == set()
    assert welded_edges("left, top") == {"left", "top"}
    with pytest.raises(ValueError):
        welded_edges("middle")
    m = MetalSheet("p", position=(1, 2, 3), size=(1.0, 0.5), rotation=(90, 0, 0), resolution=0.1, welded="left")
    v, f, w = sheet_mesh(m)
    assert np.allclose(v.mean(axis=0), (1, 2, 3))
    assert np.ptp(v[:, 1]) < 1e-9 and np.ptp(v[:, 2]) == pytest.approx(0.5)  # stood up by the rotation
    assert len(w) == 2 * 6  # two rows of the 0.5 m edge
    with pytest.raises(ValueError):
        check_sheet(MetalSheet("p", material="paper"))
    with pytest.raises(ValueError):
        check_sheet(MetalSheet("p", size=(10.0, 10.0), resolution=0.01))


def _ram(speed, weld_strength=0.0, seconds=0.5, z=0.8, density=7800.0):
    s = Scene()
    s.metal_sheets.append(MetalSheet("plate", position=(0, 0, 0.6), size=(0.6, 0.6), resolution=0.06,
                                     welded="all", weld_strength=weld_strength))
    s.rigid_boxes.append(RigidBox("ram", position=(0, 0, z), half_extents=(0.08, 0.08, 0.08), density=density,
                                  velocity=(0, 0, -speed)))
    sim = Simulation(s)
    sim.step(int(seconds * 24))
    return sim


def test_hit_dents_the_plate_and_the_plate_stops_the_ram():
    sim = _ram(6.0)
    metal, rigid = sim.solvers["metal"], sim.solvers["rigid"]
    dent = metal.stats()["sheets"]["plate"]
    assert dent["max_fold"] > 0.05 and dent["out_of_plane"] > 0.02  # bent for good
    assert dent["bend_energy"] > 1.0
    z = rigid.body_transforms()[0, 2]
    assert 0.3 < z < 0.75  # stopped in the dent, not through the plate and not bounced off over it
    v = rigid.state_0.body_qd.numpy()[0]
    assert abs(v[2]) < 2.0  # the plate took most of its 6 m/s


def test_soft_touch_leaves_no_dent():
    """A 4 kg block set down on the plate bends it, but only elastically."""
    sim = _ram(0.0, seconds=0.4, z=0.6 + 0.08 + 0.002, density=1000.0)
    dent = sim.solvers["metal"].stats()["sheets"]["plate"]
    assert dent["max_fold"] < 1e-3


def test_weak_welds_tear():
    sim = _ram(8.0, weld_strength=2.0e3, seconds=0.4)
    assert sim.solvers["metal"].stats()["welds_broken"] > 0
    strong = _ram(8.0, weld_strength=0.0, seconds=0.4)
    assert strong.solvers["metal"].stats()["welds_broken"] == 0


def test_engine_create_edit_cache(tmp_path):
    e = Engine()
    e.create_object("metal_sheet", "hull", position=[0, 0, 0.6], size=[0.6, 0.6], resolution=0.06)
    e.create_object("rigid_box", "ram", position=[0, 0, 0.8], half_extents=[0.08, 0.08, 0.08], density=7800,
                    velocity=[0, 0, -6])
    with pytest.raises(CommandError):
        e.set_param("hull", "material", "cardboard")
    with pytest.raises(CommandError):
        e.create_object("metal_sheet", "bad", welded="middle")
    e.set_param("hull", "thickness", 0.003)
    e.translate_object("hull", [0, 0, 0.0])
    assert e.get_object("hull")["thickness"] == 0.003
    e.start_recording()
    e.step(4)
    e.export_cache(str(tmp_path / "c.usda"))
    text = (tmp_path / "c.usda").read_text()
    assert 'string orrunfx = "metal_sheet"' in text and "faceVertexIndices" in text
    e.delete_object("hull")
    assert "hull" not in e.scene.object_names()


@pytest.mark.slow
def test_dent_makes_a_crumple_sound(tmp_path):
    e = Engine()
    e.create_object("metal_sheet", "hull", position=[0, 0, 0.6], size=[0.6, 0.6], resolution=0.06)
    e.create_object("rigid_box", "ram", position=[0, 0, 0.8], half_extents=[0.08, 0.08, 0.08], density=7800,
                    velocity=[0, 0, -6])
    r = e.destruction_sound(0.5, out_dir=str(tmp_path))
    rep = r["sheets"]["hull"]
    assert "crumple.wav" in rep["files"] and rep["snaps"] > 0
    assert (tmp_path / "sheet_hull" / "crumple.wav").stat().st_size > 1000
