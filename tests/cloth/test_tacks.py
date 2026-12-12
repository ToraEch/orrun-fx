# SPDX-License-Identifier: GPL-3.0-or-later
"""Tacks: one point of a garment stitched to another (a corner caught up, a cuff turned back)."""

import numpy as np
import pytest

from orrunfx.cloth.pattern import build_garment
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene, Tack, garment_from_dict
from orrunfx.solvers import cloth_zozo as Z

needs_zozo = pytest.mark.skipif(not Z.available()[0], reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


def drape(*tacks) -> Garment:
    """A 40 cm square hanging from its top edge (edge 2, from the right corner to the left)."""
    sheet = Panel("sheet", [(-0.2, 0), (0.2, 0), (0.2, 0.4), (-0.2, 0.4)], position=(0, 0, 0.8), rotation=(90, 0, 0))
    return Garment("drape", [sheet], [], resolution=0.04, sew_time=0.8, tacks=list(tacks))


def test_tacks_pair_the_points_they_name_after_the_seams():
    g = drape(Tack("sheet:0:0", "sheet:2:5"), Tack("sheet:0:-1", "sheet:1:3"))
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks)
    e = gm.panel_edges[0]
    assert gm.seam_pairs.tolist() == [sorted([e[0][0], e[2][5]]), sorted([e[0][-1], e[1][3]])]
    assert gm.seam_of_pair.tolist() == [0, 1]
    assert np.allclose(gm.rest[e[2][5]], (0.0, 0.4))  # the middle of the top edge


@pytest.mark.parametrize(
    "tack, words",
    [
        (Tack("sheet:0", "sheet:2:5"), "panel:edge:k"),
        (Tack("cuff:0:0", "sheet:2:5"), "unknown panel 'cuff'"),
        (Tack("sheet:7:0", "sheet:2:5"), "no edge 7"),
        (Tack("sheet:0:40", "sheet:2:5"), "no point 40"),
        (Tack("sheet:0:0", "sheet:3:-1"), "to itself"),  # the bottom-left corner ends edge 3 too
    ],
)
def test_bad_tacks_are_refused(tack, words):
    g = drape(tack)
    with pytest.raises(ValueError, match=words):
        build_garment(g.panels, g.seams, g.resolution, g.tacks)


def test_tacks_survive_save_and_load():
    g = drape(Tack("sheet:0:0", "sheet:2:5", stiffness=500.0))
    d = {**g.__dict__, "panels": [p.__dict__ for p in g.panels], "tacks": [t.__dict__ for t in g.tacks]}
    assert garment_from_dict(d) == g


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_tacked_corner_is_caught_up_to_the_top():
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.garments.append(drape(Tack("sheet:0:0", "sheet:2:5")))
    s.attachments.append(Attachment("drape", "sheet:2", "world"))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        gm = build_garment(s.garments[0].panels, [], 0.04, s.garments[0].tacks)
        corner, top = gm.panel_edges[0][0][0], gm.panel_edges[0][2][5]
        sim.step(48)
        P = c.positions("drape")
        assert np.isfinite(P).all()
        assert np.linalg.norm(P[corner] - P[top]) < 0.01  # held up at the top, 40 cm above where it hung
        assert P[gm.panel_edges[0][0][-1], 2] < P[top, 2] - 0.15  # the other bottom corner still hangs down
    finally:
        sim.close()


def test_vbd_sews_tacks_as_springs():
    pytest.importorskip("newton")
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.garments.append(drape(Tack("sheet:0:0", "sheet:2:5", stiffness=900.0)))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        assert len(c.objects["drape"]["seam_pairs"]) == 1
        assert len(c._springs) == 1
    finally:
        sim.close()
