# SPDX-License-Identifier: GPL-3.0-or-later
"""Inflation pressure: a closed garment puffs up like a pillow or a puffer jacket's baffles (ZOZO)."""

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Garment, Panel, Scene, Seam
from orrunfx.solvers import cloth_zozo as Z

needs_zozo = pytest.mark.skipif(not Z.available()[0], reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


def pillow(pressure: float) -> Garment:
    """Two 30 cm squares sewn all round, face to face."""
    sq = [(-0.15, 0), (0.15, 0), (0.15, 0.3), (-0.15, 0.3)]
    front = Panel("front", sq, position=(0, -0.004, 1.0), rotation=(90, 0, 0))
    back = Panel("back", sq, position=(0, 0.004, 1.0), rotation=(90, 0, 180))  # u runs the other way
    seams = [Seam("front", i, "back", j) for i, j in ((0, 0), (1, 3), (2, 2), (3, 1))]
    return Garment("pillow", [front, back], seams, resolution=0.03, sew_time=0.5, pressure=pressure)


def enclosed_volume(x, tris) -> float:
    a, b, c = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
@pytest.mark.parametrize("pressure", [0.0, 30.0])
def test_a_pillow_puffs_up_under_pressure_and_stays_sewn(pressure):
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.settings.gravity = (0.0, 0.0, 0.0)
    s.garments.append(pillow(pressure))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(48)
        x = c.positions("pillow")
        tris = c.objects["pillow"]["triangles"]
        vol = enclosed_volume(x, tris)
        area = 0.5 * np.linalg.norm(np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]), axis=1).sum()
        assert c.seam_gap("pillow") < 0.008
        assert area == pytest.approx(2 * 0.09, rel=0.02)  # the fabric holds: it puffs by shape, not by stretching
        if pressure:
            assert vol > 0.003  # a 30 cm pillow plumps up (fully round it would hold about 6 litres)
        else:
            assert vol < 0.0005  # flat
    finally:
        sim.close()


def test_vbd_refuses_pressure():
    pytest.importorskip("newton")
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.garments.append(pillow(30.0))
    with pytest.raises(ValueError, match="pressure needs the zozo"):
        Simulation(s)
