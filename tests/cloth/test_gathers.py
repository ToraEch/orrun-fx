# SPDX-License-Identifier: GPL-3.0-or-later
"""Gathered seams (Marvelous Designer's M:N sewing): a longer edge sewn to a shorter one gathers into it."""

import numpy as np
import pytest

from orrunfx.cloth.pattern import build_garment
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene, Seam
from orrunfx.solvers import cloth_zozo as Z

needs_zozo = pytest.mark.skipif(not Z.available()[0], reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
W = 0.3


def ruffled(ratio: float = 2.0) -> Garment:
    """A band 30 cm wide with a ruffle ``ratio`` times as wide sewn along its lower edge."""
    band = Panel("band", [(-W / 2, 0), (W / 2, 0), (W / 2, 0.04), (-W / 2, 0.04)], position=(0, 0, 1.0), rotation=(90, 0, 0))
    rw = W * ratio
    ruffle = Panel("ruffle", [(-rw / 2, 0), (rw / 2, 0), (rw / 2, 0.12), (-rw / 2, 0.12)], position=(0, 0.01, 0.86),
                   rotation=(90, 0, 0))  # fmt: skip
    return Garment("g", [band, ruffle], [Seam("band", 0, "ruffle", 2)], resolution=0.015, sew_time=0.8)


def test_a_longer_edge_is_spread_evenly_along_the_shorter_one():
    g = ruffled(2.0)
    gm = build_garment(g.panels, g.seams, g.resolution)
    a, b = gm.rest[gm.seam_pairs[:, 0]], gm.rest[gm.seam_pairs[:, 1]]
    assert len(gm.seam_pairs) >= W / g.resolution
    # each pair sits at the same share of its edge: the ruffle's points twice as far apart as the band's
    assert np.allclose(b[:, 0], 2 * a[:, 0], atol=1e-9)


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_ruffle_twice_as_wide_gathers_into_its_band():
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.garments.append(ruffled(2.0))
    s.attachments += [Attachment("g", "band:1", "world"), Attachment("g", "band:3", "world")]
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(36)
        P = c.positions("g")
        gm = build_garment(s.garments[0].panels, s.garments[0].seams, s.garments[0].resolution)
        top = P[gm.seam_pairs[:, 1]]  # the ruffle's sewn edge
        assert c.seam_gap("g") < 0.008
        assert np.ptp(top[:, 0]) == pytest.approx(W, abs=0.02)  # 60 cm of ruffle gathered into the 30 cm band
        assert P[:, 2].min() < 0.92 and np.isfinite(P).all()  # and it hangs below
    finally:
        sim.close()
