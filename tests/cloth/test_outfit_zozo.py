# SPDX-License-Identifier: GPL-3.0-or-later
"""Outfits on the ZOZO backend: shrinking, gathering, one-point pins and the outfit gate (needs ORRUNFX_ZOZO_ROOT)."""

import numpy as np
import pytest

from orrunfx.cloth.outfit import Outfit, dress
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import AnimatedBox, Attachment, Garment, Keyframe, Panel, Scene
from orrunfx.solvers import cloth_zozo as Z

needs_zozo = pytest.mark.skipif(not Z.available()[0], reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
pytestmark = [needs_zozo, pytest.mark.zozo]


def _zozo_scene() -> Scene:
    s = Scene()
    s.settings.cloth_backend = "zozo"
    return s


def test_one_point_pin_on_a_still_collider_stays_put():
    # ZOZO reads a one-point move target as a move of the object's centre; the adapter corrects for it
    s = _zozo_scene()
    s.animated_boxes.append(AnimatedBox("post", (0.05, 0.05, 0.5), [Keyframe(0.0, (0.0, 0.0, 0.5))]))
    s.garments.append(Garment("flag", [Panel("p", [(0, 0), (0.3, 0), (0.3, 0.2), (0, 0.2)], position=(0.06, 0.0, 0.8),
                                             rotation=(90, 0, 0))], resolution=0.05, sew_time=0.0))  # fmt: skip
    s.attachments += [Attachment("flag", "p:3:0", "post"), Attachment("flag", "p:3:1", "post")]
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    sim = Simulation(s)
    start = sim.solvers["cloth"].positions("flag").copy()
    sim.step(12)
    x = sim.solvers["cloth"].positions("flag")
    ids = sim.solvers["cloth"].select("flag", "p:3:0") + sim.solvers["cloth"].select("flag", "p:3:1")
    pinned = [i - sim.solvers["cloth"].objects["flag"]["start"] for i in ids]
    assert np.abs(x[pinned] - start[pinned]).max() < 1e-3
    assert x[:, 2].min() < start[:, 2].min() - 0.02  # the rest of the flag falls
    sim.close()


@pytest.mark.slow
def test_belt_shrinks_across_but_not_along():
    s = _zozo_scene()
    dress(s, Outfit.from_dict({"resolution": 0.04, "pieces": [{"kind": "belt", "buckle": None}]}))
    belt = s.garments[0]
    belt.shrink_weft = 0.8
    sim = Simulation(s)
    c = sim.solvers["cloth"]
    r0 = np.hypot(*c.positions(belt.name)[:, :2].T).mean()
    h0 = np.ptp(c.positions(belt.name)[:, 2])
    sim.step(24)
    x = c.positions(belt.name)
    assert np.hypot(*x[:, :2].T).mean() < 0.9 * r0  # cinched in to the waist
    assert np.ptp(x[:, 2]) == pytest.approx(h0, abs=0.01)  # as tall as it was cut
    sim.close()


@pytest.mark.slow
def test_skirt_waist_gathers_onto_the_waist():
    s = _zozo_scene()
    dress(s, Outfit.from_dict({"resolution": 0.05, "pieces": [{"kind": "skirt", "length": "knee"}]}))
    sim = Simulation(s)
    c = sim.solvers["cloth"]
    sim.step(18)
    assert c.attachment_error() < 3e-3  # the gathered pins reached their targets
    assert c.seam_gap("character_skirt") < 0.02
    sim.close()


@pytest.mark.slow
def test_outfit_gate_passes_on_zozo():
    import asyncio

    from orrunfx.cloth.outfit_gate import check, run_gate

    engine, dressed, stats, track, _ = asyncio.run(run_gate(1.5, resolution=0.04, motion="still", backend="zozo"))
    assert stats["cloth"]["backend"] == "zozo"
    failed = [(n, d) for n, ok, d in check(engine, dressed, stats, track) if not ok]
    engine._invalidate()
    assert not failed, failed


@pytest.mark.slow
@pytest.mark.parametrize("material", ["cotton", "canvas"])
def test_trousers_sew_closed_and_stay_up(material):
    # each leg starts in its own tube and the crotch under the body; the rest shape is the flat pattern.
    # Canvas needs the stronger stitches stiff cloth gets, or its crotch seams spring open
    s = _zozo_scene()
    dress(s, Outfit.from_dict({"resolution": 0.05, "pieces": [{"kind": "pants", "length": "knee", "material": material}]}))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(30)  # sewing (0.8 s) and a little hanging
        name = "character_pants"
        assert c.seam_gap(name) < 0.02
        assert c.attachment_error() < 3e-3  # the waistband reached the waist
        x = c.positions(name)
        waist = next(b for b in s.animated_boxes if b.name == "character_waist")
        assert x[:, 2].max() > waist.keys[0].position[2] - waist.half_extents[2]  # still up on the waist
        # relaxed to the cut, not held in the start pose: nearly all of the cloth is within 12 % of its length
        g = s.garments[0]
        gm = build_garment(g.panels, g.seams, g.resolution)
        t = gm.triangles
        ratio = np.max([np.linalg.norm(x[t[:, i]] - x[t[:, j]], axis=1) / np.linalg.norm(gm.rest[t[:, i]] - gm.rest[t[:, j]], axis=1)
                        for i, j in ((0, 1), (1, 2), (2, 0))], axis=0)  # fmt: skip
        assert np.percentile(ratio, 99) < 1.12
    finally:
        sim.close()


@pytest.mark.slow
def test_hood_sews_on_and_goes_over_the_head():
    s = _zozo_scene()
    dress(s, Outfit.from_dict({"resolution": 0.04, "pieces": [{"kind": "top", "hood": True, "sleeves": "short"}]}))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(30)
        name = "character_top"
        assert c.seam_gap(name) < 0.05
        head = next(b for b in s.animated_boxes if b.name == "character_head")
        top = head.keys[0].position[2] + head.half_extents[2]
        assert c.positions(name)[:, 2].max() > top  # the hood is up, over the crown
    finally:
        sim.close()
