# SPDX-License-Identifier: GPL-3.0-or-later
"""Dressing an outfit on a real character's mesh (cloth/fit.mesh_frame, outfit.character)."""

import os

import numpy as np
import pytest
from figures import figure
from matplotlib.path import Path as MPath
from scipy.spatial import ConvexHull

from orrunfx.cloth.fit import mesh_frame, sections
from orrunfx.cloth.outfit import Outfit, OutfitError, dress
from orrunfx.cloth.pattern import build_garment
from orrunfx.scene.scene import MeshCollider, Scene
from orrunfx.solvers import cloth_zozo as Z

HAVE_ZOZO = Z.available()[0] if os.environ.get("ORRUNFX_ZOZO_ROOT") else False
needs_zozo = pytest.mark.skipif(not HAVE_ZOZO, reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


@pytest.fixture(scope="module")
def body():
    return figure(stance=0.06)


def on_figure(pieces, body, resolution=0.04) -> Scene:
    p, t = body
    s = Scene()
    s.add(MeshCollider("hero", points=[tuple(map(float, x)) for x in p], triangles=[tuple(map(int, x)) for x in t]))
    dress(s, Outfit.from_dict({"name": "m", "character": "hero", "resolution": resolution, "pieces": pieces}))
    return s


def inside_body(x: np.ndarray, body, step=0.01) -> int:
    """How many points lie inside the figure: inside a loop of the cut through the mesh at their height."""
    p, t = body
    n = 0
    for z in np.unique(np.round(x[:, 2] / step) * step):
        sel = np.abs(x[:, 2] - z) <= step / 2
        for lp in sections(p, t, float(z)):
            if len(lp) >= 3:
                n += int(MPath(lp).contains_points(x[sel, :2]).sum())
    return n


def test_the_anchors_sit_inside_the_body(body):
    p, t = body
    f, m = mesh_frame(p, t)
    assert m["chest"] == pytest.approx(0.92, rel=0.03)
    assert f.z_crotch == pytest.approx(0.47 * 1.7, abs=0.02)
    built = [part for part in f.parts if part[0] not in f.layout_only]
    assert sorted(part[0] for part in built) == ["neck", "pelvis", "torso", "waist"]
    for name, c, he, _ in built:
        for z in (c[2] - he[2], c[2] + he[2]):
            corners = [(c[0] + sx * he[0], c[1] + sy * he[1]) for sx in (-1, 1) for sy in (-1, 1)]
            hulls = [MPath(lp[ConvexHull(lp).vertices]) for lp in sections(p, t, z) if len(lp) >= 3]
            assert any(h.contains_points(corners).all() for h in hulls), name


def test_the_legs_are_followed_down_to_the_feet(body):
    p, t = body
    f, _ = mesh_frame(p, t)
    low, high = f.leg_at(0.1), f.leg_at(0.7)
    assert low[0] > high[0] + 0.04  # the feet stand wider than the hips
    assert low[0] == pytest.approx(0.09 + 0.06 * (1 - 0.1 / (0.49 * 1.7)), abs=0.01)


@pytest.mark.parametrize(
    "pieces",
    [
        [{"kind": "top", "sleeves": "none", "length": "hip"}],
        [{"kind": "top", "sleeves": "short", "length": "hip"}],
        [{"kind": "skirt", "length": "knee"}],
        [{"kind": "pants", "length": "ankle"}],
        [{"kind": "top", "sleeves": "short"}, {"kind": "pants"}, {"kind": "belt"}],
    ],
    ids=["sleeveless", "short-sleeves", "skirt", "trousers", "belted"],
)
def test_garments_start_clear_of_the_body(pieces, body):
    s = on_figure(pieces, body)
    assert {b.name for b in s.animated_boxes} == {"m_torso", "m_waist", "m_pelvis", "m_neck"}
    for g in s.garments:
        gm = build_garment(g.panels, g.seams, g.resolution)
        assert inside_body(gm.positions, body) == 0, g.name


def test_the_waistband_slides_onto_the_body_itself(body):
    s = on_figure([{"kind": "skirt"}], body)
    targets = np.array([a.slide_to for a in s.attachments if a.slide_to is not None])
    waist = next(b for b in s.animated_boxes if b.name == "m_waist")
    r = np.hypot(targets[:, 0], targets[:, 1])
    # on the body's own waist (girth 0.74 m, so about 0.12 m out), not on the small anchor box inside it
    assert r.min() > max(waist.half_extents[:2]) + 0.03
    assert 2 * np.pi * np.median(r) == pytest.approx(0.74 + 2 * np.pi * 0.012, rel=0.12)


def test_long_sleeves_and_moving_characters_are_refused(body):
    with pytest.raises(OutfitError, match="sleeves on a character mesh"):
        on_figure([{"kind": "top", "sleeves": "long"}], body)
    with pytest.raises(OutfitError, match="no mesh body"):
        s = Scene()
        dress(s, Outfit.from_dict({"name": "m", "character": "nobody", "pieces": [{"kind": "skirt"}]}))


def test_zero_area_collider_triangles_are_dropped():
    pts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0)]
    _, _, tris, _ = Z.body_frames(MeshCollider("m", points=pts, triangles=[(0, 1, 2), (0, 1, 3)]))
    assert tris.tolist() == [[0, 1, 2]]
    with pytest.raises(ValueError, match="no triangle"):
        Z.body_frames(MeshCollider("m", points=pts, triangles=[(0, 1, 3)]))


@needs_zozo
@pytest.mark.zozo
def test_an_outfit_sews_shut_on_a_character():
    from orrunfx.core.simulation import Simulation

    body = figure(stance=0.06)
    s = on_figure([{"kind": "top", "sleeves": "none", "length": "hip"}, {"kind": "skirt", "length": "knee"}], body)
    s.settings.cloth_backend = "zozo"
    sim = Simulation(s)
    try:
        sim.step(30)
        c = sim.solvers["cloth"]
        for g in s.garments:
            assert c.seam_gap(g.name) < 0.02, g.name  # as on the mannequin (tests/cloth/test_outfit_zozo.py)
            assert inside_body(c.positions(g.name), body, step=0.002) <= 2, g.name
    finally:
        sim.close()
