# SPDX-License-Identifier: GPL-3.0-or-later
"""Darts: wedges cut into a panel's edge and sewn shut, so the flat panel takes a curve."""

import numpy as np
import pytest

from orrunfx.cloth.pattern import build_garment, dart_outline, mesh_panel
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Garment, Panel, Scene, Seam, garment_from_dict, panel_from_dict
from orrunfx.solvers import cloth_zozo as Z

needs_zozo = pytest.mark.skipif(not Z.available()[0], reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
SQ = [(0.0, 0.0), (0.4, 0.0), (0.4, 0.4), (0.0, 0.4)]


def test_a_dart_cuts_a_wedge_into_its_edge():
    big, owner, legs = dart_outline(SQ, [(0, 0.5, 0.06, 0.15)])
    assert np.allclose(big, [(0, 0), (0.17, 0), (0.2, 0.15), (0.23, 0), (0.4, 0), (0.4, 0.4), (0, 0.4)])
    assert owner == [0, -1, -1, 0, 1, 2, 3]
    assert legs == [(1, 2)]
    clockwise, _, _ = dart_outline(SQ[::-1], [(2, 0.5, 0.06, 0.15)])  # the bottom edge, now walked right to left
    assert np.allclose(clockwise[4], (0.2, 0.15))  # the tip still points into the panel


def test_a_darted_edge_keeps_its_number_and_its_point_count():
    plain = mesh_panel(SQ, 0.04)
    m = mesh_panel(SQ, 0.04, darts=[(0, 0.5, 0.06, 0.15), (2, 0.3, 0.04, 0.1)])
    assert [len(e) for e in m.edges] == [len(e) for e in plain.edges]  # seams to it still pair one to one
    assert m.edges[0][0] == m.edges[3][-1] and m.edges[0][-1] == m.edges[1][0]  # corners are shared as before
    for near, far in m.darts:
        assert len(near) == len(far) and near[-1] == far[-1]  # the legs meet at the tip
        assert np.linalg.norm(m.uv[near[0]] - m.uv[far[0]]) == pytest.approx(0.06 if near is m.darts[0][0] else 0.04)
        leg = lambda ids: np.linalg.norm(np.diff(m.uv[ids], axis=0), axis=1).sum()  # noqa: E731
        assert leg(near) == pytest.approx(leg(far))
    tip = m.uv[m.darts[0][0][-1]]
    assert np.allclose(tip, (0.2, 0.15))
    inside = (m.uv[:, 1] < 0.15 - 1e-9) & (np.abs(m.uv[:, 0] - 0.2) < 0.03 * (1 - m.uv[:, 1] / 0.15) - 1e-9)
    assert not inside.any()  # nothing is left inside the wedge


def test_sewing_pairs_each_darts_legs():
    g = Garment("skirt", [Panel("front", SQ, darts=[(2, 0.5, 0.06, 0.15)])], [], resolution=0.04)
    gm = build_garment(g.panels, g.seams, g.resolution)
    assert len(gm.seam_pairs) >= 3
    assert set(gm.seam_of_pair.tolist()) == {0}  # numbered after the seams and tacks (none here)
    a, b = gm.rest[gm.seam_pairs[:, 0]], gm.rest[gm.seam_pairs[:, 1]]
    assert np.allclose(np.abs(a[:, 0] - 0.2), np.abs(b[:, 0] - 0.2))  # mirror points across the dart's middle
    assert np.allclose(a[:, 1], b[:, 1])


def test_a_seam_sews_a_darted_edge_to_a_plain_one():
    front = Panel("front", SQ, darts=[(2, 0.5, 0.06, 0.15)])
    band = Panel("band", [(0.0, 0.5), (0.4, 0.5), (0.4, 0.55), (0.0, 0.55)])
    gm = build_garment([front, band], [Seam("front", 2, "band", 0)], 0.04)
    assert len(gm.seam_pairs) > 10


@pytest.mark.parametrize(
    "dart, words",
    [
        ((0, 0.5, 0.06), "edge, at, width, depth"),
        ((7, 0.5, 0.06, 0.1), "has 4 edges"),
        ((0, 0.0, 0.06, 0.1), "0 < at < 1"),
        ((0, 0.5, 0.5, 0.1), "does not fit"),
        ((0, 0.5, 0.06, 0.5), "out of the panel"),
    ],
)
def test_bad_darts_are_refused(dart, words):
    with pytest.raises(ValueError, match=words):
        mesh_panel(SQ, 0.04, darts=[dart])


def test_a_dart_on_a_curved_edge_is_refused():
    with pytest.raises(ValueError, match="darts go on straight edges"):
        mesh_panel(SQ, 0.04, curves=[(0, 0.1, -0.05, 0.3, -0.05)], darts=[(0, 0.5, 0.06, 0.1)])


def test_darts_survive_save_and_load():
    p = Panel("front", SQ, darts=[(0, 0.5, 0.06, 0.15)])
    assert panel_from_dict({**p.__dict__, "darts": [[0, 0.5, 0.06, 0.15]]}) == p
    g = Garment("skirt", [p], [])
    assert garment_from_dict({**g.__dict__, "panels": [p.__dict__]}) == g


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_sewing_a_dart_shut_cups_the_panel():
    """A flat square with a deep dart closes it while sewing and comes out as a shallow cone."""
    s = Scene()
    s.settings.cloth_backend = "zozo"
    darted = Panel("front", SQ, position=(0, 0, 1.0), darts=[(0, 0.5, 0.12, 0.2)])
    s.garments.append(Garment("cup", [darted], [], resolution=0.03, sew_time=1.0))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(24)  # 1 s: sewn, gravity not yet on
        o = c.objects["cup"]
        x = c._x[o["start"] : o["start"] + o["count"]]
        pairs = o["seam_pairs"] - o["start"]
        assert np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1).max() < 0.01  # the dart is shut
        lift = np.ptp(x[:, 2])
        assert lift > 0.03  # no longer flat: closing the wedge cups it
    finally:
        sim.close()


def test_vbd_sews_darts_too():
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.garments.append(Garment("cup", [Panel("front", SQ, position=(0, 0, 1.0), darts=[(0, 0.5, 0.12, 0.2)])], [],
                              resolution=0.05, sew_time=0.5))  # fmt: skip
    sim = Simulation(s)
    try:
        sim.step(2)
    finally:
        sim.close()


# -- inner (diamond) darts ----------------------------------------------------------------------
def _area(m):
    a, b, c = (m.uv[m.triangles[:, i]] for i in range(3))
    return float(np.sum(0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])))


@pytest.mark.parametrize("h", [0.01, 0.02, 0.04])
def test_an_inner_dart_cuts_a_diamond_out_and_pairs_its_sides(h):
    m = mesh_panel(SQ, h, inner_darts=[(0.2, 0.2, 0.05, 0.2)])
    assert _area(m) == pytest.approx(0.16 - 0.5 * 0.05 * 0.2, rel=1e-9)
    (left, right), = m.darts
    assert left[0] == right[0] and left[-1] == right[-1]  # the tips are shared
    assert np.allclose(m.uv[left, 1], m.uv[right, 1])  # each pair at one height,
    assert np.allclose(m.uv[left, 0] + m.uv[right, 0], 0.4)  # mirrored across the dart's centre line
    assert np.isclose(m.uv[left, 0].min(), 0.175) and np.isclose(m.uv[right, 0].max(), 0.225)
    plain = mesh_panel(SQ, h)
    assert [len(e) for e in m.edges] == [len(e) for e in plain.edges]  # the outline is untouched


def test_inner_and_edge_darts_mix_and_number_after_the_tacks():
    p = Panel("front", SQ, darts=[(0, 0.5, 0.04, 0.1)], inner_darts=[(0.1, 0.25, 0.03, 0.12), (0.3, 0.25, 0.03, 0.12)])
    gm = build_garment([p], [], 0.03)
    assert sorted(set(gm.seam_of_pair.tolist())) == [0, 1, 2]


@pytest.mark.parametrize(
    "rows, words",
    [
        ([(0.2, 0.2, 0.05)], "u, v, width, length"),
        ([(0.2, 0.2, 0.2, 0.1)], "width < length"),
        ([(0.2, 0.2, 0.0, 0.1)], "width < length"),
        ([(0.38, 0.2, 0.05, 0.2)], "does not fit"),
        ([(0.2, 0.32, 0.05, 0.2)], "does not fit"),
        ([(0.2, 0.2, 0.05, 0.2), (0.21, 0.25, 0.05, 0.2)], "overlaps"),
    ],
)
def test_bad_inner_darts_are_refused(rows, words):
    with pytest.raises(ValueError, match=words):
        mesh_panel(SQ, 0.02, inner_darts=rows)


def test_an_inner_dart_must_keep_clear_of_a_hole():
    with pytest.raises(ValueError, match="hole"):
        mesh_panel(SQ, 0.02, holes=[(0.2, 0.2, 0.01)], inner_darts=[(0.2, 0.2, 0.05, 0.2)])


def test_inner_darts_survive_a_save():
    p = Panel("front", SQ, inner_darts=[(0.2, 0.2, 0.05, 0.2)])
    assert panel_from_dict({**p.__dict__, "inner_darts": [[0.2, 0.2, 0.05, 0.2]]}) == p


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_sewing_an_inner_dart_shut_shapes_the_panel():
    """A flat square with a deep diamond dart closes it while sewing and bows out of flat."""
    s = Scene()
    s.settings.cloth_backend = "zozo"
    p = Panel("front", SQ, position=(0, 0, 1.0), inner_darts=[(0.2, 0.2, 0.1, 0.3)])
    s.garments.append(Garment("bodice", [p], [], resolution=0.03, sew_time=1.0))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(24)  # 1 s: sewn, gravity not yet on
        o = c.objects["bodice"]
        x = c._x[o["start"] : o["start"] + o["count"]]
        pairs = o["seam_pairs"] - o["start"]
        assert np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1).max() < 0.01  # the dart is shut
        assert np.ptp(x[:, 2]) > 0.02  # taking in the middle bows the panel out of flat
    finally:
        sim.close()


def test_vbd_sews_inner_darts_too():
    s = Scene()
    s.settings.cloth_backend = "vbd"
    p = Panel("front", SQ, position=(0, 0, 1.0), inner_darts=[(0.2, 0.2, 0.1, 0.3)])
    s.garments.append(Garment("bodice", [p], [], resolution=0.05, sew_time=0.5))
    sim = Simulation(s)
    try:
        sim.step(2)
    finally:
        sim.close()
