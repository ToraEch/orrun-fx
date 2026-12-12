# SPDX-License-Identifier: GPL-3.0-or-later
from types import SimpleNamespace as NS

import numpy as np
import pytest

from orrunfx.cloth.pattern import build_garment, mesh_panel, place, polygon_area, strip_mesh

L_SHAPE = [(0, 0), (0.4, 0), (0.4, 0.15), (0.15, 0.15), (0.15, 0.4), (0, 0.4)]


def tri_areas(uv, t):
    a, b, c = uv[t[:, 0]], uv[t[:, 1]], uv[t[:, 2]]
    return 0.5 * ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])


@pytest.mark.parametrize("outline", [[(0, 0), (0.5, 0), (0.5, 0.3), (0, 0.3)], L_SHAPE, list(reversed(L_SHAPE))])
def test_mesh_covers_outline_exactly(outline):
    m = mesh_panel(outline, 0.03)
    a = tri_areas(m.uv, m.triangles)
    assert (a > 0).all(), "triangles must be counter-clockwise and non-degenerate"
    assert a.sum() == pytest.approx(abs(polygon_area(outline)), rel=1e-9)


def test_mesh_quality_and_resolution():
    m = mesh_panel([(0, 0), (0.6, 0), (0.6, 0.6), (0, 0.6)], 0.03)
    t = m.triangles
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    lengths = np.linalg.norm(m.uv[e[:, 0]] - m.uv[e[:, 1]], axis=1)
    assert 0.02 < np.median(lengths) < 0.04
    a = tri_areas(m.uv, t)
    assert a.min() > 0.2 * np.median(a)  # no slivers


def test_edges_run_corner_to_corner():
    outline = [(0, 0), (0.3, 0), (0.3, 0.2), (0, 0.2)]
    m = mesh_panel(outline, 0.05, edge_counts=[6, 4, 6, 4])
    assert [len(e) for e in m.edges] == [7, 5, 7, 5]
    for i, e in enumerate(m.edges):
        assert np.allclose(m.uv[e[0]], outline[i]) and np.allclose(m.uv[e[-1]], outline[(i + 1) % 4])
    assert len(m.boundary) == 20


def test_bad_input():
    with pytest.raises(ValueError):
        mesh_panel([(0, 0), (1, 0)], 0.1)
    with pytest.raises(ValueError):
        mesh_panel([(0, 0), (1, 0), (2, 0)], 0.1)
    with pytest.raises(ValueError):
        mesh_panel([(0, 0), (1, 0), (1, 1)], 0.1, edge_counts=[1, 2])


def test_strip_mesh():
    m = strip_mesh(0.03, 0.4, 0.01)
    assert len(m.edges[0]) == 4 and len(m.edges[1]) == 41
    assert tri_areas(m.uv, m.triangles).sum() == pytest.approx(0.03 * 0.4)
    assert np.allclose(m.uv[m.edges[0]][:, 1], 0) and np.allclose(m.uv[m.edges[2]][:, 1], 0.4)


def test_wrap_is_isometric_along_u():
    m = mesh_panel([(-0.2, 0), (0.2, 0), (0.2, 0.3), (-0.2, 0.3)], 0.02)
    flat = place(m.uv, (0, 0, 0), (0, 0, 0))
    curved = place(m.uv, (0, 0, 0), (0, 0, 0), wrap_radius=0.15)
    # arc length along the bottom edge is preserved
    bottom = sorted(m.edges[0])
    order = np.argsort(m.uv[bottom, 0])
    p = curved[np.array(bottom)[order]]
    arc = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    assert arc == pytest.approx(0.4, rel=0.01)
    assert np.ptp(curved[:, 2]) > 0.05 and np.ptp(flat[:, 2]) == 0


def test_place_rotation_and_translation():
    uv = np.array([[1.0, 0.0], [0.0, 1.0]])
    p = place(uv, (1, 2, 3), (90, 0, 0))  # local Y (v) becomes world Z
    assert np.allclose(p, [[2, 2, 3], [1, 2, 4]], atol=1e-12)


def _panel(name, **kw):
    return NS(name=name, outline=kw.get("outline", [(0, 0), (0.2, 0), (0.2, 0.3), (0, 0.3)]),
              position=kw.get("position", (0, 0, 0)), rotation=(90, 0, 0), wrap_radius=0.0)  # fmt: skip


def test_garment_seams_pair_vertices():
    a = _panel("a", outline=[(0, 0), (0.2, 0), (0.2, 0.3), (0, 0.3)])
    b = _panel("b", outline=[(0, 0), (0.25, 0), (0.25, 0.37), (0, 0.37)], position=(0, 0.2, 0))
    seams = [NS(a="a", a_edge=1, b="b", b_edge=3, reverse=True)]
    g = build_garment([a, b], seams, 0.03)
    ea, eb = g.panel_edges[0][1], g.panel_edges[1][3]
    assert len(ea) == len(eb)  # forced to the same count on both sides
    assert len(g.seam_pairs) == len(ea)
    assert (g.seam_of_pair == 0).all()
    # reverse: start of a's edge joins the end of b's edge
    assert tuple(sorted((ea[0], eb[-1]))) in {tuple(p) for p in g.seam_pairs.tolist()}
    assert g.vertex_panel[ea[0]] == 0 and g.vertex_panel[eb[0]] == 1
    assert g.triangles.max() < len(g.positions)


def test_garment_errors():
    a = _panel("a")
    with pytest.raises(ValueError, match="unknown panel"):
        build_garment([a], [NS(a="a", a_edge=0, b="x", b_edge=0, reverse=True)], 0.05)
    with pytest.raises(ValueError, match="no edge"):
        build_garment([a, _panel("b")], [NS(a="a", a_edge=9, b="b", b_edge=0, reverse=True)], 0.05)
    with pytest.raises(ValueError, match="unique"):
        build_garment([a, _panel("a")], [], 0.05)
    with pytest.raises(ValueError, match="itself"):
        build_garment([a], [NS(a="a", a_edge=1, b="a", b_edge=1, reverse=True)], 0.05)


def test_holes_are_punched_through_a_panel():
    from collections import Counter

    belt = [(-0.45, 0.0), (0.45, 0.0), (0.45, 0.04), (-0.45, 0.04)]
    m = mesh_panel(belt, 0.02, holes=[(0.3, 0.02, 0.007), (0.34, 0.02, 0.007)])
    e1, e2 = m.uv[m.triangles[:, 1]] - m.uv[m.triangles[:, 0]], m.uv[m.triangles[:, 2]] - m.uv[m.triangles[:, 0]]
    area = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
    assert (area > 0).all() and area.sum() == pytest.approx(0.9 * 0.04 - 2 * 0.007**2)
    edges = Counter(tuple(sorted(e)) for t in m.triangles for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
    inner = lambda e: np.all(np.abs(m.uv[list(e), 1] - 0.02) < 0.01)  # noqa: E731 - off the outline
    rim = [e for e, n in edges.items() if n == 1 and inner(e)]
    assert len(rim) == 24 and max(edges.values()) == 2  # each hole is a clean square of 12 edges
    cent = m.uv[m.triangles].mean(1)
    assert not np.any(np.max(np.abs(cent - (0.3, 0.02)), axis=1) < 0.0035)  # nothing left inside
    assert [len(e) for e in m.edges] == [len(e) for e in mesh_panel(belt, 0.02).edges]  # seams line up as before


@pytest.mark.parametrize(
    "holes, words",
    [([(0.3, 0.038, 0.007)], "does not fit"), ([(0.3, 0.02, 0.007), (0.31, 0.02, 0.007)], "too close")],
)
def test_holes_that_do_not_fit_are_refused(holes, words):
    with pytest.raises(ValueError, match=words):
        mesh_panel([(-0.45, 0.0), (0.45, 0.0), (0.45, 0.04), (-0.45, 0.04)], 0.02, holes=holes)


def test_panel_holes_survive_save_and_load():
    from orrunfx.scene.scene import Panel, panel_from_dict

    p = Panel("band", [(0, 0), (1, 0), (1, 0.04), (0, 0.04)], holes=[(0.5, 0.02, 0.007)])
    assert panel_from_dict({**p.__dict__, "holes": [[0.5, 0.02, 0.007]]}) == p


def test_curved_edges_follow_their_bezier():
    from orrunfx.cloth.pattern import _bezier, edge_lengths, outline_polygon

    sq = [(0.0, 0.0), (0.3, 0.0), (0.3, 0.3), (0.0, 0.3)]
    scoop = [(2, 0.2, 0.15, 0.1, 0.15)]  # the top edge dips into a neckline
    m = mesh_panel(sq, 0.02, curves=scoop)
    t = np.linspace(0, 1, 20001)
    curve = _bezier(np.array([0.3, 0.3]), np.array([0.2, 0.15]), np.array([0.1, 0.15]), np.array([0.0, 0.3]), t)
    on_edge = m.uv[m.edges[2]]
    assert np.min(np.linalg.norm(on_edge[:, None] - curve[None], axis=2), axis=1).max() < 1e-4  # on the curve
    steps = np.linalg.norm(np.diff(on_edge, axis=0), axis=1)
    assert steps.max() / steps.min() < 1.05  # evenly spaced along it
    L = edge_lengths(sq, scoop)
    assert L[2] == pytest.approx(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum(), rel=1e-3) and L[0] == 0.3
    e1, e2 = m.uv[m.triangles[:, 1]] - m.uv[m.triangles[:, 0]], m.uv[m.triangles[:, 2]] - m.uv[m.triangles[:, 0]]
    area = ((e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2).sum()
    assert area == pytest.approx(polygon_area(outline_polygon(sq, scoop)), rel=0.01)
    assert area < 0.3 * 0.3 - 0.005  # the scoop is cut away


def test_a_curved_edge_sews_to_a_straight_one():
    a = NS(name="a", outline=[(0, 0), (0.3, 0), (0.3, 0.2), (0, 0.2)], position=(0, 0, 0), rotation=(0, 0, 0),
           wrap_radius=0.0, curves=[(2, 0.2, 0.3, 0.1, 0.3)])  # fmt: skip
    b = NS(name="b", outline=[(0, 0), (0.35, 0), (0.35, 0.1), (0, 0.1)], position=(0, 0, 0.5), rotation=(0, 0, 0),
           wrap_radius=0.0)  # fmt: skip
    gm = build_garment([a, b], [NS(a="a", a_edge=2, b="b", b_edge=0, reverse=True)], 0.02)
    assert len(gm.seam_pairs) == len(gm.panel_edges[0][2]) == len(gm.panel_edges[1][0])


@pytest.mark.parametrize(
    "curves, words",
    [([(4, 0, 0, 0, 0)], "no edge 4"), ([(1, 0, 0, 0)], "edge, c1 u"), ([(1, 0, 0, 0, 0), (1, 0, 0, 0, 0)], "twice")],
)
def test_bad_curves_are_refused(curves, words):
    with pytest.raises(ValueError, match=words):
        mesh_panel([(0, 0), (1, 0), (1, 1), (0, 1)], 0.1, curves=curves)


def test_panel_curves_survive_save_and_load():
    from orrunfx.scene.scene import Panel, panel_from_dict

    p = Panel("front", [(0, 0), (1, 0), (1, 1), (0, 1)], curves=[(2, 0.7, 0.8, 0.3, 0.8)])
    assert panel_from_dict({**p.__dict__, "curves": [[2, 0.7, 0.8, 0.3, 0.8]]}) == p
