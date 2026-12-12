# SPDX-License-Identifier: GPL-3.0-or-later
"""Material fracture: pieces fill the solid exactly, look like their material and fit back together."""

import numpy as np
import pytest

from orrunfx.core import params as P
from orrunfx.destruction import fracture as F
from orrunfx.destruction.materials import STRUCTURAL, structural

WALL = F.box_mesh((0.5, 0.1, 0.4))


def _break(style, pieces=24, detail=0.0, mesh=WALL, **kw):
    v, f = mesh
    return F.fracture(v, f, style, F.FractureSettings(pieces=pieces, style=style, detail=detail, **kw))


@pytest.mark.parametrize("style", F.STYLES[1:])
def test_pieces_add_up_to_the_solid(style):
    mesh = F.box_mesh((0.5, 0.4, 0.004)) if style == "glass" else WALL
    fr = _break(style, mesh=mesh, impact=(0.1, 0.0, 0.1))
    total = sum(p.volume for p in fr.pieces)
    assert total == pytest.approx(fr.volume, rel=1e-5)
    assert 0.5 * 24 <= len(fr.pieces) <= 1.2 * 24
    assert all(p.volume > 0 for p in fr.pieces)
    assert fr.facets, "neighbouring pieces must share facets"
    for fc in fr.facets:
        assert fc.a < fc.b and fc.area > 0
        assert np.linalg.norm(fc.normal) == pytest.approx(1.0)


def test_every_point_inside_is_in_exactly_one_piece():
    fr = _break("voronoi", pieces=16)
    rng = np.random.default_rng(1)
    pts = rng.uniform((-0.49, -0.09, -0.39), (0.49, 0.09, 0.39), size=(400, 3))
    owners = np.zeros(len(pts), dtype=int)
    for p in fr.pieces:
        owners += F.winding_inside(pts - p.centre, p.vertices, p.faces)
    # points within a hair of a crack may count twice or not at all; the rest exactly once
    assert np.mean(owners == 1) > 0.99


def test_the_same_seed_gives_the_same_break_and_another_seed_another():
    a, b, c = _break("concrete", seed=3), _break("concrete", seed=3), _break("concrete", seed=4)
    assert [p.volume for p in a.pieces] == [p.volume for p in b.pieces]
    assert [p.volume for p in a.pieces] != [p.volume for p in c.pieces]


def _extent_along(p, axis):
    return float(np.ptp(p.hull_vertices @ np.asarray(axis, float)))


def test_wood_splinters_run_along_the_grain():
    fr = _break("wood", pieces=30, grain=(1.0, 0.0, 0.0))
    ratio = np.median([_extent_along(p, (1, 0, 0)) / _extent_along(p, (0, 0, 1)) for p in fr.pieces])
    plain = _break("voronoi", pieces=30)
    base = np.median([_extent_along(p, (1, 0, 0)) / _extent_along(p, (0, 0, 1)) for p in plain.pieces])
    assert ratio > 2.0 * base


def test_stone_breaks_into_flat_slabs_across_its_bedding():
    fr = _break("stone", pieces=30, grain=(0.0, 0.0, 1.0))
    flat = np.median([_extent_along(p, (0, 0, 1)) / _extent_along(p, (1, 0, 0)) for p in fr.pieces])
    plain = _break("voronoi", pieces=30)
    base = np.median([_extent_along(p, (0, 0, 1)) / _extent_along(p, (1, 0, 0)) for p in plain.pieces])
    assert flat < 0.6 * base


def test_glass_shards_are_small_at_the_hit_and_long_away_from_it():
    pane = F.box_mesh((0.5, 0.5, 0.003))
    fr = _break("glass", pieces=60, mesh=pane, impact=(0.1, 0.1, 0.0))
    hit = np.array([0.1, 0.1, 0.0])
    near = [p for p in fr.pieces if np.linalg.norm(p.centre - hit) < 0.15]
    far = [p for p in fr.pieces if np.linalg.norm(p.centre - hit) > 0.25]
    assert near and far
    assert np.median([p.volume for p in near]) < 0.5 * np.median([p.volume for p in far])
    # shards are longer along the line to the hit than across it (radial cracks)
    radial = []
    for p in far:
        d = (p.centre - hit)[:2]
        d = np.array([*d / np.linalg.norm(d), 0.0])
        across = np.array([-d[1], d[0], 0.0])
        radial.append(_extent_along(p, d) / _extent_along(p, across))
    assert np.median(radial) > 1.3


def test_pieces_crowd_round_the_impact():
    fr = _break("concrete", pieces=40, impact=(0.4, 0.0, 0.3), impact_focus=2.0)
    hit = np.array([0.4, 0.0, 0.3])
    d = np.array([np.linalg.norm(p.centre - hit) for p in fr.pieces])
    vol = np.array([p.volume for p in fr.pieces])
    assert np.corrcoef(d, vol)[0, 1] > 0.3  # small near, big far


def test_an_l_shaped_solid_breaks_without_bridging_its_notch():
    # an L in the xz plane: two boxes welded
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0.3], [0.3, 0, 0.3], [0.3, 0, 1], [0, 0, 1]], float)
    n = len(v)
    front, back = v, v + [0, 0.2, 0]
    pts = np.concatenate([front, back])
    tris = [[0, 2, 1], [0, 3, 2], [0, 5, 3], [3, 5, 4]]  # front face, facing -y
    tris += [[a + n, b + n, c + n] for a, c, b in tris]  # back face
    for i in range(n):
        j = (i + 1) % n
        tris += [[i, j, j + n], [i, j + n, i + n]]
    from orrunfx.cloth.hardware import closed_surface

    sv, sf = closed_surface(pts, np.array(tris), "L")
    fr = _break("voronoi", pieces=12, mesh=(sv, sf))
    assert sum(p.volume for p in fr.pieces) == pytest.approx(fr.volume, rel=1e-5)
    notch = np.array([[0.7, 0.1, 0.7]])  # outside the L
    for p in fr.pieces:
        assert not F.winding_inside(notch - p.centre, p.vertices, p.faces)[0]


def _surface_distance(p, v, f):
    """Distance from each point to the nearest triangle (closest point on triangle, vectorised)."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    out = np.full(len(p), np.inf)
    for i, x in enumerate(p):
        ab, ac, ap = b - a, c - a, x - a
        d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
        d20, d21 = (ap * ab).sum(1), (ap * ac).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
        vv = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
        ww = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
        s = vv + ww
        s = np.maximum(s, 1e-30)
        vv, ww = np.where(s > 1, vv / s, vv), np.where(s > 1, ww / s, ww)
        q = a + vv[:, None] * ab + ww[:, None] * ac
        out[i] = np.min(np.linalg.norm(q - x, axis=1))
    return out


def test_rough_faces_still_fit_their_neighbours():
    fr = _break("concrete", pieces=10, detail=0.06)
    assert any(p.interior.any() for p in fr.pieces)
    size = (fr.volume / len(fr.pieces)) ** (1 / 3)
    rough = 0.0
    checked = 0
    for fc in fr.facets:
        if fc.area < (0.5 * size) ** 2:  # slivers: too small to roughen, and hard to tell from other cracks
            continue
        a, b = fr.pieces[fc.a], fr.pieces[fc.b]
        # broken faces of a on this crack: facing b, within the noise band of the crack's plane
        v = a.vertices + a.centre
        f = a.faces[a.interior]
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        c = v[f].mean(axis=1)
        rel = c - fc.centre
        on = ((n @ fc.normal > 0.8) & (np.abs(rel @ fc.normal) < 0.05 * size)
              & (np.linalg.norm(rel - np.outer(rel @ fc.normal, fc.normal), axis=1) < 0.4 * np.sqrt(fc.area)))
        va = v[np.unique(f[on])]
        if not len(va):
            continue
        d = _surface_distance(va[:40], b.vertices + b.centre, b.faces)
        rough = max(rough, float(np.max(np.abs((va - fc.centre) @ fc.normal))))
        assert np.median(d) < 0.01 * size, "the two sides of a crack must stay together"
        assert np.percentile(d, 80) < 0.03 * size
        checked += 1
    assert checked >= 3
    assert rough > 0.005 * size, "broken faces should not be flat"


def test_collision_proxies_are_convex_and_padded():
    fr = _break("voronoi", pieces=12)
    for p in fr.pieces:
        hv, hf = p.hull_vertices, p.hull_faces
        vol, cen = F.mass_properties(hv, hf)
        assert 0 < vol < p.volume
        assert np.ptp(hv, axis=0).max() < np.ptp(p.vertices, axis=0).max()


def test_a_mesh_that_is_not_closed_is_refused_with_a_reason():
    v, f = WALL
    with pytest.raises(ValueError, match="volume|closed"):
        F.fracture(v, f[:-2], "voronoi", F.FractureSettings(pieces=4))


def test_param_lists_match_the_material_library():
    assert set(P.STRUCTURAL_MATERIALS) == set(STRUCTURAL)
    assert tuple(P.FRACTURE_STYLES) == F.STYLES
    for m in STRUCTURAL.values():
        assert m.style in F.STYLES and m.sound in P.SOUND_MATERIALS
    assert structural("glass", tensile=1.0).tensile == 1.0
    with pytest.raises(KeyError, match="unknown structural"):
        structural("cheese")
