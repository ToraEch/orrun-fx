# SPDX-License-Identifier: GPL-3.0-or-later
"""Fold lines: internal lines a panel's mesh follows, resting folded along them (a cuff, a lapel, a crease)."""

import numpy as np
import pytest

from orrunfx.cloth.pattern import fold_sides, folded_rest, mesh_panel
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene, panel_from_dict
from orrunfx.solvers import cloth_zozo as Z

needs_zozo = pytest.mark.skipif(not Z.available()[0], reason="ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
SQ = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)]


def edges_of(m):
    return {tuple(sorted(e)) for t in m.triangles for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}


@pytest.mark.parametrize("line", [(0.1, 0.0, 0.1, 0.2), (0.0, 0.0, 0.2, 0.2), (0.0, 0.07, 0.2, 0.13)])
def test_the_mesh_follows_a_fold_line(line):
    m = mesh_panel(SQ, 0.03, folds=[(*line, 60.0)])
    a, b = np.array(line[:2]), np.array(line[2:])
    d = (b - a) / np.linalg.norm(b - a)
    off = np.abs((m.uv - a) @ np.array([-d[1], d[0]]))
    on = np.nonzero(off < 1e-9)[0]
    on = on[np.argsort((m.uv[on] - a) @ d)]
    assert len(on) >= 0.2 / 0.03
    have = edges_of(m)
    assert all((min(i, j), max(i, j)) in have for i, j in zip(on[:-1], on[1:], strict=True))  # an unbroken mesh line


def test_the_rest_shape_folds_the_left_part_and_keeps_lengths():
    line = (0.1, 0.0, 0.1, 0.2, 90.0)
    m = mesh_panel(SQ, 0.03, folds=[line])
    x = folded_rest(m.uv, m.folds)
    left = fold_sides(m.uv, m.folds)[0]
    assert np.all(m.uv[left, 0] < 0.1) and not np.any(m.uv[~left, 0] < 0.1 - 1e-9)
    assert np.allclose(x[left, 0], 0.1) and x[left, 2].max() == pytest.approx(0.1)  # stood straight up
    assert np.allclose(x[~left, 2], 0.0)
    e = np.array(sorted(edges_of(m)))
    flat_len = np.linalg.norm(m.uv[e[:, 0]] - m.uv[e[:, 1]], axis=1)
    assert np.allclose(np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1), flat_len)  # folding stretches nothing


def test_a_flat_placed_panel_starts_folded_short_of_shut():
    from orrunfx.cloth.pattern import build_garment

    p = Panel("cuff", SQ, position=(0, 0, 1.0), folds=[(0.0, 0.1, 0.2, 0.1, 180.0)])  # turned right back
    gm = build_garment([p], [], 0.03)
    top = gm.rest[:, 1] > 0.1 + 1e-6
    assert gm.positions[top, 2].max() == pytest.approx(1.0 + 0.1 * np.sin(np.radians(170)), abs=1e-6)
    assert np.all(gm.positions[top, 1] <= 0.1 + 1e-9)  # folded back over the lower half


def test_bad_fold_lines_are_refused():
    with pytest.raises(ValueError, match="leaves the panel"):
        mesh_panel(SQ, 0.03, folds=[(0.1, 0.0, 0.1, 0.4, 30.0)])
    with pytest.raises(ValueError, match="two different end points"):
        mesh_panel(SQ, 0.03, folds=[(0.1, 0.1, 0.1, 0.1, 30.0)])


def test_folds_survive_save_and_load():
    p = Panel("cuff", SQ, folds=[(0.0, 0.1, 0.2, 0.1, 180.0)])
    assert panel_from_dict({**p.__dict__, "folds": [[0.0, 0.1, 0.2, 0.1, 180.0]]}) == p


@needs_zozo
@pytest.mark.zozo
@pytest.mark.slow
def test_a_panel_folds_up_along_its_fold_line():
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.settings.gravity = (0.0, 0.0, 0.0)
    p = Panel("p", SQ, position=(0, 0, 1.0), material="canvas", folds=[(0.1, 0.0, 0.1, 0.2, 90.0)])
    s.garments.append(Garment("g", [p], [], resolution=0.02, sew_time=0.0))
    s.attachments.append(Attachment("g", "p:1", "world", length=0.0))  # the right edge (u = 0.2) held
    sim = Simulation(s)
    try:
        sim.step(36)
        x = sim.solvers["cloth"].positions("g")
        far = x[np.argsort(x[:, 0])[:5]]  # the free left edge
        assert far[:, 2].mean() > 1.06  # it stays folded up, near a right angle
    finally:
        sim.close()
