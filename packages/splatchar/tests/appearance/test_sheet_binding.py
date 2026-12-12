# SPDX-License-Identifier: GPL-3.0-or-later
"""Appearance on field-riding skin: surfels bound to skin-sheet particles (format v0.2)."""

import numpy as np
import pytest

from splatchar.appearance import lighting as LT
from splatchar.appearance.bindings import make_view_fn, neighbour_groups, sheet_view
from splatchar.appearance.camera import orbit
from splatchar.appearance.fit import Capture, FitOptions, fit_appearance
from splatchar.appearance.render import render
from splatchar.commands import run
from splatchar.muscles import triangles
from splatchar.package import publish, read_character
from splatchar.sheet import _vertex_normals, bind_to_sheet, seed_sheet
from splatchar.stub import stub_arm
from splatchar.surfels import sample_surface


@pytest.fixture(scope="module")
def sheet_arm():
    ch = stub_arm(rings=25, segments=16, splats=False)
    tris = triangles(ch.body)
    pts = ch.body.points
    sheet = seed_sheet(pts, tris, 0.008, ch.body.joint_indices, ch.body.joint_weights)
    n = 2500
    ti, bary = sample_surface(pts, tris, n, np.random.default_rng(4))
    pos = np.einsum("nk,nki->ni", bary, pts[tris[ti]])
    vn = _vertex_normals(pts, tris)
    nrm = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    s = bind_to_sheet(
        sheet,
        pos,
        nrm,
        np.tile([0.004, 0.004, 0.0], (n, 1)),
        np.full(n, 0.95),
        np.tile([0.42, 0.30, 0.24], (n, 1)),
        roughness=np.full(n, 0.45),
        specular=np.full(n, 0.5),
    )
    gt = type(s)(**{**s.__dict__})
    gt.albedo = s.albedo.copy()
    gt.albedo[np.sin(pos[:, 1] * 200) * np.sin(pos[:, 2] * 150) > 0.6] = [0.25, 0.12, 0.08]
    ch.splats, ch.sheet = gt, sheet
    return ch, sheet, s, gt


def test_sheet_view_at_rest_matches_binding(sheet_arm):
    ch, sheet, s, gt = sheet_arm
    v = sheet_view(sheet, s)
    assert np.allclose(np.linalg.norm(v.normals, axis=1), 1)
    assert np.allclose(v.stretch, 1)
    assert neighbour_groups(s).shape == s.particles.shape


def test_fit_on_sheet_bound_splats(sheet_arm):
    ch, sheet, s, gt = sheet_arm
    view = make_view_fn(None, sheet)(None, None, gt)
    caps = [
        Capture(render(c, view, gt, LT.flat())[0], c, LT.flat())
        for c in orbit(sheet.rest, 6, 96, 96, elevations=(10, -30, 50))
    ]
    fs, rep = fit_appearance(sheet.rest, s, caps, FitOptions(fit_material=False), sheet=sheet)
    assert type(fs) is type(s)
    assert np.abs(fs.albedo - gt.albedo).mean() < 0.04
    assert rep["shading_leak"] < 0.2


def test_sheet_normals_round_trip_and_commands(sheet_arm, tmp_path):
    ch, sheet, s, gt = sheet_arm
    gt.normal = np.tile([0.1, 0.0, 0.995], (len(gt), 1))
    pub = publish(ch, tmp_path / "pk")
    back = read_character(pub.path)
    assert back.splats.normal is not None and np.allclose(back.splats.normal, gt.normal, atol=1e-6)
    gt.normal = None
    caps = run(
        "render_captures", path=str(pub.path), out_dir=str(tmp_path / "caps"), views=3, elevations="[10, 45]", size=64
    )
    fit = run("fit_appearance", path=str(pub.path), captures=caps["folder"], iterations=1, fit_normals=False)
    assert run("validate", path=fit["path"])["ok"]
    gate = run("relight_check", path=fit["path"], out_dir=str(tmp_path / "gate"), size=64)
    assert gate["layout"]["rows"] == ["rest"] and gate["note"]
    with pytest.raises(ValueError, match="flesh solver"):
        run("render_character", path=fit["path"], out_png=str(tmp_path / "x.png"), pose='{"lowerarm01.L": [0, -90, 0]}')
