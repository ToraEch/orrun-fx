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


ELBOW = '{"lowerarm01.L": [0, -90, 0]}'


def test_posed_sheet_skin_renders_fits_and_gates(sheet_arm, tmp_path):
    """Field-riding skin posed by the flesh solver: render, posed captures, posed gate."""
    pytest.importorskip("warp")
    from splatchar.appearance.bindings import posed_nodes
    from splatchar.appearance.fit import load_captures

    ch, sheet, s, gt = sheet_arm
    gt.normal = None
    pub = publish(ch, tmp_path / "pk")
    pts, nrm = posed_nodes(read_character(pub.path), {"lowerarm01.L": [0, -90, 0]})
    assert pts.shape == sheet.rest.shape and nrm.shape == sheet.rest.shape
    assert np.abs(pts - sheet.rest).max() > 0.05  # the forearm moved

    out = run("render_character", path=str(pub.path), out_png=str(tmp_path / "bent.png"), pose=ELBOW, size=64)
    assert out["coverage"] > 0.02

    caps = run("render_captures", path=str(pub.path), out_dir=str(tmp_path / "caps"), views=4, size=64, pose=ELBOW)
    loaded = load_captures(caps["folder"], read_character(pub.path))
    assert all(c.posed_points is not None and c.posed_normals is not None for c in loaded)
    assert loaded[0].posed_points is loaded[-1].posed_points  # one solve per distinct pose
    folder = caps["folder"]
    fit = run(
        "fit_appearance", path=str(pub.path), captures=folder, iterations=1, fit_material=False, fit_normals=False
    )
    fitted = read_character(fit["path"]).splats
    assert min(fit["psnr_db"]) > 25
    assert np.abs(fitted.albedo - gt.albedo).mean() < 0.05

    gate = run("relight_check", path=str(pub.path), out_dir=str(tmp_path / "gate"), size=64)
    assert gate["layout"]["rows"] == [
        "rest",
        "elbow_flexed_120",
        "elbow_flexed_120_closeup",
        "arm_raised_elbow_60",
        "arm_raised_elbow_60_closeup",
    ]
    assert "flesh solver" in gate["note"] and gate["worst_holes"] < 0.2


def test_full_body_gate_poses_bend_the_right_way():
    full_body = pytest.importorskip("splatchar.full_body")
    from splatchar.appearance.gate import default_poses
    from splatchar.appearance.render import pose_points

    ch = full_body.zanatomy_body()
    poses = default_poses(ch)
    assert list(poses) == ["rest", "elbow_flexed_120", "arm_raised_elbow_60", "hip_90_knee_110"]
    sk, P = ch.skeleton, ch.body.points

    def moved(pose, joint):
        near = np.linalg.norm(P - sk.bind[sk.index(joint)][:3, 3], axis=1) < 0.04
        return (pose_points(ch, poses[pose])[near] - P[near]).mean(0)

    assert moved("elbow_flexed_120", "l_wrist")[2] > 0.2  # the hand comes up
    assert moved("arm_raised_elbow_60", "l_lowarm")[2] > 0.15  # the elbow goes up
    foot = moved("hip_90_knee_110", "l_foot")
    assert foot[2] > 0.2 and foot[1] < -0.1  # the foot comes up and forward (-Y is front)


def test_sheet_skin_densified_for_stretch(sheet_arm, tmp_path):
    """Splitting along the stretch keeps posed sheet surfels about their rest size."""
    pytest.importorskip("warp")
    from splatchar.appearance.bindings import posed_nodes
    from splatchar.appearance.stretch import densify_sheet, plan_sheet_density
    from splatchar.sheet import pose_sheet_splats

    ch, sheet, s, gt = sheet_arm
    gt.normal = None
    bent = posed_nodes(ch, {"lowerarm01.L": [0, -120, 0]}, "cpu")
    n1, n2, d1, s1 = plan_sheet_density(sheet, gt, [bent])
    assert n1.max() >= 2 and (n1 * n2).max() <= 9
    ds, parent = densify_sheet(gt, n1, n2, d1, slack=s1)
    assert len(ds) == int((n1 * n2).sum()) and np.array_equal(ds.albedo, gt.albedo[parent])
    # at rest the children tile the parent's footprint (within about its sigma)
    v0, v1 = sheet_view(sheet, gt, None, None), sheet_view(sheet, ds, None, None)
    assert np.linalg.norm(v1.means - v0.means[parent], axis=1).max() < 1.5 * gt.local_scale[:, 0].max()
    size = lambda sc: np.percentile(sc[:, :2].max(1), 99)  # noqa: E731
    before = size(pose_sheet_splats(sheet, *bent, gt)[2])
    after = size(pose_sheet_splats(sheet, *bent, ds)[2])
    rest = size(gt.local_scale)
    assert before > 1.4 * rest and after < 1.2 * rest
    assert len(ds) < 1.6 * len(gt)  # split along the stretch, not evenly

    # slack skin: folded at rest, smoothed out when stretched; fitting sees no folds
    slack = ds.extra["slack"] > 1.05
    assert slack.any()
    flat_rest = sheet_view(sheet, ds, None, None, folds=False).normals
    folded_rest = sheet_view(sheet, ds, None, None).normals
    tilt_rest = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", flat_rest, folded_rest), -1, 1)))
    flat_bent = sheet_view(sheet, ds, *bent, folds=False).normals
    tilt_bent = np.degrees(
        np.arccos(np.clip(np.einsum("ni,ni->n", flat_bent, sheet_view(sheet, ds, *bent).normals), -1, 1))
    )
    assert tilt_rest[slack].mean() > 8 and tilt_rest[~slack].max() < 1e-3
    assert tilt_bent[slack].mean() < 0.5 * tilt_rest[slack].mean()
    assert np.allclose(make_view_fn(None, sheet, fitting=True)(None, None, ds).normals, flat_rest)
    # more slack with age: deeper folds, but never past the cap (no loose flaps)
    from splatchar.appearance.stretch import MAX_FOLD_TILT, slack_scale_for

    old = sheet_view(
        sheet, ds, None, None, slack_scale=slack_scale_for(type("C", (), {"measurements": {"age_years": 80}}))
    )
    tilt_old = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", flat_rest, old.normals), -1, 1)))
    assert tilt_old[slack].mean() > tilt_rest[slack].mean() and tilt_old.max() <= np.degrees(MAX_FOLD_TILT) + 1e-6

    pub = publish(ch, tmp_path / "pk")
    out = run("densify_for_stretch", path=str(pub.path))
    assert out["splats_after"] > out["splats_before"]
    gate = run("relight_check", path=out["path"], out_dir=str(tmp_path / "gate"), size=64)
    assert max(gate["splat_growth"].values()) < 1.5
