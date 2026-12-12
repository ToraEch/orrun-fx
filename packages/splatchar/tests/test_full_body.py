# SPDX-License-Identifier: GPL-3.0-or-later
"""The full Z-Anatomy body on Meta MHR's skeleton (data built by tools/zanatomy/build_body.py)."""

import json
from importlib import resources

import numpy as np
import pytest

from splatchar.anatomy import JointSpec
from splatchar.body import BodyField
from splatchar.full_body import mhr_neutral, zanatomy_body
from splatchar.muscles import round_cone_rows, round_cone_sdf, smin
from splatchar.package import publish, read_character


@pytest.fixture(scope="module")
def full():
    return zanatomy_body()


def test_mhr_neutral_body():
    sk, body, height = mhr_neutral()
    assert len(sk.joints) == 127
    assert 150 < height < 200
    pts = np.asarray(body.points)
    assert abs((pts[:, 2].max() - pts[:, 2].min()) * 100 - height) < 2  # metres, Z up


def test_full_body_contents(full):
    assert len(full.muscles) > 600
    assert full.body_model == "mhr"
    kinds = {o.kind for o in full.organs}
    assert {"brain", "heart", "lung", "liver", "stomach", "intestine"} <= kinds
    # left and right halves match
    left = {m.name[:-2] for m in full.muscles if m.name.endswith(".L")}
    right = {m.name[:-2] for m in full.muscles if m.name.endswith(".R")}
    assert left == right
    joints = set(full.skeleton.joints)
    for m in full.muscles:
        assert {m.origin_joint, m.insertion_joint} <= joints
        assert all(j in joints for j, _ in m.via)


def test_no_non_commercial_parts():
    data = json.loads(resources.files("splatchar").joinpath("data/zanatomy_mhr.json").read_text())
    assert data["license"] == "CC-BY-SA-4.0"
    sources = [m["source"] for m in data["muscles"] + data["passive"] + data["organs"]]
    sources += [c["source"] for chains in data["bones"].values() for c in chains]
    banned = ("kidney", "renal", "suprarenal", "ear", "cochlea", "vestibul", "semicircular")
    assert not [s for s in sources if any(b in s.lower() for b in banned)]


def test_bone_chains_replace_stick_bones(full):
    chains = sum(len(js.bone_chains) for js in full.joint_specs)
    assert chains > 400
    with pytest.raises(ValueError):
        JointSpec("x", bone_chains=[(np.zeros((3, 3)), np.array([0.01, 0.01]))])


def test_package_round_trip_keeps_bone_chains(full, tmp_path):
    pub = publish(full, tmp_path, note="full body")
    back = read_character(pub.path)
    a = {j.joint: j.bone_chains for j in full.joint_specs}
    b = {j.joint: j.bone_chains for j in back.joint_specs}
    assert a.keys() == b.keys()
    for k in a:
        assert len(a[k]) == len(b[k])
        for (p, r), (p2, r2) in zip(a[k], b[k], strict=True):
            assert np.allclose(p, p2, atol=1e-6) and np.allclose(r, r2, atol=1e-6)
    assert back.fat_layer.skin_blend == pytest.approx(full.fat_layer.skin_blend)
    assert len(back.organs) == len(full.organs)


def test_round_cone_rows_matches_single_rows():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(50, 3)) * 0.1
    a, b = rng.normal(size=(7, 3)) * 0.05, rng.normal(size=(7, 3)) * 0.05
    ra, rb = rng.uniform(0.005, 0.03, 7), rng.uniform(0.005, 0.03, 7)
    b[0] = a[0]  # a degenerate row (a sphere)
    rows = round_cone_rows(p, a, b, ra, rb)
    for r in range(7):
        assert np.allclose(rows[:, r], round_cone_sdf(p, a[r], b[r], ra[r], rb[r]), atol=1e-12)


def test_culled_field_matches_brute_force(full):
    b = BodyField(full).at_pose()
    f = b.inner
    pts = np.asarray(full.body.points)[::25]
    pts = pts + np.random.default_rng(1).normal(0, 0.01, pts.shape)
    D = round_cone_rows(pts, f.a, f.b, f.ra + b.fat, f.rb + b.fat)
    d = D[:, 0]
    for r in range(1, D.shape[1]):
        d = smin(d, D[:, r], b.skin_k)
    assert np.abs(d - b.sdf(pts)).max() < 1e-5


def test_anatomy_sits_under_mhr_skin(full):
    """Bones, organs and muscles stay inside MHR's skin: few MHR vertices lie inside the bare anatomy."""
    b = BodyField(full).at_pose()
    pts = np.asarray(full.body.points)[::10]
    inner = b.inner_sdf(pts)
    assert np.mean(inner < -0.002) < 0.02


def test_vectorised_pose_matches_per_muscle_reference(full):
    """MuscleField.at_pose works on all muscles at once; check it against the per-muscle functions."""
    from splatchar.muscles import (
        SEGMENTS,
        MuscleField,
        path_length,
        path_points,
        pose_world,
        resample_path,
        shaped_radii,
    )

    angles = {js.joint: {d.name: 0.3 * (d.min_deg + d.max_deg) for d in js.dofs} for js in full.joint_specs}
    world = pose_world(full, angles)
    act = {m.name: (i % 3) / 2 for i, m in enumerate(full.muscles)}
    field = MuscleField(full)
    posed = field.at_pose(world, act)
    t = np.linspace(0.0, 1.0, SEGMENTS + 1)
    first = len(posed.ra) - SEGMENTS * len(full.muscles)
    for i, m in enumerate(full.muscles[::37]):
        row = first + full.muscles.index(m) * SEGMENTS
        path = path_points(full.skeleton, m, world)
        pts = resample_path(path, t)
        r = shaped_radii(m, path_length(path), field.rest_volume[m.name], act[m.name])
        assert np.allclose(posed.a[row : row + SEGMENTS], pts[:-1], atol=1e-12), i
        assert np.allclose(posed.ra[row : row + SEGMENTS], r[:-1], atol=1e-12), i
        assert posed.owner[row] == m.name


def test_background_detail_keeps_the_skin(full, tmp_path):
    """The background body has well under half the rows and nearly the same skin."""
    bg = zanatomy_body(detail="background")
    b_full, b_bg = BodyField(full).at_pose(), BodyField(bg).at_pose()
    assert len(b_bg.fat) < 0.5 * len(b_full.fat)
    assert {m.name for m in bg.muscles} == {m.name for m in full.muscles}
    pts = b_full.project(np.asarray(full.body.points)[::12], 3)
    err = np.abs(b_bg.sdf(pts))
    assert err.mean() < 0.0015 and np.percentile(err, 95) < 0.005
    back = read_character(publish(bg, tmp_path, note="background").path)
    assert back.muscle_tolerance == pytest.approx(bg.muscle_tolerance)
    assert len(BodyField(back).at_pose().fat) == len(b_bg.fat)
