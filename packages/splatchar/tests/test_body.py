# SPDX-License-Identifier: GPL-3.0-or-later
"""The field body: outer surface, organs, surface extraction and shape fitting."""

import copy

import numpy as np
import pytest

from splatchar import commands
from splatchar.arm import anatomy_arm
from splatchar.body import BodyField, surface_nets
from splatchar.fit import _fold, fit_body
from splatchar.muscles import round_cone_sdf, smin
from splatchar.package import publish, read_character


@pytest.fixture(scope="module")
def arm():
    return anatomy_arm(splats=False)


@pytest.fixture(scope="module")
def body(arm):
    return BodyField(arm).at_pose()


def test_outer_primitives_are_the_inflated_rows(body):
    prim = body.primitives()
    assert np.allclose(prim["ra"] - body.inner.ra, prim["fat"])
    assert set(prim["k"]) == {body.skin_k}
    assert {"density", "softness", "owner"} <= set(prim)
    pts = np.random.default_rng(2).uniform(*body.bounds(), (3000, 3))
    d = np.full(len(pts), np.inf)
    for r in range(len(prim["ra"])):
        di = round_cone_sdf(pts, prim["a"][r], prim["b"][r], prim["ra"][r], prim["rb"][r])
        d = di if r == 0 else smin(d, di, prim["k"][r])
    assert np.abs(d - body.sdf(pts)).max() < 1e-5  # culling changes nothing that matters


def test_fat_sits_between_inner_and_outer(body):
    biceps = [r for r, o in enumerate(body.inner.owner) if o == "biceps_brachii.L"][5]
    a, b = body.inner.a[biceps], body.inner.b[biceps]
    out = np.array([0.0, -1.0, 0.0])  # the biceps faces forward
    p = body.project((0.5 * (a + b) + 0.05 * out)[None])
    assert abs(body.sdf(p)[0]) < 1e-4
    assert 0.003 < body.fat_depth(p)[0] < 0.03
    assert body.inner_sdf(p)[0] > 0


def test_surface_is_closed_and_faces_out(body):
    pts, quads = body.mesh(0.012)
    e = np.sort(np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]), 1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert (counts == 2).mean() > 0.99
    tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    p = pts[tri]
    assert np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() > 0
    d = np.abs(body.sdf(pts))
    assert np.median(d) < 1e-5 and d.max() < 3e-3  # creases converge slower


def test_surface_nets_on_a_sphere():
    v, q = surface_nets(lambda p: np.linalg.norm(p, axis=1) - 0.1, [-0.15] * 3, [0.15] * 3, 0.01)
    assert np.abs(np.linalg.norm(v, axis=1) - 0.1).max() < 1e-3


def test_samples_cover_the_skin(body):
    x, n = body.sample(400)
    assert np.abs(body.sdf(x)).max() < 2e-4
    assert np.allclose(np.linalg.norm(n, axis=1), 1)


def test_organs_and_fat_round_trip(arm, tmp_path):
    ch = copy.deepcopy(arm)
    ch.fat_layer.by_row["biceps_brachii.L"] = [0.004 + 0.001 * i for i in range(10)]
    back = read_character(publish(ch, tmp_path).path)
    assert [o.name for o in back.organs] == [o.name for o in ch.organs]
    for a, b in zip(ch.organs, back.organs, strict=True):
        assert np.allclose(a.points, b.points, atol=1e-6) and np.allclose(a.radii, b.radii)
        assert (a.kind, a.joint) == (b.kind, b.joint)
    assert back.fat_layer.by_owner == pytest.approx(ch.fat_layer.by_owner)
    assert back.fat_layer.by_row["biceps_brachii.L"] == pytest.approx(ch.fat_layer.by_row["biceps_brachii.L"])
    assert np.allclose(BodyField(back).at_pose().fat, BodyField(ch).at_pose().fat)


def test_fold_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    D = rng.normal(0.0, 0.02, (6, 50))
    fat = rng.uniform(0.0, 0.01, 6)
    d, W = _fold(D, fat, 0.02, grad=True)
    for r in range(6):
        D2 = D.copy()
        D2[r] += 1e-7
        assert np.allclose((_fold(D2, fat, 0.02) - d) / 1e-7, W[r], atol=1e-5)


def test_fit_recovers_muscle_size_and_fat(arm):
    target = copy.deepcopy(arm)
    for m in target.muscles:
        if m.name == "biceps_brachii.L":
            m.radii = m.radii * 1.3
        if m.name == "deltoid_middle.L":
            m.radii = m.radii * 0.8
    target.fat_layer.by_owner["triceps_brachii.L"] = 0.013
    x, n = BodyField(target).at_pose().sample(2000)
    fitted, res = fit_body(arm, x, n)
    assert res.rms_before > 0.001 and res.rms_after < 0.0003
    assert res.scales["biceps_brachii.L"] == pytest.approx(1.3, abs=0.06)
    assert res.scales["deltoid_middle.L"] == pytest.approx(0.8, abs=0.06)
    assert res.fat["triceps_brachii.L"] == pytest.approx(0.013, abs=0.0015)
    assert np.abs(BodyField(fitted).at_pose().sdf(x)).mean() < 0.0003


def test_body_commands(tmp_path):
    r = commands.run("create_anatomy_character", out_dir=str(tmp_path))
    rep = commands.run("body_report", path=r["path"])
    assert "heart" in rep["organs"] and rep["volume_litres"] > 5
    added = commands.run(
        "add_organ", path=r["path"], name="kidney.L", joint="spine01", points="[[0.06, 0.05, -0.24]]",
        radii="[0.03]", kind="kidney",
    )  # fmt: skip
    assert added["version"].endswith("_v002")
    assert "organ:kidney.L" in BodyField(read_character(added["path"])).at_pose().inner.owner
    obj = commands.run("export_body_surface", path=added["path"], out_obj=str(tmp_path / "b.obj"), voxel=0.015)
    pts, faces = commands.read_obj(obj["obj"])
    assert len(pts) == obj["points"] and len(faces) == obj["faces"]
