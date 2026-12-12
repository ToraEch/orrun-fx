# SPDX-License-Identifier: GPL-3.0-or-later
import json

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdSkel, UsdVol

from splatchar import conventions as C
from splatchar.package import publish, read_splats
from splatchar.skeleton import anny_joint_names, anny_joints, joint_paths
from splatchar.skinning import axis_angle, lbs, rotate_about_joint, world_transforms
from splatchar.splats import pose, quat_to_matrix, rest_world
from splatchar.stub import stub_arm
from splatchar.validate import validate_path


@pytest.fixture
def published(tmp_path):
    ch = stub_arm()
    return ch, publish(ch, tmp_path, note="test", date="2026-12-11T00:00:00Z")


def test_anny_skeleton_has_104_joints_parents_first():
    js = anny_joints()
    assert len(js) == 104
    seen = set()
    for name, parent in js:
        assert parent is None or parent in seen
        seen.add(name)
    names = anny_joint_names()
    assert "upperarm01.L" in names and "upperarm01.R" in names
    paths = joint_paths(names, [names.index(p) if p else -1 for _, p in js])
    assert UsdSkel.Topology(paths).Validate()[0]


def test_package_layout_and_conventions(published):
    ch, pub = published
    vdir = pub.path.parent
    assert pub.version == "stub_arm_v001"
    assert sorted(p.name for p in vdir.iterdir()) == sorted(
        ["stub_arm.usda", "geo.usda", "rig.usda", "anatomy.usda", "splats.usdc"]
    )
    stage = Usd.Stage.Open(str(pub.path))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    root = stage.GetDefaultPrim()
    assert root.GetPath() == "/StubArm" and root.IsA(UsdSkel.Root)
    assert root.GetAttribute("splatchar:format").Get() == C.FORMAT
    assert root.GetAttribute("insideout:measure:height_cm").Get() == pytest.approx(175.0)
    proxy = stage.GetPrimAtPath("/StubArm/Geo/Body_Proxy")
    assert proxy.GetAttribute("insideout:collider").Get() is True
    assert len(UsdGeom.Mesh(proxy).GetPointsAttr().Get()) == len(ch.body.points)  # inherits the body
    gs = stage.GetPrimAtPath("/StubArm/Splats/Skin")
    assert gs.IsA(UsdVol.ParticleField) and gs.HasAPI(UsdVol.ParticleFieldKernelGaussianSurfletAPI)
    assert gs.GetAttribute("splatchar:kernel").Get() == "surfel"
    assert root.GetAttribute("splatchar:bodyModel").Get() == "stub"
    versions = json.loads((vdir.parent / "versions.json").read_text())
    assert versions["format"] == C.FORMAT and versions["versions"][0]["fingerprint"]["splats"] == len(ch.splats)


def test_stub_validates_clean(published):
    _, pub = published
    issues = validate_path(pub.path)
    assert [i for i in issues if i.severity == "error"] == []


def test_splats_round_trip(published):
    ch, pub = published
    s, rest = read_splats(Usd.Stage.Open(str(pub.path)))
    np.testing.assert_array_equal(s.triangle, ch.splats.triangle)
    np.testing.assert_allclose(s.local_orientation, ch.splats.local_orientation, atol=1e-6)
    np.testing.assert_allclose(rest, ch.body.points, atol=1e-6)


def test_pixar_skinning_matches_ours(published):
    ch, pub = published
    stage = Usd.Stage.Open(str(pub.path))
    elbow = axis_angle([0, 1, 0], np.radians(-80))
    local = rotate_about_joint(ch.skeleton, {"lowerarm01.L": elbow})
    world = world_transforms(ch.skeleton, local)
    ours = lbs(ch.body.points, ch.skeleton, ch.body.joint_indices, ch.body.joint_weights, world)
    # pose the same way through UsdSkel
    from pxr import Gf, Vt

    anim = UsdSkel.Animation.Define(stage, "/StubArm/Anim")
    skel = UsdSkel.Skeleton(stage.GetPrimAtPath("/StubArm/Skel"))
    anim.CreateJointsAttr(skel.GetJointsAttr().Get())
    rot, tr = [], []
    for m in local:
        rot.append(Gf.Quatf(Gf.Matrix4d(m.T.tolist()).ExtractRotationQuat()))
        tr.append(Gf.Vec3f(*m[:3, 3].tolist()))
    anim.CreateRotationsAttr(Vt.QuatfArray(rot))
    anim.CreateTranslationsAttr(Vt.Vec3fArray(tr))
    anim.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(local)))
    UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    cache = UsdSkel.Cache()
    root = UsdSkel.Root(stage.GetPrimAtPath("/StubArm"))
    cache.Populate(root, Usd.TraverseInstanceProxies())
    skq = cache.GetSkelQuery(skel)
    body = stage.GetPrimAtPath("/StubArm/Geo/Body")
    sq = cache.GetSkinningQuery(body)
    xf = skq.ComputeSkinningTransforms(Usd.TimeCode.Default())
    pts = Vt.Vec3fArray(UsdGeom.Mesh(body).GetPointsAttr().Get())
    assert sq.ComputeSkinnedPoints(xf, pts, Usd.TimeCode.Default())
    np.testing.assert_allclose(np.asarray(pts), ours, atol=1e-4)


def test_splats_follow_and_stretch_with_skin():
    ch = stub_arm()
    s = ch.splats
    pos0, rot0, scl0 = rest_world(ch.body.points, s)
    # uniform 1.5x stretch along X: splats move with the skin and grow, never leave it
    stretched = ch.body.points * np.array([1.5, 1.0, 1.0])
    pos, rot, scl, cov, stretch = pose(ch.body.points, stretched, s)
    np.testing.assert_allclose(pos[:, 1:], pos0[:, 1:] * 1, atol=2e-3)
    assert (stretch >= 0.999).all() and stretch.max() > 1.1
    assert (scl[:, :2] > 0).all() and np.allclose(scl[:, 2], 0)  # surfels stay discs in the skin
    assert scl[:, :2].max(1).mean() > scl0[:, :2].max(1).mean() * 1.1
    # a rigid rotation keeps sizes and rotates orientations
    R = axis_angle([0, 0, 1], 0.7)
    pos_r, rot_r, scl_r, _, stretch_r = pose(ch.body.points, ch.body.points @ R.T, s)
    np.testing.assert_allclose(pos_r, pos0 @ R.T, atol=1e-9)
    np.testing.assert_allclose(np.sort(scl_r, 1), np.sort(scl0, 1), atol=1e-9)
    np.testing.assert_allclose(stretch_r, 1.0, atol=1e-9)


def test_breaking_change_is_refused(tmp_path):
    ch = stub_arm()
    publish(ch, tmp_path)
    smaller = stub_arm(rings=20)
    with pytest.raises(ValueError, match="topology"):
        publish(smaller, tmp_path, allow_breaking=False)
    pub = publish(smaller, tmp_path, allow_breaking=True)
    assert pub.number == 2 and pub.breaking


def test_surfel_normal_follows_bent_skin():
    ch = stub_arm()
    elbow = axis_angle([0, 1, 0], np.radians(-90))
    world = world_transforms(ch.skeleton, rotate_about_joint(ch.skeleton, {"lowerarm01.L": elbow}))
    posed = lbs(ch.body.points, ch.skeleton, ch.body.joint_indices, ch.body.joint_weights, world)
    pos, rot, scl, _, _ = pose(ch.body.points, posed, ch.splats)
    from splatchar.splats import triangle_frames

    R1, _ = triangle_frames(posed, ch.splats.triangle)
    normals = quat_to_matrix(rot)[:, :, 2]
    # every surfel's normal is the posed skin normal
    np.testing.assert_allclose(np.abs(np.einsum("ni,ni->n", normals, R1[:, :, 2])), 1.0, atol=1e-6)
