# SPDX-License-Identifier: GPL-3.0-or-later
"""The polygon output: a mesh carried by the skin sheet, its UDIM bake and its USD cache."""

import json

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from splatchar.muscles import triangles
from splatchar.polymesh import (
    MeshPoser,
    bake_textures,
    bind_mesh,
    pose_mesh,
    surfel_lookup,
    tangled_triangles,
    texel_samples,
    untangle,
)
from splatchar.sheet import seed_sheet
from splatchar.skinning import axis_angle, lbs, rotate_about_joint, world_transforms
from splatchar.stub import stub_arm


def _arm(rings=41, segments=24):
    ch = stub_arm(rings=rings, segments=segments, splats=False)
    tris = triangles(ch.body)
    sheet = seed_sheet(ch.body.points, tris, 0.006, ch.body.joint_indices, ch.body.joint_weights)
    sm = bind_mesh(
        sheet, ch.body.points, tris, joint_indices=ch.body.joint_indices, joint_weights=ch.body.joint_weights
    )
    return ch, tris, sheet, sm


def test_rest_pose_is_the_identity():
    _, _, sheet, sm = _arm()
    x = pose_mesh(sm, sheet, sheet.rest, sheet.rest_normals)
    assert np.abs(x - sm.rest).max() < 1e-9
    assert np.allclose(sm.weights.sum(1), 1)


def test_affine_motion_is_followed():
    _, _, sheet, sm = _arm()
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R = q * np.sign(np.linalg.det(q))
    t = np.array([0.3, -0.1, 0.05])
    x = pose_mesh(sm, sheet, sheet.rest @ R.T + t, sheet.rest_normals @ R.T)
    assert np.abs(x - (sm.rest @ R.T + t)).max() < 1e-6  # rigid motion: exact


def test_warp_matches_numpy():
    pytest.importorskip("warp")
    ch, _, sheet, sm = _arm()
    sk = ch.skeleton
    world = world_transforms(sk, rotate_about_joint(sk, {sk.joints[2]: axis_angle([0, 1, 0], np.radians(60))}))
    xs = lbs(sheet.rest, sk, sheet.joint_indices, sheet.joint_weights, world)
    ns = sheet.rest_normals
    ref = pose_mesh(sm, sheet, xs, ns)
    got = MeshPoser(sm, sheet, device="cpu").pose(xs, ns)
    assert np.abs(got - ref).max() < 2e-6


def test_untangle_fixes_folded_triangles_and_leaves_the_rest():
    ch, tris, sheet, sm = _arm()
    lbs_x = sm.rest.copy()
    bad = sm.rest.copy()
    v = sm.tris[100]
    c = sm.rest[v].mean(0)
    bad[v[0]] = c + 3 * (c - sm.rest[v[0]])  # flip a triangle by pushing a corner through it
    assert tangled_triangles(bad, lbs_x, sm.tris).any()
    fixed, rep = untangle(sm, bad, lbs_x)
    assert rep["tangled_before"] > 0 and rep["tangled_after"] == 0
    far = np.linalg.norm(sm.rest - c, axis=1) > 0.06
    assert np.abs(fixed[far] - bad[far]).max() == 0  # nothing far away moved
    clean, rep2 = untangle(sm, sm.rest, lbs_x)
    assert rep2["tangled_before"] == 0 and np.array_equal(clean, sm.rest)


def test_texel_samples_cover_a_quad():
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    uv = pts[tris][:, :, :2]
    r, c, p = texel_samples(pts, tris, uv, 1001, 16)
    assert len(r) == 256  # every texel exactly once
    assert np.allclose(p[:, 0], (c + 0.5) / 16) and np.allclose(p[:, 1], 1 - (r + 0.5) / 16)
    r2, _, _ = texel_samples(pts, tris, uv + [1, 0], 1002, 16)
    assert len(r2) == 256


def test_bake_writes_udim_textures(tmp_path):
    from PIL import Image

    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    uv = pts[tris][:, :, :2]
    sm = bind_mesh(seed_sheet(pts, tris, 0.1), pts, tris, uv=uv)
    g = np.mgrid[0:1:40j, 0:1:40j].reshape(2, -1).T
    sp = np.c_[g, np.zeros(len(g))]
    alb = np.where(sp[:, :1] < 0.5, [0.5, 0.3, 0.2], [0.1, 0.05, 0.04])
    look = surfel_lookup(sp, np.tile([0, 0, 1.0], (len(sp), 1)), np.full(len(sp), 0.02))
    rep = bake_textures(sm, {"albedo": alb, "roughness": np.full(len(sp), 0.4)}, look, tmp_path, res=64)
    assert rep["tiles"][0]["tile"] == 1001 and rep["tiles"][0]["coverage"] > 0.99
    a = np.asarray(Image.open(tmp_path / "skin_albedo.1001.png"))
    assert a[32, 5].mean() > a[32, 60].mean() + 40  # light on the left, dark on the right
    r = np.asarray(Image.open(tmp_path / "skin_roughness.1001.png"))
    assert abs(r.mean() / 65535 - 0.4) < 0.01


def test_cache_round_trip_and_cloth_reads_it(tmp_path):
    from splatchar.mesh_cache import MeshCacheWriter

    ch, tris, sheet, sm = _arm()
    path = tmp_path / "shot.usda"
    w = MeshCacheWriter(
        path,
        "Hero Arm",
        sm.tris,
        sm.rest,
        uv=np.zeros((len(sm.tris), 3, 2)),
        look={"skin": {"albedo": str(tmp_path / "t/skin_albedo.<UDIM>.png")}},
    )
    box = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]])
    w.add_implant("neck plug", box, np.array([[0, 1, 2]]))
    w.add_camera("body", np.eye(4), 30.0, 16 / 9)
    for f in range(1, 4):
        M = np.eye(4)
        M[2, 3] = 0.01 * f
        w.add_frame(f, sm.rest + [0, 0, 0.01 * f], {"neck plug": M})
    rep = w.close()
    assert rep["frames"] == 3
    st = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageUpAxis(st) == "Z" and st.GetEndTimeCode() == 3
    skin = st.GetPrimAtPath("/World/Hero_Arm/Skin")
    assert skin.GetAttribute("orrunfx:collider").Get() and skin.GetAttribute("insideout:collider").Get()
    p2 = np.asarray(UsdGeom.Mesh(skin).GetPointsAttr().Get(2))
    assert np.allclose(p2, sm.rest + [0, 0, 0.02], atol=1e-6)
    x = UsdGeom.Xformable(st.GetPrimAtPath("/World/Hero_Arm/Implants/neck_plug"))
    assert np.asarray(x.ComputeLocalToWorldTransform(3))[3, 2] == pytest.approx(0.03)
    look = json.loads((tmp_path / "shot.look.json").read_text())
    assert look["skin"]["albedo"] == "t/skin_albedo.<UDIM>.png" and "neck_plug" in look["implants"]
