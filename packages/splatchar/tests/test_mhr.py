# SPDX-License-Identifier: GPL-3.0-or-later
"""MHR loader: numpy FK and skinning, conversion to package conventions, and (when the real
assets and Meta's torch model are installed) a match against MHR itself to 1e-5 m."""

import importlib.util

import numpy as np
import pytest

from splatchar import mhr as M
from splatchar.skinning import lbs
from splatchar.validate import validate_path


def _inverse_state(s):
    q = s[..., 3:7] * np.array([-1, -1, -1, 1.0])
    inv_s = 1 / s[..., 7:]
    t = -inv_s * M._qrot(q, s[..., :3])
    return np.concatenate([t, q, inv_s], -1)


@pytest.fixture
def mini_assets(tmp_path):
    """A four-joint arm in MHR's file layout (cm, Y up, faces +Z), with a 3x8 grid of skin points."""
    names = np.array(["body_world", "root", "l_uparm", "l_lowarm"])
    parents = np.array([-1, 0, 1, 2], np.int32)
    offsets = np.array([[0, 0, 0], [0, 100, 0], [18, 40, -3], [17, -19, 1]], np.float32)
    rng = np.random.default_rng(3)
    pre = rng.normal(size=(4, 4)).astype(np.float32)
    pre /= np.linalg.norm(pre, axis=1, keepdims=True)
    n_params = 321
    pt = np.zeros((4 * 7, n_params), np.float32)
    for j in range(4):
        for k in range(6):
            pt[j * 7 + k, j * 6 + k] = 1.0
    # pose of the zero model parameters, then its inverse is the inverse bind pose
    model = M.MHRModel(
        lod=1,
        joint_names=list(names),
        parents=parents.astype(np.int64),
        offsets=offsets.astype(np.float64),
        prerotations=pre.astype(np.float64),
        inverse_bind=np.zeros((4, 8)),
        parameter_transform=pt.astype(np.float64),
        parameter_names=[f"p{i}" for i in range(n_params)],
        base_shape=np.zeros((1, 3)),
        identity_shapes=np.zeros((45, 1, 3)),
        faces=np.zeros((1, 3), np.int64),
        texcoords=np.zeros((1, 2)),
        texcoord_faces=np.zeros((1, 3), np.int64),
        skin_indices=np.zeros((1, 8), np.int64),
        skin_weights=np.zeros((1, 8)),
    )
    inv_bind = _inverse_state(model.skeleton_state())
    t = np.linspace(0, 1, 8)
    ring = np.array([[0, 0, 4], [3.5, 0, -2], [-3.5, 0, -2]])
    shoulder, elbow = np.array([18, 140, -3.0]), np.array([35, 121, -2.0])
    verts = np.concatenate([shoulder + ti * (elbow - shoulder) * 1.8 + ring for ti in t])
    V = len(verts)
    faces = []
    for r in range(7):
        for s in range(3):
            a, b = r * 3 + s, r * 3 + (s + 1) % 3
            faces += [[a, b, b + 3], [a, b + 3, a + 3]]
    w = np.clip(np.repeat(t, 3) * 2 - 0.5, 0, 1)
    si = np.zeros((V, 8), np.int32)
    si[:, 0], si[:, 1] = 2, 3
    sw = np.zeros((V, 8), np.float32)
    sw[:, 0], sw[:, 1] = 1 - w, w
    shapes = np.zeros((117, V, 3), np.float32)
    shapes[0, :, 0] = 1.0  # identity 0 widens along x
    folder = tmp_path / "assets"
    folder.mkdir()
    np.savez(
        folder / "rig.npz",
        joint_names=names,
        joint_parents=parents,
        joint_offsets=offsets,
        joint_prerotations=pre,
        inverse_bind_pose=inv_bind.astype(np.float32),
        parameter_transform=pt,
        parameter_names=np.array(model.parameter_names),
    )
    np.savez(
        folder / "lod1.npz",
        base_shape=verts.astype(np.float32),
        shape_vectors=shapes,
        faces=np.array(faces, np.int32),
        texcoords=np.zeros((V, 2), np.float32),
        texcoord_faces=np.array(faces, np.int32),
        skin_indices=si,
        skin_weights=sw,
    )
    return folder


def test_conversion_is_a_rotation_to_z_up_minus_y_front():
    assert np.isclose(np.linalg.det(M.AXES), 1.0)
    assert np.allclose(M.AXES @ [0, 1, 0], [0, 0, 1])  # MHR up (+Y) -> +Z
    assert np.allclose(M.AXES @ [0, 0, 1], [0, -1, 0])  # MHR front (+Z) -> -Y
    assert np.allclose(M.AXES @ [1, 0, 0], [1, 0, 0])  # left stays +X


def test_missing_assets_say_how_to_get_them(tmp_path, monkeypatch):
    monkeypatch.delenv("MHR_ASSETS", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="mhr-download-assets"):
        M.find_assets(tmp_path / "nowhere")


def test_assets_found_in_dest_assets_subfolder(mini_assets):
    assert M.find_assets(mini_assets.parent) == mini_assets


def test_rest_pose_is_identity_skinning(mini_assets):
    m = M.MHRModel.load(mini_assets)
    rest = m.rest_vertices()
    assert np.abs(m.posed_vertices() - rest).max() < 1e-4  # cm


def test_package_skinning_matches_mhr_skinning(mini_assets):
    m = M.MHRModel.load(mini_assets)
    ident = np.zeros(45)
    ident[0] = 0.5
    ch = m.character("Mini", identity=ident)
    assert ch.body_model == "mhr"
    assert np.isclose(ch.body.points[:, 2].min(), 0.0)  # feet (here: the arm) on the ground
    lift = m.ground_lift(ident)
    mp = np.zeros(204)
    mp[14:18] = [0.3, -0.4, 0.2, 0.5]  # rotate the shoulder and elbow
    want = m.to_package_points(m.posed_vertices(ident, mp), lift)
    got = lbs(ch.body.points, ch.skeleton, ch.body.joint_indices, ch.body.joint_weights, m.world_matrices(mp, lift))
    assert np.abs(got - want).max() < 1e-7  # metres
    assert not np.allclose(got, ch.body.points)


def test_mhr_package_validates(mini_assets, tmp_path):
    from splatchar.package import publish
    from splatchar.surfels import seed_surfels

    m = M.MHRModel.load(mini_assets)
    ch = m.character("Mini")
    ch.splats = seed_surfels(ch.body.points, m.faces, 500)
    pub = publish(ch, tmp_path / "out", note="mini")
    errors = [i for i in validate_path(pub.path) if i.severity == "error"]
    assert not errors, errors


# ---------------------------------------------------------------- real MHR assets (optional)
def _real_assets():
    try:
        return M.find_assets(None, 1)
    except FileNotFoundError:
        return None


real = pytest.mark.skipif(_real_assets() is None, reason="MHR assets not installed (set MHR_ASSETS)")


@real
def test_real_mhr_rest_is_an_a_pose_in_package_frame():
    m = M.MHRModel.load(None, 1)
    assert 35 < m.arm_angle_deg("l") < 55 and 35 < m.arm_angle_deg("r") < 55
    ch = m.character()
    lo, hi = ch.body.points.min(0), ch.body.points.max(0)
    assert np.isclose(lo[2], 0) and 1.5 < hi[2] < 2.0  # metres, Z up
    hand = ch.skeleton.bind[m.joint_names.index("l_wrist"), :3, 3]
    assert hand[0] > 0.3  # left hand on +X
    nose_side = ch.body.points[ch.body.points[:, 2] > hi[2] - 0.15]
    assert nose_side[:, 1].min() < -0.08  # face points to -Y


@real
@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("mhr") is None,
    reason="Meta's mhr package and torch not installed",
)
def test_real_mhr_matches_meta_torch_model():
    import torch
    from mhr import MHR

    folder = M.find_assets(None, 1)
    ref = MHR.from_files(folder, device="cpu", lod=1, wants_pose_correctives=False)
    m = M.MHRModel.load(folder, 1)
    rng = np.random.default_rng(0)
    ident, mp = 0.8 * rng.standard_normal(45), 0.2 * (rng.random(204) - 0.5)
    with torch.no_grad():
        v, _ = ref(torch.tensor(ident[None], dtype=torch.float32), torch.tensor(mp[None], dtype=torch.float32), None)
    err_m = np.abs(m.posed_vertices(ident, mp) - v[0].double().numpy()).max() * M.CM_TO_M
    assert err_m < 1e-5
