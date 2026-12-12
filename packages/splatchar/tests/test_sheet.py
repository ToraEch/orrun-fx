# SPDX-License-Identifier: GPL-3.0-or-later
"""Field-riding binding (v0.2): surfels on skin-sheet particles, the numpy sheet, and the package round trip."""

import numpy as np
import pytest
from pxr import Usd

from splatchar import conventions as C
from splatchar.muscles import triangles
from splatchar.package import publish, read_character, read_splats, sheet_rest_world
from splatchar.sheet import SheetSplats, bind_to_sheet, pose_sheet_splats, seed_sheet
from splatchar.splats import quat_to_matrix
from splatchar.stub import stub_arm
from splatchar.surfels import sample_surface
from splatchar.validate import validate_path


def _arm_with_sheet(n=3000):
    ch = stub_arm(rings=41, segments=24, splats=False)
    tris = triangles(ch.body)
    pts = ch.body.points
    sheet = seed_sheet(pts, tris, 0.006, ch.body.joint_indices, ch.body.joint_weights)
    ti, bary = sample_surface(pts, tris, n, np.random.default_rng(4))
    pos = np.einsum("nk,nki->ni", bary, pts[tris[ti]])
    from splatchar.sheet import _vertex_normals

    vn = _vertex_normals(pts, tris)
    nrm = np.einsum("nk,nki->ni", bary, vn[tris[ti]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    sc = np.tile([0.002, 0.002, 0.0], (n, 1))
    fs = bind_to_sheet(sheet, pos, nrm, sc, np.full(n, 0.9), np.tile([0.6, 0.4, 0.3], (n, 1)))
    fs.extra["input_normal"] = nrm  # what the surfels were sampled with (the tests compare to it)
    return ch, sheet, fs, pos


def test_sheet_is_faceless_and_symmetric():
    _, sheet, fs, _ = _arm_with_sheet()
    assert sheet.edges.shape[1] == 2 and (sheet.edges[:, 0] < sheet.edges[:, 1]).all()
    assert len(np.unique(sheet.edges, axis=0)) == len(sheet.edges)
    assert np.allclose(sheet.joint_weights.sum(1), 1)
    assert np.allclose(fs.weights.sum(1), 1)


def test_affine_deformation_is_reproduced_exactly():
    _, sheet, fs, pos = _arm_with_sheet()
    A = np.array([[1.5, 0.2, 0.0], [0.0, 1.2, 0.1], [0.1, 0.0, 0.9]])
    t = np.array([0.1, -0.2, 0.3])
    posed = sheet.rest @ A.T + t
    n = (np.linalg.inv(A).T @ sheet.rest_normals.T).T  # normals transform by A^-T
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    p, q, s, stretch = pose_sheet_splats(sheet, posed, n, fs)
    assert np.abs(p - (pos @ A.T + t)).max() < 1e-3  # curved arm, strong shear: sub-millimetre
    # at rest nothing moves or changes size
    p0, q0, s0, st0 = pose_sheet_splats(sheet, sheet.rest, sheet.rest_normals, fs)
    assert np.abs(p0 - pos).max() < 1e-9 and np.allclose(s0, fs.local_scale) and np.allclose(st0, 1)
    # each disc keeps its rest normal (the sampled surface's), carried by the deformation (A^-T)
    R = quat_to_matrix(q)
    nd = (np.linalg.inv(A).T @ quat_to_matrix(fs.rest_orientation)[:, :, 2].T).T
    nd /= np.linalg.norm(nd, axis=1, keepdims=True)
    assert np.einsum("ni,ni->n", R[:, :, 2], nd).min() > 0.999
    assert np.einsum("ni,ni->n", quat_to_matrix(fs.rest_orientation)[:, :, 2], fs.extra["input_normal"]).min() > 0.99
    # without detail normals the discs lie in the posed sheet's tangent plane
    flat = bind_to_sheet(
        sheet, pos, fs.extra["input_normal"], fs.local_scale, fs.opacity, fs.albedo, detail_normals=False
    )
    _, qf, _, _ = pose_sheet_splats(sheet, posed, n, flat)
    w = np.einsum("nk,nki->ni", flat.weights, n[flat.particles])
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    assert np.abs(np.einsum("ni,ni->n", quat_to_matrix(qf)[:, :, 2], w)).min() > 0.999
    # the disc covers the stretched skin patch (column norms bound the area; 1% for the curved projection)
    assert (s[:, 0] * s[:, 1] >= 0.002**2 * stretch**2 * 0.99).all()


def test_affine_on_a_flat_sheet_is_exact():
    g = np.stack(np.meshgrid(np.linspace(0, 0.1, 25), np.linspace(0, 0.1, 25)), -1).reshape(-1, 2)
    pts = np.c_[g, np.zeros(len(g))]
    tris = []
    for r in range(24):
        for c in range(24):
            i = r * 25 + c
            tris += [[i, i + 1, i + 26], [i, i + 26, i + 25]]
    tris = np.array(tris)
    sheet = seed_sheet(pts, tris, 0.005)
    rng = np.random.default_rng(1)
    pos = np.c_[0.02 + 0.06 * rng.random((300, 2)), np.zeros(300)]
    nrm = np.tile([0, 0, 1.0], (300, 1))
    fs = bind_to_sheet(sheet, pos, nrm, np.tile([0.002, 0.002, 0], (300, 1)), np.ones(300), np.ones((300, 3)) * 0.5)
    A = np.array([[1.5, 0.3, 0.0], [0.0, 1.2, 0.0], [0.0, 0.0, 1.0]])
    p, _, s, stretch = pose_sheet_splats(sheet, sheet.rest @ A.T, sheet.rest_normals, fs)
    assert np.abs(p - pos @ A.T).max() < 1e-9
    assert np.allclose(stretch, np.sqrt(np.linalg.det(A[:2, :2])))


def test_sheet_package_round_trip_and_validation(tmp_path):
    ch, sheet, fs, pos = _arm_with_sheet()
    ch.sheet, ch.splats = sheet, fs
    sheet.fat_depth = np.full(len(sheet), 0.006)
    pub = publish(ch, tmp_path, note="sheet")
    errors = [i for i in validate_path(pub.path) if i.severity == "error"]
    assert not errors, errors
    stage = Usd.Stage.Open(str(pub.path))
    root = stage.GetDefaultPrim()
    assert root.GetAttribute(f"{C.NS}:formatVersion").Get() == "0.2"
    assert stage.GetPrimAtPath(root.GetPath().AppendPath("Splats/Skin")).GetAttribute(C.BIND_MODE).Get() == "sheet"
    s, rest = read_splats(stage)
    assert isinstance(s, SheetSplats)
    assert np.array_equal(s.particles, fs.particles) and np.allclose(s.weights, fs.weights, atol=1e-6)
    p, _, _ = sheet_rest_world(read_character(stage).sheet, s)
    assert np.abs(p - pos).max() < 1e-5
    back = read_character(pub.path)
    assert len(back.sheet) == len(sheet) and np.array_equal(back.sheet.edges, sheet.edges)
    assert np.allclose(back.sheet.fat_depth, 0.006)


def test_validator_catches_bad_sheet_weights(tmp_path):
    ch, sheet, fs, _ = _arm_with_sheet(500)
    fs.weights[0] *= 2
    ch.sheet, ch.splats = sheet, fs
    pub = publish(ch, tmp_path)
    codes = {i.code for i in validate_path(pub.path) if i.severity == "error"}
    assert "splat_weights" in codes


def test_sheet_splats_need_the_sheet(tmp_path):
    ch, _, fs, _ = _arm_with_sheet(200)
    ch.splats = fs
    with pytest.raises(ValueError, match="skin sheet"):
        publish(ch, tmp_path)


def test_rest_pull_limits_slide_on_a_real_muscle_field():
    from splatchar.spike import ride_demo

    r = ride_demo(flex_deg=90, activation=1.0, n_splats=8000)
    assert r["biceps_radius_scale"] > 1.1  # the biceps really bulges
    for mode in ("rest_pull", "free_slide"):
        assert r[mode]["hole_fraction"] < 0.002
        assert r[mode]["depth_error_p99_mm"] < 0.5
    assert r["rest_pull"]["slide_p99_mm"] < r["free_slide"]["slide_p99_mm"]
    assert r["rest_pull"]["pass"]


class _Sphere:
    """A field whose outer surface is a sphere of radius 0.1 m."""

    def sdf(self, p):
        return np.linalg.norm(p, axis=1) - 0.1

    def gradient(self, p):
        return p / np.linalg.norm(p, axis=1, keepdims=True)

    def project(self, p):
        return 0.1 * self.gradient(p)


def test_seed_sheet_can_rest_on_the_field_surface():
    # an octahedron-ish mesh 6 mm outside the field, like the neck fit residual
    pts = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float) * 0.106
    tris = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    on_mesh = seed_sheet(pts, tris, 0.01)
    assert np.abs(_Sphere().sdf(on_mesh.rest)).max() > 0.02  # flat faces sit inside, corners outside
    on_field = seed_sheet(pts, tris, 0.01, field=_Sphere(), max_move=0.05)
    assert np.abs(_Sphere().sdf(on_field.rest)).max() < 1e-9
    assert np.allclose(on_field.rest_normals, _Sphere().gradient(on_field.rest))
    part = seed_sheet(pts, tris, 0.01, field=_Sphere(), max_move=0.01)  # beyond max_move: left on the mesh
    far = np.abs(_Sphere().sdf(on_mesh.rest)) >= 0.01
    assert far.any() and np.allclose(part.rest[far], on_mesh.rest[far])


def test_detail_density_adds_surfels_only_where_skin_curves():
    from splatchar.surfels import detail_density

    ch = stub_arm(rings=41, segments=24, splats=False)
    tris = triangles(ch.body)
    from splatchar.sheet import _vertex_normals

    vn = _vertex_normals(ch.body.points, tris)
    d = detail_density(ch.body.points, tris, vn, sigma0=0.0013)
    assert d.min() == 1.0 and d.max() <= 16.0
    # a much coarser surfel needs more help on the same curved arm
    assert detail_density(ch.body.points, tris, vn, sigma0=0.02).mean() > d.mean()
