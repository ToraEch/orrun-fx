import numpy as np
import pytest

from orrunrender.scene import Camera, Gaussians, Scene, quad, quat_to_matrix
from orrunrender.bench import scenes as S


def test_quaternion_matrix_is_a_rotation():
    q = np.random.default_rng(0).normal(size=(20, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    m = quat_to_matrix(q)
    assert np.allclose(np.einsum("nij,nkj->nik", m, m), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(m), 1.0)


def test_gaussian_validation():
    with pytest.raises(ValueError):
        Gaussians([[0, 0, 0]], [[0.1, -0.1, 0.1]], [[1, 0, 0, 0]], [0.5], [[1, 1, 1]])
    with pytest.raises(ValueError):
        Gaussians([[0, 0, 0]], [[0.1, 0.1, 0.1]], [[1, 0, 0, 0]], [1.5], [[1, 1, 1]])
    with pytest.raises(ValueError):
        Gaussians([[0, 0, 0]], [[0.1, 0.1, 0.1]], [[0, 0, 0, 0]], [0.5], [[1, 1, 1]])
    g = Gaussians([[0, 0, 0]], [[0.1, 0.2, 0.0]], [[2, 0, 0, 0]], [0.5], [[1, 1, 1]])
    assert g.is_surfel[0] and np.allclose(g.rotations[0], [1, 0, 0, 0])


def test_bounds_cover_three_sigma():
    g = Gaussians([[1, 2, 3]], [[0.1, 0.2, 0.3]], [[1, 0, 0, 0]], [1.0], [[1, 1, 1]])
    lo, hi = g.bounds()
    assert np.allclose(hi - lo, 2 * 3 * np.array([0.1, 0.2, 0.3]), atol=1e-5)


def test_bad_mesh_is_refused():
    s = Scene()
    with pytest.raises(ValueError):
        s.add_mesh("bad", np.zeros((3, 3)), [[0, 1, 5]])
    with pytest.raises(ValueError):
        s.add_mesh("bad", *quad((0, 0, 0), (1, 0, 0), (0, 1, 0)), material=7)


def test_save_load_roundtrip(tmp_path):
    s = S.hybrid(16, 16)
    s.save(tmp_path / "scene.json")
    t = Scene.load(tmp_path / "scene.json")
    assert t.camera == s.camera
    assert len(t.meshes) == len(s.meshes) and t.materials == s.materials
    assert np.allclose(t.gaussians.positions, s.gaussians.positions)
    a, b = s.merged_triangles(), t.merged_triangles()
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
