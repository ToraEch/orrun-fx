# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from splatchar.appearance import lighting as LT
from splatchar.appearance.camera import Camera, look_at
from splatchar.appearance.color import ACESCG_TO_REC709, REC709_TO_ACESCG, acescg_to_srgb, to_acescg
from splatchar.appearance.raster import rasterize_mesh, rasterize_surfels
from splatchar.appearance.shading import shade, shading_terms

rng = np.random.default_rng(0)


def unit(n):
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def test_flat_light_irradiance_is_pi_everywhere():
    lt = LT.flat(1.0)
    E = lt.irradiance(unit(50))
    assert np.allclose(E, np.pi, rtol=2e-3)


def test_sun_irradiance_and_rotation():
    lt = LT.Lighting(np.zeros((9, 3)), [LT.Sun([1, 0, 0], [2, 2, 2])])
    assert np.allclose(lt.irradiance(np.array([[1.0, 0, 0], [-1.0, 0, 0]])), [[2, 2, 2], [0, 0, 0]])
    r = lt.rotated_z(90)
    assert np.allclose(r.suns[0].direction, [0, 1, 0], atol=1e-9)


def test_sh_projection_of_a_sky_gradient():
    lt = LT.overcast()
    up, down = lt.irradiance(np.array([[0, 0, 1.0], [0, 0, -1.0]]))
    assert up.mean() > 3 * down.mean()


def test_hdr_roundtrip_and_sun_extraction(tmp_path):
    h, w = 64, 128
    d, _ = LT.equirect_directions(h, w)
    env = np.full((h, w, 3), 0.2)
    sun_dir = np.array([0.5, -0.5, 0.7071])
    env[(d @ sun_dir) > 0.9995] = 5000.0
    path = tmp_path / "sky.hdr"
    LT.write_hdr(path, env)
    back = LT.read_hdr(path)
    assert np.allclose(back, env, rtol=0.02)
    lt = LT.from_hdr(path)
    assert len(lt.suns) == 1
    assert lt.suns[0].direction @ sun_dir > 0.99
    # the background is left as soft SH light
    assert lt.irradiance(np.array([[0, 0, -1.0]]), include_suns=False).mean() == pytest.approx(0.2 * np.pi, rel=0.1)


def test_colour_matrices_and_white():
    assert np.allclose(REC709_TO_ACESCG @ ACESCG_TO_REC709, np.eye(3))
    assert np.allclose(REC709_TO_ACESCG.sum(1), 1, atol=1e-6)  # white stays white
    assert np.allclose(acescg_to_srgb(to_acescg(np.array([0.5, 0.2, 0.8]), "srgb")), [0.5, 0.2, 0.8], atol=1e-6)


def test_shading_is_linear_in_albedo_and_flat_light_returns_albedo():
    n = unit(40)
    v = n.copy()
    a = rng.uniform(0, 1, (40, 3))
    D, S = shading_terms(n, v, 0.4, 0.5, LT.studio())
    assert np.allclose(shade(a, n, v, 0.4, 0.5, LT.studio()), a * D + S)
    D, S = shading_terms(n, v, 0.4, 0.0, LT.flat())
    assert np.allclose(D, 1.0, rtol=2e-3)
    assert (S < 0.05).all()


def test_surfel_raster_alpha_and_depth_order():
    cam = look_at([0, -2, 0], [0, 0, 0], 64, 64, 30)
    R = np.eye(3)[None].repeat(2, 0)
    R[:, :, 2] = [0, -1, 0]  # face the camera
    R[:, :, 1] = [0, 0, 1]
    means = np.array([[0, 0, 0.0], [0, 0.5, 0.0]])  # first is nearer
    r = rasterize_surfels(cam, means, R, np.array([[0.2, 0.2, 0], [0.4, 0.4, 0]]), np.array([0.99, 0.99]))
    img = r.image(np.array([[1.0, 0, 0], [0, 1.0, 0]]))
    c = img[32, 32]
    assert c[0] > 0.95 and c[1] < 0.05
    assert r.alpha().max() <= 1.0 + 1e-9
    # W and W^T are adjoint
    x, y = rng.normal(size=2), rng.normal(size=64 * 64)
    assert r.apply(x) @ y == pytest.approx(x @ r.apply_t(y))


def test_mesh_raster_depth_and_normals():
    cam = Camera(np.array([[50, 0, 32], [0, 50, 32], [0, 0, 1.0]]), np.eye(4), 64, 64)
    cam.world_to_camera[2, 3] = 0  # camera at origin looking down +z
    pts = np.array([[-1, -1, 2.0], [1, -1, 2.0], [0, 1, 2.0]])
    m = rasterize_mesh(cam, pts, np.array([[0, 2, 1]]))
    assert m.mask.sum() > 300
    assert np.allclose(m.depth[m.mask], 2.0)
    assert np.allclose(m.normal[m.mask], [0, 0, -1])  # winding faces the camera
