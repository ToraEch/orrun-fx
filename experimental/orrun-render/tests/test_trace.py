"""Analytic checks of the hybrid trace: splat alpha, shadows both ways, depth order (target 6)."""

import math

import numpy as np

from orrunrender.render import Renderer
from orrunrender.scene import Camera, Gaussians, Scene, quad, quat_from_axis_angle

FACE_CAMERA = quat_from_axis_angle((1, 0, 0), math.pi / 2)  # disc normal along -Y


def backdrop_scene(fov=2.0, res=8):
    s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=fov, width=res, height=res), max_bounces=0)
    back = s.add_material((0, 0, 0), emission=(1, 1, 1))
    s.add_mesh("back", *quad((-3, 1, -3), (6, 0, 0), (0, 0, 6)), back)
    return s


def test_surfel_lets_through_one_minus_alpha(device):
    s = backdrop_scene()
    s.add_gaussians(Gaussians([[0, 0, 0]], [[0.3, 0.3, 0]], [FACE_CAMERA], [0.7], [[0, 0, 0]]))
    img = Renderer(s, device=device).render(1024, chunk=256)
    assert abs(img.mean() - 0.3) < 0.02  # the pixel footprint is tiny against sigma, so alpha ~ opacity


def test_round_gaussian_peak_alpha(device):
    s = backdrop_scene()
    s.add_gaussians(Gaussians([[0, 0, 0]], [[0.3, 0.2, 0.4]], [[1, 0, 0, 0]], [0.6], [[0, 0, 0]]))
    img = Renderer(s, device=device).render(1024, chunk=256)
    assert abs(img.mean() - 0.4) < 0.02


def test_overlapping_coplanar_surfels_multiply(device):
    """Two discs in exactly the same plane each count (Cycles counts such overlaps once)."""
    s = backdrop_scene()
    s.add_gaussians(Gaussians([[0, 0, 0], [0.01, 0, 0]], [[0.3, 0.3, 0]] * 2, [FACE_CAMERA] * 2, [0.5, 0.5], [[0, 0, 0]] * 2))
    img = Renderer(s, device=device).render(1024, chunk=256)
    assert abs(img.mean() - 0.25) < 0.02


def test_cutoff_at_three_sigma(device):
    s = backdrop_scene()
    s.add_gaussians(Gaussians([[0.35, 0, 0]], [[0.1, 0.1, 0]], [FACE_CAMERA], [1.0], [[0, 0, 0]]))
    img = Renderer(s, device=device).render(64)
    assert img.min() == 1.0  # 3.5 sigma away: no effect at all


def floor_under_light(occluder=None, res=8):
    """Camera looks straight down at a white floor lit by a small light 2 m up; direct light only."""
    s = Scene(camera=Camera(position=(0, 0, 3), target=(0, 0, 0), up=(0, 1, 0), fov_deg=2, width=res, height=res),
              max_bounces=0)
    floor = s.add_material((1, 1, 1))
    light = s.add_material((0, 0, 0), emission=(5000, 5000, 5000))
    s.add_mesh("floor", *quad((-2, -2, 0), (4, 0, 0), (0, 4, 0)), floor)
    s.add_mesh("light", *quad((-0.02, -0.02, 2), (0, 0.04, 0), (0.04, 0, 0)), light)
    if occluder is not None:
        occluder(s)
    return s


def side_camera(s):
    """Look at the floor below the light from the side, from outside every occluder."""
    s.camera.position = (1.6, 0, 1.0)
    s.camera.target = (0, 0, 0)
    s.camera.up = (0, 0, 1)
    return s


def test_splat_shadows_mesh(device):
    """A splat halfway to a small light lets through 1 - opacity of its light (exact, no random choice)."""
    def splat(s):
        s.add_gaussians(Gaussians([[0, 0, 1]], [[0.3, 0.3, 0]], [[1, 0, 0, 0]], [0.6], [[0, 0, 0]]))

    lit = Renderer(side_camera(floor_under_light()), device=device).render(256, chunk=256).mean()
    shadow = Renderer(side_camera(floor_under_light(splat)), device=device).render(256, chunk=256).mean()
    assert lit > 0.05
    assert abs(shadow / lit - 0.4) < 0.02


def test_mesh_shadows_splat(device):
    """A surfel lying on the floor is dark when a mesh blocks the light, lit when not."""
    def scene(blocked):
        def occ(s):
            s.add_gaussians(Gaussians([[0, 0, 0.01]], [[0.3, 0.3, 0]], [[1, 0, 0, 0]], [1.0], [[0.5, 0.5, 0.5]]))
            if blocked:
                white = s.add_material((0.5, 0.5, 0.5))
                s.add_mesh("blocker", *quad((-0.2, -0.2, 1.5), (0.4, 0, 0), (0, 0.4, 0)), white)
        return side_camera(floor_under_light(occ))
    lit = Renderer(scene(False), device=device).render(256, chunk=256).mean()
    dark = Renderer(scene(True), device=device).render(256, chunk=256).mean()
    assert lit > 0.05
    assert dark < 1e-6


def test_depth_order_both_ways(device):
    """A red surfel in front of a blue mesh shows red; behind it, blue."""
    def scene(splat_y):
        s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=2, width=4, height=4),
                  environment=(1, 1, 1), max_bounces=0)
        blue = s.add_material((0, 0, 0), emission=(0, 0, 1))
        s.add_mesh("blue", *quad((-1, 0, -1), (2, 0, 0), (0, 0, 2)), blue)
        red_emitting_albedo = [[1, 0, 0]]  # lit by the white sky: shows red
        s.add_gaussians(Gaussians([[0, splat_y, 0]], [[0.3, 0.3, 0]], [FACE_CAMERA], [1.0], red_emitting_albedo))
        return s
    front = Renderer(scene(-0.5), device=device).render(64).mean(axis=(0, 1))
    behind = Renderer(scene(0.5), device=device).render(64).mean(axis=(0, 1))
    assert front[0] > 0.3 and front[2] < 0.05
    assert behind[2] > 0.95 and behind[0] < 1e-6
