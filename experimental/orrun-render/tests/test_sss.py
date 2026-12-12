"""R3: random-walk subsurface scattering on meshes and through closed shells of splat surfels."""

import numpy as np
import pytest

from orrunrender import Camera, Renderer, Scene
from orrunrender.bench.scenes import ellipsoid_surfels, sphere_surfels
from orrunrender.scene import uv_sphere

ALBEDO = (0.8, 0.45, 0.2)
RADIUS = (0.3, 0.12, 0.06)


def sky_scene(res=24, env=1.0) -> Scene:
    return Scene(camera=Camera(position=(0, -4, 0), target=(0, 0, 0), fov_deg=30, width=res, height=res),
                 environment=(env, env, env), max_bounces=16)


def mesh_sphere(scene, albedo=ALBEDO, radius=RADIUS, weight=1.0, rough=1.0, rings=32):
    m = scene.add_material(albedo=albedo, subsurface=weight, subsurface_radius=radius, subsurface_roughness=rough)
    scene.add_mesh("s", *uv_sphere((0, 0, 0), 0.7, rings, 2 * rings), m)
    return scene


def centre(img):
    h, w = img.shape[:2]
    return img[h * 3 // 8:h * 5 // 8, w * 3 // 8:w * 5 // 8].reshape(-1, 3).mean(0)


def test_subsurface_furnace(device):
    """White subsurface material in a white sky, smooth entry: every walk comes back out, so the sphere
    vanishes into the sky. (Like Cycles, a walk gives up after 256 steps, which costs the short-path
    blue channel about 1% here.)"""
    s = mesh_sphere(sky_scene(16), albedo=(1, 1, 1), radius=(0.5, 0.2, 0.05), rough=0.0)
    img = Renderer(s, device=device).render(1024)
    assert np.allclose(centre(img), 1.0, atol=0.02)


def test_thick_subsurface_looks_like_its_colour(device):
    """With a mean free path far below the object's size, Cycles' van de Hulst mapping makes a subsurface
    sphere in a white sky look about its colour (it is built to)."""
    s = mesh_sphere(sky_scene(), radius=(0.01, 0.01, 0.01))
    c = centre(Renderer(s, device=device).render(256))
    assert np.allclose(c, ALBEDO, rtol=0.1, atol=0.02), c


def test_weight_mixes_linearly(device):
    """subsurface = 0.5 is the mean of the Lambertian and the full subsurface image."""
    imgs = [Renderer(mesh_sphere(sky_scene(16), weight=w), device=device).render(512, seed=3) for w in (0.0, 0.5, 1.0)]
    assert np.allclose(centre(imgs[1]), 0.5 * (centre(imgs[0]) + centre(imgs[2])), rtol=0.03)


def test_spectral_matches_rgb_for_flat_spectra(device):
    """Grey colour and equal radii have flat spectra, so the spectral walk must agree with the RGB walk."""
    s = mesh_sphere(sky_scene(16), albedo=(0.5, 0.5, 0.5), radius=(0.1, 0.1, 0.1))
    a = centre(Renderer(s, device=device).render(512))
    b = centre(Renderer(s, device=device, spectral=True).render(512))
    assert np.allclose(a, b, rtol=0.02), (a, b)


def test_surfel_shell_matches_mesh(device):
    """The splat skin: a closed shell of overlapping surfels must scatter like the mesh it stands for
    (the R3 gate is measured on the B4 bench; this is the quick check)."""
    ref = centre(Renderer(mesh_sphere(sky_scene(), rings=48), device=device).render(512))
    s = sky_scene()
    g = sphere_surfels((0, 0, 0), 0.7, 4000, ALBEDO)
    g.subsurface[:] = 1.0
    g.subsurface_radius[:] = RADIUS
    s.add_gaussians(g)
    ours = centre(Renderer(s, device=device).render(512))
    assert np.allclose(ours, ref, rtol=0.05), (ours, ref)


def test_shell_surfels_are_one_sided(device):
    """Seen from inside, a skin shell is invisible (its surfels face out), so a camera at the centre
    sees the sky; a two-sided (non-subsurface) shell blocks it."""
    def inside(sss):
        s = Scene(camera=Camera(position=(0, 0, 0), target=(0, 1, 0), fov_deg=40, width=8, height=8),
                  environment=(1, 1, 1), max_bounces=2)
        g = sphere_surfels((0, 0, 0), 0.7, 2000, (0.5, 0.5, 0.5))
        g.subsurface[:] = sss
        s.add_gaussians(g)
        return Renderer(s, device=device).render(16).mean()

    assert inside(1.0) == pytest.approx(1.0, abs=1e-3)
    assert inside(0.0) < 0.9


def test_thin_part_lets_light_through(device):
    """A thin subsurface slab lit only from behind glows on the front; a Lambertian one stays dark."""
    def front(weight):
        s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=20, width=12, height=12),
                  max_bounces=4)
        m = s.add_material(ALBEDO, subsurface=weight, subsurface_radius=RADIUS)
        v, t = uv_sphere((0, 0, 0), 1.0, 24, 48)
        s.add_mesh("slab", v * [0.5, 0.04, 0.5], t, m)
        light = s.add_material((0, 0, 0), emission=(10, 10, 10))
        from orrunrender.scene import quad
        s.add_mesh("light", *quad((-0.3, 0.3, -0.3), (0.6, 0, 0), (0, 0, 0.6)), light)
        return centre(Renderer(s, device=device).render(256)).mean()

    assert front(0.0) < 1e-6  # nothing reaches the front of an opaque slab
    assert front(1.0) > 0.05


def test_ellipsoid_shell_is_closed(device):
    """The B4 ear: a thin ellipsoid of surfels has no holes (an opaque two-sided shell blocks a camera
    looking straight through it)."""
    s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=8, width=12, height=12),
              environment=(1, 1, 1), max_bounces=0)
    s.add_gaussians(ellipsoid_surfels((0, 0, 0), (0.3, 0.05, 0.34), 6000, (0.0, 0.0, 0.0)))
    assert Renderer(s, device=device).render(64).max() < 0.02


def test_scene_round_trip_keeps_subsurface(tmp_path):
    s = mesh_sphere(sky_scene(8), weight=0.7, rough=0.3)
    g = sphere_surfels((0, 0, 0), 0.5, 50, ALBEDO)
    g.subsurface[:] = 0.5
    g.subsurface_radius[:] = RADIUS
    g.subsurface_ior = 1.33
    s.add_gaussians(g)
    s.save(tmp_path / "scene")
    t = Scene.load(tmp_path / "scene")
    m = t.materials[-1]
    assert (m.subsurface, m.subsurface_roughness, m.subsurface_radius) == (0.7, 0.3, RADIUS)
    assert np.allclose(t.gaussians.subsurface, 0.5) and np.allclose(t.gaussians.subsurface_radius, RADIUS)
    assert t.gaussians.subsurface_ior == pytest.approx(1.33)


def test_bad_subsurface_values_are_refused():
    s = Scene()
    with pytest.raises(ValueError):
        s.add_material(subsurface=1.5)
    with pytest.raises(ValueError):
        s.add_material(subsurface=1.0, subsurface_radius=(0.0, 0.1, 0.1))
