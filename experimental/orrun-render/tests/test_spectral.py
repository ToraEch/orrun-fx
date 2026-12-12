"""Spectral mode (R2): uplift, colour spaces, energy, and agreement with Mitsuba 3 (target 7)."""

import numpy as np
import pytest

from orrunrender import spectral as sp
from orrunrender.bench import scenes as S
from orrunrender.exr import write_exr
from orrunrender.render import Renderer


def test_uplift_round_trips_rgb():
    rgb = np.random.default_rng(3).uniform(0.001, 0.999, size=(200, 3))
    lam, _, _ = sp.tables()
    back = sp.reflectance_to_srgb(sp.sigmoid_poly(sp.uplift(rgb), lam))
    assert np.abs(back - rgb).max() < 1e-5


def test_uplift_spectra_are_physical_and_smooth():
    lam, _, _ = sp.tables()
    spec = sp.sigmoid_poly(sp.uplift([[0.65, 0.05, 0.05], [0.02, 0.9, 0.95], [0.5, 0.5, 0.5]]), lam)
    assert spec.min() >= 0 and spec.max() <= 1
    assert np.allclose(spec[2], spec[2].mean(), atol=1e-3)  # grey stays flat
    assert np.abs(np.diff(spec, axis=1)).max() < 0.05  # no spikes from one nm to the next


def test_black_and_white_are_exact():
    c = sp.uplift([[0, 0, 0], [1, 1, 1]])
    lam, _, _ = sp.tables()
    s = sp.sigmoid_poly(c, lam)
    assert np.all(s[0] == 0) and np.all(s[1] == 1)


def test_white_light_is_white_in_both_spaces():
    lam, xyz, d65 = sp.tables()
    white = (d65 * sp.d65_norm()) @ xyz
    assert np.allclose(white @ sp.XYZ_TO_SRGB.T, 1, atol=2e-3)
    assert np.allclose(sp.xyz_to(white[None], "acescg"), 1, atol=2e-3)


def test_blackbody_normalised_to_luminance_and_warm():
    rgb = sp.blackbody_srgb(2856.0, 2.0)
    assert abs(rgb @ [0.2126, 0.7152, 0.0722] - 2.0) < 2e-3  # Rec.709 luma weights vs the tabulated ybar
    assert rgb[0] > rgb[1] > rgb[2]  # tungsten is orange


def test_spectral_furnace(device):
    img = Renderer(S.furnace("mesh", 1.0, 16, 16), device=device, spectral=True).render(1024, chunk=256)
    assert np.allclose(img.mean(axis=(0, 1)), 1.0, atol=0.01)


def test_spectral_matches_rgb_for_one_bounce_under_white_light(device):
    """Under D65 light, one diffuse bounce must give the patch colour back (uplift round trip)."""
    s = S.chart(48, 32, "d65", max_bounces=0)
    a = Renderer(s, device=device, spectral=True).render(1024, chunk=256)
    b = Renderer(s, device=device).render(1024, chunk=256)
    assert abs(a.mean() / b.mean() - 1) < 0.01


def test_exr_writer(tmp_path):
    img = np.random.default_rng(0).random((4, 6, 3)).astype(np.float32)
    path = tmp_path / "x.exr"
    write_exr(path, img, "acescg")
    data = path.read_bytes()
    assert data[:4] == bytes([0x76, 0x2F, 0x31, 0x01]) and b"chromaticities" in data
    bpy = pytest.importorskip("bpy")
    im = bpy.data.images.load(str(path))
    im.colorspace_settings.name = "Non-Color"
    px = np.array(im.pixels[:], dtype=np.float32).reshape(4, 6, 4)[::-1, :, :3]
    assert np.array_equal(px, img)


@pytest.mark.mitsuba
@pytest.mark.parametrize("light", ["d65", "a"])
def test_chart_matches_mitsuba(device, light):
    pytest.importorskip("mitsuba")
    from orrunrender.bench import mitsuba as MB
    from orrunrender.bench.run import chart_delta_e

    s = S.chart(72, 48, light)
    ref = MB.render(s, spp=1024, seed=1).image
    ours = Renderer(s, device=device, spectral=True).render(1024, chunk=256)
    de = chart_delta_e(ours, ref, s)
    assert de.mean() < 1.0, de
    if light == "a":  # an RGB renderer (like Cycles) gets tungsten light visibly wrong
        rgb = Renderer(s, device=device).render(256, chunk=256)
        assert chart_delta_e(rgb, ref, s).mean() > 2.0


@pytest.mark.mitsuba
def test_cornell_matches_mitsuba(device):
    pytest.importorskip("mitsuba")
    from orrunrender.bench import mitsuba as MB

    s = S.cornell(32, 32)
    ref = MB.render(s, spp=1024, seed=1).image
    ours = Renderer(s, device=device, spectral=True).render(1024, chunk=256)
    assert abs(ours.mean() / ref.mean() - 1) < 0.02
    blk = lambda x: x.reshape(4, 8, 4, 8, 3).mean(axis=(1, 3)).sum(-1)  # noqa: E731
    assert np.all(np.abs(blk(ours) / blk(ref) - 1) < 0.08)
