"""Steam Audio bakes checked against physics: arrival times, 1/r, Eyring, occlusion, direction, reciprocity."""

import math

import numpy as np
import pytest

from orrunfx.audio.acoustics import estimate, metrics
from orrunfx.audio.acoustics.bake import Baker, BakeSettings, ambix_foa, band_impulse, convolve
from orrunfx.audio.acoustics.geometry import AcousticScene, Endpoint, SceneError

pytestmark = pytest.mark.steam
FS = 48000


def shoebox(material="concrete", src=(2, 2, 1.6), lis=(6, 4, 1.5), size=(8, 6, 3), ahead=(-1, 0, 0)):
    s = AcousticScene.box((0, 0, 0), size, material)
    s.sources.append(Endpoint("src", src))
    s.listeners.append(Endpoint("lis", lis, ahead))
    return s


def bake(scene, formats=("mono",), **kw):
    kw.setdefault("rays", 8192)
    with Baker(scene, BakeSettings(**kw)) as b:
        return b.bake(formats=formats)


def test_direct_sound_arrives_on_time_with_inverse_distance():
    s = shoebox()
    ir = bake(s, duration=1.0)[0]
    d = math.dist((2, 2, 1.6), (6, 4, 1.5))
    assert ir.direct["distance_m"] == pytest.approx(d)
    assert np.argmax(np.abs(ir.mono)) == round(d / estimate.SPEED_OF_SOUND * FS)
    assert ir.direct["distance_attenuation"] == pytest.approx(1 / d, rel=0.01)
    assert ir.direct["occlusion"] == pytest.approx(1.0)  # nothing in the way


def test_nothing_arrives_before_the_direct_sound():
    """Steam Audio's reflections come from ~10 ms energy bins; the baker cuts what leaks ahead of the
    direct path, so distant sources keep a clean onset."""
    s = shoebox("concrete", src=(2, 3, 1.5), lis=(38, 3, 1.5), size=(40, 6, 3))
    ir = bake(s, duration=1.0)[0]
    n = round(36 / 343 * FS)
    assert not ir.mono[: n - 130].any()  # the direct sound's band filter spans +-127 samples
    assert np.abs(ir.mono[n + 100:]).max() > 0  # reflections follow


@pytest.fixture
def flat_material():
    """Test materials with the same absorption in every band, so Steam Audio's band crossovers do not mix
    decays (with frequency-dependent materials the slowest band's tail bleeds into neighbouring octaves)."""
    from orrunfx.audio.acoustics import materials as M

    made = []

    def make(alpha, scattering=0.5):
        name = f"flat_{round(alpha * 100)}_{round(scattering * 100)}"
        M.LIBRARY[name] = M.AcousticMaterial(name, (alpha,) * 3, scattering, (0.0, 0.0, 0.0))
        made.append(name)
        return name

    yield make
    for n in made:
        M.LIBRARY.pop(n, None)


@pytest.mark.parametrize(("alpha", "scattering", "size"), [(0.1, 0.5, (8, 6, 3)), (0.2, 0.05, (8, 6, 3)),
                                                           (0.2, 1.0, (12, 9, 4)), (0.5, 0.5, (8, 6, 3))])
def test_reverb_time_agrees_with_eyring(flat_material, alpha, scattering, size):
    s = shoebox(flat_material(alpha, scattering), size=size, src=(2, 2, 1.6), lis=(size[0] - 2, size[1] - 2, 1.5))
    est = estimate.room(s, air=False)["eyring_s"][1]
    ir = bake(s, rays=16384, air_absorption=False)[0]
    t30 = metrics.decay(ir.mono, FS, 1000)["t30_s"]
    assert t30 == pytest.approx(est, rel=0.25), (t30, est)


def test_more_absorption_means_shorter_reverb():
    live = bake(shoebox("ceramic"), duration=4.0)[0]
    dead = bake(shoebox("carpet"), duration=4.0)[0]
    t_live = metrics.decay(live.mono, FS)["t30_s"]
    t_dead = metrics.decay(dead.mono, FS)["t30_s"]
    assert t_live > 3 * t_dead


def test_a_wall_in_the_way_occludes_and_glass_lets_more_through_than_concrete():
    def with_wall(mat):
        s = shoebox("plaster", src=(2, 3, 1.5), lis=(6, 3, 1.5))
        s.add_box((3.9, 0.5, 0.0), (4.1, 5.5, 2.9), mat)  # a partition between them
        return bake(s, duration=0.5)[0].direct

    open_ = bake(shoebox("plaster", src=(2, 3, 1.5), lis=(6, 3, 1.5)), duration=0.5)[0].direct
    conc, glass = with_wall("concrete"), with_wall("glass")
    assert open_["occlusion"] == pytest.approx(1.0) and conc["occlusion"] < 0.05
    assert glass["band_gains"][0] > conc["band_gains"][0]
    assert conc["band_gains"][1] < 0.02 * open_["band_gains"][1]


def test_reciprocity():
    a = shoebox()
    b = shoebox(src=(6, 4, 1.5), lis=(2, 2, 1.6))
    ra, rb = bake(a, duration=2.0, rays=16384)[0], bake(b, duration=2.0, rays=16384)[0]
    assert np.argmax(np.abs(ra.mono)) == np.argmax(np.abs(rb.mono))
    ta, tb = metrics.decay(ra.mono, FS)["t30_s"], metrics.decay(rb.mono, FS)["t30_s"]
    assert ta == pytest.approx(tb, rel=0.1)


def test_winding_does_not_matter():
    a = shoebox()
    b = shoebox()
    b.triangles = b.triangles[:, ::-1].copy()  # every normal flipped
    ta = metrics.decay(bake(a, duration=2.0)[0].mono, FS)["t30_s"]
    tb = metrics.decay(bake(b, duration=2.0)[0].mono, FS)["t30_s"]
    assert ta == pytest.approx(tb, rel=0.1)


def test_direction_left_and_right():
    # listener at the centre facing +Y; the source on its left (-X)
    s = shoebox("acoustic_foam", src=(1.5, 3, 1.5), lis=(4, 3, 1.5), ahead=(0, 1, 0))
    ir = bake(s, formats=("stereo", "binaural", "ambix"), duration=0.3)[0]
    n = np.argmax(np.abs(ir.mono))
    win = slice(n - 64, n + 300)
    for fmt in ("stereo", "binaural"):
        lr = (ir.decodes[fmt][:, win] ** 2).sum(1)
        assert lr[0] > 2 * lr[1], (fmt, lr)
    w, y, z, x = ir.decodes["ambix"][:, n]
    assert y > 0.9 * abs(w) and abs(x) < 0.1 * abs(w) and abs(z) < 0.1 * abs(w)  # ambiX +Y is left


def test_ambix_rotates_with_the_listener():
    amb = np.zeros((4, 10))
    amb[0, 0] = 1 / math.sqrt(4 * math.pi)
    amb[3, 0] = math.sqrt(3) / math.sqrt(4 * math.pi)  # Steam's front channel: a world +Y plane wave
    facing_y = ambix_foa(amb, Endpoint("l", (0, 0, 0), (0, 1, 0)))
    facing_x = ambix_foa(amb, Endpoint("l", (0, 0, 0), (1, 0, 0)))
    assert facing_y[:, 0] == pytest.approx([1, 0, 0, 1], abs=1e-9)  # straight ahead
    assert facing_x[:, 0] == pytest.approx([1, 1, 0, 0], abs=1e-9)  # world +Y is now on the left


def test_every_format_has_the_right_shape_and_no_nan():
    st = dict(duration=0.4)
    ir = bake(shoebox(), formats=("mono", "stereo", "binaural", "ambix"), **st)[0]
    n = int(0.4 * FS)
    assert ir.decodes["mono"].shape == (1, n) and ir.decodes["stereo"].shape == (2, n)
    assert ir.decodes["binaural"].shape == (2, n) and ir.decodes["ambix"].shape == (4, n)
    for v in ir.decodes.values():
        assert v.dtype == np.float32 and np.all(np.isfinite(v))


def test_higher_order_ambisonics():
    ir = bake(shoebox(), duration=0.3, order=3, formats=("mono", "stereo"))[0]
    assert ir.ambisonic.shape[0] == 16


def test_many_sources_and_listeners_in_one_bake():
    s = shoebox()
    for k in range(5):
        s.sources.append(Endpoint(f"s{k}", (1 + k, 1, 1.5)))
    s.listeners.append(Endpoint("l2", (7, 5, 1.5)))
    irs = bake(s, duration=0.3)
    assert len(irs) == 12 and {(i.source, i.listener) for i in irs} >= {("s4", "l2"), ("src", "lis")}
    with Baker(s, BakeSettings(duration=0.3, rays=1024)) as b:
        assert len(b.bake(sources=["s1"], listeners=["lis"])) == 1
        with pytest.raises(SceneError):
            b.bake(sources=["nobody"])
        with pytest.raises(SceneError, match="formats"):
            b.bake(formats=("surround",))


def test_source_and_listener_at_the_same_point_does_not_explode():
    s = shoebox(src=(4, 3, 1.5), lis=(4, 3, 1.5))
    ir = bake(s, duration=0.3)[0]
    assert np.all(np.isfinite(ir.mono)) and ir.direct["distance_m"] == 0


def test_listener_outside_a_closed_room_hears_only_through_the_walls():
    s = shoebox("concrete", lis=(20, 3, 1.5))
    inside = shoebox("concrete", lis=(7, 3, 1.5))
    out_e = (bake(s, duration=0.5)[0].mono ** 2).sum()
    in_e = (bake(inside, duration=0.5)[0].mono ** 2).sum()
    assert out_e < 0.01 * in_e


def test_settings_are_validated():
    s = shoebox()
    for bad in (dict(sample_rate=100), dict(order=5), dict(rays=1), dict(bounces=0), dict(duration=100.0),
                dict(frame_size=300)):
        with pytest.raises(SceneError):
            Baker(s, BakeSettings(**bad))
    with pytest.raises(SceneError, match="no geometry"):
        Baker(AcousticScene.empty(), BakeSettings(duration=0.2))
    empty = AcousticScene.box((0, 0, 0), (1, 1, 1))
    with Baker(empty, BakeSettings(duration=0.2)) as b, pytest.raises(SceneError, match="source"):
        b.bake()


def test_auto_duration_follows_the_room():
    with Baker(shoebox("ceramic"), BakeSettings(rays=1024)) as b:
        assert b.settings.duration > 2.0
    with Baker(shoebox("acoustic_foam"), BakeSettings(rays=1024)) as b:
        assert b.settings.duration == 0.5


def test_band_impulse_is_flat_when_gains_are_equal():
    h = band_impulse([0.5, 0.5, 0.5], 100.0, FS, 1000)
    assert h.sum() == pytest.approx(0.5, rel=1e-2) and np.argmax(h) == 100
    assert not band_impulse([1, 1, 1], 5000.0, FS, 1000).any()  # arrives after the IR ends
    lowpass = band_impulse([1, 0, 0], 300.0, FS, 1000)
    spec = np.abs(np.fft.rfft(lowpass, 8192))
    f = np.fft.rfftfreq(8192, 1 / FS)
    assert spec[f < 300].mean() > 0.9 and spec[f > 2000].mean() < 0.05


def test_convolve_shapes():
    y = convolve(np.ones(10), np.ones((2, 5)))
    assert y.shape == (2, 14) and y[0, 4] == 5
    with pytest.raises(ValueError):
        convolve(np.ones((3, 10)), np.ones((2, 5)))
