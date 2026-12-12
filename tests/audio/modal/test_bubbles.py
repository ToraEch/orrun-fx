# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase 3: bubble physics against textbook values, entrainment from the SPH fluid, rendering."""

import json

import numpy as np
import pytest
import warp as wp

from orrunfx.audio.modal import bubbles as B
from orrunfx.audio.modal import reference
from orrunfx.audio.modal.render import SoundSettings, simulate_and_render
from orrunfx.scene import presets

RATE = 48_000
DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])


def test_minnaert_frequency_matches_the_textbook():
    # the classic rule of thumb: f * r = 3.26 m/s for air in water at one atmosphere, larger bubbles
    for r in (1e-3, 3e-3, 1e-2):
        assert B.minnaert_hz(r) * r == pytest.approx(3.26, rel=0.02)
    # surface tension stiffens small bubbles: they ring above the rule
    assert B.minnaert_hz(1e-4) * 1e-4 > 3.3
    assert np.all(np.diff(B.minnaert_hz(np.geomspace(1e-4, 1e-2, 50))) < 0)


def test_decay_is_van_den_doel():
    assert B.bubble_decay(1e-3) == pytest.approx(0.13 / 1e-3 + 0.0072 * 1e-3**-1.5)
    assert B.bubble_decay(1e-4) > B.bubble_decay(1e-3) > B.bubble_decay(1e-2)  # small bubbles die fastest


def test_radius_distribution_follows_both_power_laws():
    r = B.sample_radii(400_000, np.random.default_rng(0))
    assert r.min() >= B.R_MIN and r.max() <= B.R_MAX

    def slope(lo, hi):
        edges = np.geomspace(lo, hi, 8)
        n, _ = np.histogram(r, edges)
        dens = n / np.diff(edges)
        mid = np.sqrt(edges[1:] * edges[:-1])
        return np.polyfit(np.log(mid), np.log(dens), 1)[0]

    assert slope(2e-4, 8e-4) == pytest.approx(-1.5, abs=0.15)
    assert slope(1.5e-3, 6e-3) == pytest.approx(-10 / 3, abs=0.3)
    assert len(B.sample_radii(0, np.random.default_rng(0))) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_one_bubble_rings_at_its_pitch_and_decays_and_rises(device):
    r = 2e-3
    b = B.Bubbles(np.array([0.01]), np.array([r]), np.zeros((1, 3)), np.array([0.01]))
    x = B.render_bubbles(b, RATE // 4, RATE, device=device, chirp=0.0)
    found = reference.partials(x, RATE, max_partials=1)
    assert found[0].hz == pytest.approx(B.minnaert_hz(r), rel=0.01)
    assert found[0].decay == pytest.approx(B.bubble_decay(r), rel=0.1)
    assert np.abs(x).max() == pytest.approx(0.03 * B.bubble_pressure_amplitude(r, 0.01), rel=0.05)
    assert not x[: int(0.01 * RATE)].any()
    # with the chirp on, the pitch late in the ring is higher than at the start
    y = B.render_bubbles(b, RATE // 4, RATE, device=device, chirp=0.5)
    zc = lambda s: np.nonzero(np.diff(np.signbit(s)))[0]  # noqa: E731
    z = zc(y[int(0.01 * RATE) :])
    early, late = np.diff(z[:20]).mean(), np.diff(z[-20:]).mean()
    assert late < early


def test_render_skips_what_cannot_be_heard_or_is_out_of_the_clip():
    b = B.Bubbles(np.array([0.0, 5.0]), np.array([1e-5, 1e-3]), np.zeros((2, 3)), np.array([0.01, 0.01]))
    assert not B.render_bubbles(b, 1000).any()  # 1e-5 m rings above Nyquist; the other starts after the clip
    assert not B.render_bubbles(B.Bubbles(), 1000).any()
    assert B.render_bubbles(B.Bubbles(), 0).shape == (0,)


def test_many_bubbles_stay_finite_and_add_up():
    rng = np.random.default_rng(1)
    n = 20_000
    b = B.Bubbles(rng.random(n), B.sample_radii(n, rng), np.zeros((n, 3)), np.full(n, 0.01))
    x = B.render_bubbles(b, RATE)
    assert np.all(np.isfinite(x)) and np.abs(x).max() > 0
    half = B.Bubbles(b.time[: n // 2], b.radius[: n // 2], b.position[: n // 2], b.excitation[: n // 2])
    rest = B.Bubbles(b.time[n // 2 :], b.radius[n // 2 :], b.position[n // 2 :], b.excitation[n // 2 :])
    assert np.allclose(B.render_bubbles(half, RATE) + B.render_bubbles(rest, RATE), x, atol=1e-4 * np.abs(x).max())


def test_entry_bubbles_scale_with_energy():
    rng = np.random.default_rng(0)
    slow = B.entry_bubbles(0.5, (0, 0, 0), 1.0, 1.0, 0.06, rng)
    fast = B.entry_bubbles(0.5, (0, 0, 0), 4.0, 1.0, 0.06, rng)
    assert len(fast) > 4 * len(slow) > 0
    assert slow.radius[0] == pytest.approx(0.02) and slow.time[0] > 0.5  # the cavity pinches off after entry
    assert len(B.entry_bubbles(0.5, (0, 0, 0), 0.0, 1.0, 0.1, rng)) == 0


def test_bubbles_round_trip():
    b = B.Bubbles(np.array([0.1, 0.2]), np.array([1e-3, 2e-3]), np.ones((2, 3)), np.array([0.01, 0.02]))
    c = B.Bubbles.from_dict(json.loads(json.dumps(b.to_dict())))
    assert all(np.array_equal(getattr(b, k), getattr(c, k)) for k in ("time", "radius", "position", "excitation"))


def test_still_water_is_silent():
    from orrunfx.core.simulation import Simulation

    s = presets.dam_break(spacing=0.06, device="cpu")
    s.fluids[0] = type(s.fluids[0])("water", (0, 0, 0), (1.6, 0.5, 0.2), spacing=0.06)  # a flat pool, nothing moving
    sim = Simulation(s)
    rec = B.BubbleRecorder(sim.solvers["fluid"])
    for f in range(6):
        sim.step(1)
        rec.record((f + 1) / 24, 1 / 24)
    assert len(rec.bubbles) == 0


@pytest.fixture(scope="module")
def dam(tmp_path_factory):
    out = tmp_path_factory.mktemp("dam")
    r = simulate_and_render(presets.dam_break(spacing=0.06, device="cpu"), 1.2, out, None, SoundSettings())
    return out, r


def test_dam_break_makes_water_sound_when_the_wave_hits(dam):
    out, r = dam
    assert r["bubbles"] > 100 and "water" in r["peak_pa"] and r["peak_pa"]["water"] > 0
    b = B.Bubbles.from_dict(json.loads((out / "bubbles.json").read_text()))
    # the column needs time to fall and run across the tank before it breaks against the far wall
    early = (b.time < 0.15).sum()
    assert early < 0.1 * len(b)
    assert r["brightness_hz"]["water"] > 300  # small bubbles: a hiss and patter, not a hum


def test_body_plunging_in_makes_a_splash_event_and_a_plop(tmp_path):
    from orrunfx.audio.events import EventList

    r = simulate_and_render(presets.heavy_splash(spacing=0.06, device="cpu"), 0.8, tmp_path, None,
                            SoundSettings(max_modes=16))  # fmt: skip
    assert r["splashes"] == 1
    ev = EventList.from_json(tmp_path / "events.json").of_kind("splash")[0]
    assert ev.a == "block" and ev.b == "water" and ev.normal_speed > 1.0 and 0.05 < ev.time < 0.4
    b = B.Bubbles.from_dict(json.loads((tmp_path / "bubbles.json").read_text()))
    assert b.radius.max() > 0.01  # the cavity
    r2 = simulate_and_render(presets.heavy_splash(spacing=0.06, device="cpu"), 0.8, tmp_path / "dry", None,
                             SoundSettings(max_modes=16, liquid=False))  # fmt: skip
    assert "water" not in r2["peak_pa"] and r2["bubbles"] == 0
