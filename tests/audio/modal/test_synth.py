# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthesis against closed forms: pitch, decay, onset timing, linearity, contact time, radiation."""

import numpy as np
import pytest
import warp as wp

from orrunfx.audio.modal import materials, model, synth, tetmesh

DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
RATE = 48_000
STEEL = materials.acoustic("steel")


@pytest.fixture(scope="module")
def bar():
    # a 30 cm steel bar: lowest mode ~1.67 kHz
    return model.compute(tetmesh.box((0.15, 0.015, 0.015), cells=(20, 2, 2)), STEEL, max_modes=12)


def one_mode(m: model.ModalModel, k: int) -> model.ModalModel:
    return model.ModalModel(m.material, m.frequencies[k : k + 1], m.damping[k : k + 1], m.shapes[:, k : k + 1],
                            m.surface_points, m.surface_normals, m.mass, m.centroid, m.size)  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
def test_single_mode_matches_damped_sine_exactly(bar, device):
    m = one_mode(bar, 0)
    t0 = 0.01 + 0.3 / RATE  # between samples
    out = synth.ring(m, [synth.Hit(t0, np.array([0.7]))], 4800, RATE, 1.0, device)
    t = np.arange(4800) / RATE
    w, xi = m.omega[0], m.damping[0]
    wd = w * np.sqrt(1 - xi**2)
    dt = np.clip(t - t0, 0, None)
    expect = np.where(t >= t0, 0.7 * np.exp(-xi * w * dt) * np.sin(wd * dt) / wd, 0.0)
    expect *= synth.radiation_weights(m, 1.0)[0]
    assert np.abs(out - expect).max() <= 1e-5 * np.abs(expect).max()
    assert np.all(out[: int(t0 * RATE)] == 0)


def test_pitch_and_decay_read_back_from_the_signal(bar):
    m = one_mode(bar, 0)
    n = RATE
    out = synth.ring(m, [synth.Hit(0.0, np.array([1.0]))], n, RATE)
    spec = np.abs(np.fft.rfft(out * np.hanning(n)))
    f_peak = np.argmax(spec) * RATE / n
    assert f_peak == pytest.approx(m.frequencies[0], abs=2.0)
    env = np.abs(out)
    a, b = env[: RATE // 10].max(), env[RATE // 10 : RATE // 5].max()
    decay = np.log(a / b) / 0.1
    assert decay == pytest.approx(m.damping[0] * m.omega[0], rel=0.1)


@pytest.mark.parametrize("device", DEVICES)
def test_linear_and_superposed(bar, device):
    amp = synth.excitation(bar, bar.surface_points[0], (0, 0, 1), 0.01)
    h1 = synth.Hit(0.001, amp)
    h2 = synth.Hit(0.0173, amp * -0.4)
    a = synth.ring(bar, [h1], 2400, RATE, device=device)
    b = synth.ring(bar, [h2], 2400, RATE, device=device)
    both = synth.ring(bar, [h2, h1], 2400, RATE, device=device)  # unsorted on purpose
    double = synth.ring(bar, [synth.Hit(0.001, 2 * amp)], 2400, RATE, device=device)
    scale = np.abs(both).max()
    assert np.abs(both - (a + b)).max() <= 1e-5 * scale
    assert np.abs(double - 2 * a).max() <= 1e-5 * scale


def test_devices_agree(bar):
    if len(DEVICES) < 2:
        pytest.skip("needs a CUDA device")
    hits = [synth.Hit(0.002 * i, synth.excitation(bar, bar.surface_points[i], (0, 0, 1), 0.01)) for i in range(20)]
    a = synth.ring(bar, hits, 9600, RATE, device="cpu")
    b = synth.ring(bar, hits, 9600, RATE, device="cuda:0")
    assert np.abs(a - b).max() <= 1e-4 * np.abs(a).max()


def test_hits_outside_the_clip_and_empty_input_are_silent(bar):
    amp = synth.excitation(bar, bar.surface_points[0], (0, 0, 1), 1.0)
    assert not synth.ring(bar, [], 100).any()
    assert not synth.ring(bar, [synth.Hit(10.0, amp)], 100).any()
    assert not synth.ring(bar, [synth.Hit(-1.0, amp)], 100).any()
    assert synth.ring(bar, [synth.Hit(0.0, amp)], 0).shape == (0,)


def test_excitation_follows_the_mode_shape_and_ignores_direction_length(bar):
    p = bar.surface_points[5]
    a = synth.excitation(bar, p, (0, 0, 2.0), 0.5)
    b = synth.excitation(bar, p, (0, 0, 1.0), 0.5)
    assert np.allclose(a, b)
    v = bar.nearest_surface(p)[0]
    assert np.allclose(a, bar.shapes[v] @ np.array([0, 0, 0.5]))
    # a hit on the top face sets the bar ringing
    assert np.abs(synth.excitation(bar, (0, 0, 0.015), (0, 0, 1), 1.0)).max() > 0


def test_pulse_spectrum_and_contact_time():
    w = np.linspace(0, 1e5, 1000)
    h = synth.pulse_spectrum(w, 1e-4)
    assert h[0] == pytest.approx(1.0) and np.all(h <= 1.0 + 1e-12) and np.all(np.isfinite(h))
    assert synth.pulse_spectrum(np.array([np.pi / 1e-4]), 1e-4)[0] == pytest.approx(np.pi / 4)
    wood, steel = materials.acoustic("wood"), materials.acoustic("steel")
    t_slow = synth.hertz_contact_time(1.0, 0.5, steel, steel)
    t_fast = synth.hertz_contact_time(1.0, 5.0, steel, steel)
    assert t_fast / t_slow == pytest.approx(10 ** -0.2, rel=1e-6)  # tau ~ v^(-1/5)
    assert synth.hertz_contact_time(1.0, 1.0, wood, wood) > synth.hertz_contact_time(1.0, 1.0, steel, steel)
    assert synth.hertz_contact_time(1e6, 1e-9, steel) == pytest.approx(0.01)  # clamped
    assert synth.hertz_contact_time(1e-9, 1e3, steel) == pytest.approx(1 / 48_000)


def test_soft_hits_are_duller(bar):
    p = bar.surface_points[3]
    sharp = np.abs(synth.excitation(bar, p, (0, 0, 1), 1.0, tau=1e-5))
    dull = np.abs(synth.excitation(bar, p, (0, 0, 1), 1.0, tau=5e-4))
    hi = bar.frequencies > 5000
    assert (dull[hi] / np.maximum(sharp[hi], 1e-30)).max() < 0.5


def test_radiation_weights_and_level(bar):
    w = synth.radiation_weights(bar)
    assert np.all(np.isfinite(w)) and np.all(w >= 0)
    assert np.allclose(synth.radiation_weights(bar, 2.0), w / 2)
    # a 1 N*s hit on a 2 kg steel bar heard at 1 m: loud but physical (well under 1 kPa)
    out = synth.ring(bar, [synth.Hit(0.0, synth.excitation(bar, bar.surface_points[0], (0, 0, 1), 1.0))], 4800)
    assert 0.01 < np.abs(out).max() < 1000


def test_ring_time(bar):
    t = synth.ring_time(bar)
    sig = (bar.damping * bar.omega).min()
    assert t == pytest.approx(np.log(1000) / sig)


def test_extreme_many_hits_and_huge_impulses_stay_finite(bar):
    rng = np.random.default_rng(3)
    hits = [synth.Hit(float(t), synth.excitation(bar, bar.surface_points[rng.integers(len(bar.surface_points))],
                                                 rng.standard_normal(3), float(10 ** rng.uniform(-6, 4))))
            for t in rng.uniform(0, 1.0, 5000)]  # fmt: skip
    out = synth.ring(bar, hits, RATE)
    assert np.all(np.isfinite(out)) and np.abs(out).max() > 0
