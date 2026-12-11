# SPDX-License-Identifier: GPL-3.0-or-later
"""The measuring tools recover what we put in: pitches, decays and a material's damping."""

import numpy as np
import pytest

from orrunfx.audio.modal import materials, model, reference, synth, tetmesh

RATE = 48_000


def tone(parts, seconds=1.0, lead=0.05, noise=0.0, seed=0):
    t = np.arange(int(seconds * RATE)) / RATE
    x = sum(a * np.exp(-d * t) * np.sin(2 * np.pi * f * t) for f, d, a in parts)
    x = np.concatenate([np.zeros(int(lead * RATE)), x])
    return x + noise * np.random.default_rng(seed).standard_normal(len(x))


def test_partials_recover_pitch_and_decay():
    parts = [(440.0, 8.0, 1.0), (1230.0, 20.0, 0.6), (3105.0, 60.0, 2.0)]
    found = reference.partials(tone(parts, noise=1e-4), RATE)
    assert len(found) == 3
    for p, (f, d, _) in zip(found, parts):
        assert p.hz == pytest.approx(f, abs=1.5)
        assert p.decay == pytest.approx(d, rel=0.1)
    assert max(p.level_db for p in found) == pytest.approx(0.0, abs=0.5)


def test_silence_and_short_input_give_nothing():
    assert reference.partials(np.zeros(1000), RATE) == []
    assert reference.partials(np.ones(10), RATE) == []
    assert reference.describe(np.zeros(100), RATE)["partials"] == []


@pytest.mark.parametrize("name", ["steel", "wood", "glass", "plastic"])
def test_fit_damping_recovers_a_material(name):
    mat = materials.acoustic(name)
    hz = np.geomspace(100, 12_000, 30)
    w = 2 * np.pi * hz
    decay = mat.damping_ratio(w) * w
    alpha, beta, eta = reference.fit_damping(zip(hz, decay))
    fitted = materials.acoustic(name, alpha=alpha, beta=beta, eta=eta)
    assert np.allclose(fitted.damping_ratio(w) * w, decay, rtol=1e-3)


def test_fit_damping_from_our_own_sound_closes_the_loop():
    """Render a struck wooden bar, measure it like a recording, and get wood's damping back."""
    wood = materials.acoustic("wood")
    m = model.compute(tetmesh.box((0.2, 0.02, 0.01), cells=(16, 2, 1)), wood, max_modes=10, max_hz=8000)
    lists = []
    for v in (0, 7, 19, 31):
        amp = synth.excitation(m, m.surface_points[v], (0, 0, 1), 0.05)
        lists.append(reference.partials(synth.ring(m, [synth.Hit(0.01, amp)], RATE // 2), RATE))
    pairs = reference.robust_pairs(lists)
    assert len(pairs) >= 6
    alpha, beta, eta = reference.fit_damping(pairs)
    fitted = materials.acoustic("wood", alpha=alpha, beta=beta, eta=eta)
    w = 2 * np.pi * pairs[:, 0]
    assert np.allclose(fitted.damping_ratio(w), wood.damping_ratio(w), rtol=0.2)


def test_fit_needs_data_and_ignores_outliers():
    with pytest.raises(ValueError):
        reference.fit_damping([(100.0, 1.0)])
    P = reference.Partial
    lists = [[P(1000.0, 10.0, 0.0), P(1010.0, 11.0, -3.0), P(990.0, 9.0, -5.0), P(1005.0, 900.0, -2.0), P(2000.0, 5.0, -60.0)]]
    pairs = reference.robust_pairs(lists)
    assert len(pairs) == 3 and pairs[:, 1].max() < 20
    assert reference.robust_pairs([[]]).shape == (0, 2)


def test_describe_tells_a_knock_from_a_ring():
    knock = reference.describe(tone([(300.0, 120.0, 1.0), (700.0, 200.0, 0.5)]), RATE)
    ring = reference.describe(tone([(2000.0, 4.0, 1.0), (5200.0, 6.0, 0.7)]), RATE)
    assert knock["centroid_hz"] < 1000 < ring["centroid_hz"]
    assert knock["t60"] < 0.15 < ring["t60"]
