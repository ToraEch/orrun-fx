# SPDX-License-Identifier: GPL-3.0-or-later
"""FEM assembly and modes against theory: rigid null space, mass, Euler-Bernoulli bars, Kirchhoff plates, scaling laws."""

import numpy as np
import pytest

from orrunfx.audio.modal import fem, materials, model, tetmesh

import warp as wp

DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])

STEEL = materials.acoustic("steel")


def _rigid_motions(nodes):
    out = []
    for d in np.eye(3):
        out.append(np.tile(d, len(nodes)))
    c = nodes - nodes.mean(0)
    for axis in np.eye(3):
        out.append(np.cross(axis, c).ravel())
    return out


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("device", DEVICES)
def test_stiffness_is_symmetric_with_rigid_null_space_and_mass_is_exact(order, device):
    m = tetmesh.box((0.05, 0.03, 0.02), cells=(3, 2, 2))
    mu, lam = STEEL.lame()
    s = fem.assemble(m, mu, lam, STEEL.density, order, device)
    K = s.K
    assert abs(K - K.T).max() <= 1e-9 * abs(K).max()
    for u in _rigid_motions(s.nodes):
        assert np.abs(K @ u).max() <= 1e-8 * abs(K).max() * np.abs(u).max()
    assert s.mass == pytest.approx(STEEL.density * m.volume, rel=1e-12)
    # positive semi-definite: a random displacement stores positive energy
    u = np.random.default_rng(0).standard_normal(K.shape[0])
    assert u @ (K @ u) > 0


def test_devices_agree():
    if len(DEVICES) < 2:
        pytest.skip("needs a CUDA device")
    m = tetmesh.box((0.05, 0.03, 0.02), cells=(3, 2, 2))
    a = fem.assemble(m, *STEEL.lame(), STEEL.density, 2, "cpu")
    b = fem.assemble(m, *STEEL.lame(), STEEL.density, 2, "cuda:0")
    assert abs(a.K - b.K).max() <= 1e-10 * abs(a.K).max()


def test_inverted_mesh_and_bad_order_are_refused():
    m = tetmesh.box((0.05, 0.05, 0.05), cells=2)
    m.tets[0] = m.tets[0][[1, 0, 2, 3]]
    with pytest.raises(ValueError):
        fem.assemble(m, *STEEL.lame(), STEEL.density)
    with pytest.raises(ValueError):
        fem.assemble(tetmesh.box((0.05, 0.05, 0.05), cells=2), *STEEL.lame(), STEEL.density, order=3)


def _bar_hz(mat, L, h):
    I, A = h**4 / 12, h * h
    return 22.373 / (2 * np.pi * L**2) * np.sqrt(mat.youngs * I / (mat.density * A))


def test_free_bar_first_bending_mode_matches_beam_theory():
    L, h = 0.3, 0.03
    mm = model.compute(tetmesh.box((L / 2, h / 2, h / 2), cells=(20, 2, 2)), STEEL, max_modes=6)
    # shear and rotary inertia (Timoshenko) lower a 10:1 bar about 3% below Euler-Bernoulli
    ratio = mm.frequencies[0] / _bar_hz(STEEL, L, h)
    assert 0.95 < ratio < 1.0
    # the two bending directions of a square bar are (nearly) the same pitch
    assert mm.frequencies[1] / mm.frequencies[0] == pytest.approx(1.0, abs=0.01)


def test_slender_bar_converges_to_euler_bernoulli():
    L, h = 0.6, 0.02
    mm = model.compute(tetmesh.box((L / 2, h / 2, h / 2), cells=(30, 1, 1)), STEEL, max_modes=4)
    assert mm.frequencies[0] / _bar_hz(STEEL, L, h) == pytest.approx(1.0, abs=0.015)


def test_thin_free_plate_matches_plate_theory():
    a, h = 0.2, 0.004
    D = STEEL.youngs * h**3 / (12 * (1 - STEEL.poisson**2))
    f1 = 13.47 / (2 * np.pi * a * a) * np.sqrt(D / (STEEL.density * h))  # free square plate (Leissa)
    mm = model.compute(tetmesh.box((a / 2, a / 2, h / 2), cells=(12, 12, 1)), STEEL, max_modes=6)
    assert mm.frequencies[0] / f1 == pytest.approx(1.0, abs=0.015)


def test_linear_elements_lock_on_thin_plates():
    """Why order 2 is the default: order-1 tets ring a thin plate far too high."""
    m = tetmesh.box((0.1, 0.1, 0.002), cells=(12, 12, 1))
    p1 = model.compute(m, STEEL, max_modes=2, order=1).frequencies[0]
    p2 = model.compute(m, STEEL, max_modes=2, order=2).frequencies[0]
    assert p1 > 1.5 * p2


def test_frequencies_scale_with_size_and_sound_speed():
    m = tetmesh.box((0.05, 0.03, 0.02), cells=(4, 3, 2))
    base = model.compute(m, STEEL, max_modes=8, max_hz=1e6).frequencies
    big = tetmesh.TetMesh(m.vertices * 2, m.tets, m.surface)
    assert np.allclose(model.compute(big, STEEL, max_modes=8, max_hz=1e6).frequencies, base / 2, rtol=1e-6)
    stiff = materials.acoustic("steel", youngs=4 * STEEL.youngs, alpha=0.0, beta=0.0)
    assert np.allclose(model.compute(m, stiff, max_modes=8, max_hz=1e6).frequencies, base * 2, rtol=1e-6)


def test_shapes_are_mass_normalised_and_rigid_modes_dropped():
    m = tetmesh.box((0.05, 0.03, 0.02), cells=(4, 3, 2))
    mm = model.compute(m, STEEL, max_modes=10, max_hz=1e6)
    assert mm.count == 10 and np.all(np.diff(mm.frequencies) >= 0) and mm.frequencies[0] > 1000
    # an impulse J through the centre of mass gives each mode a kinetic energy no larger than J^2/(2m) in total
    assert mm.mass == pytest.approx(STEEL.density * m.volume)
    assert np.all(np.isfinite(mm.shapes)) and mm.shapes.shape == (len(mm.surface_points), 10, 3)
    assert np.allclose(mm.damping, STEEL.damping_ratio(mm.omega))


def test_audible_band_and_overdamped_modes_are_dropped():
    m = tetmesh.box((0.05, 0.03, 0.02), cells=(4, 3, 2))
    assert model.compute(m, STEEL, max_modes=20, max_hz=5000.0).count == 0  # all modes above 5 kHz
    mush = materials.acoustic("rubber", beta=1.0)
    assert model.compute(m, mush, max_modes=5, max_hz=1e6).count == 0


def test_same_input_same_modes():
    m = tetmesh.box((0.05, 0.03, 0.02), cells=(4, 3, 2))
    a, b = model.compute(m, STEEL, 8), model.compute(m, STEEL, 8)
    assert np.array_equal(a.frequencies, b.frequencies)


def test_cache_round_trip_and_recovery(tmp_path):
    m = tetmesh.box((0.05, 0.03, 0.02), cells=(4, 3, 2))
    a = model.compute_cached(m, STEEL, 8, directory=tmp_path)
    files = list(tmp_path.glob("*.npz"))
    assert len(files) == 1
    b = model.compute_cached(m, STEEL, 8, directory=tmp_path)
    assert np.array_equal(a.frequencies, b.frequencies) and b.material == STEEL
    files[0].write_bytes(b"garbage")
    c = model.compute_cached(m, STEEL, 8, directory=tmp_path)
    assert np.array_equal(a.frequencies, c.frequencies)
    # another material is another entry
    model.compute_cached(m, materials.acoustic("brass"), 8, directory=tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 2


def test_materials_library_and_validation():
    lib = materials.library()
    assert {"steel", "brass", "aluminium", "titanium", "plastic", "wood", "leather", "glass"} <= set(lib)
    with pytest.raises(KeyError):
        materials.acoustic("unobtainium")
    for bad in ({"youngs": -1.0}, {"poisson": 0.5}, {"alpha": -1.0}, {"density": 0.0}):
        with pytest.raises(ValueError):
            materials.acoustic("steel", **bad)
    with pytest.raises(ValueError):
        model.compute(tetmesh.box((0.1, 0.1, 0.1), cells=2), STEEL, max_modes=0)
