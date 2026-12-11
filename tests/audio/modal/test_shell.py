# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin-shell modes against theory: plates (Leissa), rings, the solid solver, scaling laws, radiation, extremes."""

import numpy as np
import pytest

from orrunfx.audio.modal import materials, model, shell, synth, tetmesh

STEEL = materials.acoustic("steel")
E, NU, RHO = STEEL.youngs, STEEL.poisson, STEEL.density


def plate_parameter(mod, a, t):
    """Leissa's frequency parameter w a^2 sqrt(rho t / D)."""
    D = E * t**3 / (12 * (1 - NU**2))
    return mod.omega * a * a * np.sqrt(RHO * t / D)


def rigid_motions(x):
    out = []
    for d in np.eye(3):
        q = np.zeros((len(x), 6))
        q[:, :3] = d
        out.append(q.ravel())
    for axis in np.eye(3):
        q = np.zeros((len(x), 6))
        q[:, :3] = np.cross(axis, x)
        q[:, 3:] = axis
        out.append(q.ravel())
    return out


@pytest.mark.parametrize("mesh", [shell.panel(0.3, 0.2, 4, 3), shell.panel(0.3, 0.2, 4, 3, radius=0.4), shell.tube(0.1, 0.2, 8, 3)],
                         ids=["flat", "curved", "tube"])  # fmt: skip
def test_stiffness_is_symmetric_with_exactly_the_rigid_null_space_and_mass_is_exact(mesh):
    K, M = shell.assemble(mesh, STEEL, 0.003)
    assert abs(K - K.T).max() < 1e-9 * abs(K).max() and abs(M - M.T).max() == 0
    for q in rigid_motions(mesh.vertices):
        assert np.abs(K @ q).max() < 1e-9 * abs(K).max()
    mass = RHO * 0.003 * mesh.area()
    for q in rigid_motions(mesh.vertices)[:3]:
        assert q @ (M @ q) == pytest.approx(mass, rel=1e-12)
    # nothing else is free: the seventh eigenvalue is far above the rigid six
    vals = np.sort(np.linalg.eigvalsh(K.toarray()))
    assert vals[5] < 1e-9 * vals[-1] and vals[6] > 1e3 * abs(vals[5])
    assert np.linalg.eigvalsh(M.toarray()).min() > 0


def test_simply_supported_plate_matches_the_exact_pitches():
    a, t = 0.5, 0.002
    mod = shell.compute(shell.panel(a, a, 20), STEEL, t, 6, edges="pinned")
    exact = np.array([2, 5, 5, 8, 10, 10]) * np.pi**2  # (m^2 + n^2) pi^2
    assert plate_parameter(mod, a, t) == pytest.approx(exact, rel=0.02)
    assert plate_parameter(mod, a, t)[0] == pytest.approx(exact[0], rel=0.005)


def test_clamped_and_free_plates_match_leissa():
    a, t = 0.5, 0.002
    clamped = shell.compute(shell.panel(a, a, 24), STEEL, t, 3, edges="clamped")
    assert plate_parameter(clamped, a, t) == pytest.approx([35.985, 73.39, 73.39], rel=0.01)
    steel3 = materials.acoustic("steel", poisson=0.3)
    free = shell.compute(shell.panel(a, a, 24), steel3, t, 5)
    D = steel3.youngs * t**3 / (12 * (1 - 0.3**2))
    lam = free.omega * a * a * np.sqrt(RHO * t / D)
    assert lam == pytest.approx([13.468, 19.596, 24.270, 34.80, 34.80], rel=0.01)


def test_plate_pitches_converge_from_above_as_the_mesh_refines():
    a, t = 0.5, 0.002
    firsts = [plate_parameter(shell.compute(shell.panel(a, a, n), STEEL, t, 1, edges="clamped"), a, t)[0] for n in (6, 12, 24)]
    assert firsts[0] > firsts[1] > firsts[2] > 35.985
    assert firsts[0] - firsts[1] > firsts[1] - firsts[2]


def test_ring_bends_at_the_textbook_pitches():
    R, b, t = 0.2, 0.01, 0.002
    mod = shell.compute(shell.tube(R, b, 96, 1), STEEL, t, 8)
    I, A = b * t**3 / 12, b * t
    for n in (2, 3):  # in-plane bending of a thin ring (Love)
        f = np.sqrt(E * I / (RHO * A * R**4) * n * n * (n * n - 1) ** 2 / (n * n + 1)) / (2 * np.pi)
        assert np.abs(mod.frequencies - f).min() < 0.01 * f
    assert mod.frequencies[0] == pytest.approx(mod.frequencies[1], rel=1e-6)  # the two n = 2 ovals
    assert mod.two_sided  # open at both ends: the air reaches both faces


def test_shell_agrees_with_the_solid_solver_on_a_plate():
    solid = model.compute(tetmesh.box((0.15, 0.1, 0.003), cells=(12, 8, 1)), STEEL, 5)
    thin = shell.compute(shell.panel(0.3, 0.2, 24), STEEL, 0.006, 5)
    assert thin.frequencies == pytest.approx(solid.frequencies, rel=0.015)
    assert thin.mass == pytest.approx(solid.mass, rel=1e-9)


def test_scaling_laws():
    base = shell.compute(shell.panel(0.4, 0.3, 12), STEEL, 0.002, 6)
    thick = shell.compute(shell.panel(0.4, 0.3, 12), STEEL, 0.004, 6)
    assert thick.frequencies == pytest.approx(2 * base.frequencies, rel=1e-3)  # bending: pitch follows thickness
    big = shell.compute(shell.panel(0.8, 0.6, 12), STEEL, 0.004, 6)
    assert big.frequencies == pytest.approx(base.frequencies / 2, rel=1e-6)  # everything doubled: an octave down
    soft = shell.compute(shell.panel(0.4, 0.3, 12), materials.acoustic("steel", youngs=E / 4), 0.002, 6)
    assert soft.frequencies == pytest.approx(base.frequencies / 2, rel=1e-6)


def test_curvature_and_supports_raise_the_pitch():
    flat = shell.compute(shell.panel(0.5, 0.4, 16), STEEL, 0.002, 4, edges="clamped")
    curved = shell.compute(shell.panel(0.5, 0.4, 16, radius=1.0), STEEL, 0.002, 4, edges="clamped")
    assert curved.frequencies[0] > 1.5 * flat.frequencies[0]
    pinned = shell.compute(shell.panel(0.5, 0.4, 16), STEEL, 0.002, 4, edges="pinned")
    assert pinned.frequencies[0] < flat.frequencies[0]
    # a stiffener down the middle splits the panel into two smaller, higher panels
    mesh = shell.panel(0.5, 0.4, 16)
    rib = np.nonzero(np.abs(mesh.vertices[:, 0]) < 1e-9)[0]
    ribbed = shell.compute(mesh, STEEL, 0.002, 4, edges="clamped", pinned=rib)
    assert ribbed.frequencies[0] > 1.5 * flat.frequencies[0]


def test_modes_are_mass_normalised_and_supports_do_not_move():
    mesh = shell.panel(0.4, 0.3, 10)
    _, M = shell.assemble(mesh, STEEL, 0.002)
    mod = shell.compute(mesh, STEEL, 0.002, 5, edges="clamped")
    assert np.abs(mod.shapes[mesh.boundary()]).max() == 0
    # bending modes of a flat panel move along z only, so displacements alone give phi^T M phi = 1 (less rotary inertia)
    n = len(mesh.vertices)
    for k in range(mod.count):
        q = np.zeros((n, 6))
        q[:, :3] = mod.shapes[:, k]
        assert 0.99 < q.ravel() @ (M @ q.ravel()) <= 1.0 + 1e-9
    assert mod.shapes.shape == (n, 5, 3) and mod.thickness == 0.002


def test_a_struck_panel_rings_at_its_first_mode():
    mod = shell.compute(shell.panel(0.6, 0.4, 16), STEEL, 0.003, 24, edges="clamped")
    centre = mod.nearest_surface(np.zeros((1, 3)))[0]
    amp = synth.excitation(mod, mod.surface_points[centre], (0, 0, -1.0), 0.05)
    x = synth.ring(mod, [synth.Hit(0.0, amp)], 48_000)
    assert np.isfinite(x).all() and np.abs(x).max() > 0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    assert np.argmax(spec) == pytest.approx(mod.frequencies[0], abs=2)  # 1 Hz bins


def test_a_loose_sheet_is_quieter_than_a_panel_in_a_wall_at_low_pitch_only():
    mesh = shell.panel(0.5, 0.4, 20)
    loose = shell.compute(mesh, STEEL, 0.002, 60)
    walled = shell.compute(mesh, STEEL, 0.002, 60, two_sided=False)
    assert loose.two_sided and not walled.two_sided
    ratio = synth.radiation_weights(loose) / synth.radiation_weights(walled)
    assert ratio[0] < 0.2 and np.all(ratio <= np.sqrt(2) + 1e-9)
    assert ratio[-1] > ratio[0]
    # radiation is cached on the model and scales as 1/distance
    assert synth.radiation_weights(loose) is synth.radiation_weights(loose)
    assert synth.radiation_weights(loose, 2.0) == pytest.approx(synth.radiation_weights(loose) / 2)


def test_patches_cancel_when_closer_than_a_wavelength():
    """A clamped panel's first mode (one bulge) pumps air; its second (two opposite bulges) mostly cancels."""
    mod = shell.compute(shell.panel(0.5, 0.5, 20), STEEL, 0.002, 2, edges="clamped")
    w = synth.radiation_weights(mod)
    per_hz2 = w / mod.frequencies**2  # a small source's pressure grows with f^2: take that out
    assert per_hz2[0] > 5 * per_hz2[1]


def test_large_shells_are_gathered_into_patches_without_changing_the_answer_much():
    mod = shell.compute(shell.panel(0.5, 0.5, 44), STEEL, 0.002, 6, edges="clamped")
    assert len(mod.surface_points) > synth.MAX_SOURCES
    centres, vol = synth._patches(mod)
    assert len(centres) <= synth.MAX_SOURCES and vol.shape == (6, len(centres))
    vn = np.einsum("skd,sd->ks", mod.shapes, mod.surface_normals)
    assert vol.sum(1) == pytest.approx(vn.sum(1), rel=1e-9, abs=1e-12)  # no volume lost
    small = shell.compute(shell.panel(0.5, 0.5, 24), STEEL, 0.002, 6, edges="clamped")
    assert synth.radiation_weights(mod)[0] == pytest.approx(synth.radiation_weights(small)[0], rel=0.1)


def test_cache_round_trip_keeps_the_shell_fields(tmp_path):
    mesh = shell.panel(0.3, 0.2, 6)
    a = shell.compute_cached(mesh, STEEL, 0.002, 4, directory=tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    b = shell.compute_cached(mesh, STEEL, 0.002, 4, directory=tmp_path)
    assert b.thickness == 0.002 and b.two_sided and np.array_equal(a.frequencies, b.frequencies)
    shell.compute_cached(mesh, STEEL, 0.002, 4, edges="clamped", directory=tmp_path)
    shell.compute_cached(mesh, STEEL, 0.003, 4, directory=tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 3
    # solid models written before shells existed still load
    old = model.compute(tetmesh.box((0.05, 0.03, 0.02), cells=(2, 2, 2)), STEEL, 3)
    old.save(tmp_path / "solid.npz")
    assert model.ModalModel.load(tmp_path / "solid.npz").thickness == 0.0


# -- extremes -------------------------------------------------------------------------------------


def test_bad_meshes_and_arguments_are_refused():
    with pytest.raises(ValueError, match="no area"):
        shell.ShellMesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]])
    with pytest.raises(ValueError, match="does not exist"):
        shell.ShellMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 3]])
    with pytest.raises(ValueError, match="no triangle"):
        shell.ShellMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]], [[0, 1, 2]])
    with pytest.raises(ValueError, match="finite"):
        shell.ShellMesh([[0, 0, 0], [1, 0, 0], [0, np.nan, 0]], [[0, 1, 2]])
    with pytest.raises(ValueError):
        shell.ShellMesh(np.zeros((0, 3)), np.zeros((0, 3)))
    mesh = shell.panel(0.3, 0.2, 4)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="thickness"):
            shell.compute(mesh, STEEL, bad)
    with pytest.raises(ValueError, match="edges"):
        shell.compute(mesh, STEEL, 0.002, edges="glued")
    with pytest.raises(ValueError, match="does not exist"):
        shell.compute(mesh, STEEL, 0.002, pinned=[999])
    with pytest.raises(ValueError, match="max_modes"):
        shell.compute(mesh, STEEL, 0.002, max_modes=0)
    with pytest.raises(ValueError, match="nothing can vibrate"):
        shell.compute(mesh, STEEL, 0.002, clamped=np.arange(len(mesh.vertices)))
    for args in ((0, 1), (1, -1)):
        with pytest.raises(ValueError):
            shell.panel(*args)
    with pytest.raises(ValueError):
        shell.panel(1.0, 1.0, radius=0.1)  # would wrap right round
    with pytest.raises(ValueError):
        shell.tube(0.1, 0.2, 2)


def test_extreme_sizes_stay_finite_and_follow_the_scaling():
    foil = shell.compute(shell.panel(1.0, 1.0, 12), materials.acoustic("aluminium"), 2e-5, 12, edges="clamped")
    assert foil.count == 12 and np.isfinite(foil.shapes).all() and np.all(np.diff(foil.frequencies) >= 0)
    hull = shell.compute(shell.panel(30.0, 12.0, 24), STEEL, 0.02, 12, edges="clamped")  # a ship-sized plate
    assert np.isfinite(hull.frequencies).all()
    # mostly below hearing: only the modes above 20 Hz are kept
    assert hull.count == 0 or hull.frequencies[0] >= 20.0
    tiny = shell.compute(shell.panel(0.004, 0.004, 6), STEEL, 0.0002, 6)  # a 4 mm flake rings above hearing
    assert tiny.count == 0
    assert np.isfinite(synth.radiation_weights(foil)).all()


def test_one_triangle_and_slivers_work():
    one = shell.compute(shell.ShellMesh([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0]], [[0, 1, 2]]), STEEL, 0.001, 4)
    assert np.isfinite(one.frequencies).all()
    long = shell.compute(shell.panel(2.0, 0.02, 40, 1), STEEL, 0.002, 4)  # a strip of slivers: a beam
    f1 = 22.373 / (2 * np.pi) * np.sqrt(E * 0.002**2 / (12 * RHO * 2.0**4))  # free-free Euler-Bernoulli
    assert np.isfinite(long.frequencies).all()
    assert np.abs(long.frequencies - f1).min() < 0.03 * f1 or f1 < 20


def test_vertex_order_and_winding_do_not_change_the_pitches():
    mesh = shell.panel(0.4, 0.3, 8, radius=0.8)
    ref = shell.compute(mesh, STEEL, 0.002, 6)
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(mesh.vertices))
    inv = np.argsort(perm)
    shuffled = shell.ShellMesh(mesh.vertices[perm], inv[mesh.faces][:, [1, 2, 0]])
    flipped = shell.ShellMesh(mesh.vertices, mesh.faces[:, ::-1])
    turn = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])
    turned = shell.ShellMesh(mesh.vertices @ turn.T + [3.0, -2.0, 7.0], mesh.faces)
    for other in (shuffled, flipped, turned):
        assert shell.compute(other, STEEL, 0.002, 6).frequencies == pytest.approx(ref.frequencies, rel=1e-6)


def test_spread_keeps_the_low_modes_and_samples_the_rest_up_to_the_mesh_limit():
    mesh = shell.panel(2.0, 1.0, 48)
    low = shell.compute(mesh, STEEL, 0.003, 32, edges="clamped")
    wide = shell.compute(mesh, STEEL, 0.003, 32, edges="clamped", spread=True)
    assert wide.count <= 32 and np.all(np.diff(wide.frequencies) > 0)
    assert wide.frequencies[:16] == pytest.approx(low.frequencies[:16], rel=1e-9)
    assert np.abs(wide.shapes[:, :16]) == pytest.approx(np.abs(low.shapes[:, :16]), abs=1e-6 * np.abs(low.shapes).max())
    limit = shell.mesh_limit_hz(mesh, STEEL, 0.003)
    assert wide.frequencies[-1] > 2.5 * low.frequencies[-1] and wide.frequencies[-1] <= limit
    # the sampled modes stand for their neighbours: struck the same way, the wide model is brighter and not quieter
    hit = lambda m: synth.ring(m, [synth.Hit(0.0, synth.excitation(m, (0.31, 0.17, 0.0), (0, 0, -1.0), 0.1))], 24_000)  # noqa: E731
    a, b = hit(low), hit(wide)
    centroid = lambda x: float((np.abs(np.fft.rfft(x)) * np.fft.rfftfreq(len(x), 1 / 48_000)).sum() / np.abs(np.fft.rfft(x)).sum())  # noqa: E731
    assert centroid(b) > 2 * centroid(a) and np.square(b).sum() > np.square(a).sum()
    # a small panel whose modes already reach the top of the range is left alone
    small = shell.panel(0.2, 0.15, 6)
    assert shell.compute(small, STEEL, 0.003, 16, spread=True).frequencies == pytest.approx(
        shell.compute(small, STEEL, 0.003, 16).frequencies
    )


def test_modal_density_matches_a_count_of_real_modes():
    mesh = shell.panel(1.0, 0.8, 40)
    mod = shell.compute(mesh, STEEL, 0.002, 60, edges="pinned")
    counted = (mod.count - 10) / (mod.frequencies[-1] - mod.frequencies[9])
    assert counted == pytest.approx(shell.modal_density(STEEL, 0.002, 0.8), rel=0.15)
