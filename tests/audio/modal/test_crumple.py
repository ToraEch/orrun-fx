# SPDX-License-Identifier: GPL-3.0-or-later
"""Crumple sound: fold angles, plastic work, snap statistics, energy bookkeeping, rendering, extremes."""

import json

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from orrunfx.audio.modal import crumple, materials, shell

DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
RATE = 48_000
ALU = materials.acoustic("aluminium")
STEEL = materials.acoustic("steel")
T = 0.0005


def crease(mesh, angles, axis=0):
    """Frames folding the sheet about the line x = 0 (or y = 0) by each angle in ``angles`` (the fold is angle)."""
    v = mesh.vertices
    out = []
    for a in angles:
        w = v.copy()
        side = np.abs(v[:, axis])
        w[:, axis] = np.sign(v[:, axis]) * side * np.cos(a / 2)
        w[:, 2] = -side * np.sin(a / 2)
        out.append(w)
    return np.array(out)


@pytest.fixture(scope="module")
def sheet():
    mesh = shell.panel(0.4, 0.3, 16)
    return mesh, shell.compute(mesh, ALU, T, 48, spread=True)


def test_interior_edges_and_signed_fold_angles():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    ends, opp = crumple.interior_edges(f)
    assert len(ends) == 1 and set(ends[0]) == {0, 2} and set(opp[0]) == {1, 3}
    assert crumple.fold_angles(v, ends, opp) == pytest.approx([0.0], abs=1e-12)
    up, down = v.copy(), v.copy()
    up[3, 2], down[3, 2] = 0.3, -0.3
    a, b = crumple.fold_angles(up, ends, opp)[0], crumple.fold_angles(down, ends, opp)[0]
    assert a == pytest.approx(-b) and abs(a) == pytest.approx(np.arctan2(0.3, np.sqrt(0.5)), rel=1e-9)
    assert crumple.fold_angles(np.stack([v, up]), ends, opp).shape == (2, 1)
    # a closed tetrahedron: every edge is interior
    tet = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]])
    assert len(crumple.interior_edges(tet)[0]) == 6


def test_a_still_or_rigidly_moving_sheet_makes_no_sound(sheet):
    mesh, mod = sheet
    still = np.repeat(mesh.vertices[None], 10, axis=0)
    turn = np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])
    moving = np.array([mesh.vertices @ np.linalg.matrix_power(turn, k).T + [0.1 * k, 0, 0.5 * k] for k in range(6)])
    for frames in (still, moving):
        ev = crumple.crumple_events(frames, mesh.faces, 24, ALU, T)
        assert len(ev) == 0 and ev.work.sum() == pytest.approx(0, abs=1e-9) and ev.fold.max() < 1e-6
        assert np.abs(crumple.render_crumple(mod, ev, 4800)).max() == 0


def test_gentle_flexing_stays_elastic_and_silent(sheet):
    mesh, _ = sheet
    v = mesh.vertices
    bowed = v.copy()
    bowed[:, 2] = 0.0005 * np.cos(np.pi * v[:, 0] / 0.4)  # half a millimetre of bow over 40 cm
    frames = np.array([v + (bowed - v) * s for s in np.sin(np.linspace(0, 6 * np.pi, 40))])
    ev = crumple.crumple_events(frames, mesh.faces, 24, ALU, T)
    assert len(ev) == 0 and ev.work.sum() == 0 and ev.fold.max() > 0


def test_one_crease_costs_plastic_moment_times_length_times_angle(sheet):
    mesh, _ = sheet
    angle = 1.0
    frames = crease(mesh, np.linspace(0, angle, 30))
    cfg = crumple.CrumpleSettings()
    ev = crumple.crumple_events(frames, mesh.faces, 24, ALU, T, cfg)
    moment = crumple.yield_stress(ALU) * T**2 / 4
    width = crumple.hinge_width(T, (0.4 / 16) * 2 / 3, 0.3 / 12)  # the ridge is narrower than the mesh spacing
    assert width < (0.4 / 16) * 2 / 3
    elastic = 2 * crumple.yield_stress(ALU) / (ALU.youngs * T) * width
    assert ev.work.sum() == pytest.approx(moment * 0.3 * (angle - elastic), rel=0.05)
    # the energy handed to the snaps is the chosen share of that work, and they sit on the crease
    assert len(ev) > 60
    assert ev.energy.sum() == pytest.approx(cfg.acoustic_fraction * ev.work.sum(), rel=0.1)
    assert np.abs(mesh.vertices[ev.vertex, 0]).max() < 1e-9
    assert np.all(np.diff(ev.time) >= 0) and ev.time.min() >= 0 and ev.time.max() <= 29 / 24
    assert np.linalg.norm(ev.direction, axis=1) == pytest.approx(1.0)
    assert ev.fold[-1] > ev.fold[0] == 0


def test_unfolding_costs_work_too_and_holding_still_costs_none(sheet):
    mesh, _ = sheet
    fold = crease(mesh, np.linspace(0, 0.8, 20))
    there = crumple.crumple_events(fold, mesh.faces, 24, ALU, T).work.sum()
    back = crumple.crumple_events(np.concatenate([fold, fold[::-1]]), mesh.faces, 24, ALU, T)
    # the hinge springs back through its elastic range (twice: once to unload, once to load the other way)
    elastic = 2 * crumple.yield_stress(ALU) / (ALU.youngs * T) * crumple.hinge_width(T, (0.4 / 16) * 2 / 3, 0.3 / 12)
    assert back.work.sum() == pytest.approx(there * (1 + (0.8 - 2 * elastic) / (0.8 - elastic)), rel=0.02)
    assert back.work.sum() > 1.5 * there
    held = crumple.crumple_events(np.concatenate([fold, np.repeat(fold[-1:], 20, axis=0)]), mesh.faces, 24, ALU, T)
    assert held.work.sum() == pytest.approx(there) and held.time.max() < 20 / 24


def test_snap_energies_follow_the_power_law_and_are_repeatable(sheet):
    mesh, _ = sheet
    frames = crumple.crush_frames(mesh, 2.0, 24, folds=10, seed=1)
    cfg = crumple.CrumpleSettings(exponent=1.3, energy_range=1e4, snap_angle=0.2)  # a wide range shows the law
    a = crumple.crumple_events(frames, mesh.faces, 24, ALU, T, cfg)
    b = crumple.crumple_events(frames, mesh.faces, 24, ALU, T, cfg)
    assert len(a) > 5000 and np.array_equal(a.time, b.time) and np.array_equal(a.energy, b.energy)
    other = crumple.crumple_events(frames, mesh.faces, 24, ALU, T, replace(cfg, seed=5))
    assert not np.array_equal(a.time[:100], other.time[:100])
    assert other.energy.sum() == pytest.approx(a.energy.sum(), rel=0.1)
    # slope of the histogram on log axes (edges all have nearly the same length here, so one law)
    e = a.energy / a.energy.max()
    hist, edges = np.histogram(np.log10(e), bins=12, range=(-3.5, -0.5))
    centres = 0.5 * (edges[1:] + edges[:-1])
    slope = np.polyfit(centres, np.log10(hist), 1)[0]  # d log N / d log E for log-spaced bins = 1 - exponent
    assert slope == pytest.approx(1 - 1.3, abs=0.12)
    assert e.min() > 1e-4 * 0.5 and np.all(a.size > 0) and a.size.max() <= shell.ShellMesh(mesh.vertices, mesh.faces).edge_length() * 2


def test_the_event_cap_merges_snaps_but_keeps_the_energy(sheet):
    mesh, _ = sheet
    frames = crumple.crush_frames(mesh, 2.0, 24, folds=10, seed=1)
    full = crumple.crumple_events(frames, mesh.faces, 24, ALU, T)
    capped = crumple.crumple_events(frames, mesh.faces, 24, ALU, T, crumple.CrumpleSettings(max_events=300))
    assert 200 < len(capped) < 400 and len(full) > 2.5 * len(capped)
    assert capped.energy.sum() == pytest.approx(full.energy.sum(), rel=0.25)


def test_each_hit_gives_the_modes_exactly_the_snap_energy(sheet):
    mesh, mod = sheet
    ev = crumple.crumple_events(crease(mesh, np.linspace(0, 0.5, 12)), mesh.faces, 24, ALU, T)
    hits = crumple.crumple_hits(mod, ev)
    assert len(hits) == len(ev)
    given = np.array([0.5 * (h.amplitudes**2).sum() for h in hits])
    assert given == pytest.approx(ev.energy, rel=1e-9)
    # on a clamped panel, snaps at the frame move nothing
    clamped = shell.compute(mesh, ALU, T, 8, edges="clamped")
    edge = crumple.CrumpleEvents(np.array([0.1]), mesh.boundary()[:1], np.array([[0, 0, 1.0]]), np.array([1e-6]),
                                 np.array([0.01]), np.zeros(4), np.zeros(3), 24.0)  # fmt: skip
    assert crumple.crumple_hits(clamped, edge) == []
    with pytest.raises(ValueError, match="same mesh"):
        crumple.crumple_hits(shell.compute(shell.panel(0.1, 0.1, 2), ALU, T, 4), ev)


def test_click_pulses_carry_the_snap_energy_into_the_plate(sheet):
    mesh, mod = sheet
    ev = crumple.crumple_events(crease(mesh, np.linspace(0, 0.5, 12)), mesh.faces, 24, ALU, T)
    tau, peak = crumple.snap_pulses(mod, ev, RATE, 1.0)
    D = ALU.youngs * T**3 / (12 * (1 - ALU.poisson**2))
    m = ALU.density * T
    force = peak * np.sqrt(3) * 2 * np.pi * m / 1.204
    taken = force**2 * tau / 2 / (8 * np.sqrt(D * m))
    long_enough = tau > 1.5 / RATE
    assert long_enough.any() and taken[long_enough] == pytest.approx(ev.energy[long_enough], rel=1e-6)
    assert np.all(taken <= ev.energy * (1 + 1e-9))  # shorter than a sample: only the audible share
    assert np.all(tau >= 1 / RATE)
    assert crumple.snap_pulses(mod, ev, RATE, 2.0)[1] == pytest.approx(peak / 2)
    # bigger patches make longer, duller clicks
    order = np.argsort(ev.size)
    assert np.all(np.diff(tau[order]) >= -1e-15)


@pytest.mark.parametrize("device", DEVICES)
def test_clicks_render_one_pulse_per_snap(sheet, device):
    _, mod = sheet
    ev = crumple.CrumpleEvents(np.array([0.01, 0.05]), np.array([5, 9]), np.array([[0, 0, 1.0]] * 2), np.array([1e-6, 4e-6]),
                               np.array([0.004, 0.012]), np.zeros(4), np.zeros(3), 24.0)  # fmt: skip
    x = crumple.render_clicks(mod, ev, 4800, RATE, device=device)
    tau, peak = crumple.snap_pulses(mod, ev, RATE)
    assert x.dtype == np.float32 and len(x) == 4800 and np.isfinite(x).all()
    for t, n, p in zip(ev.time, np.maximum(np.round(tau * RATE), 1).astype(int), peak, strict=True):
        i = int(round(t * RATE))
        assert np.abs(x[i:i + n]).max() == pytest.approx(p, rel=0.15)  # fmt: skip
        assert np.abs(x[i + n:i + n + 20]).max() == 0  # fmt: skip
    assert np.abs(x[: int(0.01 * RATE)]).max() == 0
    if device != "cpu":
        assert x == pytest.approx(crumple.render_clicks(mod, ev, 4800, RATE), abs=1e-7)


@pytest.mark.parametrize("device", DEVICES)
def test_crumpling_sounds_like_a_crackle_that_follows_the_motion(sheet, device):
    mesh, mod = sheet
    frames = np.concatenate([np.repeat(mesh.vertices[None], 12, axis=0), crumple.crush_frames(mesh, 1.0, 24, folds=8),
                             ])  # fmt: skip
    frames = np.concatenate([frames, np.repeat(frames[-1:], 24, axis=0)])
    ev = crumple.crumple_events(frames, mesh.faces, 24, ALU, T)
    n = int(2.6 * RATE)
    x = crumple.render_crumple(mod, ev, n, RATE, device=device)
    assert np.isfinite(x).all() and x.dtype == np.float32
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    before, during, after = x[: int(0.45 * RATE)], x[int(0.6 * RATE) : int(1.4 * RATE)], x[int(2.3 * RATE) :]
    assert rms(before) < 1e-9 * rms(during) and rms(during) > 1e-3 and rms(after) < 0.01 * rms(during)
    spec, freq = np.abs(np.fft.rfft(x)), np.fft.rfftfreq(n, 1 / RATE)
    assert (spec * freq).sum() / spec.sum() > 3000  # bright
    body = crumple.render_crumple(mod, ev, n, RATE, settings=crumple.CrumpleSettings(clicks=False), device=device)
    bspec = np.abs(np.fft.rfft(body))
    assert np.abs(body).max() > 0 and (bspec * freq).sum() / bspec.sum() < 1000  # the sheet's own ring is low
    # more folding is louder; a thicker sheet is duller and louder
    more = crumple.crumple_events(np.concatenate([frames[:12], crumple.crush_frames(mesh, 1.0, 24, folds=8, angle=1.2)]),
                                  mesh.faces, 24, ALU, T)  # fmt: skip
    assert rms(crumple.render_crumple(mod, more, n, RATE, device=device)) > rms(x)


def test_a_patch_of_stiffer_sheet_snaps_faster():
    mesh = shell.panel(0.4, 0.3, 8)
    ev = crumple.CrumpleEvents(np.array([0.01]), np.array([5]), np.array([[0, 0, 1.0]]), np.array([1e-6]),
                               np.array([0.03]), np.zeros(4), np.zeros(3), 24.0)  # fmt: skip
    thin, thick = (crumple.snap_pulses(shell.compute(mesh, STEEL, t, 4), ev)[0][0] for t in (0.001, 0.002))
    assert thin == pytest.approx(2 * thick, rel=1e-9)  # bending waves run twice as fast in a sheet twice as thick
    D = STEEL.youngs * 0.001**3 / (12 * (1 - STEEL.poisson**2))
    assert thin == pytest.approx(0.03**2 / (np.pi * np.sqrt(D / (STEEL.density * 0.001))))


def test_fold_damping_grows_with_the_fold(sheet):
    mesh, _ = sheet
    ev = crumple.crumple_events(crease(mesh, np.linspace(0, 1.0, 25)), mesh.faces, 24, ALU, T)
    d = crumple.fold_damping(ev, RATE, RATE, 40.0)
    assert d[0] == 1.0 and np.all(np.diff(d) <= 1e-9) and 0 < d[-1] < 1
    assert np.all(crumple.fold_damping(ev, 100, RATE, 0.0) == 1.0)


def test_events_round_trip_through_json(sheet):
    mesh, _ = sheet
    ev = crumple.crumple_events(crease(mesh, np.linspace(0, 0.5, 6)), mesh.faces, 24, ALU, T)
    back = crumple.CrumpleEvents.from_dict(json.loads(json.dumps(ev.to_dict())))
    for name in ("time", "vertex", "direction", "energy", "size", "fold", "work"):
        assert np.array_equal(getattr(back, name), getattr(ev, name))
    assert back.fps == 24.0 and len(back) == len(ev)
    empty = crumple.CrumpleEvents.from_dict(json.loads(json.dumps(crumple.CrumpleEvents().to_dict())))
    assert len(empty) == 0 and empty.direction.shape == (0, 3)


def test_yield_stress_table_and_fallback():
    assert crumple.yield_stress(STEEL) == 2.5e8
    wood = materials.acoustic("wood")
    assert crumple.yield_stress(wood) == pytest.approx(0.002 * wood.youngs)
    mesh = shell.panel(0.4, 0.3, 8)
    frames = crease(mesh, np.linspace(0, 1.0, 10))
    soft = crumple.crumple_events(frames, mesh.faces, 24, STEEL, T, crumple.CrumpleSettings(yield_stress=1e8))
    hard = crumple.crumple_events(frames, mesh.faces, 24, STEEL, T)
    assert hard.work.sum() > 2 * soft.work.sum()


# -- extremes -------------------------------------------------------------------------------------


def test_bad_input_is_refused(sheet):
    mesh, _ = sheet
    frames = np.repeat(mesh.vertices[None], 3, axis=0)
    with pytest.raises(ValueError, match="frames"):
        crumple.crumple_events(mesh.vertices, mesh.faces, 24, ALU, T)
    bad = frames.copy()
    bad[1, 0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        crumple.crumple_events(bad, mesh.faces, 24, ALU, T)
    for fps, t in ((0, T), (24, 0), (-1, T), (24, -T)):
        with pytest.raises(ValueError, match="positive"):
            crumple.crumple_events(frames, mesh.faces, fps, ALU, t)
    with pytest.raises(ValueError, match="vertex counts"):
        crumple.crumple_events(frames, mesh.faces, 24, ALU, T, rest=np.vstack([mesh.vertices, [[9, 9, 9]]]))
    for kw in ({"energy_range": 1.0}, {"snap_angle": 0.0}, {"exponent": 0.0}, {"acoustic_fraction": -1.0}):
        with pytest.raises(ValueError, match="settings"):
            crumple.crumple_events(frames, mesh.faces, 24, ALU, T, crumple.CrumpleSettings(**kw))
    with pytest.raises(ValueError):
        crumple.crush_frames(mesh, 0.0)
    solid_like = shell.compute(mesh, ALU, T, 4)
    solid_like.thickness = 0.0
    with pytest.raises(ValueError, match="shell"):
        crumple.snap_pulses(solid_like, crumple.CrumpleEvents())


def test_degenerate_clips_and_meshes_are_quiet_not_broken(sheet):
    mesh, mod = sheet
    one = crumple.crumple_events(mesh.vertices[None], mesh.faces, 24, ALU, T)
    assert len(one) == 0 and one.fold.shape == (1,) and one.work.shape == (0,)
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    lone = crumple.crumple_events(np.stack([tri, tri * 2]), [[0, 1, 2]], 24, ALU, T)  # no interior edge
    assert len(lone) == 0
    assert len(crumple.render_crumple(mod, one, 0)) == 0
    assert crumple.render_crumple(mod, one, 100).shape == (100,)
    # the exponent 1 and 2 special cases of the power law
    for ex in (1.0, 2.0):
        ev = crumple.crumple_events(crease(mesh, np.linspace(0, 1.5, 12)), mesh.faces, 24, ALU, T,
                                    crumple.CrumpleSettings(exponent=ex))  # fmt: skip
        assert len(ev) > 0 and np.isfinite(ev.energy).all()
        assert ev.energy.sum() == pytest.approx(0.01 * ev.work.sum(), rel=0.5)  # few snaps: a loose check


def test_violent_motion_stays_finite(sheet):
    mesh, mod = sheet
    rng = np.random.default_rng(0)
    frames = mesh.vertices[None] + rng.normal(0, 0.05, (8, len(mesh.vertices), 3))  # every edge folds wildly each frame
    frames[0] = mesh.vertices
    ev = crumple.crumple_events(frames, mesh.faces, 24, ALU, T, crumple.CrumpleSettings(max_events=20_000))
    assert 0 < len(ev) <= 30_000 and np.isfinite(ev.energy).all() and ev.fold.max() <= np.pi
    x = crumple.render_crumple(mod, ev, RATE // 2)
    assert np.isfinite(x).all() and np.abs(x).max() > 0
    # folded flat on itself (angle pi) and back
    flat = crease(mesh, [0.0, np.pi * 0.999, 0.0])
    assert np.isfinite(crumple.crumple_events(flat, mesh.faces, 24, ALU, T).work).all()


def test_thin_sheet_focuses_its_folds_into_ridges():
    # thick plate: the mesh spacing is the narrower; thin foil: the ridge is
    assert crumple.hinge_width(0.005, 0.01, 0.02) == 0.01
    assert crumple.hinge_width(2e-5, 0.01, 0.02) == pytest.approx(2e-5 ** (1 / 3) * 0.02 ** (2 / 3))
    # so kitchen foil creases and crackles where the coarse mesh alone would call the fold elastic
    mesh = shell.panel(0.4, 0.3, 16)
    ev = crumple.crumple_events(crumple.crush_frames(mesh, 1.0, 24, folds=8, angle=0.9), mesh.faces, 24, ALU, 2e-5)
    assert len(ev) > 100


def test_snaps_come_in_avalanches_not_as_static(sheet):
    """Tora (2026-12-12): evenly spread snaps at ~10k a second sounded like static. Grouping (burst_size)
    makes bursts with quiet gaps; the defaults are fitted to real tinfoil."""
    mesh, _ = sheet
    frames = crumple.crush_frames(mesh, 2.0, 24, folds=10, seed=1)
    ev = crumple.crumple_events(frames, mesh.faces, 24, ALU, T, crumple.CrumpleSettings(burst_size=20.0))
    assert 50 < len(crumple.crumple_events(frames, mesh.faces, 24, ALU, T)) / 2.0 < 2000  # defaults: not static
    gaps = np.diff(ev.time)
    flat = crumple.crumple_events(frames, mesh.faces, 24, ALU, T, crumple.CrumpleSettings(burst_size=1.0))
    assert len(flat) == len(ev)  # grouping moves snaps in time only
    assert np.array_equal(np.sort(flat.energy), np.sort(ev.energy))
    # bursty: most snaps follow the last within a few ms, yet the gaps between bursts are long
    assert np.median(gaps) < 0.5 * np.median(np.diff(flat.time))
    assert np.quantile(gaps, 0.99) > 2 * np.quantile(np.diff(flat.time), 0.99)
    # the 1 ms envelope is spiky (pops), where evenly spread snaps give a flatter one
    def spikiness(t):
        counts = np.bincount((t * 1000).astype(int))
        return counts.std() / max(counts.mean(), 1e-9)
    assert spikiness(ev.time) > 1.5 * spikiness(flat.time)
    with pytest.raises(ValueError):
        crumple.crumple_events(frames, mesh.faces, 24, ALU, T, crumple.CrumpleSettings(burst_size=0.5))


def test_hand_crumpled_foil_matches_the_texture_of_a_real_recording():
    """Measured with orrunfx.audio.modal.texture on tinfoil crumpled by hand (a recording Tora picked,
    2026-12-12; kept private on Obelisk): 22 clicks a second, gap CV 1.37, Fano 1.34, 30 % of the energy
    above 1 kHz in clicks, spectrum rising from -22 dB at 125 Hz to a top near 8 kHz."""
    from orrunfx.audio.modal import metal, texture
    from orrunfx.audio.modal.materials import acoustic

    foil, mat, t = shell.panel(0.4, 0.3, 28), acoustic("aluminium"), 2e-5
    frames = crumple.crush_frames(foil, 6.5, 24, folds=60, angle=0.6, seed=2)
    mesh = shell.ShellMesh(frames[0], foil.faces)
    while shell.mesh_limit_hz(mesh, mat, t) < metal.TARGET_HZ and 4 * len(mesh.vertices) <= metal.MAX_VERTICES:
        mesh = shell.refine(mesh)
    model = shell.compute_cached(mesh, mat, t, 96, 0.45 * RATE, spread=True)
    ev = crumple.crumple_events(frames, foil.faces, 24, mat, t)
    a = texture.analyse(crumple.render_crumple(model, ev, int(6.8 * RATE), RATE), RATE)
    assert 12 < a["clicks_per_active_second"] < 40
    assert 0.8 < a["gap_cv"] < 2.0 and 0.7 < a["fano_100ms"] < 2.5
    assert 0.18 < a["click_energy_share"] < 0.45
    real = {"125": -22.4, "250": -20.4, "500": -15.0, "1000": -12.0, "2000": -6.8, "4000": -2.8, "8000": 0.0, "16000": -0.9}
    assert max(abs(a["octave_db"][k] - v) for k, v in real.items()) < 6.0
