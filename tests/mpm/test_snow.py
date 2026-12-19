# SPDX-License-Identifier: GPL-3.0-or-later
"""Cam-Clay snow (powder_snow, packed_snow) against measured snow and the snow judge round's gates (2026-12-16,
docs/MPM.md "Snow" has the numbers and sources).

Return mapping, on the numpy twin (no grid; tests/mpm/test_core.py holds the GPU to the twin):
- confined compression of powder follows Abele & Gow 1975 (CRREL RR 336: 0.1 g/cm^3 snow reaches 0.3 at 1 bar
  and 0.5 at 10 bar) within a factor of 2 in stress; unloading gives back 5 % of the volume at most;
- broken snow sheared at constant volume ends on the critical state line, q / p = M within 3 %;
- pulled apart, it holds the tension beta p0 within 5 %.
Scenes on the GPU (lavapipe in CI, cells of 2-3 cm, plane strain where that is enough):
- an elastic column's period is 4 L / c (wave speed within 10 %), and its own weight settles it 3 % at most;
- a 20 kPa plate (a boot): powder sinks 12-22 cm of 30, packed 1.5 cm at most, and the dent stays when it is
  lifted;
- fresh powder holds a 20 cm wall; broken powder runs to a heap at 35-55 degrees; broken packed snow stands at
  30 or more;
- a packed 40 cm block dropped: 5 cm keeps 95 % in one piece (the cells crushed on the rigid floor aside), 30 cm
  keeps 70 % (Gus: packed blocks survive), 1 m breaks (largest 70 % at most), more breaks the higher it falls;
  powder dropped 30 cm keeps no block (largest 50 % at most); dust (particles with no neighbour) 15 % at most;
- on a hardware GPU, the 1 m drop at half the cell size breaks the same within 0.15 (fracture in MPM depends on
  the cell; this guards the presets).
"""

import dataclasses
import math

import numpy as np
import pytest

from orrunfx.mpm import materials as M

from mpm_reference import kirchhoff, plasticity

G = 9.81


# -- the return mapping (numpy twin) -------------------------------------------------------------------------------
def _rec(name, **over):
    m = dataclasses.replace(M.resolve(name), **over)
    return m, M.record(m, 1e-6).astype(np.float64)


def _confined(name, stops, unload=False):
    """Squeeze along z with the sides held (an oedometer, as Abele & Gow): density when the axial stress first
    reaches each of ``stops`` [Pa], and the volume given back when the load is taken off again (after the last
    stop)."""
    m, rec = _rec(name)
    pl = M.plastic_start(m)
    F, J, out, step = np.eye(3), 1.0, {}, 0.9995
    for _ in range(40000):
        J *= step
        F, pl = plasticity(rec, F @ np.diag([1, 1, step]), pl, 1e-4)
        tau = kirchhoff(rec, F, pl)
        sz = -tau[2, 2] / np.linalg.det(F)
        for s in stops:
            if s not in out and sz >= s:
                out[s] = m.density / J
        if len(out) == len(stops):
            break
    back = None
    if unload:  # stretch back until the axial stress is gone
        J0 = J
        for _ in range(40000):
            J /= step
            F, pl = plasticity(rec, F @ np.diag([1, 1, 1 / step]), pl, 1e-4)
            if kirchhoff(rec, F, pl)[2, 2] >= 0:
                break
        back = J / J0 - 1
    return out, back


def test_compaction_follows_abele_gow():
    rho, _ = _confined("powder_snow", (1e5, 1e6))
    # Abele & Gow 1975: 100 kg/m^3 snow to 300 at 100 kPa and to 500 at 1 MPa; a factor of 2 in stress is
    # 230-390 and 400-650 on their curve (the judge round's bands)
    assert 230 < rho[1e5] < 390, rho
    assert 400 < rho[1e6] < 650, rho
    # packed powder stays packed: from a boot or a snowball's 100 kPa it gives back 5 % at most (from 1 MPa it
    # gives back ~17 %: the stiffness is capped at 5 MPa for the time step, Scapozza's at 480 kg/m^3 is 250 MPa)
    _, back = _confined("powder_snow", (1e5,), unload=True)
    assert back < 0.05, back
    packed, _ = _confined("packed_snow", (2e4, 1e5))
    assert packed[1e5] < 1.05 * M.resolve("packed_snow").density  # packed snow barely packs further at 1 bar


def test_shear_ends_on_the_critical_state_line():
    """Broken snow (no cohesion, no healing) pressed to about 50 kPa, then sheared at constant volume: q / p tends
    to M."""
    m, rec = _rec("powder_snow", heal_time=0.0)
    pl = (M.plastic_start(m)[0], 0.0)
    F = np.eye(3)
    for _ in range(3000):
        F, pl = plasticity(rec, F * 0.9997, pl, 1e-4)
        if -np.trace(kirchhoff(rec, F, pl)) / 3 > 5e4:
            break
    for _ in range(4000):
        F, pl = plasticity(rec, np.diag([1.001, 1 / 1.001, 1.0]) @ F, pl, 1e-4)
    tau = kirchhoff(rec, F, pl)
    p = -np.trace(tau) / 3
    s = tau + p * np.eye(3)
    q = math.sqrt(1.5) * np.linalg.norm(s)
    assert abs(q / p / rec[8] - 1) < 0.03, (q / p, rec[8])


@pytest.mark.parametrize("name", ["powder_snow", "packed_snow"])
def test_tension_holds_beta_p0(name):
    m, rec = _rec(name)
    pl = M.plastic_start(m)
    F, worst = np.eye(3), 0.0
    for _ in range(4000):
        F, pl = plasticity(rec, F * 1.00002, pl, 1e-4)
        worst = min(worst, -np.trace(kirchhoff(rec, F, pl)) / 3)
    want = m.tension_ratio * m.consolidation
    assert abs(-worst / want - 1) < 0.05, (-worst, want)


@pytest.mark.parametrize("name", ["powder_snow", "packed_snow"])
def test_snow_at_rest_after_yielding_stays_put(name):
    """Sheared past its strength on the loose side, then held still: after settling it must not yield again
    (the return puts the stress on the surface as softened, so cohesion does not drain away under a load that
    does not change)."""
    m, rec = _rec(name, heal_time=0.0)
    for shear in (0.01, 0.05, 0.3):
        pl = M.plastic_start(m)
        F, pl = plasticity(rec, np.diag([1 + shear, 1 / (1 + shear), 1.001]), pl, 1e-4)
        assert pl != M.plastic_start(m)  # (it yielded)
        for _ in range(3):  # (it settles in a few substeps: the tip moves as the cohesion goes, geometrically)
            F, pl = plasticity(rec, F, pl, 1e-4)
        for _ in range(5):
            F2, pl2 = plasticity(rec, F, pl, 1e-4)
            assert pl2 == pytest.approx(pl, rel=1e-6, abs=1e-9) and np.allclose(F2, F, atol=1e-9)
            F, pl = F2, pl2


# -- scenes on the GPU ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dev():
    pytest.importorskip("slangpy")
    from orrunfx.simkit import device

    try:
        return device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def lattice(lo, hi, sp, seed=0):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.maximum(np.round((hi - lo) / sp).astype(int), 1)
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    x = (g + 0.5) * sp + lo
    return x + np.random.default_rng(seed).uniform(-0.25, 0.25, x.shape) * sp


def make(dev, bodies, dx, size, ground_mu=0.6, wall_mu=0.0, plast=None):
    """``bodies``: [(Material, x, velocity)] in a domain from 0 to ``size`` on the ground."""
    from orrunfx.mpm.core import MpmCore

    x = np.concatenate([b[1] for b in bodies])
    v = np.concatenate([np.broadcast_to(np.asarray(b[2], float), b[1].shape) for b in bodies])
    mat = np.concatenate([np.full(len(b[1]), j) for j, b in enumerate(bodies)]).astype(np.uint32)
    if plast is None:
        plast = np.concatenate([M.plastic_starts(b[0], b[1]) for b in bodies])  # (the presets' strength scatter)
    nb = np.ceil((np.asarray(size) + 6 * dx) / (4 * dx)).astype(int)
    core = MpmCore(np.full(3, -3 * dx), dx, nb, np.stack([M.record(b[0], (dx / 2) ** 3) for b in bodies]), x, v,
                   mat, plast, [M.wave_speed(b[0]) for b in bodies], [b[0].kind in M.SNOW_KINDS for b in bodies],
                   ground=0.0, ground_mu=ground_mu, wall_mu=wall_mu, hi=size, dev=dev)
    return core, mat


def run(core, t, dt=1 / 60, still=None, t_min=0.3):
    s = 0.0
    while s < t:
        core.run(dt)
        s += dt
        if still is not None and s > t_min and core.max_speed < still:
            break


def test_wave_speed_and_self_weight(dev):
    """A 30 cm powder column, frictionless sides, gravity switched on: the top swings with the period 4 L / c of
    the constrained modulus; after 2 s its own weight (0.3 kPa, under p0) has settled it 3 % at most (real fresh
    snow settles over hours, by creep)."""
    dx, L = 0.03, 0.3
    m = M.resolve("powder_snow")
    x = lattice((0, 0, 0), (2 * dx, 2 * dx, L), dx / 2)
    core, _ = make(dev, [(m, x, 0)], dx, (2 * dx, 2 * dx, 0.5), ground_mu=-1)
    top = x[:, 2] > L - dx
    z0 = x[top, 2].mean()
    zs = []
    for _ in range(240):
        core.run(1 / 4000)
        zs.append(core.read("x")[top, 2].mean() - z0)
    # the period: the strongest line of the swing's spectrum (zero-padded), the mean taken off
    d = np.asarray(zs) - np.mean(zs)
    spec = np.abs(np.fft.rfft(d * np.hanning(len(d)), 1 << 14))
    freq = np.fft.rfftfreq(1 << 14, 1 / 4000)
    period = 1 / freq[1 + np.argmax(spec[1:])]
    mu, lam = M.lame(m)
    expect = 4 * L / math.sqrt((lam + 2 * mu) / m.density)
    assert abs(period / expect - 1) < 0.10, (period, expect)
    run(core, 2.0)
    assert z0 - core.read("x")[top, 2].mean() < 0.03 * L
    core.close()


def _plate(dev, name, dx=0.03, W=0.36, D=0.3, pw=0.12, P=2e4, T=0.6):
    """A 20 kPa plate (a boot: dense jelly, 2 cells thick) set on a 30 cm layer, plane strain (one strip through
    a slab between frictionless walls). Returns the core, materials and how far the plate sank."""
    Y, pt = 2 * dx, 2 * dx
    snow = M.resolve(name)
    plate = dataclasses.replace(M.resolve("jelly"), density=P / (G * pt), stiffness=2e7)
    x = lattice((0, 0, 0), (W, Y, D), dx / 2)
    xp = lattice((W / 2 - pw / 2, 0, D + 0.25 * dx), (W / 2 + pw / 2, Y, D + 0.25 * dx + pt), dx / 2, 1)
    core, mat = make(dev, [(snow, x, 0), (plate, xp, 0)], dx, (W, Y, D + 0.3))
    z0 = core.read("x")[mat == 1, 2].min()
    run(core, T)
    return core, mat, z0 - core.read("x")[mat == 1, 2].min()


def test_footprint_powder_sinks_and_the_dent_stays(dev):
    from orrunfx.mpm.core import MpmCore

    core, mat, sink = _plate(dev, "powder_snow")
    assert 0.12 <= sink <= 0.22, sink  # judges' band (oedometric estimate ~16 cm)
    snow = mat == 0
    x, F, pl = core.read("x")[snow], core.read("F")[snow], core.read("plast")[snow]
    core.close()
    # lift the boot: the snow alone, as it was left
    dx, m = 0.03, M.resolve("powder_snow")

    def dent(p):
        mid = np.abs(p[:, 0] - 0.18) < 0.03
        side = np.abs(p[:, 0] - 0.18) > 0.12
        return np.percentile(p[side, 2], 95) - np.percentile(p[mid, 2], 95)

    before = dent(x)
    nb = np.ceil((np.asarray((0.36, 0.06, 0.6)) + 6 * dx) / (4 * dx)).astype(int)
    lift = MpmCore(np.full(3, -3 * dx), dx, nb, M.record(m, (dx / 2) ** 3)[None], x, np.zeros_like(x),
                   np.zeros(len(x), np.uint32), pl, [M.wave_speed(m)], [True], ground=0.0, ground_mu=0.6,
                   wall_mu=0.0, hi=(0.36, 0.06, 0.6), dev=dev)
    lift.write("F", F)
    run(lift, 0.5)
    after = dent(lift.read("x"))
    assert after >= 0.9 * before, (before, after)
    lift.close()


def test_footprint_packed_holds(dev):
    core, _, sink = _plate(dev, "packed_snow", T=0.4)
    assert sink <= 0.015, sink
    core.close()


def _column(dev, name, H, cohesion=None, dx=0.02, W=0.6, T=1.5):
    """A column H high and 10 cm wide against a wall (plane strain); returns its height and slope angle at rest."""
    m = M.resolve(name)
    Y = 2 * dx
    x = lattice((0, 0, 0), (0.1, Y, H), dx / 2)
    pl = np.tile(np.asarray(M.plastic_start(m), np.float32), (len(x), 1))
    if cohesion is not None:
        pl[:, 1] = cohesion
    core, _ = make(dev, [(m, x, 0)], dx, (W, Y, H + 0.1), wall_mu=0.3, plast=pl)
    run(core, T, still=5e-3)
    p = core.read("x")
    core.close()
    bins = np.arange(0, W, dx)
    tops = np.array([np.percentile(p[k, 2], 98) if (k := (p[:, 0] >= b) & (p[:, 0] < b + dx)).sum() > 3 else 0.0
                     for b in bins])
    hmax = tops.max()
    sel = (tops > 0.2 * hmax) & (tops < 0.8 * hmax)
    if sel.sum() < 2:
        return hmax, 90.0
    return hmax, math.degrees(math.atan(-np.polyfit(bins[sel] + dx / 2, tops[sel], 1)[0]))


def test_walls_and_heaps(dev):
    h, _ = _column(dev, "powder_snow", 0.2, T=0.5)
    assert h > 0.19, h  # fresh powder holds a 20 cm wall (Gus)
    _, ang = _column(dev, "powder_snow", 0.2, cohesion=0.0)
    assert 35 <= ang <= 55, ang  # broken powder clumps (Mara 35-55; Gus 30-40 for damaged snow)
    _, ang = _column(dev, "packed_snow", 0.3, cohesion=0.0)
    assert ang >= 30, ang  # collapsed packed debris


def _drop(dev, name, h, dx=0.03, side=0.4, T=0.3):
    """A ``side`` cube of snow hitting the ground at the speed of a ``h`` fall: (largest piece's share of all
    particles, share broken, share of dust). Pieces: particles that kept half their cohesion, joined within 1.5
    particle spacings (broken snow between them is crumbs, drawn as grains)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    m = M.resolve(name)
    W = 4 * side
    x = lattice((W / 2 - side / 2, W / 2 - side / 2, 0.5 * dx), (W / 2 + side / 2, W / 2 + side / 2, side + 0.5 * dx),
                dx / 2)
    core, _ = make(dev, [(m, x, (0, 0, -math.sqrt(2 * G * h)))], dx, (W, W, side + 0.3))
    run(core, T, dt=1 / 120)
    p, pl = core.read("x"), core.read("plast")
    core.close()
    keep = pl[:, 1] >= 0.5
    sp = dx / 2
    dust = float((cKDTree(p).query(p, k=2)[0][:, 1] > 1.5 * sp).mean())
    if not keep.any():
        return 0.0, 1.0, dust, p, keep
    pairs = cKDTree(p[keep]).query_pairs(1.5 * sp, output_type="ndarray")
    n = int(keep.sum())
    _, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
                                  directed=False)
    sizes = np.bincount(lab) / len(p)
    print(f"drop {name} {h} m dx {dx}: largest {sizes.max():.3f}, pieces >= 2 % {int((sizes >= 0.02).sum())}, "
          f"broken {1 - keep.mean():.3f}, dust {dust:.3f}")
    return sizes.max(), 1 - keep.mean(), dust, p, keep


def test_block_drop(dev):
    out = {h: _drop(dev, "packed_snow", h) for h in (0.05, 0.3, 1.0)}
    # 5 cm: one piece, but for the layer crushed against the rigid floor (two cells)
    _, _, _, p, keep = out[0.05]
    above = p[:, 2] > 2 * 0.03
    assert keep[above].mean() >= 0.95, keep[above].mean()
    assert out[0.3][0] >= 0.70, out[0.3][:3]
    assert out[1.0][0] <= 0.70, out[1.0][:3]
    broken = [out[h][1] for h in (0.05, 0.3, 1.0)]
    assert broken[0] < broken[1] < broken[2], broken
    largest, _, dust, _, _ = _drop(dev, "powder_snow", 0.3)
    assert largest <= 0.5, largest
    assert max(dust, *(out[h][2] for h in out)) <= 0.15


def test_powder_drop_settles_to_a_snow_heap(dev):
    """Powder dropped 30 cm settles to a heap at or above its friction angle, not a sand-like skirt (Gus, snow look
    round 3: flank >= 30 degrees, footprint <= 2.2x the block)."""
    dx, side, h = 0.04, 0.4, 0.3
    W = 4 * side
    x = lattice((W / 2 - side / 2, W / 2 - side / 2, 0.5 * dx), (W / 2 + side / 2, W / 2 + side / 2, side + 0.5 * dx),
                dx / 2)
    core, _ = make(dev, [(M.resolve("powder_snow"), x, (0, 0, -math.sqrt(2 * G * h)))], dx, (W, W, side + 0.3))
    run(core, 2.5, dt=1 / 60, still=0.01, t_min=1.0)
    p = core.read("x")
    core.close()
    r = np.hypot(p[:, 0] - W / 2, p[:, 1] - W / 2)
    R = np.percentile(r, 97)
    edges = np.linspace(0, R, 20)
    c = 0.5 * (edges[:-1] + edges[1:])
    top = np.array([np.percentile(p[(r >= a) & (r < b), 2], 98) if ((r >= a) & (r < b)).sum() > 20 else np.nan
                    for a, b in zip(edges[:-1], edges[1:])])
    k = (c > 0.3 * R) & (c < 0.8 * R) & ~np.isnan(top)
    flank = math.degrees(math.atan(-np.polyfit(c[k], top[k], 1)[0]))
    assert flank >= 30 and 2 * R / side <= 2.2, (flank, 2 * R / side)


def test_block_drop_same_at_half_the_cell(dev):
    """Fracture in MPM depends on the cell size; the presets must not (judges: within 0.15). 8x the particles,
    so on a hardware GPU only (the 4090 runs of src/orrunfx/mpm/bench_gpu.py)."""
    if "llvmpipe" in str(getattr(getattr(dev, "info", None), "adapter_name", "llvmpipe")).lower():
        pytest.skip("half-cell drop needs a hardware GPU (lavapipe: ~16x the 1 m drop)")
    a = _drop(dev, "packed_snow", 1.0)[0]
    b = _drop(dev, "packed_snow", 1.0, dx=0.015)[0]
    assert abs(a - b) <= 0.15, (a, b)
