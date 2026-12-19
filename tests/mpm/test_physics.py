# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM Lite against physics and published experiments (on lavapipe in CI; docs/MPM.md has the numbers):

- free fall and a block sliding on a frictionless ground keep g t^2 / 2 and their momentum;
- a granular column collapse (sand, axisymmetric, aspect ratio 1) keeps its volume and ends near Lube et al.'s
  (J. Fluid Mech. 508, 2004) deposit: height H/H0 ~ 0.74; the runout is ~60 % of theirs with the rate-independent
  Drucker-Prager friction of the sand preset (a recorded limit of the model, gated so it can only improve);
- a mud cylinder slumps as Pashias et al.'s (J. Rheol. 40, 1996) slump law says for its yield stress (von Mises
  yield, so the law's Tresca yield stress is sqrt(3)/2 tau_y);
- a box pressed 3 cm into snow or sand and lifted leaves its print, and jelly springs back.
"""

import math

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.mpm import materials as M  # noqa: E402

G = 9.81


@pytest.fixture(scope="module")
def dev():
    from orrunfx.simkit import device

    try:
        return device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def lattice(lo, hi, sp):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.round((hi - lo) / sp).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    return (g + 0.5) * sp + lo


def make(dev, kind, x, dx, size, ground_mu=0.6, wall_mu=0.0, gravity=(0, 0, -G), v=None, **override):
    """One body of ``kind`` in a domain from 0 to ``size`` (the ground at z = 0)."""
    from orrunfx.mpm.core import MpmCore

    m = M.resolve(kind, **override)
    nb = np.ceil((np.asarray(size) + 6 * dx) / (4 * dx)).astype(int)
    return MpmCore(np.full(3, -3 * dx), dx, nb, M.record(m, (dx / 2) ** 3)[None], x,
                   np.zeros_like(x) if v is None else v, np.zeros(len(x), np.uint32),
                   np.tile(np.asarray(M.plastic_start(m), np.float32), (len(x), 1)), [M.wave_speed(m)],
                   [m.kind in M.SNOW_KINDS], gravity=gravity, ground=0.0, ground_mu=ground_mu, wall_mu=wall_mu, dev=dev)


def settle(core, t_max, dt=1 / 120, still=2e-3, t_min=0.2):
    t = 0.0
    while t < t_max:
        core.run(dt)
        t += dt
        if t > t_min and core.max_speed < still:
            break
    return t


def test_free_fall_and_sliding_keep_momentum(dev):
    dx = 0.01
    x = lattice((0.1, 0.1, 0.3), (0.2, 0.2, 0.4), dx / 2)
    core = make(dev, "jelly", x, dx, (0.3, 0.3, 0.5), ground_mu=0.0)
    t = 0.0
    for _ in range(12):
        core.run(1 / 120)
        t += 1 / 120
    v = core.read("v")
    assert abs(v[:, 2].mean() + G * t) < 1e-4 * G * t
    assert abs((core.read("x")[:, 2].mean() - x[:, 2].mean()) + 0.5 * G * t * t) < 0.01 * 0.5 * G * t * t
    for kind in ("jelly", "sand"):  # on a frictionless ground nothing slows it
        x = lattice((0.05, 0.05, 0.0), (0.15, 0.15, 0.05), dx / 2)
        v0 = np.zeros_like(x)
        v0[:, 0] = 1.0
        core = make(dev, kind, x, dx, (0.6, 0.2, 0.1), ground_mu=0.0, v=v0)
        for _ in range(24):
            core.run(1 / 120)
        assert abs(core.read("v")[:, 0].mean() - 1.0) < 1e-3, kind
        core.close()


def test_sand_column_collapse(dev):
    """Axisymmetric collapse, a = H0 / R0 = 1, R0 = 5 cells. Lube et al. 2004: (R - R0) / R0 = 1.24 a, H / R0 =
    0.74 a^(1/3) here. Measured (dx 1 and 0.5 cm alike): runout 0.71-0.74, H / H0 0.67-0.71."""
    dx, r0, a = 0.01, 0.05, 1.0
    side = r0 * (1 + 1.24 * a) * 1.4
    x = lattice((-r0, -r0, 0), (r0, r0, a * r0), dx / 2)
    x = x[np.hypot(x[:, 0], x[:, 1]) < r0] + [side, side, 0]
    core = make(dev, "sand", x, dx, (2 * side, 2 * side, 1.2 * a * r0))
    settle(core, 2.0)
    p = core.read("x")
    r = np.hypot(p[:, 0] - side, p[:, 1] - side)
    runout = (np.percentile(r, 99.9) - r0) / r0
    height = np.percentile(p[r < 1.5 * dx, 2], 99) / (a * r0)
    # volume: grains within 1.5 cells of a grain, as many as when packed at the start (sand is not compressible)
    from scipy.spatial import cKDTree

    before = np.percentile([len(n) for n in cKDTree(x).query_ball_point(x, 1.5 * dx)], 90)
    after = np.percentile([len(n) for n in cKDTree(p).query_ball_point(p, 1.5 * dx)], 90)
    assert abs(after / before - 1) < 0.05, (before, after)
    assert abs(height - 0.74) < 0.12, height
    assert 0.55 * 1.24 < runout < 1.3 * 1.24, runout
    core.close()


def test_mud_slump_follows_pashias(dev):
    """Cylinder H = 10 cm, R = 5 cm, tau_y / (rho g H) = 0.25, viscous enough to stop without overshoot.
    Pashias et al. 1996: s' = 1 - 2 t (1 - ln 2 t) with t the Tresca yield stress = sqrt(3)/2 tau_y here.
    Measured 0.218 against 0.205."""
    dx, h, rad, tau = 0.01, 0.1, 0.05, 0.25
    x = lattice((-rad, -rad, 0), (rad, rad, h), dx / 2)
    x = x[np.hypot(x[:, 0], x[:, 1]) < rad] + [0.2, 0.2, 0]
    rho = M.resolve("mud").density
    core = make(dev, "mud", x, dx, (0.4, 0.4, 0.12), yield_stress=tau * rho * G * h, viscosity=100.0)
    settle(core, 3.0, still=1e-3)
    p = core.read("x")
    r = np.hypot(p[:, 0] - 0.2, p[:, 1] - 0.2)
    slump = (h - np.percentile(p[r < 2 * dx, 2], 99)) / h
    t2 = 2 * tau * math.sqrt(3) / 2
    expect = 1 - t2 * (1 - math.log(t2))
    assert abs(slump - expect) < 0.04, (slump, expect)
    core.close()


@pytest.mark.parametrize("kind, keeps", [("snow", True), ("sand", True), ("jelly", False)])
def test_footprint(dev, kind, keeps):
    """A box pressed 2 cm into a layer and lifted out: snow and sand keep the print, jelly springs back."""
    dx = 0.01
    x = lattice((0, 0, 0), (0.12, 0.12, 0.04), dx / 2)
    core = make(dev, kind, x, dx, (0.12, 0.12, 0.1), wall_mu=0.3)
    for _ in range(24):
        core.run(1 / 120)
    top = np.percentile(core.read("x")[:, 2], 99.5)
    box = np.zeros((1, 24))
    box[0, 3:7] = (0, 0, 0, 1)
    box[0, 7:10] = (0.025, 0.025, 0.02)
    box[0, 16] = 0.5
    zc, dt = top + 0.02 + 0.005, 1 / 240
    for vz, steps in ((-0.2, 60), (0.0, 24), (0.4, 48)):  # 2.5 cm down (2 into the surface), hold, out
        for _ in range(steps):
            box[0, 0:3] = (0.06, 0.06, zc)
            box[0, 10:13] = (0, 0, vz)
            core.set_boxes(box)
            core.run(dt)
            zc += vz * dt
    box[0, 0:3] = (0.06, 0.06, 1.0)
    box[0, 10:13] = 0
    core.set_boxes(box)
    for _ in range(48):
        core.run(1 / 120)
    p = core.read("x")
    r = np.hypot(p[:, 0] - 0.06, p[:, 1] - 0.06)
    dent = np.percentile(p[(r > 0.045) & (r < 0.055), 2], 99) - np.percentile(p[r < 0.012, 2], 99)
    if keeps:
        assert dent > 0.014, dent  # 70 % of the 2 cm press stays
    else:
        assert dent < 0.004, dent
    core.close()
