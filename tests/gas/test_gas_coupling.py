# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas coupling: bodies block and stir the gas, the gas drags bodies and blows cloth, sources ride bodies."""

import numpy as np
import pytest
import warp as wp

from orrunfx.core.simulation import Simulation
from orrunfx.gas.coupling import k_box_drag, k_rasterize_boxes
from orrunfx.gas.solver import GasSettings, GasSolver
from orrunfx.scene.scene import (AnimatedBox, Attachment, GasDomain, GasSource, Keyframe, RigidBox, Scene, Settings,
                                 Strap, Tank)

wp.config.quiet = True


def test_rasterized_box_is_solid_and_moves_its_faces():
    s = GasSolver(GasSettings(lo=(0, 0, 0), hi=(0.8, 0.8, 0.8), dx=0.05), device="cpu")
    g = s.grid
    g.set_tiles(np.ones(g.tiles_shape, bool))
    xf = wp.array([wp.transform(wp.vec3(0.4, 0.4, 0.4), wp.quat_identity())], dtype=wp.transform)
    half = wp.array([wp.vec3(0.1, 0.1, 0.1)], dtype=wp.vec3)
    qd = wp.array([wp.spatial_vector(1.0, 0.0, -2.0, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector)
    wp.launch(k_rasterize_boxes, g.threads, [g.view, 1, xf, half, qd, g["solid"], g["su"], g["sv"], g["sw"]])
    solid = g.dense("solid")
    assert solid.sum() == 4 ** 3  # 0.2 m cube = 4 voxels a side
    assert solid[8, 8, 8] == 1.0 and solid[3, 3, 3] == 0.0
    su, sw = g.dense("su"), g.dense("sw")
    assert su[8, 8, 8] == pytest.approx(1.0) and sw[8, 8, 8] == pytest.approx(-2.0)
    assert su[2, 2, 2] == 0.0


def test_drag_follows_relative_wind_and_air_density():
    s = GasSolver(GasSettings(lo=(0, 0, 0), hi=(0.8, 0.8, 0.8), dx=0.05), device="cpu")
    g = s.grid
    g.set_tiles(np.ones(g.tiles_shape, bool))
    g.set_dense("u", np.full(g.shape, 5.0, np.float32))  # 5 m/s wind along +x
    xf = wp.array([wp.transform(wp.vec3(0.4, 0.4, 0.4), wp.quat_identity())], dtype=wp.transform)
    half = wp.array([wp.vec3(0.05, 0.05, 0.05)], dtype=wp.vec3)
    qd = wp.zeros(1, dtype=wp.spatial_vector)
    f, t = wp.zeros(1, dtype=wp.vec3), wp.zeros(1, dtype=wp.vec3)

    def drag(temp):
        g.set_dense("temperature", np.full(g.shape, temp, np.float32))
        wp.launch(k_box_drag, 1, [g.view, g["u"], g["v"], g["w"], g["temperature"], 293.15, xf, half, qd,
                                  wp.zeros(1, dtype=float), 0, 0.01, 1.0, f, t])
        return f.numpy()[0].copy()

    cold = drag(0.0)
    assert cold[0] == pytest.approx(0.5 * 1.2 * 1.05 * 0.01 * 25.0, rel=1e-3)  # 1/2 rho Cd A v^2
    assert abs(cold[1]) < 1e-6 and abs(cold[2]) < 1e-6
    hot = drag(293.15)
    assert hot[0] == pytest.approx(0.5 * cold[0], rel=1e-3)  # air at twice the kelvin is half as dense


def jet_scene(field_rule=None):
    sc = Scene(settings=Settings(device="cpu"))
    sc.add(GasDomain("air", lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 1.6), voxel_size=0.05, closed=()))
    sc.add(GasSource("jet", center=(0.0, 0.0, 0.15), size=(0.15, 0.15, 0.15), velocity=(0.0, 0.0, 12.0),
                     temperature=0.0))
    return sc


def test_a_jet_lifts_a_light_chip_and_not_a_heavy_block():
    sc = jet_scene()
    sc.tank = Tank((-0.4, -0.4, 0.0), (0.4, 0.4, 0.02))
    sc.add(RigidBox("chip", position=(0.0, 0.0, 0.5), half_extents=(0.04, 0.04, 0.005), density=30.0))
    sc.add(RigidBox("block", position=(0.0, 0.0, 1.3), half_extents=(0.06, 0.06, 0.06), density=3000.0))
    sc.coupling = [{"source": "rigid", "target": "gas", "mode": "lagged"}]
    sim = Simulation(sc)
    sim.step(8)
    bodies = sim.stats()["rigid"]["bodies"]
    assert bodies["chip"]["position"][2] > 0.6  # blown upward against gravity (from 0.5 m)
    assert bodies["block"]["position"][2] < 1.2  # the heavy block in the same jet falls anyway
    assert not sim.unstable_solvers()


def test_one_way_bodies_push_smoke_without_feeling_it():
    sc = jet_scene()
    sc.tank = Tank((-0.4, -0.4, 0.0), (0.4, 0.4, 0.02))
    sc.add(RigidBox("chip", position=(0.0, 0.0, 0.5), half_extents=(0.04, 0.04, 0.005), density=30.0))
    sc.coupling = [{"source": "rigid", "target": "gas", "mode": "one_way"}]
    sim = Simulation(sc)
    sim.step(3)
    assert sim.stats()["rigid"]["bodies"]["chip"]["position"][2] < 0.5
    assert sim.solvers["gas"].gas.grid.values("solid").sum() > 0  # it still blocks the gas


def test_source_rides_on_a_keyframed_box():
    sc = Scene(settings=Settings(device="cpu"))
    sc.add(GasDomain("air", lo=(-1.0, -0.4, 0.0), hi=(1.0, 0.4, 1.0), voxel_size=0.05, buoyancy=0.0))
    sc.add(AnimatedBox("torch", half_extents=(0.05, 0.05, 0.05),
                       keys=[Keyframe(0.0, (-0.6, 0.0, 0.4)), Keyframe(0.5, (0.6, 0.0, 0.4))]))
    sc.add(GasSource("smoke", center=(0.0, 0.0, 0.1), size=(0.08,) * 3, attach_to="torch", temperature=0.0))
    sc.coupling = [{"source": "anim", "target": "gas", "mode": "one_way"}]
    sim = Simulation(sc)
    sim.step(12)
    g = sim.solvers["gas"].gas.grid
    d, ijk = g.values("density"), g.voxel_coords()
    xs = ijk[d > 0.05, 0] * 0.05 - 1.0
    assert xs.min() < 0.0 and xs.max() > 0.5  # a trail along the torch's path
    zs = ijk[d > 0.5, 2] * 0.05
    assert zs.min() >= 0.35  # 0.1 m above the box centre, in the box's frame


def test_attach_to_unknown_body_is_refused():
    sc = jet_scene()
    sc.gas_sources[0].attach_to = "ghost"
    with pytest.raises(ValueError, match="ghost"):
        Simulation(sc)


def test_cloth_blows_in_the_gas_wind():
    def run(rule):
        sc = Scene(settings=Settings(device="cpu"))
        sc.add(GasDomain("air", lo=(-0.6, -0.6, 0.0), hi=(0.6, 0.6, 1.2), voxel_size=0.1, wind=(4.0, 4.0, 0.0)))
        sc.add(Strap("flag", start=(0.0, 0.0, 0.9), end=(0.0, 0.0, 0.6), width=0.1, material="cotton",
                     resolution=0.025))
        sc.attachments.append(Attachment("flag", "start", "world"))
        if rule:
            sc.coupling = [{"source": "gas", "target": "cloth", "mode": "field"}]
        sim = Simulation(sc, cloth_backend="auto")
        assert type(sim.solvers["cloth"]).__name__ == "ClothSolver"
        sim.step(10)
        x = sim.solvers["cloth"].state_0.particle_q.numpy()
        return np.abs(x[:, :2]).max()

    still, blown = run(False), run(True)
    assert blown > still + 0.05  # the wind swings the hanging strip sideways


def test_wind_carries_smoke():
    sc = Scene(settings=Settings(device="cpu"))
    sc.add(GasDomain("air", lo=(-0.4, -0.4, 0.0), hi=(1.2, 0.4, 0.8), voxel_size=0.05, wind=(3.0, 0.0, 0.0),
                     buoyancy=0.0))
    sc.add(GasSource("puff", center=(-0.2, 0.0, 0.4), size=(0.1,) * 3, temperature=0.0, end=1))
    sim = Simulation(sc)
    sim.step(6)  # 0.25 s at 3 m/s: 0.75 m downwind
    g = sim.solvers["gas"].gas.grid
    d, ijk = g.values("density"), g.voxel_coords()
    cx = (d * (ijk[:, 0] * 0.05 - 0.4 + 0.025)).sum() / d.sum()
    assert cx == pytest.approx(0.5, abs=0.12)
