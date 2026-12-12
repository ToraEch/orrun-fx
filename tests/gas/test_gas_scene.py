# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas domains and sources in scenes: validation, saving, the shared clock, VDB frames."""

import numpy as np
import pytest
import warp as wp

from orrunfx.core.simulation import Simulation
from orrunfx.core.validate import validate_scene
from orrunfx.gas.vdb import read_vdb
from orrunfx.scene.scene import GasDomain, GasSource, RigidBox, Scene, Settings, Tank

wp.config.quiet = True


def scene(**src):
    sc = Scene(settings=Settings(device="cpu"))
    sc.add(GasDomain("air", lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 1.2), voxel_size=0.05))
    sc.add(GasSource("fire", center=(0.0, 0.0, 0.2), size=(0.12, 0.12, 0.12), **src))
    return sc


def test_save_and_load_round_trip(tmp_path):
    sc = scene(noise=0.4, end=12)
    sc.save(tmp_path / "s.json")
    back = Scene.load(tmp_path / "s.json")
    assert back.gas_domains == sc.gas_domains and back.gas_sources == sc.gas_sources
    assert back.find("fire").end == 12


@pytest.mark.parametrize("change, message", [
    (lambda s: setattr(s.gas_domains[0], "voxel_size", 0.0), "voxel size"),
    (lambda s: setattr(s.gas_domains[0], "closed", ("-q",)), "side"),
    (lambda s: setattr(s.gas_domains[0], "voxel_size", 1e-5), "voxels"),
    (lambda s: setattr(s.gas_sources[0], "shape", "cone"), "shape"),
    (lambda s: setattr(s.gas_sources[0], "noise", 2.0), "noise"),
    (lambda s: setattr(s.gas_sources[0], "temperature", float("nan")), "non-finite"),
    (lambda s: setattr(s.gas_sources[0], "name", "air"), "twice"),
])
def test_bad_values_are_refused(change, message):
    sc = scene()
    change(sc)
    with pytest.raises(ValueError, match=message):
        validate_scene(sc)


def test_smoke_rises_through_frames_and_writes_vdb(tmp_path):
    sim = Simulation(scene(temperature=400.0))
    for _ in range(4):
        sim.step()
    st = sim.stats()["gas"]
    assert st["active_tiles"] > 0 and st["smoke"] > 0
    assert 1 <= st["steps_last_frame"] <= 8
    out = read_vdb(sim.solvers["gas"].write_vdb(tmp_path / "f0004.vdb"))
    assert set(out) == {"density", "temperature", "velocity"}
    assert out["temperature"]["metadata"]["orrunfx_ambient"] == pytest.approx(293.15)
    assert not sim.unstable_solvers()


def test_gas_with_rigid_bodies_keeps_its_own_step_count():
    sc = scene()
    sc.tank = Tank((-0.4, -0.4, 0.0), (0.4, 0.4, 0.4))
    sc.add(RigidBox("crate", position=(0.0, 0.0, 0.6), half_extents=(0.05, 0.05, 0.05)))
    sim = Simulation(sc)
    assert sim.scheduler.sync_steps == sim.solvers["rigid"].substeps == sim.solvers["gas"].substeps
    sim.step(2)
    assert sim.solvers["gas"].steps_last_frame <= 8  # not one per rigid handover (24)
    assert sim.solvers["gas"].frame == 2


def test_source_start_and_end_frames():
    sim = Simulation(scene(start=2))
    sim.step(2)
    assert sim.stats()["gas"]["smoke"] == 0.0
    sim.step(1)
    assert sim.stats()["gas"]["smoke"] > 0.0


def test_reset_clears_the_gas():
    sim = Simulation(scene())
    sim.step(2)
    sim.reset()
    assert sim.stats()["gas"]["active_tiles"] == 0
    sim.step(1)
    assert sim.stats()["gas"]["smoke"] > 0.0


def test_fast_gas_takes_more_steps():
    sc = scene(velocity=(0.0, 0.0, 12.0), temperature=0.0)
    sc.gas_domains[0].max_steps = 6
    sim = Simulation(sc)
    sim.step(3)
    assert sim.solvers["gas"].steps_last_frame > 1
    assert np.isfinite(sim.stats()["gas"]["smoke"])


def test_fire_burns_and_exports_fuel_and_flame(tmp_path):
    from orrunfx.scene.scene import GasDomain, GasSource

    sc = Scene(settings=Settings(device="cpu"))
    sc.add(GasDomain("air", lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 1.2), voxel_size=0.05, turbulence=4.0))
    sc.add(GasSource("fire", center=(0.0, 0.0, 0.15), size=(0.12,) * 3, fuel=1.0, temperature=600.0, density=0.0))
    validate_scene(sc)
    sim = Simulation(sc)
    sim.step(4)
    st = sim.stats()["gas"]
    assert st["flame"] > 0 and st["smoke"] > 0  # soot comes only from burning here
    assert st["max_temperature"] > 1000.0
    out = read_vdb(sim.solvers["gas"].write_vdb(tmp_path / "fire.vdb"))
    assert {"density", "temperature", "fuel", "flame", "velocity"} == set(out)
    assert not sim.unstable_solvers()


def test_smoke_only_scene_has_no_fuel_channels():
    sim = Simulation(scene())
    assert "fuel" not in sim.solvers["gas"].gas.channels
