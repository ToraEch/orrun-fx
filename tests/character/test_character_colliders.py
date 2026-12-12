# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase M3 gate (CPU): a character's simulated skin is a collider for rigid bodies, fluids and cloth."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

pytest.importorskip("splatchar")
pytest.importorskip("pxr")

from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.core.simulation import Simulation  # noqa: E402
from orrunfx.scene.scene import Character, PoseKey, Scene, Strap  # noqa: E402

# the stub arm hangs 45 degrees down from the shoulder (0.18, 0, 1.42); this holds it out level along +x
LEVEL = {"upperarm01.L": (0.0, -45.0, 0.0)}
ARM_TOP = 1.42 + 0.045  # skin on top of the upper arm, near the shoulder


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return Engine().char_create_stub_character(out_dir=str(tmp_path_factory.mktemp("arm")), name="Arm")["path"]


@wp.kernel
def _signed(mesh: wp.uint64, x: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    q = wp.mesh_query_point_sign_normal(mesh, x[i], 1.0)
    d = 1.0
    if q.result:
        d = q.sign * wp.length(x[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
    out[i] = d


def signed_distance(solver, x: np.ndarray) -> np.ndarray:
    out = wp.zeros(len(x), dtype=float, device=solver.device)
    wp.launch(_signed, len(x), [solver.mesh.id, wp.array(np.asarray(x, np.float32), dtype=wp.vec3, device=solver.device),
                                out], device=solver.device)  # fmt: skip
    return out.numpy()


def test_the_arm_pose_is_level(package):
    s = Scene()
    s.settings.device = "cpu"
    s.characters.append(Character("arm", package, keys=[PoseKey(0.0, LEVEL)]))
    sim = Simulation(s)
    pts, _ = sim.solvers["character"].skin_mesh("arm")
    assert pts[:, 0].max() > 0.7 and abs(np.median(pts[pts[:, 0] > 0.3, 2]) - 1.42) < 0.02


def test_a_box_lands_and_rests_on_the_arm(package):
    e = Engine()
    e.new_scene()
    e.set_settings(device="cpu")
    e.create_object("character", "arm", package=package, keys=[{"time": 0.0, "pose": LEVEL}])
    e.create_object("rigid_box", "box", position=[0.35, 0.0, 1.62], half_extents=[0.03, 0.03, 0.03], density=300.0)
    e.set_coupling("rigid", "character", "lagged")
    e.build()
    for _ in range(36):  # 1.5 s: falls 13 cm, lands, settles
        e.step(1)
    pos = np.array(e.get_scene_stats()["rigid"]["bodies"]["box"]["position"]) if "bodies" in e.get_scene_stats()["rigid"] \
        else e.sim.solvers["rigid"].body_transforms()[0, :3]
    assert ARM_TOP < pos[2] < ARM_TOP + 0.06, pos  # resting on the skin, not through it and not bouncing
    v = e.sim.solvers["rigid"].state_0.body_qd.numpy()[0, :3]
    assert np.linalg.norm(v) < 0.05


def test_a_box_falls_past_without_the_coupling(package):
    e = Engine()
    e.new_scene()
    e.set_settings(device="cpu")
    e.create_object("character", "arm", package=package, keys=[{"time": 0.0, "pose": LEVEL}])
    e.create_object("rigid_box", "box", position=[0.35, 0.0, 1.62], half_extents=[0.03, 0.03, 0.03], density=300.0)
    e.build()
    e.step(24)
    assert e.sim.solvers["rigid"].body_transforms()[0, 2] < 1.3


def test_water_poured_on_the_arm_stays_outside_the_skin(package):
    e = Engine()
    e.new_scene()
    e.set_settings(device="cpu")
    e.set_tank(lo=[0.0, -0.3, 1.0], hi=[0.9, 0.3, 1.9])
    e.create_object("character", "arm", package=package, keys=[{"time": 0.0, "pose": LEVEL}])
    e.create_object("fluid_block", "water", lo=[0.3, -0.06, 1.52], hi=[0.5, 0.06, 1.6], spacing=0.015)
    e.set_coupling("character", "fluid", "one_way")
    e.build()
    sim = e.sim
    hit = False
    for _ in range(12):
        e.step(1)
        x = sim.solvers["fluid"].positions()
        d = signed_distance(sim.solvers["character"], x)
        assert d.min() > -0.002, d.min()  # nothing leaks into the arm
        hit |= bool((d < 0.02).any())
    assert hit  # and the water did reach it


def test_cloth_rests_on_a_still_character_on_vbd(package):
    pytest.importorskip("newton")
    s = Scene()
    s.settings.device = "cpu"
    s.settings.cloth_backend = "vbd"
    s.characters.append(Character("arm", package, keys=[PoseKey(0.0, LEVEL)]))
    s.straps.append(Strap("towel", (0.3, -0.15, 1.56), (0.3, 0.15, 1.56), width=0.1, material="cotton",
                          across=(1, 0, 0), resolution=0.02))  # fmt: skip
    s.coupling.append({"source": "character", "target": "cloth", "mode": "one_way"})
    sim = Simulation(s)
    try:
        for _ in range(24):
            sim.step(1)
        p = sim.solvers["cloth"].positions("towel")
        d = signed_distance(sim.solvers["character"], p)
        assert d.min() > -0.003  # draped over the arm, not through it
        assert p[:, 2].max() < 1.56 and p[:, 2].max() > ARM_TOP - 0.01  # it fell onto the arm and hangs there
    finally:
        sim.close()


def test_vbd_refuses_a_moving_character(package):
    pytest.importorskip("newton")
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.characters.append(Character("arm", package, keys=[PoseKey(0.0, {}), PoseKey(1.0, LEVEL)]))
    s.straps.append(Strap("s", (0.3, -0.15, 1.7), (0.3, 0.15, 1.7)))
    s.coupling.append({"source": "character", "target": "cloth", "mode": "one_way"})
    with pytest.raises(ValueError, match="zozo"):
        Simulation(s)


def test_the_shot_ahead_for_zozo(package):
    from orrunfx.solvers.character import character_frames

    c = Character("arm", package, keys=[PoseKey(0.0, {}), PoseKey(0.5, LEVEL)])
    times, frames, tris, mu = character_frames(c, 24.0, "cpu")
    assert len(times) == len(frames) == 37 and times[-1] == pytest.approx(1.5)  # the shot plus a second to settle
    assert frames[-1][:, 0].max() > 0.7 > frames[0][:, 0].max()  # the arm rose to level
    assert tris.shape[1] == 3 and 0 < mu < 2


def test_coupling_rules_for_characters_are_checked():
    e = Engine()
    with pytest.raises(CommandError, match="one_way"):
        e.set_coupling("character", "fluid", "lagged")
    with pytest.raises(CommandError, match="rigid -> character"):
        e.set_coupling("fluid", "character", "one_way")
    assert {"source": "character", "target": "cloth", "mode": "one_way"} in e.set_coupling("character", "cloth", "one_way")


@pytest.mark.zozo
def test_a_scarf_rides_a_moving_arm_on_zozo(package):
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")
    s = Scene()
    s.settings.cloth_backend = "zozo"
    s.characters.append(Character("arm", package, keys=[PoseKey(0.0, LEVEL), PoseKey(0.5, {"upperarm01.L": (0, -60, 0)})]))
    s.straps.append(Strap("scarf", (0.35, -0.12, 1.5), (0.35, 0.12, 1.5), width=0.08, material="cotton",
                          across=(1, 0, 0), resolution=0.02))  # fmt: skip
    s.coupling.append({"source": "character", "target": "cloth", "mode": "one_way"})
    sim = Simulation(s)
    try:
        for _ in range(24):
            sim.step(1)
        p = sim.solvers["cloth"].positions("scarf")
        d = signed_distance(sim.solvers["character"], p)
        assert d.min() > -0.003  # riding on the skin as the arm lifts, not through it
        assert p[:, 2].max() > 1.5  # lifted with the arm (it rose 15 degrees past level)
    finally:
        sim.close()
