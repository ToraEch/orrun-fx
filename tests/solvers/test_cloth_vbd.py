# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth adapter on CPU with small meshes."""

import numpy as np
import pytest
import warp as wp

from orrunfx.cloth import materials
from orrunfx.coupling.interfaces import BoxColliders
from orrunfx.scene.scene import Attachment, Garment, Hardware, Panel, Scene, Seam, Settings, Strap
from orrunfx.solvers.cloth_vbd import BackendUnavailable, ClothSolver, backend_available

SUB = 24
DT = 1 / 24 / SUB


def run(c, frames):
    for _ in range(frames * SUB):
        c.step(DT)


def hanging(material="leather", buckle=None, length=0.0, start=(0, 0, 1.0), end=(0, 0, 0.8), substeps=SUB):
    s = Scene(settings=Settings(device="cpu"))
    s.straps.append(Strap("strap", start, end, width=0.025, material=material, resolution=0.0125))
    s.attachments.append(Attachment("strap", "start", "world", length=length))
    if buckle:
        e = np.array(end, float)
        s.hardware.append(Hardware("buckle", tuple(e + (0, 0, -0.02)), (0.025, 0.004, 0.02), material=buckle))
        s.attachments.append(Attachment("strap", "end", "buckle"))
    c = ClothSolver(substeps=substeps)
    c.build(s, "cpu")
    return c


def test_backends():
    assert backend_available("vbd")[0]
    ok, why = backend_available("nedo")
    assert not ok and "NeDO" in why
    with pytest.raises(BackendUnavailable):
        ClothSolver(backend="nedo")
    with pytest.raises(BackendUnavailable, match="unknown"):
        ClothSolver(backend="magic")


def test_mass_from_areal_density():
    c = hanging()
    m = c.model.particle_mass.numpy()
    o = c.objects["strap"]
    pinned = m[o["start"] : o["start"] + o["count"]] == 0
    assert pinned.sum() == 3  # the start row
    # areal density x area, counting the mass the pin removed
    total = materials.sheet("leather").areal_density * 0.025 * 0.2
    assert m.sum() == pytest.approx(total * (1 - pinned.sum() / o["count"]), rel=0.1)


def test_hardware_mass_from_material():
    c = hanging(buckle="brass")
    assert c.model.body_mass.numpy()[c.body_of["buckle"]] == pytest.approx(8500.0 * 0.05 * 0.008 * 0.04, rel=1e-4)


def test_heavy_buckle_hangs_and_stays_pinned():
    c = hanging(buckle="brass")
    run(c, 24)
    z = c.hardware_transform("buckle")[2]
    assert z == pytest.approx(0.78, abs=0.02)
    assert c.attachment_error() < 1e-3
    assert c.max_stretch("strap") < 0.02
    assert np.isfinite(c.positions()).all()


def test_riveted_patch_pins_more_than_hinge():
    c = hanging()
    assert len(c.select("strap", "start", 0.0)) == 3
    assert len(c.select("strap", "start", 0.02)) == 2 * 3  # rows at v = 0 and 0.0125
    with pytest.raises(ValueError):
        c.select("strap", "middle")


def test_bending_stiffness_holds_a_cantilever():
    """A horizontal strip clamped at one end: stiff leather droops less than silk."""
    tips = {}
    for mat in ("leather", "silk"):
        c = hanging(mat, start=(0, 0, 1.0), end=(0.075, 0, 1.0), length=0.02)
        run(c, 36)
        tips[mat] = c.positions("strap")[c.select("strap", "end")][:, 2].mean() - 1.0
    assert tips["silk"] < -0.045  # silk just hangs (0.05 m beyond the clamp)
    # VBD under-converges on stiff bending at this substep count (docs/CLOTH.md), so the margin is small
    assert tips["leather"] > tips["silk"] + 0.002


def test_reaction_forces_carry_the_cloth_weight():
    """A sheet resting on a mirrored collider pushes it down with its weight."""
    s = Scene(settings=Settings(device="cpu"))
    s.rigid_boxes.append(__import__("orrunfx.scene.scene", fromlist=["RigidBox"]).RigidBox("table", (0, 0, 0.5), (0.3, 0.3, 0.05)))
    s.garments.append(Garment("sheet", [Panel("p", [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)], position=(0, 0, 0.57),
                                              material="denim")], resolution=0.05, sew_time=0.0))  # fmt: skip
    s.coupling.append({"source": "rigid", "target": "cloth", "mode": "lagged"})
    c = ClothSolver(substeps=SUB)
    c.build(s, "cpu")
    pose = BoxColliders(1, wp.array([wp.transform((0, 0, 0.5), wp.quat_identity())], dtype=wp.transform),
                        wp.array([wp.vec3(0.3, 0.3, 0.05)], dtype=wp.vec3),
                        wp.zeros(1, dtype=wp.spatial_vector), wp.array([0], dtype=wp.int32))  # fmt: skip
    # the pose sits on Warp's default device: CUDA on GPU machines, so this also covers cross-device colliders
    for _ in range(24):
        c.set_colliders("rigid", pose)
        run(c, 1)
        batch = c.reaction_forces("rigid")
    weight = c.model.particle_mass.numpy().sum() * 9.81
    f = batch.force.numpy()[0]
    assert f[2] == pytest.approx(-weight, rel=0.25)
    assert abs(f[0]) < 0.1 * weight and abs(f[1]) < 0.1 * weight
    assert c.positions("sheet")[:, 2].min() > 0.55 - 0.005


def test_mirror_moves_between_sync_points():
    s = Scene(settings=Settings(device="cpu"))
    s.rigid_boxes.append(__import__("orrunfx.scene.scene", fromlist=["RigidBox"]).RigidBox("b", (0, 0, 0.5), (0.1, 0.1, 0.1)))
    s.straps.append(Strap("s", (0, 0, 2.0), (0, 0, 1.9)))
    s.coupling.append({"source": "rigid", "target": "cloth", "mode": "one_way"})
    c = ClothSolver(substeps=SUB)
    c.build(s, "cpu")
    v = wp.array([wp.spatial_vector(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector)
    c.set_colliders("rigid", BoxColliders(1, wp.array([wp.transform((0, 0, 0.5), wp.quat_identity())], dtype=wp.transform),
                                          wp.array([wp.vec3(0.1, 0.1, 0.1)], dtype=wp.vec3), v, wp.array([0], dtype=wp.int32)))  # fmt: skip
    for _ in range(10):
        c.step(0.01)
    assert c.body_transforms()[c.body_of["b"]][0] == pytest.approx(0.1, abs=1e-5)
    assert c.reaction_forces("other") is None


def two_panel_bag(sew_time=0.3):
    sq = [(0, 0), (0.2, 0), (0.2, 0.2), (0, 0.2)]
    front = Panel("front", sq, position=(-0.1, -0.06, 1.0), rotation=(90, 0, 0))
    back = Panel("back", sq, position=(0.1, 0.06, 1.0), rotation=(90, 0, 180))
    seams = [Seam("front", 1, "back", 3), Seam("front", 3, "back", 1), Seam("front", 0, "back", 0)]
    return Garment("bag", [front, back], seams, resolution=0.04, sew_time=sew_time)


def test_sewing_closes_seams_without_flinging():
    s = Scene(settings=Settings(device="cpu"))
    s.garments.append(two_panel_bag())
    c = ClothSolver(substeps=SUB)
    c.build(s, "cpu")
    gap0 = c.seam_gap("bag")
    assert gap0 > 0.1 and c.sewing
    run(c, 8)  # 0.33 s, sewing just finished
    assert not c.sewing
    assert c.seam_gap("bag") < 0.003
    p = c.positions("bag")
    assert p[:, 2].max() < 1.25  # nothing thrown up while sewing (panel tops were at 1.2)
    assert c.stats()["objects"]["bag"]["seam_gap"] < 0.003


def test_garment_attachment_and_selection():
    s = Scene(settings=Settings(device="cpu"))
    s.garments.append(two_panel_bag())
    s.attachments.append(Attachment("bag", "front:2", "world"))
    c = ClothSolver(substeps=SUB)
    c.build(s, "cpu")
    assert len(c.select("bag", "front:2")) == len(c.objects["bag"]["edges"]["front"][2])
    assert len(c.select("bag", "front:2:0")) == 1
    for bad in ("front", "nope:1", "front:9"):
        with pytest.raises(ValueError):
            c.select("bag", bad)


def test_bad_attachment_target():
    s = Scene(settings=Settings(device="cpu"))
    s.straps.append(Strap("s", (0, 0, 1), (0, 0, 0.9)))
    s.attachments.append(Attachment("s", "start", "ghost"))
    with pytest.raises(ValueError, match="ghost"):
        ClothSolver().build(s, "cpu")


def test_reset_restores_start():
    c = hanging(buckle="steel")
    x0 = c.positions().copy()
    run(c, 4)
    assert not np.allclose(c.positions(), x0)
    c.reset()
    assert np.allclose(c.positions(), x0)
    st = c.stats()
    assert st["backend"] == "vbd" and "buckle" in st["hardware"] and st["objects"]["strap"]["kind"] == "strap"
    assert "tension" in st["objects"]["strap"]


@pytest.mark.slow
def test_heavy_buckle_loads_its_strap():
    """With enough substeps VBD converges: the strap carries the buckle's weight, a heavy buckle more."""
    t = {}
    for mat in ("brass", "plastic"):
        c = hanging(buckle=mat, substeps=96)
        for _ in range(24 * 96):
            c.step(1 / 24 / 96)
        w = c.model.body_mass.numpy()[c.body_of["buckle"]] * 9.81
        t[mat] = (c.strap_tension("strap"), w)
    assert t["brass"][0] == pytest.approx(t["brass"][1], rel=0.4)
    # the light strap still carries some unconverged residual stress (docs/CLOTH.md)
    assert t["brass"][0] - t["plastic"][0] > 0.6 * (t["brass"][1] - t["plastic"][1])
