# SPDX-License-Identifier: GPL-3.0-or-later
"""Sim-ready USD: solid parts, physics materials and UsdPhysics joints (with break forces) come in as
breakables and joints that hold and break like the file says."""

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.destruction.usd_import import load_sim_ready  # noqa: E402


def _cube(stage, path, centre, half, rigid=True, material=None):
    m = UsdGeom.Mesh.Define(stage, path)
    c, h = np.asarray(centre, float), np.asarray(half, float)
    pts = [tuple(c + h * np.array([sx, sy, sz])) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    if rigid:
        UsdPhysics.RigidBodyAPI.Apply(m.GetPrim())
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    return m


def _model(tmp_path, seam_per_metre=1e6, y_up=False):
    stage = Usd.Stage.CreateNew(str(tmp_path / "rig.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    glass = UsdShade.Material.Define(stage, "/Looks/Glass")
    UsdPhysics.MaterialAPI.Apply(glass.GetPrim()).CreateDensityAttr(2400.0)
    glass.GetPrim().CreateAttribute("orrun:preset", Sdf.ValueTypeNames.String).Set("glass")
    _cube(stage, "/Rig/Beam", (0, 0, 2.0), (0.5, 0.05, 0.05), rigid=False)  # does not move: held in place
    _cube(stage, "/Rig/Pane", (0, 0, 1.75), (0.5, 0.01, 0.2), material=glass)
    _cube(stage, "/Rig/Flap", (0.7, 0, 1.75), (0.2, 0.01, 0.2))
    shell = _cube(stage, "/Rig/Skin", (0, 1.0, 1.0), (0.2, 0.2, 0.001))
    shell.GetPrim().CreateAttribute("orrun:form", Sdf.ValueTypeNames.String).Set("shell")
    w = UsdPhysics.FixedJoint.Define(stage, "/Rig/Seam")
    w.CreateBody0Rel().SetTargets(["/Rig/Pane"])
    w.CreateBody1Rel().SetTargets(["/Rig/Beam"])
    w.GetPrim().CreateAttribute("orrun:jointKind", Sdf.ValueTypeNames.String).Set("weld")
    w.GetPrim().CreateAttribute("orrun:breakForcePerMetre", Sdf.ValueTypeNames.Float).Set(seam_per_metre)
    h = UsdPhysics.RevoluteJoint.Define(stage, "/Rig/Hinge")
    h.CreateBody0Rel().SetTargets(["/Rig/Pane"])
    h.CreateBody1Rel().SetTargets(["/Rig/Flap"])
    h.CreateAxisAttr("Z")
    h.CreateLocalPos0Attr(Gf.Vec3f(0.5, 0.0, 1.75))  # body frame = world here (points not moved)
    h.CreateBreakForceAttr(5000.0)
    stage.GetRootLayer().Save()
    return str(tmp_path / "rig.usda")


def test_parts_materials_and_joints_come_in_from_the_usd(tmp_path):
    model = load_sim_ready(_model(tmp_path))
    names = {b.name: b for b in model.breakables}
    assert set(names) == {"Beam", "Pane", "Flap"}
    assert names["Pane"].material == "glass" and names["Pane"].density == 2400.0
    assert any("Skin" in s and "D4" in s for s in model.skipped)
    joints = {j.name: j for j in model.joints}
    assert joints["Beam_held"].b == "world" and joints["Beam_held"].kind == "fixed"
    assert joints["Seam"].kind == "weld" and joints["Seam"].point is None and joints["Seam"].force_per_metre == 1e6
    hinge = joints["Hinge"]
    assert hinge.kind == "hinge" and hinge.break_force == 5000.0
    assert np.allclose(hinge.point, (0.5, 0.0, 1.75)) and np.allclose(np.abs(hinge.axis), (0, 0, 1))


def test_an_imported_rig_holds_and_a_weak_weld_seam_lets_go(tmp_path):
    e = Engine()
    e.new_scene()
    out = e.import_sim_ready(_model(tmp_path))
    assert set(out["parts"]) == {"Beam", "Pane", "Flap"} and out["skipped"]
    e.step(12)
    st = {j["name"]: j for j in e.list_joints()}
    assert st["Seam"]["broken"] == 0 and st["Seam"]["bonds"] > 4
    pane = e.sim.solvers["rigid"].piece_transforms("Pane")[0]
    assert abs(pane[2] - 1.75) < 5e-3

    weak = Engine()
    weak.new_scene()
    weak.import_sim_ready(_model(tmp_path, seam_per_metre=10.0), prefix="w_")
    weak.step(12)
    st = {j["name"]: j for j in weak.list_joints()}
    assert st["w_Seam"]["broken"] == st["w_Seam"]["bonds"]
    assert weak.sim.solvers["rigid"].piece_transforms("w_Pane")[0][2] < 1.5  # pane and flap fall


def test_joint_commands_check_their_input_and_undo(tmp_path):
    e = Engine()
    e.new_scene()
    e.create_object("rigid_box", "a", position=[0, 0, 1.0], half_extents=[0.1, 0.1, 0.1])
    with pytest.raises(CommandError, match="kind"):
        e.add_joint("j", "a", kind="rope")
    e.add_joint("j", "a", kind="bolt", point=[0, 0, 1.1], break_force=1e5)
    with pytest.raises(CommandError, match="already"):
        e.add_joint("j", "a")
    with pytest.raises(CommandError, match="names already"):
        e.import_sim_ready(_model(tmp_path)) and e.import_sim_ready(_model(tmp_path))
    e.step(2)
    assert e.list_joints()[0]["broken"] == 0
    e.save_scene(str(tmp_path / "s.json"))
    e2 = Engine()
    e2.load_scene(str(tmp_path / "s.json"))
    assert {j["name"] for j in e2.list_joints()} >= {"j", "Seam", "Hinge"}
    e.delete_object("a")
    assert "j" not in {j["name"] for j in e.list_joints()}
    e.undo()
    assert "j" in {j["name"] for j in e.list_joints()}
    e.remove_joint("j")
    with pytest.raises(CommandError, match="no joint"):
        e.remove_joint("j")
