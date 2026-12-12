import numpy as np
import pytest

from orrunfx.audio.acoustics.geometry import AcousticScene

try:  # on Windows, usd-core's DLLs clash with bpy's own USD once bpy is loaded in the same process
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
except ImportError as e:  # the plain test matrix (no bpy) runs these
    pytest.skip(f"usd-core not importable here: {e}", allow_module_level=True)


def stage(tmp_path, up="Z", mpu=1.0):
    p = tmp_path / "set.usda"
    st = Usd.Stage.CreateNew(str(p))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z if up == "Z" else UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, mpu)
    return st, p


def quad(st, path, pts):
    m = UsdGeom.Mesh.Define(st, path)
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    return m


def test_sim_ready_physics_binding_and_camera(tmp_path):
    st, p = stage(tmp_path)
    floor = quad(st, "/World/floor", [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)])
    mat = UsdShade.Material.Define(st, "/World/Looks/PhysConcrete")
    mat.GetPrim().CreateAttribute("orrun:preset", Sdf.ValueTypeNames.String).Set("concrete")
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    wall = quad(st, "/World/wall", [(0, 0, 0), (0, 0, 2), (0, 4, 2), (0, 4, 0)])
    look = UsdShade.Material.Define(st, "/World/Looks/Brick_Old")
    UsdShade.MaterialBindingAPI.Apply(wall.GetPrim()).Bind(look)
    xf = UsdGeom.Xform.Define(st, "/World/moved")
    xf.AddTranslateOp().Set(Gf.Vec3d(10, 0, 0))
    q = quad(st, "/World/moved/glass_pane", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    q.GetPrim().CreateAttribute("orrun:acoustic", Sdf.ValueTypeNames.String).Set("glass")
    cam = UsdGeom.Camera.Define(st, "/World/cam")
    cam.AddTranslateOp().Set(Gf.Vec3d(1, 2, 1.5))
    spk = UsdGeom.Xform.Define(st, "/World/actor")
    spk.AddTranslateOp().Set(Gf.Vec3d(3, 3, 1.6))
    spk.GetPrim().CreateAttribute("orrun:soundSource", Sdf.ValueTypeNames.Bool).Set(True)
    st.Save()
    s = AcousticScene.load(p)
    mats = {m["label"]: m["material"] for m in s.summary()["materials"]}
    assert mats == {"concrete": "concrete", "Brick_Old": "brick", "glass": "glass"}
    assert len(s.triangles) == 6
    lo, hi = s.bounds()
    assert hi[0] == pytest.approx(11.0)
    assert s.listeners[0].position == pytest.approx((1, 2, 1.5)) and s.listeners[0].ahead == pytest.approx((0, 0, -1))
    assert s.sources[0].name == "actor"


def test_y_up_centimetre_stage_is_converted(tmp_path):
    st, p = stage(tmp_path, up="Y", mpu=0.01)
    quad(st, "/floor", [(0, 0, 0), (100, 0, 0), (100, 0, -100), (0, 0, -100)])  # Y-up floor, 1 m square
    quad(st, "/tall", [(0, 0, 0), (0, 300, 0), (0, 300, -10), (0, 0, -10)])
    st.Save()
    s = AcousticScene.load(p)
    lo, hi = s.bounds()
    assert hi[2] == pytest.approx(3.0) and hi[1] == pytest.approx(1.0) and lo[2] == pytest.approx(0.0)
    assert s.areas().sum() == pytest.approx(1.0 + 0.3)


def test_hidden_prims_are_skipped(tmp_path):
    st, p = stage(tmp_path)
    m = quad(st, "/a", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    m.MakeInvisible()
    quad(st, "/b", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    st.Save()
    assert len(AcousticScene.load(p).triangles) == 2


def test_triangle_fan_for_ngons(tmp_path):
    st, p = stage(tmp_path)
    m = UsdGeom.Mesh.Define(st, "/hex")
    ang = np.linspace(0, 2 * np.pi, 7)[:-1]
    m.CreatePointsAttr([(float(np.cos(a)), float(np.sin(a)), 0.0) for a in ang])
    m.CreateFaceVertexCountsAttr([6])
    m.CreateFaceVertexIndicesAttr(list(range(6)))
    st.Save()
    s = AcousticScene.load(p)
    assert len(s.triangles) == 4 and s.areas().sum() == pytest.approx(3 * np.sqrt(3) / 2)
