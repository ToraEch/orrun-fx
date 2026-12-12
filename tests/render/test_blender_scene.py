# SPDX-License-Identifier: GPL-3.0-or-later
"""The Blender side: build and render a real cache. Needs Blender as a Python module (pip install bpy);
CI runs it in its own job (tests.yml, "Blender render"). Elsewhere it is skipped."""

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from orrunfx.core.cache import CacheRecorder  # noqa: E402
from orrunfx.render import blender_scene as bs  # noqa: E402
from orrunfx.scene.scene import FluidBlock, RigidBox, Scene, Tank  # noqa: E402


class FakeSim:
    def __init__(self, scene):
        self.scene, self.frame = scene, 0
        g = np.mgrid[0.1:0.5:0.05, 0.1:0.3:0.05, 0.02:0.15:0.05].reshape(3, -1).T.astype(np.float32)
        fluid = type("F", (), {"positions": lambda s: g + np.float32(0.01 * self.frame)})()
        rigid = type("R", (), {"body_transforms": lambda s: np.array(
            [[0.3, 0.2, 0.4 - 0.02 * self.frame, 0, 0, 0, 1], [0.15, 0.1, 0.1, 0, 0, 0.38268, 0.92388]], np.float32)})()
        self.solvers = {"rigid": rigid, "fluid": fluid}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    s = Scene(tank=Tank((0, 0, 0), (0.6, 0.4, 0.5)))
    s.rigid_boxes += [RigidBox("crate", (0.3, 0.2, 0.4), (0.05, 0.05, 0.05)), RigidBox("plank", (0.15, 0.1, 0.1), (0.08, 0.02, 0.02))]
    s.fluids.append(FluidBlock("water", (0, 0, 0), (0.6, 0.4, 0.2), spacing=0.05))
    sim, rec = FakeSim(s), CacheRecorder()
    for f in range(4):
        sim.frame = f
        rec.record(sim)
    path = tmp_path_factory.mktemp("c") / "shot.usda"
    rec.write_usda(path, s)
    return path


@pytest.mark.parametrize("text,expected", [
    ("all", [0, 1, 2, 3]), ("2", [2]), ("1-3", [1, 2, 3]), ("0-3x2", [0, 2]), ("3 1,1 9", [3, 1]),
])
def test_parse_frames(text, expected):
    assert bs.parse_frames(text, 0, 3) == expected


def test_build_and_render(cache, tmp_path):
    a = bs.args(["--cache", str(cache), "--out", str(tmp_path / "f_####"), "--frames", "2", "--samples", "4",
                 "--res", "64x36", "--device", "CPU", "--blend", str(tmp_path / "s.blend")])  # fmt: skip
    info = bs.build(a)
    assert (info["start"], info["end"], info["frames"]) == (0, 3, [2])
    assert info["fluids"] == 1 and info["boxes"] == 2 and info["device"] == "CPU"
    names = {o.name for o in bpy.data.objects}
    assert {"GlassFloor", "Floor", "Backdrop", "Camera", "Key"} <= names
    tank = next(o for o in bpy.data.objects if o.name.split(".")[0] == "tank")
    assert tank.hide_render  # the guide cube is rebuilt as glass, not rendered
    floor = bpy.data.objects["GlassFloor"]
    assert floor.dimensions.x == pytest.approx(0.6 + 2 * bs.GLASS_T, abs=1e-4)
    water = next(o for o in bpy.data.objects if o.type == "POINTCLOUD")
    bpy.context.scene.frame_set(2)
    geo = water.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    assert geo.mesh is not None and len(geo.mesh.vertices) > 100  # the points became a surface
    written = bs.render(a, info["frames"])
    assert written == [str(tmp_path / "f_0002.png")] and (tmp_path / "f_0002.png").stat().st_size > 1000
    assert (tmp_path / "s.blend").is_file()


def test_cache_without_tank_frames_the_fluid(tmp_path):
    s = Scene(tank=None)
    s.fluids.append(FluidBlock("water", (0, 0, 0), (0.6, 0.4, 0.2), spacing=0.05))
    sim, rec = FakeSim(s), CacheRecorder()
    sim.solvers.pop("rigid")
    rec.record(sim)
    rec.write_usda(tmp_path / "n.usda", s)
    info = bs.build(bs.args(["--cache", str(tmp_path / "n.usda"), "--out", str(tmp_path / "o"), "--device", "CPU"]))
    assert info["boxes"] == 0
    lo = bpy.data.objects["GlassFloor"].location
    assert 0.25 < lo.x < 0.35  # centred on the fluid's own bounds


CHARACTER_USDA = """#usda 1.0
(
    defaultPrim = "World"
    endTimeCode = 2
    metersPerUnit = 1
    startTimeCode = 1
    timeCodesPerSecond = 24
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "Hero"
    {
        def Mesh "Skin"
        {
            int[] faceVertexCounts = [3, 3, 3, 3]
            int[] faceVertexIndices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2]
            point3f[] points.timeSamples = {
                1: [(0, 0, 0), (0.4, 0, 0), (0.2, 0.35, 0), (0.2, 0.12, 1.7)],
                2: [(0, 0, 0.01), (0.4, 0, 0.01), (0.2, 0.35, 0.01), (0.2, 0.12, 1.71)],
            }
            texCoord2f[] primvars:st = [(0, 0), (1, 1), (1, 0), (0, 0), (1, 0), (0, 1), (1, 0), (1, 1), (0, 1), (0, 0), (0, 1), (1, 1)] (
                interpolation = "faceVarying"
            )
            uniform token subdivisionScheme = "none"
            bool orrunfx:collider = 1
            string orrunfx:role = "skin"
        }

        def Xform "Implants"
        {
            def Xform "neck_plug"
            {
                matrix4d xformOp:transform.timeSamples = {
                    1: ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) ),
                    2: ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0.01, 1) ),
                }
                uniform token[] xformOpOrder = ["xformOp:transform"]

                def Mesh "neck_plug"
                {
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                    point3f[] points = [(0.2, 0.2, 1.5), (0.22, 0.2, 1.5), (0.2, 0.22, 1.5)]
                }
            }
        }
    }

    def Xform "Cameras"
    {
        def Camera "face"
        {
            float focalLength = 50
            float horizontalAperture = 36
            float verticalAperture = 20.25
            matrix4d xformOp:transform = ( (1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0.2, -2, 1.5, 1) )
            uniform token[] xformOpOrder = ["xformOp:transform"]
        }
    }
}
"""


@pytest.fixture()
def character_cache(tmp_path):
    import json

    path = tmp_path / "hero.usda"
    path.write_text(CHARACTER_USDA)
    (tmp_path / "textures").mkdir()
    img = bpy.data.images.new("albedo", 8, 8)
    img.pixels.foreach_set([0.6, 0.4, 0.3, 1.0] * 64)
    img.filepath_raw = str(tmp_path / "textures" / "skin_albedo.1001.png")
    img.file_format = "PNG"
    img.save()
    look = {"skin": {"albedo": "textures/skin_albedo.<UDIM>.png", "sss_radius_mm": [3.67, 1.37, 0.68], "ior": 1.4},
            "implants": {"neck_plug": {"base_color": [0.56, 0.57, 0.58], "metallic": 1.0, "roughness": 0.22}}}  # fmt: skip
    (tmp_path / "hero.look.json").write_text(json.dumps(look))
    return path


def test_character_cache_gets_skin_implants_and_its_camera(character_cache, tmp_path):
    a = bs.args(["--cache", str(character_cache), "--out", str(tmp_path / "c_####"), "--frames", "2", "--samples", "2",
                 "--res", "48x27", "--device", "CPU", "--camera", "face"])  # fmt: skip
    info = bs.build(a)
    assert info["skins"] == 1 and info["implants"] == 1 and info["fluids"] == 0
    skin = next(o for o in bpy.data.objects if bs.base(o) == "Skin")
    mat = skin.data.materials[0]
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    assert bsdf.subsurface_method in ("RANDOM_WALK_SKIN", "RANDOM_WALK")
    assert bsdf.inputs["Subsurface Weight"].default_value == 1.0
    tex = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"]
    assert len(tex) == 1 and tex[0].image.source == "TILED"
    assert bsdf.inputs["Base Color"].is_linked
    plug = next(o for o in bpy.data.objects if bs.base(o) == "neck_plug" and o.type == "MESH")
    assert plug.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value == 1.0
    assert bs.base(bpy.context.scene.camera) == "face"
    assert {"Key", "Fill", "Rim", "Backdrop"} <= {o.name for o in bpy.data.objects}
    written = bs.render(a, info["frames"])
    assert (tmp_path / "c_0002.png").stat().st_size > 200 and len(written) == 1


def test_character_cache_without_a_camera_name_frames_the_body(character_cache, tmp_path):
    info = bs.build(bs.args(["--cache", str(character_cache), "--out", str(tmp_path / "o"), "--device", "CPU"]))
    assert info["skins"] == 1
    cam = bpy.context.scene.camera
    assert cam.name == "Camera" and cam.location.y < -1.0  # in front of the character (it faces -Y)


def test_unknown_camera_is_an_error(character_cache, tmp_path):
    with pytest.raises(RuntimeError, match="no camera"):
        bs.build(bs.args(["--cache", str(character_cache), "--out", str(tmp_path / "o"), "--device", "CPU", "--camera", "nope"]))
