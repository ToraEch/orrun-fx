"""Audio2Face blendshape import onto shape keys, in a real Blender (bpy from PyPI)."""

import json

import pytest

from orrunfx.audio.voice.blender import a2f_import as A

bpy = pytest.importorskip("bpy")


def a2f_json(path, names, rows, fps=30):
    path.write_text(json.dumps({"exportFps": fps, "numFrames": len(rows), "facsNames": names, "weightMat": rows}))
    return path


@pytest.fixture
def head():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    o = bpy.context.object
    o.shape_key_add(name="Basis")
    for n in ("jawOpen", "mouthSmileLeft", "EyeBlinkLeft", "custom_jaw"):
        o.shape_key_add(name=n)
    bpy.context.scene.render.fps = 24
    bpy.context.scene.render.fps_base = 1.0
    return o


def value_at(o, key, frame):
    bpy.context.scene.frame_set(frame)
    return o.data.shape_keys.key_blocks[key].value


def test_arkit_list_is_the_52_names():
    assert len(A.ARKIT) == 52 == len(set(A.ARKIT))


@pytest.mark.parametrize("raw, want", [("JawOpen", "jawOpen"), ("blendShapes.jawOpen", "jawOpen"),
                                       ("BLENDSHAPES.JAWOPEN", "jawOpen"), ("a2f_cheekPuff", "cheekPuff"),
                                       ("  mouthClose ", "mouthClose"), ("tail_wag", "tail_wag")])
def test_canonical(raw, want):
    assert A.canonical(raw) == want


def test_json_import_resamples_30_to_24_fps(head, tmp_path):
    p = a2f_json(tmp_path / "a.json", ["jawOpen", "cheekPuff"], [[0, 0], [0.3, 0], [0.6, 0], [0.9, 0]])
    r = A.apply(head, A.load(p), start_frame=101)
    assert r["matched"] == ["jawOpen"] and r["missing"] == ["cheekPuff"]
    assert r["frames"] == 3  # 0.1 s of 30 fps data is 2.4 frames at 24 fps
    assert value_at(head, "jawOpen", 101) == pytest.approx(0.0, abs=1e-5)
    assert value_at(head, "jawOpen", 102) == pytest.approx(0.375, abs=1e-4)  # t=1/24 s is 1.25 source frames


def test_case_insensitive_match_and_name_map(head, tmp_path):
    p = a2f_json(tmp_path / "a.json", ["eyeBlinkLeft", "jawOpen", "mouthSmileLeft"], [[1, 1, 1], [1, 1, 1]])
    r = A.apply(head, A.load(p), name_map={"jawOpen": "custom_jaw", "mouthSmileLeft": None})
    assert set(r["matched"]) == {"EyeBlinkLeft", "custom_jaw"}
    assert "mouthSmileLeft" in r["missing"]
    r = A.apply(head, A.load(p), name_map=lambda n: n if n != "eyeBlinkLeft" else None)
    assert set(r["matched"]) == {"jawOpen", "mouthSmileLeft"}


def test_strength_and_clamping(head, tmp_path):
    p = a2f_json(tmp_path / "a.json", ["jawOpen"], [[1.4], [-0.3], [0.5]])
    A.apply(head, A.load(p), start_frame=1, strength=0.5)
    fc = head.data.shape_keys.animation_data.action
    assert fc is not None
    assert value_at(head, "jawOpen", 1) == pytest.approx(0.7, abs=1e-4)


def test_reimport_replaces_keys(head, tmp_path):
    p = a2f_json(tmp_path / "a.json", ["jawOpen"], [[0.2]] * 10, fps=24)
    A.apply(head, A.load(p), start_frame=1)
    p2 = a2f_json(tmp_path / "b.json", ["jawOpen"], [[0.9]] * 10, fps=24)
    A.apply(head, A.load(p2), start_frame=1)
    assert value_at(head, "jawOpen", 5) == pytest.approx(0.9, abs=1e-4)


def test_csv_with_timecode(head, tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("timeCode,blendShapes.JawOpen,blendShapes.MouthSmileLeft\n"
                 "2.0,0,0\n2.0333333,0.5,0.25\n2.0666667,1,0.5\n")
    d = A.load(p)
    assert d["fps"] == pytest.approx(30, rel=1e-3) and d["start"] == pytest.approx(2.0)
    assert d["names"] == ["jawOpen", "mouthSmileLeft"]
    A.apply(head, d, start_frame=1)
    assert value_at(head, "jawOpen", 49) == pytest.approx(0.0, abs=1e-4)  # 2.0 s at 24 fps, from frame 1


@pytest.mark.parametrize("content, msg", [
    ({"facsNames": ["jawOpen"]}, "weightMat"),
    ({"facsNames": ["jawOpen", "x"], "weightMat": [[0.1]]}, "must have 2"),
    ({"something": 1}, "not an Audio2Face"),
])
def test_bad_json(tmp_path, content, msg):
    p = tmp_path / "a.json"
    p.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=msg):
        A.load(p)


def test_csv_without_frames(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("timeCode,jawOpen\n")
    with pytest.raises(ValueError, match="no frames"):
        A.load(p)


def test_mesh_without_shape_keys(tmp_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add()
    with pytest.raises(ValueError, match="no shape keys"):
        A.apply(bpy.context.object, {"fps": 30, "names": ["jawOpen"], "frames": [[1]]})


def test_empty_animation(head):
    assert A.apply(head, {"fps": 30, "names": ["jawOpen"], "frames": []})["frames"] == 0


def test_long_take(head, tmp_path):
    """A 3 minute monologue at 60 fps, all 52 channels."""
    rows = [[(i % 60) / 60] * 52 for i in range(60 * 180)]
    p = a2f_json(tmp_path / "long.json", list(A.ARKIT), rows, fps=60)
    r = A.apply(head, A.load(p))
    assert abs(r["frames"] - 180 * 24) <= 1
    assert len(r["matched"]) == 3
