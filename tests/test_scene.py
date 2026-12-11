# SPDX-License-Identifier: GPL-3.0-or-later
from orrunfx.scene.presets import fluid_tank_gate
from orrunfx.scene.scene import RigidBox, Scene


def test_json_roundtrip(tmp_path):
    s = fluid_tank_gate()
    p = tmp_path / "scene.json"
    s.save(p)
    assert Scene.load(p) == s


def test_unique_names():
    s = Scene()
    s.add(RigidBox("a", (0, 0, 0), (1, 1, 1)))
    try:
        s.add(RigidBox("a", (0, 0, 0), (1, 1, 1)))
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate name accepted")
