# SPDX-License-Identifier: GPL-3.0-or-later
import asyncio

import pytest

from orrunfx.core.commands import COMMANDS, CommandError, Engine
from orrunfx.mcp.server import create_server


def test_mcp_exposes_every_command():
    server = create_server()
    tools = asyncio.run(server.list_tools())
    assert sorted(t.name for t in tools) == sorted(COMMANDS)


def test_edit_scene_through_commands():
    e = Engine()
    e.set_tank([0, 0, 0], [1, 1, 1])
    e.create_object("rigid_box", "crate", position=[0.5, 0.5, 0.5], half_extents=[0.1, 0.1, 0.1])
    e.set_param("crate", "density", 500.0)
    assert e.get_param("crate", "density") == 500.0
    with pytest.raises(CommandError):
        e.set_param("crate", "colour", 1)
    with pytest.raises(CommandError):
        e.create_object("rigid_box", "crate", position=[0, 0, 0], half_extents=[1, 1, 1])
    e.delete_object("crate")
    assert e.describe_scene()["rigid_boxes"] == []


def test_rigid_only_scene_falls_and_rests():
    e = Engine()
    e.set_settings(device="cpu")
    e.set_tank([0, 0, 0], [1, 1, 1])
    e.create_object("rigid_box", "crate", position=[0.5, 0.5, 0.5], half_extents=[0.1, 0.1, 0.1])
    stats = e.step(24)
    z = stats["rigid"]["bodies"]["crate"]["position"][2]
    assert z == pytest.approx(0.1, abs=0.01)


def test_cloth_objects_through_commands(tmp_path):
    e = Engine()
    e.create_object("animated_box", "body", half_extents=[0.1, 0.1, 0.2],
                    keys=[{"time": 0, "position": [0, 0, 1]}, {"time": 1, "position": [0.2, 0, 1], "rotation": [0, 0, 10]}])  # fmt: skip
    e.create_object("garment", "cape", panels=[{"name": "p", "outline": [[0, 0], [0.3, 0], [0.3, 0.3], [0, 0.3]],
                    "position": [-0.15, -0.12, 0.9], "rotation": [90, 0, 0], "material": "silk"}], resolution=0.05)  # fmt: skip
    e.create_object("strap", "belt", start=[0.11, 0, 1], end=[0.3, 0, 1], material="leather")
    e.create_object("hardware", "buckle", position=[0.32, 0, 1], half_extents=[0.02, 0.02, 0.004], material="brass")
    e.attach("belt", "start", "body", length=0.02)
    e.attach("belt", "end", "buckle")
    e.attach("cape", "p:2", "body", stiffness=500.0)
    e.set_coupling("anim", "cloth", "one_way")
    obj = e.get_object("cape")
    assert obj["kind"] == "garment" and obj["panels"][0]["outline"][1] == [0.3, 0]
    assert len(e.describe_scene()["attachments"]) == 3
    assert "brass" in e.list_materials()["rigid"]
    e.set_param("cape", "panels", [{"name": "p", "outline": [[0, 0], [0.2, 0], [0.2, 0.2]], "material": "denim"}])
    assert e.get_object("cape")["panels"][0]["material"] == "denim"
    e.save_scene(tmp_path / "s.json")
    e2 = Engine()
    e2.load_scene(tmp_path / "s.json")
    assert e2.scene == e.scene
    e.detach("cape")
    assert len(e.scene.attachments) == 2
    e.delete_object("buckle")
    assert all(a.target != "buckle" for a in e.scene.attachments)


def test_cloth_command_errors():
    e = Engine()
    with pytest.raises(CommandError, match="unknown sheet"):
        e.create_object("strap", "s", start=[0, 0, 1], end=[0, 0, 0.5], material="unobtainium")
    e.create_object("strap", "s", start=[0, 0, 1], end=[0, 0, 0.5])
    with pytest.raises(CommandError, match="unknown rigid"):
        e.create_object("hardware", "h", position=[0, 0, 0], half_extents=[1, 1, 1], material="cheese")
    with pytest.raises(CommandError, match="unknown sheet"):
        e.set_param("s", "material", "cheese")
    assert e.get_object("s")["material"] == "leather"
    e.create_object("rigid_box", "crate", position=[0, 0, 0], half_extents=[1, 1, 1])
    with pytest.raises(CommandError, match="not a garment or strap"):
        e.attach("crate", "start")
    with pytest.raises(CommandError):
        e.attach("s", "start", "nobody")


def test_cloth_preset_builds_and_steps():
    e = Engine()
    e.new_scene("cloth_gate", device="cpu", resolution=0.06, motion=False)
    st = e.step(1)
    assert st["cloth"]["sewing"] and set(st["cloth"]["hardware"]) == {"buckle_right", "buckle_left"}
    assert "torso" in st["anim"]["bodies"]
