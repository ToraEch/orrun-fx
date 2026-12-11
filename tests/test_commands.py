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
