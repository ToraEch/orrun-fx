# SPDX-License-Identifier: GPL-3.0-or-later
"""The agent skill stays true to the code, and an agent can do the whole job through MCP alone."""

import asyncio
import json
import re

import pytest
from mcp import Client

from orrunfx.agent import DESCRIPTION, GROUPS, guide, reference, skill_md
from orrunfx.agent.cli import main as skill_cli
from orrunfx.core.commands import COMMANDS
from orrunfx.core.nodegraph import NODE_TYPES
from orrunfx.mcp.server import create_server


def test_groups_cover_every_command_once():
    grouped = [n for names in GROUPS.values() for n in names]
    assert sorted(grouped) == sorted(COMMANDS), "every command belongs to exactly one tool group"


def test_skill_file_is_valid_and_complete():
    md = skill_md()
    head = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", md)
    assert head and head.group(1) == "orrun-fx" and len(DESCRIPTION) < 1024 and "<" not in DESCRIPTION
    ref = reference()
    for c in COMMANDS:
        assert f"`{c}(" in ref, f"{c} missing from the reference"
    for t in NODE_TYPES.values():
        assert f"(`{t.name}`)" in ref, f"node {t.name} missing from the reference"


def test_guide_only_names_real_tools_and_nodes():
    text = guide()
    for call in re.findall(r"`([a-z_]+)\(", text):
        assert call in COMMANDS, f"the guide mentions a tool that does not exist: {call}"
    for t in re.findall(r'type="([a-z_]+)"', text):
        assert t in NODE_TYPES, f"the guide mentions a node type that does not exist: {t}"


def recipe_calls():
    """Every tool call in the guide's recipes, in order, as (tool, arguments)."""
    calls = []
    for block in re.findall(r"```\n(.*?)```", guide(), flags=re.S):
        for line in block.splitlines():
            line = line.split("#")[0].strip()
            m = re.fullmatch(r"([a-z_]+)\((.*)\)", line)
            if m and m.group(1) in COMMANDS:
                calls.append((m.group(1), eval(f"dict({m.group(2)})", {"__builtins__": {"dict": dict}})))  # noqa: S307
    return calls


async def call(client, name, args):
    r = await client.call_tool(name, args)
    assert not r.is_error, f"{name}({args}) failed: {r.content[0].text if r.content else ''}"
    return r.structured_content.get("result", r.structured_content) if r.structured_content else None


def test_every_recipe_in_the_guide_runs_through_mcp():
    async def run():
        async with Client(create_server()) as c:
            await call(c, "set_settings", {"params": {"device": "cpu"}})
            for name, args in recipe_calls():
                if name == "step":
                    args = {"frames": 1}  # the recipes' long runs are covered by the gate test below
                if name == "new_scene":
                    args.setdefault("params", {})
                await call(c, name, args)
                if name == "new_scene":
                    await call(c, "set_settings", {"params": {"device": "cpu"}})
            graph = await call(c, "describe_graph", {})
            return {n["id"] for n in graph["nodes"]}

    ids = asyncio.run(run())
    assert {"crate", "row", "rigid_solver", "fluid_solver", "output"} <= ids
    assert len(recipe_calls()) >= 15


def test_errors_reach_the_agent_with_the_reason():
    async def run():
        async with Client(create_server()) as c:
            r = await c.call_tool("get_object", {"name": "ghost"})
            assert r.is_error and "no object named 'ghost'" in r.content[0].text
            await call(c, "new_scene", {"preset": "fluid_tank_gate", "params": {"spacing": 0.1}})
            r = await c.call_tool("set_param", {"name": "heavy", "param": "density", "value": -5})
            assert r.is_error and "outside its limits" in r.content[0].text
            r = await c.call_tool("connect", {"source": "heavy", "output": "objects", "target": "output",
                                              "input": "solvers"})
            assert r.is_error and "cannot wire" in r.content[0].text

    asyncio.run(run())


def test_agent_runs_the_gate_through_mcp_alone():
    """The end-to-end check each release runs with Claude and Hermes, here with an in-process client."""

    async def run():
        async with Client(create_server()) as c:
            res = await c.list_resources()
            assert "orrunfx://skill" in [str(r.uri) for r in res.resources]
            skill = await c.read_resource("orrunfx://skill")
            assert "Z is up" in skill.contents[0].text
            await call(c, "new_scene", {"preset": "fluid_tank_gate", "params": {"spacing": 0.08, "device": "cpu"}})
            stats = await call(c, "step", {"frames": 48})
            return stats["rigid"]["bodies"]

    bodies = asyncio.run(run())
    z = {k: v["position"][2] for k, v in bodies.items()}
    assert z["light"] > z["neutral"] > z["heavy"], z


def test_tool_groups_load_a_subset():
    tools = asyncio.run(create_server(groups=["run", "history"]).list_tools())
    assert sorted(t.name for t in tools) == sorted(GROUPS["run"] + GROUPS["history"])
    with pytest.raises(ValueError, match="unknown tool groups"):
        create_server(groups=["teleport"])


def test_install_and_config(tmp_path, capsys):
    assert skill_cli(["install", "--dir", str(tmp_path / "a"), "--dir", str(tmp_path / "b")]) == 0
    for d in "ab":
        assert (tmp_path / d / "orrun-fx" / "SKILL.md").read_text(encoding="utf-8") == skill_md()
    capsys.readouterr()
    skill_cli(["mcp-config"])
    cfg = json.loads(capsys.readouterr().out)
    assert "orrun-fx" in cfg["mcpServers"]
    skill_cli(["print"])
    assert capsys.readouterr().out == skill_md()


def test_hermes_home_follows_hermes(monkeypatch, tmp_path):
    from orrunfx.agent import cli

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    assert cli.targets()["hermes"] == tmp_path / "hh" / "skills"
    monkeypatch.delenv("HERMES_HOME")
    monkeypatch.setattr(cli, "_windows", lambda: True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert cli.targets()["hermes"] == tmp_path / "local" / "hermes" / "skills"


def test_hermes_config_is_yaml_for_mcp_servers(capsys):
    skill_cli(["mcp-config", "--hermes"])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == "mcp_servers:" and lines[1] == "  orrun-fx:" and lines[2].startswith("    command: ")
    assert "\\" not in lines[2] and "timeout: 600" in out
