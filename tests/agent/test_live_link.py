# SPDX-License-Identifier: GPL-3.0-or-later
"""The live link: agents work on the scene open in the app, through the same MCP tools.

The server and client are tested without Qt first (any dispatch function), then through the MCP server
an agent actually talks to, then inside a real MainWindow (tests/app/test_agent_panel.py)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import urllib.request

import pytest
from mcp import Client

from orrunfx.core.commands import COMMANDS, CommandError, Engine
from orrunfx.mcp import live
from orrunfx.mcp.server import create_server


@pytest.fixture
def served(tmp_path):
    """A LiveServer in front of a plain engine (what the app does, minus Qt)."""
    engine = Engine()
    engine.set_settings(device="cpu")
    calls = []

    def dispatch(name, args):
        calls.append(name)
        engine.actor = "Agent"
        try:
            return getattr(engine, name)(**args)
        finally:
            engine.actor = ""

    s = live.LiveServer(dispatch, path=tmp_path / "live.json").start()
    yield s, engine, calls
    s.stop()


def test_discovery_file_is_private_and_removed_on_stop(tmp_path):
    s = live.LiveServer(lambda n, a: None, path=tmp_path / "live.json").start()
    d = json.loads((tmp_path / "live.json").read_text())
    assert d["port"] == s.port and d["token"] == s.token and d["pid"] == os.getpid()
    if sys.platform != "win32":
        assert stat.S_IMODE((tmp_path / "live.json").stat().st_mode) == 0o600
    s.stop()
    assert not (tmp_path / "live.json").exists()


def test_commands_run_on_the_apps_engine(served, tmp_path):
    s, engine, calls = served
    c = live.find_live(tmp_path / "live.json")
    assert c is not None and c.info()["app"] == "orrun-fx"
    c.call("new_scene", {"preset": "fluid_tank_gate", "spacing": 0.1})
    assert "heavy" in engine.scene.object_names() and calls == ["new_scene"]
    assert engine.get_history()["undo"][-1].startswith("Agent: new scene")
    assert c.call("get_param", {"name": "heavy", "param": "density"}) > 0


def test_refusals_and_bad_calls_come_back_with_the_reason(served, tmp_path):
    s, _engine, _ = served
    c = live.find_live(tmp_path / "live.json")
    with pytest.raises(CommandError, match="no object named 'ghost'"):
        c.call("get_object", {"name": "ghost"})
    with pytest.raises(CommandError, match="unknown tool"):
        c.call("rm_rf", {})
    with pytest.raises(CommandError, match="bad arguments"):
        c.call("get_object", {"nom": "x"})


def test_wrong_token_and_wrong_paths_are_refused(served):
    s, *_ = served
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def status(path, token, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{s.port}{path}", data=body,
                                     headers={"Authorization": f"Bearer {token}"})
        try:
            return opener.open(req, timeout=5).status
        except urllib.error.HTTPError as e:
            return e.code

    assert status("/info", "nope") == 401
    assert status("/call", "nope", b'{"name": "describe_scene"}') == 401
    assert status("/elsewhere", s.token) == 404
    assert status("/call", s.token, b"not json") == 400
    assert status("/info", s.token) == 200
    assert s.calls == 0  # nothing refused at the door reached the engine


def test_no_app_means_headless(tmp_path):
    assert live.find_live(tmp_path / "missing.json") is None
    (tmp_path / "stale.json").write_text(json.dumps({"port": 9, "token": "x"}))  # an app that crashed
    assert live.find_live(tmp_path / "stale.json") is None
    e = live.AutoEngine("auto", path=tmp_path / "missing.json")
    assert not e.live and e.live_status()["app_open"] is False
    with pytest.raises(CommandError, match="no running orrun-fx app"):
        live.AutoEngine("live", path=tmp_path / "missing.json")


def test_remote_engine_keeps_every_tools_signature(served, tmp_path):
    import inspect

    remote = live.RemoteEngine(live.find_live(tmp_path / "live.json"))
    for name in COMMANDS:
        want = list(inspect.signature(getattr(Engine(), name)).parameters)
        assert list(inspect.signature(getattr(remote, name)).parameters) == want, name


def test_mcp_tools_reach_the_app_and_attach_later(tmp_path):
    """An agent started before the app opened works headless, then attach_live moves it onto the app."""
    path = tmp_path / "live.json"
    auto = live.AutoEngine("auto", path=path)
    assert not auto.live
    engine = Engine()
    engine.set_settings(device="cpu")

    def dispatch(name, args):
        return getattr(engine, name)(**args)

    async def run():
        async with Client(create_server(auto)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert {"live_status", "attach_live", "new_scene"} <= names
            r = await c.call_tool("attach_live", {})
            assert r.is_error and "no running orrun-fx app" in r.content[0].text
            server = live.LiveServer(dispatch, path=path).start()
            try:
                r = await c.call_tool("attach_live", {})
                assert not r.is_error and r.structured_content["result"]["live"] is True
                r = await c.call_tool("new_scene", {"preset": "fluid_tank_gate", "params": {"spacing": 0.1}})
                assert not r.is_error
                r = await c.call_tool("set_param", {"name": "heavy", "param": "density", "value": -5})
                assert r.is_error and "outside its limits" in r.content[0].text
            finally:
                server.stop()
            r = await c.call_tool("describe_scene", {})
            assert r.is_error and "stopped answering" in r.content[0].text  # the app closed: said plainly

    asyncio.run(run())
    assert "heavy" in engine.scene.object_names()  # the work landed in the app's engine, not a private one
