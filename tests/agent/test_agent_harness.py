# SPDX-License-Identifier: GPL-3.0-or-later
"""The AI tester's harness, driven by a scripted stand-in for Claude (no API key, no cost):
tool calls reach the real MCP server, and real problems become findings."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

spec = importlib.util.spec_from_file_location("agent_tester", Path(__file__).with_name("agent_tester.py"))
agent_tester = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_tester)


def scripted(turns):
    it = iter(turns)

    def create(**kw):
        assert kw["model"] == agent_tester.MODEL and kw["tools"]
        step = next(it, None)
        if step is None:
            return NS(stop_reason="end_turn", content=[NS(type="text", text="Done. Nothing else to report.")])
        return NS(stop_reason="tool_use", content=[
            NS(type="tool_use", id=f"t{i}", name=n, input=a) for i, (n, a) in enumerate(step)])

    return create


def test_harness_runs_tools_and_reports_clean(tmp_path):
    create = scripted([
        [("new_scene", {"preset": "heavy_splash", "params": {"spacing": 0.1, "device": "cpu"}})],
        [("step", {"frames": 1}), ("set_param", {"name": "block", "param": "density", "value": -5})],
        [("undo", {}), ("get_history", {})],
    ])
    report = asyncio.run(agent_tester.explore(create, 10, tmp_path, log=lambda *_: None))
    assert report["tool_calls"] == 5
    assert report["findings"] == []
    assert "Nothing else" in report["summary"]


def test_harness_turns_internal_errors_into_findings(tmp_path, monkeypatch):
    from orrunfx.core.commands import Engine

    def broken(self, *a, **k):
        raise ZeroDivisionError("boom")

    monkeypatch.setattr(Engine, "_find", broken)  # every object lookup now hits a "bug"
    create = scripted([[("new_scene", {"preset": "heavy_splash"}), ("get_object", {"name": "block"})]])
    report = asyncio.run(agent_tester.explore(create, 5, tmp_path, log=lambda *_: None))
    assert [f["kind"] for f in report["findings"]] == ["internal error"]
