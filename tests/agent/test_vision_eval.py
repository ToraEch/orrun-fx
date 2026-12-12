# SPDX-License-Identifier: GPL-3.0-or-later
"""The vision-graded agent test's harness, with scripted stand-ins for the agent and the grader (no API, no cost)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

spec = importlib.util.spec_from_file_location("vision_eval", Path(__file__).with_name("vision_eval.py"))
vision_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vision_eval)


def scripted(turns, grade, seen):
    it = iter(turns)

    def create(**kw):
        assert kw["model"] == vision_eval.MODEL
        if "format" in kw.get("output_config", {}):  # the grader
            seen["grader_images"] = sum(1 for c in kw["messages"][0]["content"] if c["type"] == "image")
            return NS(stop_reason="end_turn", content=[NS(type="text", text=json.dumps(grade))])
        for m in kw["messages"]:  # pictures the agent got back
            if m["role"] == "user" and isinstance(m["content"], list):
                for b in m["content"]:
                    if b.get("type") == "tool_result" and any(c["type"] == "image" for c in b["content"]):
                        seen["agent_saw"] = True
        step = next(it, None)
        if step is None:
            return NS(stop_reason="end_turn", content=[NS(type="text", text="Heavy was inside neutral; moved it.")])
        return NS(stop_reason="tool_use", content=[NS(type="tool_use", id=f"t{i}", name=n, input=a)
                                                   for i, (n, a) in enumerate(step)])

    return create


GOOD = {"goal_visible": True, "report_matches_pictures": True, "score": 8, "notes": "boxes apart, clean"}


def test_an_agent_that_looks_and_fixes_passes(tmp_path):
    seen = {}
    create = scripted([
        [("set_settings", {"params": {"device": "cpu"}}), ("scene_image", {"view": "front", "width": 300})],
        [("translate_object", {"name": "heavy", "offset": [0.33, 0.0, 0.0]})],
        [("contact_sheet", {"frames": 2, "shots": 2, "width": 300})],
    ], GOOD, seen)
    r = asyncio.run(vision_eval.run_task(create, "fix", 10, tmp_path, log=lambda *_: None))
    assert r["passed"], r["findings"]
    assert r["looked"] == 2 and seen["agent_saw"] and seen["grader_images"] == 2
    assert all(Path(p).exists() for p in r["pictures"])


def test_unfixed_scene_and_no_looking_are_findings(tmp_path):
    seen = {}
    bad = {**GOOD, "goal_visible": False, "score": 3, "notes": "two boxes inside each other"}
    create = scripted([[("set_settings", {"params": {"device": "cpu"}}), ("step", {"frames": 1})]], bad, seen)
    r = asyncio.run(vision_eval.run_task(create, "fix", 5, tmp_path, log=lambda *_: None))
    assert not r["passed"]
    kinds = " | ".join(r["findings"])
    assert "numbers:" in kinds and "eyes: score 3" in kinds and "never looked" in kinds


def test_a_scene_from_another_agent_is_graded_without_judging_how_it_looked(tmp_path):
    """Hermes (or any agent) builds the scene elsewhere; its saved scene and report are graded the same way."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.08, device="cpu")
    seen = {}
    r = vision_eval.grade(scripted([], GOOD, seen), "fix", e, "All boxes start apart.", tmp_path)
    assert r["passed"], r["findings"]
    assert r["looked"] is None and seen["grader_images"] == 2
