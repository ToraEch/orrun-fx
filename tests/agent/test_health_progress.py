# SPDX-License-Identifier: GPL-3.0-or-later
"""Agents hear how a simulation is doing: sim_health verdicts, and progress while long commands run."""

from __future__ import annotations

import asyncio

from mcp import Client

from orrunfx.core import progress
from orrunfx.core.commands import Engine
from orrunfx.mcp import live
from orrunfx.mcp.server import create_server


def gate(**kw):
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1, device="cpu", **kw)
    return e


def test_not_built_says_so():
    e = gate()
    assert e.sim_health()["verdict"] == "not built"


def test_a_good_run_is_ok_and_has_numbers():
    e = gate()
    e.step(6)
    h = e.sim_health()
    assert h["verdict"] == "ok", h["issues"]
    assert h["frame"] == 6 and h["solvers"]["fluid"]["particles"] > 0
    assert set(h["solvers"]["rigid"]["bodies"]) == {"light", "neutral", "heavy"}


def test_a_body_through_the_floor_is_a_problem_with_a_hint():
    e = gate()
    e.step(1)
    rigid = e.sim.solvers["rigid"]
    q = rigid.state_0.body_q.numpy()
    q[2, 2] = -1.0  # heavy, a metre under the floor
    rigid.state_0.body_q.assign(q)
    h = e.sim_health()
    assert h["verdict"] == "problem"
    hit = [i for i in h["issues"] if i["object"] == "heavy" and "floor" in i["what"]]
    assert hit and hit[0]["hint"]


def test_leaked_fluid_is_a_problem():
    e = gate()
    e.step(1)
    f = e.sim.solvers["fluid"]
    x = f.x.numpy()
    x[: len(x) // 4, 0] += 10.0  # a quarter of the water outside the tank
    f.x.assign(x)
    h = e.sim_health()
    assert any("leaked" in i["what"] for i in h["issues"]) and h["verdict"] == "problem"


def test_step_reports_progress_per_frame():
    e = gate()
    seen = []
    with progress.reporting(lambda d, t, m: seen.append((d, t))):
        e.step(4)
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]
    seen.clear()
    with progress.reporting(lambda d, t, m: seen.append((d, t, m))):
        e.contact_sheet(frames=3, shots=2, width=300)
    assert [s[:2] for s in seen] == [(1, 3), (2, 3), (3, 3)] and "contact sheet" in seen[-1][2]


def test_mcp_clients_get_progress_notifications_and_no_ctx_argument():
    got = []

    async def on_progress(done, total, message):
        got.append((done, total))

    async def run():
        async with Client(create_server()) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert "ctx" not in tools["step"].input_schema.get("properties", {})
            await c.call_tool("new_scene", {"preset": "fluid_tank_gate", "params": {"spacing": 0.1, "device": "cpu"}})
            r = await c.call_tool("step", {"frames": 3}, progress_callback=on_progress)
            assert not r.is_error
            r = await c.call_tool("sim_health", {})
            assert r.structured_content["result"]["verdict"] == "ok"

    asyncio.run(run())
    assert got and got[-1] == (3.0, 3.0)


def test_live_calls_pass_the_apps_progress_on(tmp_path):
    state = {}

    def dispatch(name, args):
        import time

        for k in range(1, 4):
            state["p"] = {"command": name, "done": k, "total": 3, "message": f"frame {k}"}
            time.sleep(0.4)
        state["p"] = None
        return {"ok": True}

    s = live.LiveServer(dispatch, path=tmp_path / "live.json")
    s.progress = lambda: state.get("p")
    s.start()
    try:
        seen = []
        with progress.reporting(lambda d, t, m: seen.append(d)):
            assert live.find_live(tmp_path / "live.json").call("step", {"frames": 3}) == {"ok": True}
        assert seen and seen == sorted(seen) and set(seen) <= {1, 2, 3}
    finally:
        s.stop()


def test_boxes_that_start_inside_each_other_are_a_problem():
    e = gate()
    e.translate_object("heavy", [-0.33, 0.0, 0.0])  # heavy now starts inside neutral
    e.step(1)
    h = e.sim_health()
    assert h["verdict"] == "problem"
    assert any(i["object"] == "neutral+heavy" and "start inside" in i["what"] for i in h["issues"])
