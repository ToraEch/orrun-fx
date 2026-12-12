# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuzz the MCP server through a real MCP client: wrong tools, wrong argument
names, wrong types, garbage values. Every call must come back as a result
(an error result is fine), never take the server down, and never hit an
internal error.
"""

from __future__ import annotations

import asyncio

from hypothesis import given, settings
from hypothesis import strategies as st
from mcp import Client
from orrunfx_strategies import SIM_RUNNING, command_call, garbage, nasty_text

from orrunfx_testing import examples
from orrunfx.core.commands import COMMANDS, Engine
from orrunfx.mcp.server import create_server


def _text(result) -> str:
    return " ".join(getattr(c, "text", "") for c in result.content)


def _as_mcp(kw: dict, name: str) -> dict:
    # the MCP wrapper takes **kwargs (object params, preset options, settings) as one "params" dict
    named = {"create_object": ("kind", "name"), "new_scene": ("preset",), "set_settings": ()}
    if name not in named:
        return kw
    out = {k: v for k, v in kw.items() if k in named[name]}
    extra = {k: v for k, v in kw.items() if k not in named[name]}
    if extra:
        out["params"] = extra
    return out


calls = st.one_of(
    st.tuples(st.sampled_from(COMMANDS), st.dictionaries(nasty_text, garbage, max_size=4)),  # wrong names/types
    st.tuples(nasty_text, st.dictionaries(nasty_text, garbage, max_size=2)),  # tools that do not exist
)


@settings(max_examples=examples(60))
@given(data=st.data())
def test_mcp_server_survives_anything(data):
    engine = Engine()
    engine.set_settings(device="cpu")
    engine.new_scene("fluid_tank_gate", spacing=0.1, device="cpu")
    server = create_server(engine)

    async def run():
        async with Client(server) as client:
            for _ in range(data.draw(st.integers(1, 8))):
                if data.draw(st.booleans()):
                    name, args = data.draw(calls, label="raw call")
                else:
                    name, kw = data.draw(command_call(engine, allow_files=False), label="call")
                    if name in SIM_RUNNING:
                        continue
                    args = _as_mcp(kw, name)
                try:
                    r = await client.call_tool(name, args)
                except Exception as e:  # protocol-level refusal (e.g. unknown tool) is fine, a crash is not
                    assert "internal error" not in str(e).lower(), e
                    continue
                if r.is_error:
                    msg = _text(r)
                    assert msg.strip(), f"{name}: error without a message"
                    assert msg.strip() != f"Error executing tool {name}", f"{name}: the reason was hidden from the agent"
                    assert "internal error" not in msg, msg
            r = await client.call_tool("describe_scene", {})  # still alive and answering
            assert not r.is_error

    asyncio.run(run())
