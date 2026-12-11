# SPDX-License-Identifier: GPL-3.0-or-later
"""MCP server: every command of the command API becomes an MCP tool.

Run with ``python -m orrunfx.mcp`` (stdio transport), then add it to an MCP
client such as Claude Desktop.
"""

from __future__ import annotations

import functools
import inspect

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..core.commands import COMMANDS, CommandError, Engine

INSTRUCTIONS = (
    "orrun-fx simulation engine. Build a scene (new_scene with a preset, or set_tank + "
    "create_object + set_coupling), then step frames and read get_scene_stats. "
    "The scene is cooked from a node graph: describe_node_types lists the nodes, describe_graph shows the graph, "
    "and create_node / connect / set_node_param build procedural setups (for example rigid_box -> array -> "
    "rigid_solver makes a row of boxes). Wire a new node's input before its output. "
    "Units are metres, kilograms and seconds; Z is up."
)


def create_server(engine: Engine | None = None) -> MCPServer:
    engine = engine or Engine()
    server = MCPServer(name="orrun-fx", instructions=INSTRUCTIONS)
    for name in COMMANDS:
        method = getattr(engine, name)
        server.add_tool(_wrap(method), name=name, description=inspect.getdoc(method) or name)
    server.engine = engine  # type: ignore[attr-defined]
    return server


def _wrap(method):
    """Expose a bound method as a plain function with the same signature.

    ``**kwargs`` parameters (create_object's object parameters, new_scene's
    options, set_settings' values) become an explicit ``params`` dict, since
    MCP tools take named arguments only.
    """
    sig = inspect.signature(method)
    params = [p for p in sig.parameters.values() if p.kind is not p.VAR_KEYWORD]
    has_var_kw = len(params) != len(sig.parameters)

    @functools.wraps(method)
    def tool(**kwargs):
        extra = kwargs.pop("params", None) or {}
        try:
            return method(**kwargs, **extra)
        except CommandError as e:
            # The MCP SDK hides the text of unexpected exceptions; the agent needs to read why
            # its call was refused (and an internal error must be visible to testers too).
            raise ToolError(str(e)) from e
        except TypeError as e:  # unknown or missing keyword in "params"
            raise ToolError(f"bad arguments: {e}") from e

    if has_var_kw:
        params.append(inspect.Parameter("params", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=dict | None))
    tool.__signature__ = sig.replace(parameters=[p.replace(kind=inspect.Parameter.KEYWORD_ONLY) for p in params])
    del tool.__wrapped__
    return tool


def main() -> None:
    create_server().run("stdio")
