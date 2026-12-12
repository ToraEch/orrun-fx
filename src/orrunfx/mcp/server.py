# SPDX-License-Identifier: GPL-3.0-or-later
"""MCP server: every command of the command API becomes an MCP tool.

Run with ``python -m orrunfx.mcp`` (stdio transport), then add it to an MCP
client such as Claude Desktop. When the orrun-fx app is open, the tools run inside it,
on the scene the artist is looking at (see :mod:`orrunfx.mcp.live`); otherwise they run
on a private headless scene.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import inspect
import threading

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .. import __version__
from ..agent import GROUPS, reference, skill_md
from ..core.commands import COMMANDS, CommandError, Engine
from .live import AutoEngine

LIVE_TOOLS = ("live_status", "attach_live")

INSTRUCTIONS = (
    "orrun-fx simulation engine. Build a scene (new_scene with a preset, or set_tank + "
    "create_object + set_coupling), then step frames and read get_scene_stats. "
    "The scene is cooked from a node graph: describe_node_types lists the nodes, describe_graph shows the graph, "
    "and create_node / connect / set_node_param build procedural setups (for example rigid_box -> array -> "
    "rigid_solver makes a row of boxes). Wire a new node's input before its output. "
    "Units are metres, kilograms and seconds; Z is up. "
    "Read the resource orrunfx://skill first: it explains the node graph, the rules and ready recipes. "
    "live_status says whether you share the artist's open app (they see each change and can undo it) "
    "or work headless; attach_live moves you onto the app's scene."
)


def create_server(engine: Engine | None = None, groups: list[str] | None = None) -> MCPServer:
    """The MCP server. Every command is a tool unless ``groups`` names a subset (see agent.GROUPS);
    loading fewer tools is only for small context windows, never a cap on the API."""
    engine = engine or Engine()
    if groups:
        unknown = sorted(set(groups) - set(GROUPS))
        if unknown:
            raise ValueError(f"unknown tool groups {unknown}; choose from {sorted(GROUPS)}")
        allowed = {n for g in groups for n in GROUPS[g]}
        names = [n for n in COMMANDS if n in allowed]
    else:
        names = list(COMMANDS)
    server = MCPServer(name="orrun-fx", instructions=INSTRUCTIONS, version=__version__)
    lock = threading.Lock()  # the SDK runs tools on worker threads; the engine takes one command at a time
    for name in names:
        method = getattr(engine, name)
        server.add_tool(_wrap(method, lock), name=name, description=inspect.getdoc(method) or name)
    for name in LIVE_TOOLS:  # only an engine that can move between the app and headless has these
        method = getattr(type(engine), name, None) and getattr(engine, name)
        if method is not None:
            server.add_tool(_wrap(method, lock), name=name, description=inspect.getdoc(method) or name)

    @server.resource("orrunfx://skill", name="orrun-fx skill", mime_type="text/markdown",
                     description="How to drive orrun-fx well: units, the node graph, rules, recipes, and a full "
                                 "reference of every tool and node. Read this first.")
    def skill() -> str:
        return skill_md()

    @server.resource("orrunfx://reference", name="orrun-fx reference", mime_type="text/markdown",
                     description="Every tool and node type with parameters, limits and defaults.")
    def ref() -> str:
        return reference()

    @server.prompt(name="orrun_fx_guide", description="Start a session with the orrun-fx agent guide loaded.")
    def guide_prompt() -> str:
        return skill_md()

    server.engine = engine  # type: ignore[attr-defined]
    return server


def _wrap(method, lock: threading.Lock | None = None):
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
        # only commands with **options take their extras as a params dict; create_node has a real params argument
        extra = (kwargs.pop("params", None) or {}) if has_var_kw else {}
        try:
            with lock or contextlib.nullcontext():
                return method(**kwargs, **extra)
        except CommandError as e:
            raise ToolError(str(e)) from None  # the agent sees why, and can fix that one thing
        except TypeError as e:  # unknown or missing keyword in "params"
            raise ToolError(f"bad arguments: {e}") from None

    if has_var_kw:
        params.append(inspect.Parameter("params", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=dict | None))
    tool.__signature__ = sig.replace(parameters=[p.replace(kind=inspect.Parameter.KEYWORD_ONLY) for p in params])
    del tool.__wrapped__
    return tool


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="orrunfx-mcp", description="orrun-fx MCP server (stdio)")
    p.add_argument("--groups", help=f"comma-separated tool groups to load, from {', '.join(GROUPS)}; default all")
    how = p.add_mutually_exclusive_group()
    how.add_argument("--live", action="store_true", help="only work on the open app's scene; fail if it is not open")
    how.add_argument("--headless", action="store_true", help="always use a private scene, even when the app is open")
    a = p.parse_args(argv)
    try:
        engine = AutoEngine("live" if a.live else "headless" if a.headless else "auto")
    except CommandError as e:
        p.exit(2, f"orrunfx-mcp: {e}\n")
    import sys

    print(f"orrunfx-mcp: {'live: sharing the open orrun-fx app' if engine.live else 'headless scene'}",
          file=sys.stderr)  # stdout is the MCP channel
    create_server(engine, groups=a.groups.split(",") if a.groups else None).run("stdio")
