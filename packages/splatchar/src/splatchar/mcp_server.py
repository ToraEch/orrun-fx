# SPDX-License-Identifier: GPL-3.0-or-later
"""MCP server: every command in splatchar.commands becomes a tool, unchanged.

Run with ``splatchar-mcp`` (stdio). Needs the ``mcp`` extra (MCP Python SDK 2.x).
"""

from __future__ import annotations

import functools

from .commands import COMMANDS

# Mistakes an agent can fix (bad argument, missing file, invalid edit) go back to it with their message.
# MCP SDK 2.x hides the text of any other exception, so the agent only saw "Error executing tool".
AGENT_ERRORS = (ValueError, KeyError, TypeError, FileNotFoundError, NotImplementedError)


def _reporting(fn):
    from mcp.server.mcpserver.exceptions import ToolError

    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except AGENT_ERRORS as e:
            raise ToolError(f"{type(e).__name__}: {e}") from e

    return run


def build_server():
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(
        "splatchar",
        instructions=(
            "Build and check anatomical Gaussian-splat characters. Packages are USD folders in metres, "
            "Z up, character facing -Y. Call validate after every change and fix the errors it returns."
        ),
    )
    for name, fn in COMMANDS.items():
        server.add_tool(_reporting(fn), name=name)
    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
