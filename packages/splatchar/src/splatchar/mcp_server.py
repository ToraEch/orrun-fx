# SPDX-License-Identifier: GPL-3.0-or-later
"""MCP server: every command in splatchar.commands becomes a tool, unchanged.

Run with ``splatchar-mcp`` (stdio). Needs the ``mcp`` extra (MCP Python SDK 2.x).
"""

from __future__ import annotations

from .commands import COMMANDS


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
        server.add_tool(fn, name=name)
    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
