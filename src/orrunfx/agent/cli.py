# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx-skill: print the agent skill or install it where agents look for skills.

    orrunfx-skill print                 the whole SKILL.md
    orrunfx-skill install               into Claude's and Hermes' user skill folders (Hermes: $HERMES_HOME,
                                        else %LOCALAPPDATA%\\hermes on Windows, else ~/.hermes)
    orrunfx-skill install --dir PATH    into PATH/orrun-fx/SKILL.md
    orrunfx-skill mcp-config [--hermes] the MCP server entry to paste into a client's config
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from . import NAME, skill_md

def _windows() -> bool:
    return sys.platform == "win32"


def hermes_home() -> Path:
    """Where Hermes Agent keeps its config and skills: $HERMES_HOME, else %LOCALAPPDATA%\\hermes on Windows
    (found on a real install), else ~/.hermes."""
    if os.environ.get("HERMES_HOME"):
        return Path(os.environ["HERMES_HOME"])
    if _windows() and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "hermes"
    return Path.home() / ".hermes"


def targets() -> dict[str, Path]:
    return {"claude": Path.home() / ".claude" / "skills", "hermes": hermes_home() / "skills"}


AGENTS = ("claude", "hermes")


def install(dirs: list[Path]) -> list[Path]:
    written = []
    for d in dirs:
        path = d / NAME / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(skill_md(), encoding="utf-8")
        written.append(path)
    return written


def server_entry() -> dict:
    exe = shutil.which("orrunfx-mcp")
    if exe:
        return {"command": Path(exe).as_posix(), "args": []}
    return {"command": Path(sys.executable).as_posix(), "args": ["-m", "orrunfx.mcp"]}


def mcp_config() -> dict:
    """Claude Desktop / Claude Code style JSON."""
    return {"mcpServers": {"orrun-fx": server_entry()}}


def hermes_config() -> str:
    """The block to put under ``mcp_servers:`` in Hermes' config.yaml. A long step can take a while on the
    CPU, so the tool timeout is generous."""
    e = server_entry()
    args = ", ".join(json.dumps(a) for a in e["args"])
    return ("mcp_servers:\n"
            "  orrun-fx:\n"
            f"    command: {json.dumps(e['command'])}\n"
            f"    args: [{args}]\n"
            "    timeout: 600\n"
            "    connect_timeout: 120\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="orrunfx-skill", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("print")
    i = sub.add_parser("install")
    i.add_argument("--dir", type=Path, action="append", help="skills folder (repeatable)")
    i.add_argument("--only", choices=AGENTS, action="append", help="install for these agents only")
    c = sub.add_parser("mcp-config")
    c.add_argument("--hermes", action="store_true", help=f"YAML for Hermes ({hermes_home() / 'config.yaml'})")
    a = p.parse_args(argv)
    if a.cmd == "print":
        sys.stdout.write(skill_md())
    elif a.cmd == "mcp-config":
        print(hermes_config() if a.hermes else json.dumps(mcp_config(), indent=2), end="" if a.hermes else "\n")
    else:
        t = targets()
        dirs = a.dir or [t[k] for k in (a.only or AGENTS)]
        for path in install(dirs):
            print(f"installed {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
