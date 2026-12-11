# SPDX-License-Identifier: GPL-3.0-or-later
"""orrunfx-skill: print the agent skill or install it where agents look for skills.

    orrunfx-skill print                 the whole SKILL.md
    orrunfx-skill install               into Claude's and Hermes' user skill folders
    orrunfx-skill install --dir PATH    into PATH/orrun-fx/SKILL.md
    orrunfx-skill mcp-config            the MCP server entry to paste into a client's config
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import NAME, skill_md

TARGETS = {"claude": Path.home() / ".claude" / "skills", "hermes": Path.home() / ".hermes" / "skills"}


def install(dirs: list[Path]) -> list[Path]:
    written = []
    for d in dirs:
        path = d / NAME / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(skill_md(), encoding="utf-8")
        written.append(path)
    return written


def mcp_config() -> dict:
    exe = shutil.which("orrunfx-mcp")
    entry = {"command": exe, "args": []} if exe else {"command": sys.executable, "args": ["-m", "orrunfx.mcp"]}
    return {"mcpServers": {"orrun-fx": entry}}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="orrunfx-skill", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("print")
    i = sub.add_parser("install")
    i.add_argument("--dir", type=Path, action="append", help="skills folder (repeatable)")
    i.add_argument("--only", choices=sorted(TARGETS), action="append", help="install for these agents only")
    sub.add_parser("mcp-config")
    a = p.parse_args(argv)
    if a.cmd == "print":
        sys.stdout.write(skill_md())
    elif a.cmd == "mcp-config":
        print(json.dumps(mcp_config(), indent=2))
    else:
        dirs = a.dir or [TARGETS[k] for k in (a.only or sorted(TARGETS))]
        for path in install(dirs):
            print(f"installed {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
