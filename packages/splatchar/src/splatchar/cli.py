# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless command line: ``splatchar <command> --param value``. Prints JSON."""

from __future__ import annotations

import argparse
import inspect
import json
import sys

from .commands import COMMANDS, run


def _bool(text: str) -> bool:
    t = str(text).strip().lower()
    if t in ("1", "true", "yes", "on"):
        return True
    if t in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {text!r}")


def _arg_type(default):
    if isinstance(default, bool):
        return _bool
    if isinstance(default, int | float):
        return type(default)
    return str


def _json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"expected JSON, got {text!r}") from e


def _is_structured(annotation) -> bool:
    """dict / list parameters (annotations are strings under postponed evaluation) take JSON."""
    a = annotation if isinstance(annotation, str) else getattr(annotation, "__name__", str(annotation))
    return a.startswith(("dict", "list")) or "| dict" in a or "| list" in a


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="splatchar", description="Anatomical splat character tools")
    sub = ap.add_subparsers(dest="command", required=True)
    for name, fn in COMMANDS.items():
        sp = sub.add_parser(name.replace("_", "-"), help=(inspect.getdoc(fn) or "").split("\n")[0])
        for pname, p in inspect.signature(fn).parameters.items():
            flag = "--" + pname.replace("_", "-")
            if _is_structured(p.annotation):
                req = p.default is inspect.Parameter.empty
                sp.add_argument(flag, dest=pname, required=req, default=None if req else p.default, type=_json)
            elif p.default is inspect.Parameter.empty:
                sp.add_argument(flag, dest=pname, required=True)
            else:
                sp.add_argument(flag, dest=pname, default=p.default, type=_arg_type(p.default))
    return ap


def main(argv: list[str] | None = None) -> int:
    args = vars(build_parser().parse_args(argv))
    name = args.pop("command").replace("-", "_")
    result = run(name, **args)
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
