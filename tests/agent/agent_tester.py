# SPDX-License-Identifier: GPL-3.0-or-later
"""AI exploratory tester: Claude drives orrun-fx through its MCP tools, trying
the strange workflows a real artist or agent might, and reports anything that
breaks the engine's contract.

    ANTHROPIC_API_KEY=... python tests/agent/agent_tester.py --turns 40 --out agent-report

A finding is any of: an internal error (a bug, not a refused input), the MCP
server failing to answer, a NaN or infinity in a result, or a scene left in a
state that cannot be saved and loaded back. Claude also notes behaviour that
looks wrong to it. Exit code 1 if there are findings.

Runs nightly on the RTX 4090 runner when the ANTHROPIC_API_KEY secret is set.
Cost: about 40 tool turns on Claude Opus 5.5 per night.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

MODEL = "claude-opus-5-5"
SYSTEM = """You are an exploratory QA tester for orrun-fx, a node-based physics simulation engine
(rigid boxes, SPH fluid, coupling, undo/redo, markers, node layout, scene files, USD cache export).
Your job is to find bugs. Use the tools like a curious, impatient artist and like a careless script:
unusual orders of operations, undo/redo in the middle of things, extreme but allowed values, values just
past the limits, unicode and odd names, deleting things other things depend on, coupling solvers that
are not present, stepping, resetting, recording and exporting, saving and loading under {workdir}.
A refused input with a clear message is correct behaviour, not a bug. Bugs are: "internal error"
messages, crashes, NaN or absurd numbers, results that contradict earlier results, undo that does not
restore the previous state, or confusing error messages. Keep each simulation small (spacing 0.08 or
more, a few frames) so runs stay fast. When you find something, write one line starting with
"FINDING:" describing how to reproduce it. Finish with a short summary."""


def _nonfinite(x) -> bool:
    if isinstance(x, float):
        return not math.isfinite(x)
    if isinstance(x, dict):
        return any(_nonfinite(v) for v in x.values())
    if isinstance(x, list):
        return any(_nonfinite(v) for v in x)
    return False


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


async def explore(create, turns: int, workdir: Path, log=print) -> dict:
    """Run the tester. ``create(**kwargs)`` sends a Messages API request (injected for tests)."""
    from mcp import Client

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from orrunfx.core.commands import Engine
    from orrunfx.mcp.server import create_server

    engine = Engine()
    engine.set_settings(device="cpu")
    findings: list[dict] = []
    calls = 0
    async with Client(create_server(engine)) as client:
        listed = await client.list_tools()
        tools = [{"name": t.name, "description": (t.description or t.name)[:1000], "input_schema": t.input_schema}
                 for t in listed.tools]
        messages = [{"role": "user", "content": "Start testing. You have about "
                     f"{turns} rounds of tool calls."}]
        response = None
        for turn in range(turns):
            response = create(model=MODEL, max_tokens=16000, system=SYSTEM.format(workdir=workdir), tools=tools,
                              messages=messages, output_config={"effort": "medium"})
            if response.stop_reason == "refusal":
                log("model declined to continue")
                break
            messages.append({"role": "assistant", "content": response.content})
            for b in response.content:
                if b.type == "text":
                    for line in b.text.splitlines():
                        if line.strip().startswith("FINDING:"):
                            findings.append({"kind": "noted by tester", "detail": line.strip()[8:].strip()})
            uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason == "pause_turn":
                continue
            if not uses:
                break
            results = []
            for u in uses:
                calls += 1
                entry = {"tool": u.name, "input": u.input}
                try:
                    r = await client.call_tool(u.name, u.input)
                    text, is_error = _text(r), r.is_error
                except Exception as e:  # the server failed to answer at all
                    text, is_error = f"{type(e).__name__}: {e}", True
                    findings.append({"kind": "server failed", **entry, "detail": text[:2000]})
                if "internal error" in text:
                    findings.append({"kind": "internal error", **entry, "detail": text[:2000]})
                if not is_error and r.structured_content and _nonfinite(r.structured_content):
                    findings.append({"kind": "non-finite number", **entry, "detail": text[:2000]})
                log(f"[{turn}] {u.name}({json.dumps(u.input)[:200]}) -> {'ERROR ' if is_error else ''}{text[:160]!r}")
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": text[:20000] or "(empty)",
                                "is_error": is_error})
            messages.append({"role": "user", "content": results})
        # the engine must still be in a sound state, whatever the tester did
        try:
            with_path = workdir / "final_check.json"
            engine.save_scene(str(with_path))
            Engine().load_scene(str(with_path))
        except Exception as e:
            findings.append({"kind": "unsaveable final scene", "detail": f"{type(e).__name__}: {e}"})
    summary = ""
    if response is not None:
        summary = "\n".join(b.text for b in response.content if b.type == "text")
    return {"model": MODEL, "turns": turns, "tool_calls": calls, "findings": findings, "summary": summary}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--out", default="agent-report")
    a = ap.parse_args(argv)
    import anthropic

    client = anthropic.Anthropic()

    def create(**kw):
        # if a request is declined, let the API retry it on a fallback model
        return client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(exist_ok=True)
    t = time.time()
    report = asyncio.run(explore(create, a.turns, work.resolve()))
    report["seconds"] = round(time.time() - t, 1)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    lines = [f"# AI exploratory test: {len(report['findings'])} findings", "",
             f"{report['tool_calls']} tool calls in {report['seconds']} s ({report['model']})", ""]
    lines += [f"- **{f['kind']}**: {f.get('tool', '')} {json.dumps(f.get('input', ''))[:300]} - {f['detail'][:500]}"
              for f in report["findings"]]
    lines += ["", "## Tester's summary", "", report["summary"]]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
