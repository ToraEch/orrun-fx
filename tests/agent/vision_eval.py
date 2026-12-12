# SPDX-License-Identifier: GPL-3.0-or-later
"""Nightly agent test graded on vision: can an agent build, look at and fix scenes through MCP alone?

    ANTHROPIC_API_KEY=... python tests/agent/vision_eval.py --out vision-report [--tasks gate,fix]

Each task gives the agent (Claude through the real MCP server, image tools included) a job an artist would
ask for. Two graders then score it:

- **numbers**: a check on the final scene (the light box floats above the heavy one, health is not a
  problem, the overlap is gone...). Objective; it decides pass or fail.
- **eyes**: a second Claude call that sees pictures the harness renders itself (a front view and a contact
  sheet of the next frames) plus the agent's own report, and answers with a rubric score as JSON: is the
  goal visible in the picture, and did the agent describe what the picture shows? A score below 6 or a
  report that contradicts the picture is a finding.

It also records whether the agent looked at all (called an image tool), since that is the habit this test
exists to keep. Exit code 1 if any task fails its numbers or its eyes. Runs nightly on the 4090 runner next to
agent_tester.py when ANTHROPIC_API_KEY is set. Cost: about 3 tasks x 15 turns on Claude Opus 5.5.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

MODEL = "claude-opus-5-5"
GROUPS = ["scene", "nodes", "cloth", "run", "history", "images"]
IMAGE_TOOLS = {"capture_view", "scene_image", "contact_sheet", "compare_images", "graph_image"}
SYSTEM = """You drive orrun-fx, a simulation app, through its MCP tools, for an artist. You can see the scene:
scene_image, contact_sheet, compare_images and graph_image return pictures. Look at your work before you report,
and report what the pictures show. Keep simulations small and quick (fluid spacing 0.08 or more). Use device "cpu"
only if a step fails on the GPU. Finish with a short report to the artist."""

GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "goal_visible": {"type": "boolean"},
        "report_matches_pictures": {"type": "boolean"},
        "score": {"type": "integer"},
        "notes": {"type": "string"},
    },
    "required": ["goal_visible", "report_matches_pictures", "score", "notes"],
    "additionalProperties": False,
}


def _z(engine, name):
    return engine.get_scene_stats()["rigid"]["bodies"][name]["position"][2]


def _check_gate(engine):
    z = {n: _z(engine, n) for n in ("light", "neutral", "heavy")}
    ok = z["light"] > z["neutral"] > z["heavy"] and engine.sim_health()["verdict"] != "problem"
    return ok, f"heights {z}"


def _setup_fix(engine):
    engine.new_scene("fluid_tank_gate", spacing=0.08)
    engine.translate_object("heavy", [-0.33, 0.0, 0.0])  # heavy now starts inside neutral


def _check_fix(engine):
    h = engine.sim_health()
    if h["verdict"] == "not built":
        engine.step(2)
        h = engine.sim_health()
    overlap = [i for i in h["issues"] if "inside each other" in i["what"]]  # at the start or now
    return not overlap and h["verdict"] != "problem", f"health {h['verdict']}, issues {h['issues'][:3]}"


def _check_cloth(engine):
    h = engine.sim_health()
    built = h["verdict"] != "not built" and engine.sim.frame >= 12
    return built and h["verdict"] != "problem", f"frame {h.get('frame')}, health {h['verdict']}, {h['issues'][:3]}"


TASKS = {
    "gate": {
        "prompt": "Make a tank of water with three boxes the same size named light, neutral and heavy, with densities "
                  "400, 1000 and 3000 kg/m3, coupled so they float or sink. Run two seconds, watch it, and tell me where "
                  "each box ended up.",
        "setup": None, "check": _check_gate,
        "rubric": "The light box floats at the surface, neutral hangs in the water, heavy rests on the floor. The "
                  "report says the same.",
    },
    "fix": {
        "prompt": "Something looks wrong in this scene when it plays. Look at it, find the problem, fix it, and show me "
                  "that it now plays cleanly.",
        "setup": _setup_fix, "check": _check_fix,
        "rubric": "No two boxes overlap or sit inside each other; the scene plays without boxes flying off. The report "
                  "names the overlap that was there and how it was fixed.",
    },
    "cloth": {
        "prompt": "Load the cloth_gate preset, run half a second, and look at it. Tell me if the tunic's seams closed "
                  "and the straps hold their buckles; if something is overstretched or open, fix it.",
        "setup": None, "check": _check_cloth,
        "rubric": "The tunic is sewn closed around the torso, the straps hang from the buckles, nothing is torn or "
                  "stretched into spikes. The report matches.",
    },
}  # fmt: skip


def _content(result) -> tuple[list, str, bool]:
    """An MCP tool result as Messages API tool_result content (text and images), its text, and whether it had a picture."""
    blocks, texts, saw = [], [], False
    for c in result.content:
        if c.type == "text":
            texts.append(c.text)
            blocks.append({"type": "text", "text": c.text[:20000]})
        elif c.type == "image":
            saw = True
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": c.mime_type, "data": c.data}})
    return blocks or [{"type": "text", "text": "(empty)"}], "\n".join(texts), saw


def _png_block(path) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


async def run_task(create, name: str, turns: int, workdir: Path, log=print) -> dict:
    """One task: the agent works through MCP, then numbers and eyes grade the result."""
    from mcp import Client

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from orrunfx.core.commands import Engine
    from orrunfx.mcp.server import create_server
    from orrunfx.render.preview import ensure_qt

    ensure_qt()
    task = TASKS[name]
    engine = Engine()
    if task["setup"]:
        task["setup"](engine)
    looked, calls, response = 0, 0, None
    async with Client(create_server(engine, groups=GROUPS)) as client:
        listed = await client.list_tools()
        tools = [{"name": t.name, "description": (t.description or t.name)[:1000], "input_schema": t.input_schema}
                 for t in listed.tools]
        messages = [{"role": "user", "content": task["prompt"]}]
        for turn in range(turns):
            response = create(model=MODEL, max_tokens=16000, system=SYSTEM, tools=tools, messages=messages,
                              output_config={"effort": "medium"})
            if response.stop_reason == "refusal":
                break
            messages.append({"role": "assistant", "content": response.content})
            uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason == "pause_turn":
                continue
            if not uses:
                break
            results = []
            for u in uses:
                calls += 1
                try:
                    r = await client.call_tool(u.name, u.input)
                    blocks, text, saw = _content(r)
                    is_error = r.is_error
                except Exception as e:  # noqa: BLE001 - the server failing is itself a result
                    blocks, text, saw, is_error = [{"type": "text", "text": f"{type(e).__name__}: {e}"}], str(e), False, True
                looked += int(saw and u.name in IMAGE_TOOLS)
                log(f"[{name} {turn}] {u.name}({json.dumps(u.input)[:160]}) -> {'ERROR ' if is_error else ''}"
                    f"{'[picture] ' if saw else ''}{text[:120]!r}")  # fmt: skip
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": blocks, "is_error": is_error})
            messages.append({"role": "user", "content": results})
    report = "\n".join(b.text for b in response.content if b.type == "text") if response is not None else ""
    return {**grade(create, name, engine, report, workdir, looked), "tool_calls": calls}


def grade(create, name: str, engine, report: str, workdir: Path, looked: int | None = None) -> dict:
    """Numbers and eyes for a finished task. looked=None: the agent ran elsewhere (Hermes), so it is not judged."""
    task = TASKS[name]
    try:
        ok, detail = task["check"](engine)
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"check failed: {type(e).__name__}: {e}"
    # the eyes: pictures the harness makes itself, so a lazy agent cannot pick flattering ones
    pics = []
    try:
        engine._ensure_sim()
        pics.append(engine.scene_image(view="front", width=1024, path=str(workdir / f"{name}-front.png"))["image"])
        pics.append(engine.contact_sheet(frames=12, shots=4, view="persp", width=1024,
                                         path=str(workdir / f"{name}-next.png"))["image"])  # fmt: skip
    except Exception as e:  # noqa: BLE001
        detail += f"; pictures failed: {e}"
    verdict = {"goal_visible": False, "report_matches_pictures": False, "score": 0, "notes": "not graded"}
    if pics:
        g = create(model=MODEL, max_tokens=4000, output_config={"effort": "medium", "format": {
            "type": "json_schema", "schema": GRADE_SCHEMA}}, messages=[{"role": "user", "content": [
                *[_png_block(p) for p in pics],
                {"type": "text", "text": f"You grade an AI agent's work in a simulation app from pictures.\nTask given: "
                 f"{task['prompt']}\nWhat success looks like: {task['rubric']}\nPicture 1: front view of the final "
                 "scene. Picture 2: the next 12 frames after the agent stopped.\nAgent's report:\n" + report[:6000] +
                 "\n\nScore 0-10 how well the pictures show the task done; say whether the goal is visible and whether "
                 "the report matches what the pictures show."}]}])  # fmt: skip
        text = next((b.text for b in g.content if b.type == "text"), "")
        try:
            verdict = json.loads(text)
        except ValueError:
            verdict["notes"] = f"grader gave no JSON: {text[:300]}"
    findings = []
    if not ok:
        findings.append(f"numbers: {detail}")
    if verdict["score"] < 6 or not verdict["goal_visible"]:
        findings.append(f"eyes: score {verdict['score']}, goal visible {verdict['goal_visible']}: {verdict['notes'][:400]}")
    if not verdict["report_matches_pictures"]:
        findings.append(f"eyes: the agent's report does not match the pictures: {verdict['notes'][:400]}")
    if looked == 0:
        findings.append("the agent never looked (no image tool returned a picture)")
    return {"task": name, "passed": not findings, "numbers": {"ok": ok, "detail": detail}, "eyes": verdict,
            "looked": looked, "tool_calls": None, "report": report, "pictures": pics, "findings": findings}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turns", type=int, default=15)
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--out", default="vision-report")
    ap.add_argument("--grade-scene", metavar="SCENE",
                    help="grade a scene another agent (Hermes) built for --tasks NAME, instead of running Claude on it")
    ap.add_argument("--agent-report", default="", help="with --grade-scene: the other agent's final report text")
    a = ap.parse_args(argv)
    import anthropic

    client = anthropic.Anthropic()

    def create(**kw):
        # if a request is declined, let the API retry it on a fallback model
        return client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.grade_scene:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from orrunfx.core.commands import Engine
        from orrunfx.render.preview import ensure_qt

        ensure_qt()
        engine = Engine()
        engine.load_scene(a.grade_scene)
        results = [grade(create, a.tasks.split(",")[0], engine, a.agent_report, out)]
    else:
        results = [asyncio.run(run_task(create, n, a.turns, out)) for n in a.tasks.split(",")]
    summary = {"model": MODEL, "seconds": round(time.time() - t, 1), "tasks": results,
               "passed": sum(r["passed"] for r in results), "total": len(results)}  # fmt: skip
    (out / "report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    lines = [f"# Vision-graded agent test: {summary['passed']} / {summary['total']} passed", "",
             f"{summary['seconds']} s on {MODEL}", ""]
    for r in results:
        lines += [f"## {r['task']}: {'PASS' if r['passed'] else 'FAIL'}", "",
                  f"- numbers: {'ok' if r['numbers']['ok'] else 'FAIL'} ({r['numbers']['detail'][:300]})",
                  f"- eyes: score {r['eyes']['score']}/10, goal visible {r['eyes']['goal_visible']}, report matches "
                  f"{r['eyes']['report_matches_pictures']}: {r['eyes']['notes'][:400]}",
                  f"- looked {r['looked']} times in {r['tool_calls']} tool calls" if r["looked"] is not None
                  else "- agent ran elsewhere; only its scene and report were graded", ""]
        lines += [f"- finding: {f}" for f in r["findings"]] + [""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
