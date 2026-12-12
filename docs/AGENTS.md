# Driving orrun-fx from an AI agent

Any agent that speaks MCP can drive orrun-fx: Claude, a local Hermes agent (for example Qwen 4 35B-A3B), or anything else. The full API is exposed by default.

## 1. Start the MCP server

```
orrunfx-mcp                      # stdio; every tool
orrunfx-mcp --groups scene,run   # optional (gas = smoke and fire tools): load fewer tools for a small context window
```

Groups: `scene`, `nodes`, `cloth`, `run`, `cache`, `history`, `markers`, `acoustics` (set acoustics), `foley` (foley from sim events), `voice` (dialogue, creature voices, lip-sync), `assembly` (a scene's first mix and D/M/E stems; all four in AUDIO.md), `char_body`, `char_look` and `char_model` (anatomical characters: bodies, their look and field modeling; see characters/in-orrun-fx.md). Together they are the whole API; loading fewer is only a context-size option.

`orrunfx-skill mcp-config` prints the server entry for your machine, ready to paste.

- **Claude Desktop**: add it under `mcpServers` in `claude_desktop_config.json`.
- **Claude Code**: `claude mcp add orrun-fx -- orrunfx-mcp`.
- **Hermes Agent**: `orrunfx-skill mcp-config --hermes` prints the block for `mcp_servers:` in Hermes' `config.yaml`. On Windows that file is `%LOCALAPPDATA%\hermes\config.yaml` (or `$HERMES_HOME`), elsewhere `~/.hermes/config.yaml`. Back it up first, then run `hermes gateway restart` so chat gateways (Discord and others) pick the tools up; `hermes -z` sees them at once.

Verified 2026-12-11 on Tora's PC: Hermes Agent 0.23.6 with Qwen 4 35B-A3B (llama.cpp) read the skill, built the gate scene, stepped 48 frames and reported light floating, neutral hovering and heavy on the floor, in 7 tool turns. If your chat template rejects `reasoning_effort: medium`, set Hermes' reasoning effort to one the template supports (low or high).

## Agents work on the scene you have open

When the orrun-fx app is open, `orrunfx-mcp` does not make a scene of its own: every tool runs **inside the
app**, on the scene you are looking at. You see each change in the viewport as it happens, each call in the
Activity log and the **Agent** panel, and an agent's edits sit on your undo history as `Agent: set heavy.density`,
so Ctrl+Z (or *Undo last agent change* in the Agent panel) takes them back. When the agent steps the
simulation, the viewport plays the frames.

AI in orrun-fx helps when you ask and never acts on its own: the app never starts an agent. Ask it for a hint
or a check, or ask it to build a whole scene or outfit; both are the same tools. The Agent panel's
*Let agents work on this scene* switch pauses every agent at once; their calls are then refused with a note
that you paused them, and your work is untouched. `orrunfx --no-agents` starts the app without the link.

How it works: the app listens on `127.0.0.1` only (a random port) and writes the port and a random token to a
file only you can read (`%LOCALAPPDATA%\orrun-fx\live.json` on Windows, `~/.local/state/orrun-fx/live.json`
elsewhere). `orrunfx-mcp` reads it, so the same config line works for Claude and Hermes. Calls join the same
queue as your own clicks, one at a time.

- `orrunfx-mcp` (default): the open app's scene when the app is open, otherwise a private headless scene.
- `orrunfx-mcp --live`: only the app's scene; fails if the app is not open.
- `orrunfx-mcp --headless`: always a private scene (CI, batch jobs, experiments you don't want to see).
- Tools `live_status` (which one you are on) and `attach_live` (move onto the app's scene after opening it,
  without restarting the agent; `attach=false` goes back to a private scene).

## 2. Give the agent the skill

The skill is a guide written for agents: units, how the node graph works, the rules that save time, recipes, and a reference of every tool and node generated from the code.

```
orrunfx-skill install            # ~/.claude/skills/orrun-fx and Hermes' skills folder (see below)
orrunfx-skill install --dir D    # D/orrun-fx/SKILL.md
orrunfx-skill print              # read it
```

An agent that does not load skills can read the same text from the MCP resource `orrunfx://skill` (or the prompt `orrun_fx_guide`). The server's instructions tell it to.

## What agents get back

- Results are JSON.
- A refused edit returns an error with the reason (for example `density = -5 is outside its limits [1, 50000] kg/m³`), and nothing in the scene changes. An agent can fix that one thing and retry.
- Tool calls run one at a time against the engine, so a client that sends calls in parallel cannot corrupt the scene.
- Live, a call returns once its change is in the app's scene (a long `step` returns when the frames are cooked).
  If the app closes mid-session the agent is told so plainly ("the orrun-fx app stopped answering").

## Kept honest by tests

`tests/agent/test_live_link.py` and `tests/app/test_agent_panel.py` run on every PR: agent calls land in the
open window's engine with shared undo, steps move the viewport, refusals change nothing, pausing works, the
token is required, and an agent can attach after the app opens. The UI monkey test sends agent calls in the
middle of the artist's clicks.

`tests/agent/test_skill.py` runs on every PR:

- every tool and node type appears in the reference, and every tool belongs to exactly one group;
- the guide names only tools and node types that exist;
- **every recipe in the guide runs**, call by call, through an MCP client;
- an agent builds and runs the gate scene through MCP alone, and the light box ends up above the neutral one, which is above the heavy one.

End-to-end runs with a real local agent (Hermes above) are done by hand on Obelisk for now.
