# Driving orrun-fx from an AI agent

Any agent that speaks MCP can drive orrun-fx: Claude, a local Hermes agent (for example Qwen 4 35B-A3B), or anything else. The full API is exposed by default.

## 1. Start the MCP server

```
orrunfx-mcp                      # stdio; every tool
orrunfx-mcp --groups scene,run   # optional: load fewer tools for a small context window
```

Groups: `scene`, `nodes`, `cloth`, `run`, `cache`, `history`, `markers`, `acoustics` (set acoustics), `foley` (foley from sim events), `voice` (dialogue, creature voices, lip-sync), `assembly` (a scene's first mix and D/M/E stems; all four in AUDIO.md), `char_body`, `char_look` and `char_model` (anatomical characters: bodies, their look and field modeling; see characters/in-orrun-fx.md). Together they are the whole API; loading fewer is only a context-size option.

`orrunfx-skill mcp-config` prints the server entry for your machine, ready to paste.

- **Claude Desktop**: add it under `mcpServers` in `claude_desktop_config.json`.
- **Claude Code**: `claude mcp add orrun-fx -- orrunfx-mcp`.
- **Hermes Agent**: `orrunfx-skill mcp-config --hermes` prints the block for `mcp_servers:` in Hermes' `config.yaml`. On Windows that file is `%LOCALAPPDATA%\hermes\config.yaml` (or `$HERMES_HOME`), elsewhere `~/.hermes/config.yaml`. Back it up first, then run `hermes gateway restart` so chat gateways (Discord and others) pick the tools up; `hermes -z` sees them at once.

Verified 2026-12-11 on Tora's PC: Hermes Agent 0.23.6 with Qwen 4 35B-A3B (llama.cpp) read the skill, built the gate scene, stepped 48 frames and reported light floating, neutral hovering and heavy on the floor, in 7 tool turns. If your chat template rejects `reasoning_effort: medium`, set Hermes' reasoning effort to one the template supports (low or high).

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

## Kept honest by tests

`tests/agent/test_skill.py` runs on every PR:

- every tool and node type appears in the reference, and every tool belongs to exactly one group;
- the guide names only tools and node types that exist;
- **every recipe in the guide runs**, call by call, through an MCP client;
- an agent builds and runs the gate scene through MCP alone, and the light box ends up above the neutral one, which is above the heavy one.

End-to-end runs with a real local agent (Hermes above) are done by hand on Obelisk for now.
