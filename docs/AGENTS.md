# Driving orrun-fx from an AI agent

Any agent that speaks MCP can drive orrun-fx: Claude, a local Hermes agent (for example Qwen 4 35B-A3B), or anything else. The full API is exposed by default.

## 1. Start the MCP server

```
orrunfx-mcp                      # stdio; every tool
orrunfx-mcp --groups scene,run   # optional: load fewer tools for a small context window
```

Groups: `scene`, `nodes`, `run`, `cache`, `history`, `markers`. Together they are the whole API; loading fewer is only a context-size option.

`orrunfx-skill mcp-config` prints the server entry for your machine, ready to paste.

- **Claude Desktop**: add it under `mcpServers` in `claude_desktop_config.json`.
- **Claude Code**: `claude mcp add orrun-fx -- orrunfx-mcp`.
- **Hermes Agent**: add it under `mcp_servers` in `~/.hermes/config.yaml` (command `orrunfx-mcp`, no arguments). Check Hermes' own MCP docs for the exact layout of your version.

## 2. Give the agent the skill

The skill is a guide written for agents: units, how the node graph works, the rules that save time, recipes, and a reference of every tool and node generated from the code.

```
orrunfx-skill install            # ~/.claude/skills/orrun-fx/SKILL.md and ~/.hermes/skills/orrun-fx/SKILL.md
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

Checking against Claude and a local Hermes agent end to end is the next step in the agent track. It needs the agent running on a machine with the app, such as Obelisk.
