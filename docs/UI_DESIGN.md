# UI design

The interface is a core feature, not a wrapper. The bar is a tool a film artist would choose over the one they already use: fast, calm, beautiful to look at for ten hours, and never in the way of the shot.

## Goals

1. **Instant.** Every interaction answers within one frame (16 ms). Cooking and simulation never block the UI; they run in the background with live progress.
2. **The shot is the hero.** A large, high-quality viewport with the least chrome around it. Panels collapse away; a single key gives a full-screen viewport.
3. **Readable at a glance.** Node state (cooking, cached, error, out of date) visible from across the room through colour and shape, not just text.
4. **Learnable, then fast.** Everything is discoverable by mouse and menus, and every action has a shortcut and a searchable command palette (`Tab` in the node editor, `Ctrl+K` everywhere).
5. **Agent-transparent.** When an AI agent changes the graph over MCP, the artist sees it happen: nodes animate in, changed parameters highlight, and an activity panel shows each call. Every agent action is undoable like a human one.
6. **Studio-standard.** Dockable, savable layouts; OpenColorIO/ACES colour; hotkeys remappable; works on 4K and multi-monitor setups at any DPI scale.

## Visual language

- **Dark, neutral base.** Near-black greys with a slight cool tint so colour-critical work isn't skewed. No pure black or pure white.
- **One accent colour** for selection and focus; semantic colours only for state (cooking, error, warning, cached).
- **Design tokens.** All colours, spacing, radii, font sizes and motion timings live in one token file used by every widget, so the whole app can be re-themed and stays consistent.
- **Typography.** One clean UI sans-serif and one monospace for values and code, with a strict type scale. Numbers in parameter fields use tabular figures so they don't jitter while scrubbing.
- **Motion.** Short, purposeful transitions (100 to 200 ms) for panel changes and node creation; never on data the artist is scrubbing.
- **Icons.** One consistent original icon set drawn on a shared grid.

## Main surfaces

| Surface | What makes it great |
| --- | --- |
| Viewport | GPU-drawn straight from solver buffers; smooth orbit at millions of points; volumes ray-marched live; overlays for colliders, forces and fields that can be toggled per solver |
| Node editor | Smooth zoom from overview to detail; colour-coded wires by data type; network boxes, sticky notes, subnets; cook-time badges and heat-map mode to find slow nodes; drag a wire into empty space to search for a node |
| Parameter panel | Grouped, collapsible parameters; drag-to-scrub on any number; keyframe and expression on every field; presets per node; diff view against defaults |
| Timeline | Cached frames shown as a bar; scrub cached frames instantly; play, step, loop, and per-solver substep view |
| Outliner | The shared scene: every object, which solver owns it, and its coupling partners |
| Coupling view | A matrix or graph of which objects interact and how strongly (one-way, lagged, strong), editable in place |
| Agent panel | Live log of MCP calls, with the agent's intent, the diff it made, and one-click undo |
| Preset browser | Visual thumbnails of effect presets (later the spell library), drag into the scene |

## Engineering rules

- The UI only calls the command API. No widget reaches into solver internals.
- The UI thread never waits on the GPU or a cook; results arrive by signals.
- Every UI action is a command, so undo/redo, scripting, macros and MCP all share one history.
- Layouts, hotkeys and themes are plain files so they can be versioned and shared.
- Screenshots of key screens are part of the test suite, so visual regressions are caught like bugs.

## References for study

Study the interaction patterns of studio tools (node editors, parameter panels, timelines) and modern design tools for polish, then design our own. Do not copy any product's layout, icons or artwork.
