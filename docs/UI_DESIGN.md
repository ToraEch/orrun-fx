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

## Design system

The rules below are enforced in code where possible (`src/orrunfx/app/theme.py`, checked by `tests/app/test_design_system.py`), so the UI cannot drift as it grows.

**Layout conventions.** These follow what artists already know from studio tools (Houdini, Nuke, Blender, Unreal public docs), with our own visual design:
- Scene and outliner on the left, the viewport in the centre, parameters on the right, and the timeline along the bottom.
- The node network shares the centre with the viewport as a tab or split, so the selection and its parameters are always one glance apart.
- Panels are docks: they can be moved, tabbed, floated and saved as named layouts.

**Spacing.** A 4 px grid (2, 4, 8, 12, 16, 24, 32). Related controls sit 4 to 8 px apart, groups 12 to 16, and panels 6 apart with a visible border and gap, following the Gestalt principles of proximity and common region.

**Type.** One UI typeface (Inter, then Segoe UI on Windows) and one monospace face for numbers, with four sizes: 11, 12, 13 and 15 px. Section labels use 11 px semibold caps with tracking. Numbers use the monospace face so values don't jitter while you scrub.

**Colour roles.**

| Role | Tokens | Use |
| --- | --- | --- |
| Surfaces | `bg.app` < `bg.input` < `bg.panel` < `bg.raised` < `bg.hover` | Elevation by lightness, never by pure black |
| Text | `text`, `text.dim`, `text.faint` | Primary, secondary and tertiary text |
| Accent | `accent` | Selection, focus and the primary action only |
| State | `state.cooking`, `state.cached`, `state.warning`, `state.error` | Status only, never decoration |
| Solver | `solver.rigid`, `solver.fluid`, … | Identity of what owns an object, the same in every panel and in the viewport |

**Contrast.** Every text colour on every surface meets WCAG 2.2 AA (4.5:1), and focus rings meet 3:1. A test fails the build if a token change breaks this. State is never shown by colour alone: icons, labels or shapes go with it, for colour-blind artists.

**Interaction states.** Every control has default, hover, pressed, focused (accent ring), disabled and, where it applies, selected and error states. Targets are at least 24 px (WCAG 2.5.8, Fitts's law), and the primary action in each area is the largest and the only accent-filled one.

**Feedback times.** Under 100 ms feels instant, so hover, selection and scrubbing must land there. 100 ms to 1 s shows a subtle busy hint, and over 1 s shows progress with a cancel button. Cooking never blocks input.

**Icons.** One original set drawn on a 16 px grid with a 1.5 px stroke and rounded joins, with a label or tooltip on every icon. No borrowed icons from other products.

## Reference study: studio tool layouts

Studied from public documentation, December 2026. Images are linked, not copied, and orrun-fx keeps its own visual design.

**Houdini** ([main window](https://www.sidefx.com/docs/houdini/basics/ui.html), [screenshot](https://www.sidefx.com/docs/houdini/images/ui/main_window.jpg), [desktops and panes](https://www.sidefx.com/docs/houdini/basics/panes.html), [networks](https://www.sidefx.com/docs/houdini/network/index.html))
- Main menus, then a **shelf** of one-click tools across the top. The shelf builds node setups for you, so beginners never need to touch the network.
- The scene view is centre-left. A **toolbox** runs down its left edge (select, transform, snap, view) and **display options** run down its right edge. An **operation toolbar** above it shows the selected node's key parameters.
- **Parameter editor** top-right and **network editor** bottom-right: the selection and its settings stay one glance apart.
- **Playbar** along the bottom, with a status line and **cook controls** (auto-update on or off) for heavy scenes.
- Everything is a pane with tabs, which can be split, maximized, torn off and **pinned** to a node. Layouts are saved as named **desktops** per task.
- Nodes show **flags** (which is the output, bypass) and **badges** (status icons) under the name, and Tab opens a node menu right where you are.

**Nuke** ([compositing workspace](https://learn.foundry.com/NUKE/content/getting_started/using_interface/using_compositing_env.html))
- A node toolbar down the left, grouped by function. The viewer sits above the node graph, and the properties panel on the right stacks open nodes.
- Every pane has a content menu in its corner to change what it shows.

**Blender** (interface manual)
- **Workspace tabs** across the top (Layout, Modeling, Shading, Animation and so on) switch whole layouts in one click.
- Areas are split freely, and each has a header with its editor type.
- The outliner is top-right, properties bottom-right, and the timeline bottom.
- Tool shelf on the viewport's left (T), sidebar on its right (N).

**What orrun-fx takes from this (in our own visual style):**

| Convention | orrun-fx version | When |
| --- | --- | --- |
| Shelf of one-click tools | A **preset strip** above the viewport (Fluid tank, Cloth drape, Pod crash, spell presets) with thumbnails | With the preset browser |
| In-viewport tool and display strips | Slim icon rails on the viewport's left (select, move, pin, cut) and right (shading, overlays, solver views) | Next UI milestone |
| Selected-node quick bar | Key parameters of the selection shown in a bar over the viewport | With the node editor |
| Parameters above the network | Right column: parameters on top, **node network** below, tabbed with Activity | With the node editor |
| Saved desktops and workspaces | **Workspace tabs** in the header (Layout, Cloth, FX, Review), each a saved dock layout | Next UI milestone |
| Pane tabs, maximize, pin | Every dock gets tabs, a maximize button and a pin to the selected object | Next UI milestone |
| Cook controls | **Auto-cook toggle** and cook progress with cancel in the status area | Next UI milestone |
| Flags and badges | Node flags (output, bypass, freeze) and state badges (cooking, cached, error) in our token colours | With the node editor |
| Tab menu | Tab in the network and Ctrl+K anywhere open one fuzzy search over nodes, presets and commands | Next UI milestone |
| Rich timeline (Tora's note: the current one is plain) | Frame ruler with ticks and labels; editable start/end and playback range; per-solver cache bars (cached, stale, cooking); keyframe ticks for the selection; named markers and shot notes; loop, real-time / every-frame playback and fps display; hover a frame for a thumbnail | Next UI milestone |

## Heuristic review

Each UI milestone ends with a written review against Nielsen's ten usability heuristics. Findings are fixed or logged before the milestone ships.

**Milestone 1: first window + GPU viewport (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | Frame, time, cached range, ms per frame and device are always shown. Cooking has no progress bar yet | Add a cook progress bar with cancel to the timeline |
| Match with the real world | Units are shown on every field (m, kg/m³, m/s) | Keep |
| User control and freedom | No undo yet; edits rebuild from frame 0 | Command-level undo/redo (planned in the command API) |
| Consistency and standards | Solver colours match between the outliner, badges and viewport; layout follows DCC conventions | Keep |
| Error prevention | Fields accept impossible values (negative density) | Add per-parameter ranges in the parameter schema |
| Recognition over recall | The command palette is a placeholder | Build the palette (Ctrl+K) with fuzzy search |
| Flexibility and efficiency | Shortcuts exist for play, step and reset; there are no saved layouts | Add layout presets and remappable hotkeys |
| Aesthetic and minimalist design | The viewport dominates and panels are quiet. The empty space under the parameters is wasted | Fill it with per-object sections (materials, coupling) as they arrive |
| Help users recover from errors | Errors show in the status bar and the Activity log | Add inline field errors |
| Help and documentation | Tooltips on the timeline only | Tooltips on every control, and a link to the docs from each node |

## Engineering rules

- The UI only calls the command API. No widget reaches into solver internals.
- The UI thread never waits on the GPU or a cook; results arrive by signals.
- Every UI action is a command, so undo/redo, scripting, macros and MCP all share one history.
- Layouts, hotkeys and themes are plain files so they can be versioned and shared.
- Screenshots of key screens are part of the test suite, so visual regressions are caught like bugs.

## References for study

Study the interaction patterns of studio tools (node editors, parameter panels, timelines) and modern design tools for polish, then design our own. Do not copy any product's layout, icons or artwork.
