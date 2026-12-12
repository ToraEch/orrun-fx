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

**Decision (Tora, December 2026): the look and window layout are based on Blender's open-source UI**, then adapted to orrun-fx as it grows. Blender is GPL-2.0-or-later, which is compatible with our GPL-3.0-or-later, so we reuse:

- **Theme values** from Blender's default theme (`release/datafiles/userdef/userdef_default_theme.c`, commit `065ab41f`). Each token in `src/orrunfx/app/theme.py` names the theme field it comes from. We change a value only where it fails our WCAG contrast checks (secondary and hint text, the error red).
- **Icons**: Blender's SVG icon set, unmodified, in `src/orrunfx/app/icons/blender/` with a README giving source, commit, copyright (Blender Authors) and licence. They are tinted at run time with theme colours.
- **Layout**: Blender's Layout workspace, rebuilt in Qt (Blender draws its own UI, so no Blender UI code is used): a top bar with menus and workspace tabs; rounded areas split by thin dark gaps, each with its own header; the viewport with the timeline below; the outliner top-right (tabbed with our Activity log, Blender's Info editor); the properties editor bottom-right with vertical tabs and collapsible panels; a status bar with job progress.
- **Widgets**: grey rounded buttons and number fields, blue (#4772b3) for selection, toggled state and the playhead, orange for the active object, aligned button rows, stacked X/Y/Z fields with right-aligned labels.

**Not used:** the Blender name and logo (trademarks of the Blender Foundation). orrun-fx keeps its own name and wordmark and says it is not affiliated with the Blender Foundation (Help, About).

Other rules still hold:

- **Design tokens.** All colours, spacing, radii, font sizes and motion timings live in one token file used by every widget, so the whole app can be re-themed and stays consistent.
- **Typography.** Inter (as Blender 4 uses) and one monospace for values and code, with a strict type scale.
- **Motion.** Short, purposeful transitions (100 to 200 ms); never on data the artist is scrubbing.

## Style direction: Blender's body, Houdini's brain (December 2026)

Mockups and the reasoning: [style direction canvas](https://claude.ai/artifact/5aRaTUTUCT9KB8SVg28Ued). The rule
that decides each case: **when the artist is arranging the scene, the app looks and acts like Blender; when they
build a network or read sim data, it acts like Houdini.**

- **Kept from Blender:** top bar with menus and workspace tabs, rounded areas with headers, properties with vertical
  tabs, the N sidebar, a status bar that says what each mouse button does, pie menus (Z shading), theme, icons and
  shortcuts.
- **Taken from Houdini:** network flags (display, bypass, freeze, template) as coloured strips on the node edges and
  cook-time badges; a parameter pane with folders and a keyframe, expression or changed-from-default mark on every
  field; a tabbed shelf that floats and tears off; the geometry spreadsheet; a path bar above the network.
- **From what artists asked for in 2026:** menus that tear off, toolbars you can reorder and save, handles thick
  enough to see at 4K, a live lit preview while a sim cooks, one-click wedging, instant undo on heavy scenes.
- **AI is optional.** The app stands on its own for a human. The agent panel is closed by default; when opened it
  can set up, check, explain or build models, and every change it makes shows in the scene and undoes like a
  human one.

Phases (one PR each, with screenshots, a heuristic review and the contrast tests):

| Phase | What |
| --- | --- |
| **U1. Film viewport** | Lit shading mode (default): HDR with AgX, soft shadows from a key light, a cyclorama floor that catches shadows, liquid drawn as one smooth refracting surface, a glass tank. Solid and Debug one click (or Z) away |
| **U2. Start screen and top bar** | A start screen (new scene, templates, recent, "I mostly work with…", live PC checks) instead of the empty first run; the top bar fits 1366 px; mouse hints in the status bar |
| U3. Menus and Houdini editors | Add, Object, Select, View, Simulate and Render menus; the floating shelf; restyle of the flags, parameter pane and spreadsheet (their engine and first widgets come from the Houdini core thread) |
| U4. Workspaces and customising | Each workspace brings its own layout, tools, shelf tab and viewport look (FX: network over spreadsheet; Review: camera, flipbook, notes); tear-off menus; saved toolbars |

### Viewport shading

Three modes in the viewport header, in the Z menu at the mouse, and in the palette; the choice is kept between
sessions.

| Mode | For | How |
| --- | --- | --- |
| **Lit** (default) | judging a shot | `app/gl_film.py`: HDR float targets, AgX view transform (Troy Sobotka's, fitted by Benjamin Wrensch) with FXAA, vignette and dither; a 2048² directional shadow map with rotated Poisson PCF; a sky gradient with a softbox that the floor melts into; screen-space fluid (van der Laan, Green and Sainz, I3D 2009): sphere depths, three bilateral passes, normals, refraction with Beer-Lambert absorption, Fresnel sky reflection, key-light specular; glass walls with Fresnel |
| **Solid** | working fast | the forward renderer: a fixed studio light, fluid as particles in one colour |
| **Debug** | checking the solver | fluid particles coloured by speed, as before |

Lit needs float render targets; where a GPU lacks them the viewport says so in the log and uses Solid. Look values
(light, sky, water colour, exposure) are numbers in `gl_film.LOOK`.

![Lit viewport](screenshots/app-lit-layout.png)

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
| Shelf of one-click tools | A **preset strip** above the viewport: Floating boxes, Dam break, Heavy splash; Cloth drape and Pod crash shown as coming. Thumbnails come with the preset browser | **Done** (milestone 2) |
| In-viewport tool and display strips | Rails on the viewport's left (Persp, Front, Side, Top, Frame) and right (Grid, Tank, Points, Bodies). Move, pin and cut tools join the left rail with the tools that need them; drawn icons replace the text labels later | **Done** (milestone 2) |
| Selected-node quick bar | Key parameters of the selection shown in a bar over the viewport | With the node editor |
| Parameters above the network | Node editor along the bottom (Blender's Geometry Nodes workspace), parameters in the right column | **Done** (milestone 4) |
| Saved desktops and workspaces | **Workspace tabs** in the header (Layout, Poly, Splat, Cloth, FX, Review), each a saved dock layout, kept between sessions. Poly and Splat are the two character workflows ([WORKSPACES.md](WORKSPACES.md)). Cloth is greyed out until cloth draws in the viewport | **Done** (milestone 2, Poly and Splat in W1) |
| Pane tabs, maximize, pin | Every dock gets tabs, a maximize button and a pin to the selected object | Milestone 3 |
| Cook controls | **Auto-cook toggle** in the timeline; cook progress with Cancel (Esc), keeping the frames already cooked | **Done** (milestone 2) |
| Flags and badges | Node flags (output, bypass, freeze) and state badges (cooking, cached, error) in our token colours | With the node editor |
| Tab menu | **Ctrl+K** opens one fuzzy search over actions, views, workspaces, presets and objects. Tab in the network joins with the node editor | **Done** (milestone 2) |
| Rich timeline (Tora's note: the current one is plain) | Frame ruler with ticks and labels; editable start/end and playback range; per-solver cache bars (cached, stale, cooking); keyframe ticks for the selection; named markers and shot notes; loop, real-time / every-frame playback and fps display; hover a frame for a thumbnail | **Done** except keyframes (no animated parameters yet) and hover thumbnails |

## Heuristic review

Each UI milestone ends with a written review against Nielsen's ten usability heuristics. Findings are fixed or logged before the milestone ships.

**Milestone U4 (part 1): workspaces that really differ, a shelf you arrange (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | Each workspace says what it is for in the status bar; FX opens on the Simulate shelf tab, Review shows "Lit shading" | Keep |
| Match with the real world | FX opens in Houdini's split: viewport left, parameters over the network on the right, spreadsheet under the viewport. Review is a screening room: viewport and timeline only | Keep |
| User control and freedom | Any change to a workspace's areas is kept; the shelf can be shown or hidden per workspace (Review starts without it) | Keep |
| Consistency and standards | Same areas and actions in every workspace, only arranged differently; switching back to Layout puts the network back under the viewport | Keep |
| Error prevention | A workspace's first layout always starts from the home positions, so FX's arrangement never leaks into a fresh Layout | Keep |
| Recognition over recall | The shelf tab follows the workspace (Create in Layout, Simulate in FX, View in Review) | Keep |
| Flexibility and efficiency | Drag shelf tools into your own order; it is saved; right-click resets a tab | Custom shelf tabs and tools from the palette (logged) |
| Aesthetic and minimalist design | Review hides every panel and the shelf; FX hides the outliner (the network is the scene) | Keep |
| Help users recover from errors | Right-click > Reset brings back the first tool order | Keep |
| Help and documentation | Workspace hints in tab tooltips and the status bar | Keep |

Contrast: no new colours.

**Milestone U3: full menus, floating shelf, live cook preview (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | While a cook runs, a badge over the viewport says "Live preview · cooking 29 / 110" and frames appear as they finish | Keep |
| Match with the real world | Menus follow Blender's order (File Edit Add Object Select View, then Simulate Render) with Blender's keys (Shift+A, H, Alt+H, Alt+A, F12) | Keep |
| User control and freedom | Every menu tears off (dotted line on top) into a floating palette; the shelf tears off into its own window and back, and can be hidden (View > Shelf brings it back, the choice is kept) | Keep |
| Consistency and standards | Shelf tools and menu items call the same actions as the header buttons and keys; Jump to Start and Start Screen no longer share one action | Keep |
| Error prevention | A shortcut test fails if one key is bound twice; Render Flipbook says what to do when nothing is cooked yet | Keep |
| Recognition over recall | Each menu item shows its key; shelf tools show icon, name and a tooltip with the key | Keep |
| Flexibility and efficiency | Drag the Box tool onto the floor to drop a box where you point (Houdini shelf style); Select Next/Previous steps through objects | Reorderable and saved shelves come in U4 |
| Aesthetic and minimalist design | Below about 1300 px the menus fold into one ☰ button before the workspace tabs fold | Keep |
| Help users recover from errors | Hide is undone by Show Hidden (Alt+H); Stop in the shelf and Esc both cancel a cook and keep the cooked frames | Keep |
| Help and documentation | Tooltips on every shelf tool; this section | Keep |

Contrast: no new text colours (the cook badge uses `text` on a near-black panel and `state.cooking` for the dot); `tests/app/test_design_system.py` passes unchanged.

**Milestone U2: start screen, headers that fit (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | The start screen shows live checks of the PC (GPU, missing tools) with a fix button | Keep |
| Match with the real world | Templates are named after shots ("Dam break"), recent scenes show a picture of the view | Keep |
| User control and freedom | Esc, a click outside or any choice closes the start screen; "Show at startup" turns it off; Help > Start Screen brings it back | Keep |
| Consistency and standards | Blender-style splash over the window; folded groups keep the same icons in the "more" menu | Keep |
| Error prevention | Missing recent files are shown greyed out with "(missing)" instead of failing on click | Keep |
| Recognition over recall | The status bar shows what each mouse button and key does in the area under the mouse | Keep |
| Flexibility and efficiency | "I mostly work with…" opens the right workspace every time | Keep |
| Aesthetic and minimalist design | At 1366 px nothing overlaps; narrower windows fold the search text, the scene name, then the tabs into one workspace button; area headers fold groups into a "more" menu, so the central area can shrink to about 360 px (room for the Cloth pattern column) | Keep |
| Help users recover from errors | A check that cannot run says so instead of hiding | Keep |
| Help and documentation | Learn links on the start screen (quick start, AI agents as an option, this page) | Write a real quick-start page (logged) |

Contrast: new tokens `text.link` (#8fb3ff) and `bg.card` (#262626) are in the contrast tests; every text colour passes AA on `bg.card`.

**Milestone U1: film viewport (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | The header shows which shading is on (checked button); a notice confirms a switch | Keep; the live cooking preview badge comes with U2 |
| Match with the real world | Water now looks like water (refraction, depth colour, reflections); shadows ground the boxes on the floor | Keep |
| User control and freedom | Shading changes are one click or Z, and kept between sessions; Debug is never more than one step away | Keep |
| Consistency and standards | Same three-button group and icons as Blender's shading buttons; Z as in Blender | Keep |
| Error prevention | Lit falls back to Solid on GPUs without float targets instead of drawing black | Keep |
| Recognition over recall | Tooltips say what each mode is for, not just its name | Keep |
| Flexibility and efficiency | Z menu, header buttons and palette all reach it | Remappable keys still to do |
| Aesthetic and minimalist design | The wire tank became glass; the debug colours left the default view | Liquid rims seen edge-on still show sphere steps at high zoom: add curvature-flow smoothing (logged) |
| Help users recover from errors | A GPU without float targets gets a working Solid view | Show the reason in the status bar (logged) |
| Help and documentation | This section and the shading tooltips | Keep |

Contrast: no new text colours; `tests/app/test_design_system.py` passes unchanged.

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

**Milestone 3: rich timeline and Blender-based look (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | Per-solver cache lanes, cooking overlay, playback fps, job progress in the status bar | Keep |
| Match with the real world | Layout and controls match Blender, which most artists already know | Keep |
| User control and freedom | Undo covers markers and scene settings too; Ctrl+Space maximize is reversible | Keep |
| Consistency and standards | One icon set, one selection colour, Blender's shortcuts where they exist (Space, Ctrl+Space, Shift+arrows, M) | Keep |
| Error prevention | Start/end fields are clamped; impossible ranges are corrected | Keep |
| Recognition over recall | Menus (File, Edit, Presets, Window, Help) list every command with its shortcut | Keep |
| Flexibility and efficiency | Workspaces, palette, menus and shortcuts reach the same actions | Remappable hotkeys still to do |
| Aesthetic and minimalist design | Tool shelf added with Select (W), Move (G), Add box (Shift+A) and Delete (X); pin and cut join with cloth and destruction | Done for current solvers |
| Help users recover from errors | Refused edits leave the scene untouched | Inline field errors next |
| Help and documentation | Tooltips on every control and menu item | Docs links from nodes later |

**Milestone 2: workspaces, presets, palette, undo, cooking (December 2026)**

| Heuristic | Finding | Action |
| --- | --- | --- |
| Visibility of system status | Cooks show "Cooking n / N" with a progress bar; undo, redo and cancel confirm in the status bar for 5 s | Keep; per-solver cache bars come with the rich timeline |
| Match with the real world | Fields show units; limits are in real units (density above 0 kg/m³, spacing 5 mm to 1 m) | Keep |
| User control and freedom | Every scene edit is undoable (Ctrl+Z / Ctrl+Shift+Z), from the UI or an agent; cooks can be cancelled | Fixed |
| Consistency and standards | Shortcuts follow DCC habits: Space, F, Home, Ctrl+K, Esc, Ctrl+Z | Keep |
| Error prevention | The engine refuses values outside each parameter's limits and keeps fluid corners ordered; fields cannot be typed past them | Fixed; inline field errors next |
| Recognition over recall | The palette lists every action with its shortcut and category | Fixed |
| Flexibility and efficiency | Drag any number to scrub it (Shift for fine); workspaces keep your own panel layout | Remappable hotkeys still to do |
| Aesthetic and minimalist design | The rails use short text labels | Replace with drawn icons in milestone 3 |
| Help users recover from errors | Refused edits leave the scene and undo history untouched | Keep |
| Help and documentation | Every parameter has a help tooltip with its limits; rails and chips have tooltips | Docs links from nodes later |

## Engineering rules

- The UI only calls the command API. No widget reaches into solver internals.
- The UI thread never waits on the GPU or a cook; results arrive by signals.
- Every UI action is a command, so undo/redo, scripting, macros and MCP all share one history.
- Layouts, hotkeys and themes are plain files so they can be versioned and shared.
- Screenshots of key screens are part of the test suite, so visual regressions are caught like bugs.

## References for study

Study the interaction patterns of studio tools (node editors, parameter panels, timelines) and modern design tools for polish, then design our own. Do not copy any product's layout, icons or artwork.
