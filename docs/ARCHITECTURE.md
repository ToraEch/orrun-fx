# Architecture outline

This is the target architecture. Sections marked *later* are not part of phase 1.

## Principles

1. **One command API.** Every action, from the Qt app, a script or an AI agent, goes through the same command API. Anything an artist can do, an agent can do over MCP.
2. **Coupling first.** Solvers plug into a shared coupling layer that exists before any single effect is polished. A new solver joins an interaction system that already works.
3. **Data stays on the GPU.** Heavy data lives in Warp arrays from start to finish. Python schedules kernels; it never loops over points.
4. **Repeatable shots.** Fixed seeds, Warp's deterministic mode and versioned caches, so a re-run gives the same frames.
5. **Standard files.** USD for scenes, VDB for volumes, Alembic/USD for geometry caches, EXR for images.

## Layers

```
 ┌───────────────────────────────────────────────────────────┐
 │ Standalone Qt 6 app: node editor, viewport, panels        │
 ├───────────────────────────────────────────────────────────┤
 │ MCP server            │ Python scripting │ CLI batch cook  │
 ├───────────────────────────────────────────────────────────┤
 │ Command API  (create_node, connect, set_param, cook, ...) │
 ├───────────────────────────────────────────────────────────┤
 │ Node graph + cook engine        (orrunfx.core)            │
 ├───────────────────────────────────────────────────────────┤
 │ Shared scene state + clock      (orrunfx.scene)           │
 │ Coupling layer + scheduler      (orrunfx.coupling)        │
 ├───────────────────────────────────────────────────────────┤
 │ Solver adapters                 (orrunfx.solvers)         │
 │  Newton: AVBD rigid, VBD cloth, MPM │ NeDO │ rods │ fluids │
 ├───────────────────────────────────────────────────────────┤
 │ NVIDIA Warp (CUDA on RTX, CPU fallback) │ NanoVDB │ USD    │
 └───────────────────────────────────────────────────────────┘
```

## Shared scene and clock

- One scene holds every body, particle set, mesh and grid. Each object is **owned** by exactly one solver, but every solver can read every object's public state (positions, velocities, colliders).
- One clock advances frames. Inside a frame, the scheduler gives each solver its own substep count and interleaves them so exchanges happen at agreed sync points.
- This follows Newton's design, where a single `Model` is split into parts owned by different solvers.
- Frames are recorded once and replayed as one Warp graph when every solver allows it (see [PERFORMANCE.md](PERFORMANCE.md)).

## Coupling interfaces

Every solver adapter implements the same small set of interfaces:

| Interface | Direction | Examples |
| --- | --- | --- |
| `ColliderProvider` | solver → others | rigid hull as mesh + SDF; terrain heightfield |
| `ForceReceiver` / `ForceEmitter` | both | fluid drag and buoyancy on rigid bodies; contact impulses back to fluid |
| `FieldEmitter` | solver → others | wind velocity field, water flow, temperature |
| `FieldSampler` | others → solver | cloth sampling wind; smoke sampling a rigid body's velocity |

Coupling strength is chosen **per pair** of objects:

- **One-way:** animated or kinematic bodies push others and are not pushed back (characters in smoke).
- **Lagged two-way:** each side feels the other's force one substep late. Cheap; fine for debris in smoke, cloth on rigid bodies, floating objects.
- **Strong two-way:** iterate until interface forces balance. Costlier; for heavy bodies in deep water. *Phase 1 defines the interface; implementation can come later.*
- **Field:** a solver's moving air or water blows on another (gas -> cloth): `{"mode": "field"}`.
- **Shared medium:** where materials truly mix (sand, mud, snow, debris in water), put them in one MPM sim instead of coupling separate solvers. *Later.*

## Node graph

- A node is a Python class with a parameter schema and a `cook` function that launches Warp kernels. An agent can add a node by writing one file.
- Graphs serialize to USD (or a USD-adjacent JSON in phase 1) so scenes open in other tools.
- Cooking is lazy and cached; dirty propagation reruns only what changed.

## Command and MCP API

The MCP tools mirror the command API one-to-one. Initial set:

`create_node`, `delete_node`, `connect`, `set_param`, `get_param`, `cook`, `step`, `reset`, `get_scene_stats`, `export_cache`, `render_preview` (later, returns an image).

*Later:* `optimize_params` for differentiable art direction using Warp's autodiff.

## Front end

One standalone desktop app, `orrunfx.app`, built on Qt 6 (PySide6). It is a client of the command API like any agent, so the UI can never do something an agent can't. The UI is a first-class goal, not an afterthought: see [UI_DESIGN.md](UI_DESIGN.md).

- Own node editor on Qt's graphics scene, moving to GPU drawing for large graphs.
- Viewport: Slang on Vulkan in a native child window of the Qt shell (`app/vk/`: SlangPy render pipelines for every view mode, the brick field traced directly, Lit, Rendered = Orrun Render's real-time path tracing). The Stage's glass and the Qt widgets over the view are drawn in the same frame (`vk/chrome.py`, `vk/glass.py`), view labels with GPU text (`vk/text.py`). No GPU: Mesa lavapipe runs the same code. The OpenGL viewport (`app/gl_viewport.py`) and the QPainter view (`app/viewport.py`) remain only as fallbacks until the Vulkan view ships everywhere (`ORRUNFX_VIEWPORT=vulkan|gl|software`). Notes: docs/handoff/notes/vulkan-viewport.md.
- OpenColorIO 2.5 with ACES so the viewport matches final renders.
- Blender is not a front end. It stays a render and export target, and Blender code may be borrowed piece by piece under the GPL.
- Gaffer (BSD-3) is a reference for node-graph and pipeline design, not a host.

## Unified material field (in progress)

The direction for geometry is one adaptive field per object (shape, matter, light, motion) in a sparse tree of
8 x 8 x 8-cell bricks, read and written by the modeler, the solvers and the renderer, with splats, quads,
particles and strands as views made from it ([UNIFIED_FIELD.md](UNIFIED_FIELD.md)). U1, the brick store, is
built (`orrunfx.unified.bricks`: distance with sharp-edge cells, surface tiles, custom channels, edit layers, instances, levels of
detail, an `orrunfx.stream/1` folder Orrun Render reads with numpy alone), and its views are built
(`orrunfx.unified.views`, U2: splats, quads, particles and strands made from the bricks on demand; posing and
instances move a view after it is made; the Field Views node). The solvers don't use it yet: solvers writing back
(U3) and the renderer reading it (U4) come next.

## Rendering

*Today:* final frames come from Orrun Render (Slang/Vulkan, film and viewport) as multilayer EXR with Blender pass names; Blender is used only for compositing, and Cycles stays a reference renderer in tests ([RENDERING.md](RENDERING.md)).

## Language split

Python for the graph, nodes, coupling, UI and MCP server; Warp kernels for all heavy GPU math; a small Rust core (`native/orrunfx-core`, [NATIVE_CORE.md](NATIVE_CORE.md)) for measured CPU hot loops and binary file readers, each with a numpy twin. Rust, not C++, for new native code; a C++ library that is needed (OpenVDB, OpenSubdiv) is wrapped inside that core. The Rust judging round (Dec 13, 2026) kept this split: no move of the UI, graph or commands to Rust.


## Node graph in practice

The procedural graph (`orrunfx/core/nodegraph.py`) is the source of truth; the scene is what it cooks to. Design, node types and next steps are in [NODE_GRAPH.md](NODE_GRAPH.md).

