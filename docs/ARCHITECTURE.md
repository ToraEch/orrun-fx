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
- Viewport written in Slang (Vulkan / D3D12), drawing simulation buffers straight from GPU memory, embedded in a Qt window.
- OpenColorIO 2.5 with ACES so the viewport matches final renders.
- Blender is not a front end. It stays a render and export target, and Blender code may be borrowed piece by piece under the GPL.
- Gaffer (BSD-3) is a reference for node-graph and pipeline design, not a host.

## Rendering

Final frames are rendered outside the engine: export USD + VDB and render in Blender Cycles. A Cycles library or Hydra delegate can come later.

## Language split

Python for the graph, nodes, coupling and MCP server; Warp kernels for all heavy math; C++ only where a library requires it (OpenVDB, viewport).


## Node graph (December 2026)

Phase 1 keeps the scene (`orrunfx/scene/scene.py`) as the single source of truth. `orrunfx/core/graph.py`
projects it as a node graph: object nodes feed their solver, colliders feed every solver, solvers feed the
output, and coupling rules are wires between solvers. The node editor edits the scene only through commands
(`set_coupling`, `remove_coupling`, `create_object`, `delete_object`, `set_node_layout`), so agents see the
same graph with `describe_graph`. Node positions are view data: undoing them never invalidates a cooked
simulation. A procedural graph (nodes that generate and modify geometry, with cook dependencies) builds on
this in phase 2.
