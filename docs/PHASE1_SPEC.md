# Phase 1 spec: multi-solver coupling framework

## Goal

A working framework in which independent solvers share one scene and one clock and interact through standard interfaces. Phase 1 proves it with a rigid-body solver and a simple fluid solver. Effects quality is not the goal; correct, repeatable interaction is.

## In scope

1. **Shared scene** (`orrunfx.scene`)
   - Object registry: each object has an id, an owning solver and public state arrays (Warp) for positions, orientations, velocities.
   - Static colliders (ground plane, tank walls) as meshes with SDFs.
   - Scene description load/save (JSON in phase 1; USD import of meshes).
2. **Unified time-stepping** (`orrunfx.coupling.scheduler`)
   - Global frame clock (fps configurable, default 24).
   - Per-solver substep counts; sync points where coupling exchanges happen.
   - Deterministic order of solver updates; Warp deterministic mode on.
3. **Coupling interfaces** (`orrunfx.coupling.interfaces`)
   - `ColliderProvider`, `ForceEmitter`, `ForceReceiver`, `FieldEmitter`, `FieldSampler` as abstract Python classes.
   - Data passed as Warp arrays; no host copies in the hot path.
4. **Coupler** (`orrunfx.coupling.coupler`)
   - One-way and lagged two-way coupling, configured per object pair.
   - Strong two-way coupling: interface defined, implementation deferred.
5. **Solver adapters** (`orrunfx.solvers`)
   - Rigid bodies: Newton (AVBD or MuJoCo Warp, chosen during the phase).
   - Simple fluid: a basic Warp fluid (SPH or PIC/FLIP on a small grid). It only needs to push and be pushed.
6. **Command API + MCP server** (`orrunfx.core`, `orrunfx.mcp`)
   - Commands: `create_object`, `set_param`, `get_param`, `set_coupling`, `step`, `reset`, `get_scene_stats`, `export_cache`.
   - MCP server exposes the same commands (MCP Python SDK).
7. **Caches:** per-frame export of rigid transforms and fluid particles (Alembic or USD points) readable in Blender.
8. **App shell (Qt 6):** the standalone app window with dockable panels, dark theme and design tokens from UI_DESIGN.md, a scene outliner, a parameter panel, a timeline with play/step/reset, and a first viewport that draws rigid bodies and fluid particles from GPU buffers. Every control calls the command API.
9. **Blender render path:** a script that loads the exported caches into Blender for Cycles renders.

## Out of scope

Full node editor (phase 2), cloth, fracture, smoke, fire, production-quality liquids, strong two-way coupling, differentiable optimization.

## Gate test: rigid bodies in a fluid tank

Scene: a tank of fluid, three rigid boxes of different densities (lighter than, about equal to, and heavier than the fluid) dropped from above.

Pass criteria:

- [ ] Light box floats, neutral box hovers mid-depth (within tolerance), heavy box sinks to the floor.
- [ ] Fluid surface visibly displaces and splashes on entry; no fluid particles inside rigid bodies after settling.
- [ ] Total fluid volume (particle count or grid volume) drifts by less than 2% over 10 s.
- [ ] Identical output on two runs with the same seed (bit-exact on GPU in deterministic mode).
- [ ] Runs on RTX GPU and on CPU fallback with matching qualitative results.
- [ ] Whole scene built, run and exported through MCP calls alone, with no hand-written Python.
- [ ] The gate scene can be loaded, played, scrubbed and reset from the app UI, at interactive speed on an RTX 4090.
- [ ] Caches open and render in Blender.

The gate scene is saved under `tests/coupling/` and becomes the first coupling regression test.

## Interface sketch

```python
class ColliderProvider(Protocol):
    def colliders(self) -> list[Collider]: ...          # mesh + SDF, world transform, velocity

class ForceReceiver(Protocol):
    def apply_forces(self, forces: ForceBatch) -> None: ...

class ForceEmitter(Protocol):
    def emitted_forces(self) -> ForceBatch: ...          # reaction forces on other objects

class FieldEmitter(Protocol):
    def velocity_field(self) -> Field | None: ...

class SolverAdapter(ColliderProvider, ForceReceiver, ForceEmitter, FieldEmitter, Protocol):
    name: str
    substeps: int
    def step(self, dt: float) -> None: ...
```

These signatures are a starting point and will change during phase 1.

## Open questions

- AVBD (Newton `SolverVBD`) or MuJoCo Warp for phase-1 rigid bodies?
- SPH or PIC/FLIP for the placeholder fluid?
- JSON or USD as the phase-1 scene format?
- Does the app run the engine in-process, with MCP served from the same process, or talk to a separate engine process?
- Phase-1 viewport: start straight in Slang, or ship a simpler OpenGL/Qt RHI viewport first and swap it later?
