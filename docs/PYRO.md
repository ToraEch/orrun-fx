# Smoke and fire (gas solver)

Orrun FX simulates smoke, fire and other gases on a **sparse GPU grid** written in Warp. It is built as a
general gas engine, not a smoke-only tool: clouds, storms, lightning-lit air, nebulae and spells reuse the
same grid and building blocks.

Code: `src/orrunfx/gas/` (engine) and `src/orrunfx/solvers/gas.py` (the adapter on the shared clock).

## How it works

| Part | What it does | File |
| --- | --- | --- |
| Sparse tile grid | Space is cut into 8 x 8 x 8 voxel tiles; only tiles with smoke, heat, fuel or a source hold memory. A tile is exactly an OpenVDB leaf node, so export is a copy. Tiles wake ahead of the gas and sleep behind it every step. | `gas/grid.py` |
| Advection | Second-order Runge-Kutta back-trace plus a MacCormack correction with a limiter: sharp detail without overshoots. | `gas/ops.py` |
| Forces | Ideal-gas buoyancy from the exact density deficit dT / (T_ambient + dT), in real kelvin (the usual Boussinesq dT / T_ambient makes a 2000 K flame rise at 7 g; this stays under 1 g), smoke weight, vorticity confinement masked to where smoke or heat is, and moving curl-noise turbulence where it is hot. | `gas/ops.py`, `gas/combustion.py` |
| Combustion | Fuel burns above an ignition temperature as a first-order reaction (exact per step, never burns more than there is), releasing heat, soot, visible flame with its own lifetime, and expansion that the pressure solve turns into billowing and blast. | `gas/combustion.py` |
| Pressure | Conjugate gradients with a multigrid V-cycle preconditioner (MGPCG) on the sparse tiles: about 7 to 10 iterations whatever the grid size. Coarse levels are sparse tile grids too. | `gas/pressure.py` |
| Boundaries | Closed sides are walls, open sides let gas leave; the outer layer of the active region is open air (pressure 0), so the solve and the velocity update always see the same faces. | `gas/ops.py` |
| Sources | Spheres and boxes (posable, so they can ride on rigid bodies), "max" or "add" emission, moving Perlin noise, start and end frames. | `gas/sources.py` |
| VDB export | Pure numpy OpenVDB writer (format 224): density, temperature and velocity in one file per frame; checked voxel by voxel against the OpenVDB library inside Blender. A matching reader loads our caches back. | `gas/vdb.py` |

Everything runs on the RTX GPU or the CPU from the same kernels. Kernels only gather (no float atomics), so
a re-run gives the same voxels bit for bit, in fast mode too.

### Coupling

| Rule (`scene.coupling`) | Effect |
| --- | --- |
| `{"source": "rigid", "target": "gas", "mode": "one_way"}` (or `"anim"`) | Boxes are solid to the gas; the faces around them move with the box (moving and spinning), so a falling crate pushes smoke aside and leaves a wake. |
| `{"source": "rigid", "target": "gas", "mode": "lagged"}` | Also the gas pushes back: quadratic air drag, 1/2 rho Cd A v^2, from the gas velocity around each box and the air density at its temperature (hot air is thinner). Capped so a light body never overshoots the gas speed in one handover. A jet lifts a 2 g chip; a 6 kg block falls through it. |
| `{"source": "gas", "target": "cloth", "mode": "field"}` | Cloth (VBD backend) feels the moving air: per-triangle drag against the sampled gas velocity, wind included. `cloth_backend: auto` picks VBD for such scenes. |

`GasSource.attach_to` names a rigid or animated box: the source rides on it (centre is an offset in the box's
frame) and pushes gas with the box's velocity and spin, so burning wreckage trails smoke. `GasDomain.wind`
is a uniform background air velocity: stored velocities are relative to it, so still air far from any smoke
blows with it, solids hold it back, and VDB velocity includes it.

### On the shared clock

The gas takes as many steps per frame as its fastest gas needs (CFL, up to `max_steps`), not one per
coupling handover. With a rigid solver handing over 24 times a frame, the gas still steps 1 to 8 times,
on evenly spread handovers, and when it needs more than the handovers it asks the scheduler to split them.

### Reusing it (storms, clouds, spells)

`GasSolver` takes a list of named channels (`Channel`), and lists of reactions, extra forces and collider
rasterizers. A storm solver is a `GasSolver` with humidity and cloud-water channels, a condensation
reaction and a large-scale wind force; nothing in the grid, advection or pressure code changes.

## Scene objects

- `GasDomain`: the box of air, voxel size, closed sides (`-z` is the ground), ambient temperature, buoyancy,
  smoke weight, vorticity, dissipation, cooling, wind, CFL and the most steps per frame; combustion
  (ignition, burn rate, heat, max temperature, soot, flame lifetime, expansion) and turbulence (strength, size).
- `GasSource`: shape, centre, size, density, temperature (kelvin above ambient), fuel, velocity, mode,
  noise, start and end frames, and `attach_to` (a rigid or animated box it rides on).

## Presets, nodes and agent commands

- `gas/presets.py` holds twelve tuned setups: campfire, torch, candle, explosion, smoke column, wreckage fire,
  smoke trail, thruster, spell burst, spell wisp, dust puff, steam vent. `build(preset, name, position, scale,
  detail)` scales lengths by `scale`, speeds by its square root (Froude scaling, so a bigger fire looks the
  same, only slower), and keeps the voxel count unless `detail` changes it.
- Nodes: **Gas Domain** (sides: ground, open, walls), **Gas Source**, **Pyro Preset** (makes a domain named
  after the node plus its sources) and **Gas Solver**. One gas domain per scene for now.
- MCP group `gas`: `list_pyro_presets`, `create_pyro`, `export_gas_vdb`. `create_object` also takes
  `gas_domain` and `gas_source`, and `set_coupling` takes mode `field` (cloth in the gas).
- In the app: the command palette lists "Add <preset> (smoke and fire)"; the outliner has a Smoke and Fire
  group; domains and sources have their own property panels.

## Survey: published methods and their licences (December 2026)

Methods with code we may use or port need a licence that allows it; papers without a code licence are
implemented from the paper only.

| Method | What it gives | Code and licence | How we use it |
| --- | --- | --- | --- |
| Leapfrog Flow Maps (Sun et al., SIGGRAPH 2025) | Long-lived vortices in real time; matrix-free AMGPCG projection | [github.com/yuchen-sun-cg/lfm](https://github.com/yuchen-sun-cg/lfm), MIT (C++/CUDA) | Flow-map advection phase: port the leapfrog impulse scheme to Warp, credit kept |
| Particle Flow Maps / Vortex Particle Flow Maps (Georgia Tech, 2024-2025) | Vortex detail that survives hundreds of frames | Papers ([PFM site](https://pfm-gatech.github.io/pfm-website)); code licences not stated | From the papers only |
| Cirrus: adaptive hybrid particle-grid flow maps (2025) | 8^3-tile adaptive grids on one RTX 4090, 512 x 512 x 2048 effective | [github.com/wang-mengdi/Cirrus](https://github.com/wang-mengdi/Cirrus), no licence file | Ideas only (our tiles match its 8^3 layout) |
| Fluid Simulation on Neural Flow Maps (2023) | Compressed long-range flow maps | [neural_flow_maps_code](https://github.com/yitongdeng-projects/neural_flow_maps_code), no licence file | Ideas only |
| MGPCG (McAdams, Sifakis and Teran 2010) | Multigrid-preconditioned CG for large Poisson solves | Paper | Built (`gas/pressure.py`) |
| fVDB (NVIDIA, 2024) | Sparse convolutions on VDB grids for learned upres | Apache-2.0 ([developer.nvidia.com/fvdb](https://developer.nvidia.com/fvdb)) | Candidate for learned upres, trained on our own sims |
| neural-vfx (2026) | Low-res GPU sim plus learned detail, 2D demo | MIT, no weights; author calls it a tech demo | Reference only |
| tinyvdb (2026) | Header-only VDB read/write with Python wheels | Apache-2.0 | Not needed: our own writer covers export |

## Aiming past Houdini Pyro

Already: GPU sparse solve from the start, multigrid projection, physically scaled buoyancy, bit-repeatable
runs, one engine shared with storms and spells. Planned in later phases: flow-map advection (vortices that
last), combustion with real heat release and expansion, two-way coupling with debris and cloth, learned
upres trained on our own sims, NanoVDB quantized caches, and art direction with Warp's autodiff.

## Phases

1. **Gas core (PR 77):** sparse grid, advection, buoyancy, vorticity, MGPCG pressure, sources, VDB export.
2. **Combustion (built):** fuel, burn, flame, heat release, expansion, soot, turbulence.
3. **Coupling (built):** rigid and animated boxes push the gas; gas drags debris; sources ride on bodies;
   domain wind; cloth samples the gas velocity. Mesh colliders (characters) and ZOZO cloth in gas come later.
4. **Preset nodes (built):** twelve presets, Gas Domain/Source/Pyro Preset/Gas Solver nodes, MCP commands,
   app panels and palette entries.
5. **Look (built):** `export_gas_sequence` writes `gas_####.vdb` + `pyro.json`; `orrunfx-blender <folder>` runs
   `render/blender_pyro.py`: soot as a warm grey forward-scattering volume, fire as Cycles blackbody emission at the
   simulated temperature (air temperature added back) scaled by `flame`. The `pyro-look` workflow simulates
   campfire, explosion and smoke column at detail 2 on the RTX 4090 (RunPod fallback) and renders 1080p stills.

### Shading gotcha

Principled Volume's *Density/Temperature Attribute* fields multiply the node's inputs by grids of those names.
We wire the grids in through Attribute nodes, so those fields are cleared; leaving "temperature" set squares the
temperature (millions of kelvin) and blows the fire out to white at any intensity. Blackbody intensity 1 is
physically accurate; `--flame` (default 6) brightens it for the dim key light.
