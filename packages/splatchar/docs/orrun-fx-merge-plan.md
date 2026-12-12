# Plan: moving character generation into Orrun FX

*12 December 2026. Status: plan only. Nothing in Orrun FX changes until Tora approves the move itself.*

## Decision and scope

Tora decided (12 December 2026) that character generation moves into [Orrun FX](https://github.com/ToraEch/orrun-fx), the Warp GPU sim app, and that InsideOut is frozen. This repo's `splatchar` package becomes a **library that Orrun FX depends on**; it is not copied into Orrun FX. The go/no-go ([research-and-roadmap.md](research-and-roadmap.md#gono-go-end-to-end-hero-test-12-december-2026), PR 30) said:

- **Go** for the inside-out body: anatomy field, fat and skin sim, rigid implants.
- **Not yet** for splats as the final look.

So the plan moves the body core first, puts a **mesh on screen in Cycles first**, and keeps splats as a second render pass that has to earn its place.

This plan was written from a read-only look at Orrun FX `main` (no writes, no PRs). Orrun FX's self-hosted runner on Tora's PC has a known security problem on a public repo; nothing in this plan uses it or changes it.

## What Orrun FX looks like today

| Area | What is there (files in orrun-fx) | What it means for characters |
| --- | --- | --- |
| Solvers | `SolverAdapter` protocol: `name`, `substeps`, `build(scene, device)`, `step(dt)`, `reset()`, `stats()` (`src/orrunfx/coupling/interfaces.py`) | Our `FleshSolver` already has `build`, `step`, `reset`, `stats`. A thin adapter is enough. |
| Coupling colliders | `BoxColliders` only ("meshes with SDFs come in phase 2") | Rigid bodies and fluids can't hit a body yet. |
| Cloth colliders | `MeshCollider`: a triangle mesh read from USD and posed per time code, or inline points (`scene/scene.py`, `scene/usd_character.py`, `solvers/cloth_zozo.py` `body_frames`). It reads InsideOut packages: the mesh marked `insideout:collider`, posed with UsdSkel. ZOZO takes keyframed colliders only (one way). | **Cloth can already collide with a deforming character**, so blocker 3 is half cleared for cloth. We only need to write a posed mesh it can read. |
| Command API and MCP | One `Engine` class; every method is an MCP tool; `agent.GROUPS` splits tools into groups so small context windows can load a subset; `mcp>=2.3,<3` with `MCPServer` | Same SDK and the same "every command is a tool" pattern as `splatchar-mcp`. Our 87 commands fit in as a few new groups. |
| Rendering | Final frames in Blender Cycles through `orrunfx-blender` (USD cache in, Blender 4.2 or newer). No splats. | Mesh export path works with no Orrun change beyond scene building. A splat pass needs Blender 5.3 (see blocker 1). |
| Viewport | OpenGL 3.3, particles drawn as instanced sphere impostors | Surfels can be drawn the same way as flat disc impostors for preview. No gsplat needed in the app. |
| Packaging | PyInstaller one-folder app plus Inno Setup installer; Warp kernels ship as `.py` (`module_collection_mode="py"`). Heavy tools that pin their own PyTorch live in **private uv environments run as subprocesses** (`components/python_tool.py`, e.g. Qwen3-TTS with `torch_backend = "cu128"`). Every outside download is listed in `components/components.toml`. | `splatchar` core goes in the frozen app as `.py`. torch and gsplat go in a `python-tool` component, never into the app. |
| Versions | Python 3.11+, `warp-lang>=1.20`, `newton>=1.9`, `usd-core` optional (extra) | We pin `warp-lang>=1.10` and require `usd-core>=26.3`. Both need aligning (below). |
| AI images | ComfyUI portable, SDXL RealVisXL, ControlNet Union, IP-Adapter Plus already listed as components | Useful for blocker-adjacent work: consistent multi-view colour (the go/no-go's blotchy colour came from six SD 1.5 views disagreeing). |

## How the core plugs in

### Packaging

1. **Split `splatchar` into a light core and extras.** The core is numpy, Warp and USD: anatomy field, skeleton and MHR loader, skin sheet, flesh solver, implants, validator, package reader and writer, mesh export, GPU posing. Extras stay as they are: `splat` (torch, gsplat: fitting and our renderer), `spike`, `mcp`. Orrun FX imports only the core.
2. **Make heavy imports lazy.** Any module that imports torch, gsplat or scipy at the top moves those imports inside the functions that need them, so `import splatchar` works in the frozen app. A test imports every core module with torch blocked.
3. **Dependency form.** Orrun FX depends on `splatchar @ git+https://github.com/ToraEch/Anatomical-splat-character@vX.Y.Z` (a tag, never a branch) until we publish wheels. Each tag is a tested release; Orrun FX bumps it by PR. A private repo can't be fetched by Orrun FX's public CI without a token, so either this repo goes public at the move or Orrun FX CI gets a read-only deploy key. **This is a decision for Tora** (see the end).
4. **PyInstaller.** Add `splatchar` to `module_collection_mode` as `"py"` (Warp compiles kernels from source) and include `splatchar/data/*.json`. The self-test gains one step: build the stub arm and step it two frames on the CPU.
5. **Data and licences.** `zanatomy_mhr.json` (CC BY-SA 4.0) and `mhr_neutral.json` (Apache-2.0) ship inside the package with their notices; both are compatible with Orrun FX's GPL-3.0-or-later. The full MHR assets (690 MB LOD 1, Apache-2.0) become a `components.toml` entry downloaded on demand, never bundled. Nothing from SMPL, SKEL, FLAME or the non-commercial Z-Anatomy parts goes in, as now.
6. **torch and gsplat** (appearance fitting, our splat preview renderer) become a `python-tool` component: Python 3.12, `torch_backend = "cu128"`, gsplat from its prebuilt wheel index. Orrun FX calls `splatchar` fitting commands in that environment as a subprocess, the same way it runs Qwen3-TTS. The app itself never loads torch.

### Warp, Newton and USD versions

- **Warp.** Raise our floor to `warp-lang>=1.20` to match Orrun FX, and run our CI against the exact Warp version Orrun FX locks. Our solver already guards older Warp config names, so this is a floor change plus a test run. One process loads one Warp, so the two packages must agree; a CI job in this repo installs Orrun FX's lock file and runs our tests.
- **Devices and determinism.** Our kernels take a `device` string today; the adapter passes Orrun FX's device through. Orrun FX's deterministic mode and graph replay need our `step` to avoid host syncs and Python loops inside a frame. The 93 ms hero frame already runs on the GPU except posing the field rows from the skeleton (11 ms on the CPU), which moves to a Warp kernel in M2.
- **Newton.** We don't need Newton for the body. Rigid implants stay our own; a later option is to hand them to Newton's rigid solver as kinematic bodies.
- **USD.** Orrun FX makes `usd-core` a required dependency of the app (it is optional today) or we make our USD import lazy so a scene without characters doesn't need it. Requiring it is simpler; `usd-core>=26.3` is needed for the splat schemas.

### Command API and MCP

- **One server, not two.** `splatchar-mcp` keeps working for standalone use, but inside Orrun FX the commands register on Orrun FX's `Engine` and appear on its MCP server, so an agent drives body, cloth and sim through one connection, the same way a person does through the UI.
- **Groups.** New `agent.GROUPS`: `character` (build body, set shape, validate, implants), `character_look` (fit appearance, relight check, paint), `character_model` (cage and field modeling). Names get a `char_` prefix where they clash with Orrun FX names (`validate`, `export_mesh`).
- **Scene objects.** A `Character` object kind in Orrun FX's scene (package path, pose source, LOD tier hero or background), a `character` node in the node graph, and a `CharacterSolver` adapter that owns the skin sheet and implants. `import_character` keeps working for old InsideOut packages.
- **Skill docs.** The `orrunfx://skill` resource gains a character section written from our command docstrings, so an agent learns the body workflow from the same place as the rest.
- **Undo.** Orrun FX's `Engine` snapshots the scene for undo. Characters live as a package path plus parameters in the scene, so snapshots stay small; the 30 MB package is never copied into a snapshot.

## The four blockers

### 1. Cycles can't render splats

**Stage A: mesh export (first).** Each frame, write a posed skin mesh to the USD cache:

- **Topology:** the MHR LOD mesh (fixed triangles and UVs) carried by the field-riding skin sheet. Each mesh vertex binds to sheet particles exactly as surfels do today (`SheetSplats`, moving-least-squares), so the mesh follows sliding skin, fat and jiggle. No marching cubes per frame, which would flicker. This is the "fallback and export path" Tora kept in PR 8.
- **Colour:** bake surfel albedo, roughness and specular into UDIM textures on the MHR UVs once, at rest. The go/no-go showed both versions get the same colour, so nothing is lost.
- **Collider marking:** the same mesh carries `insideout:collider = true` (or a new `orrunfx:collider`), so Orrun FX's cloth reads it with no new code.
- **Shading in Blender:** `orrunfx-blender` gets a skin material (Principled BSDF with subsurface), which also clears most of blocker 4 for final frames.

Gate A: the go/no-go hero character, posed through 48 frames, renders in Cycles through `orrunfx-blender` with no Orrun FX solver changes; skin-to-implant clipping stays under 0.5 mm; a 200k-triangle hero mesh writes under 0.5 s per frame.

**Stage B: splat pass (later, R&D).** Blender 5.3 (released November 2026) imports Gaussian splats as point clouds from PLY, SPZ, USD and glTF, and **Cycles renders them**: each ray takes the point of highest opacity, so splats appear in reflections and indirect light. The release notes call relighting "rudimentary", performance "not ideal", and say Blender assumes splats were fitted in sRGB ([Radiance Fields](https://radiancefields.com/blender-5-3-ships-with-native-gaussian-splat-support)). So the splat pass is: write our posed surfels per frame as a USD point cloud, swap the emission shader for our albedo through a diffuse and glossy BSDF, and require Blender 5.3 only when the pass is on (Orrun FX needs 4.2 today). Unknowns to test first: whether splats cast and receive shadows in Cycles, whether 2D surfels (zero thickness) import correctly, motion blur on per-frame point clouds, and the colour-space error.

Gate B: the same 48 frames rendered as splats in Cycles beside Stage A, and the hero rows of the scorecard rerun on both. Splats replace the mesh for finals only if they win those rows.

### 2. gsplat untested on Windows

gsplat is **not on the path to a final frame** after Stage A: the sim, posing and mesh export are Warp only, and finals render in Cycles. gsplat is used for appearance fitting and our preview renderer. So:

- Install gsplat in the `python-tool` component from its prebuilt wheels. gsplat publishes [Windows wheels](https://github.com/nerfstudio-project/gsplat/blob/main/docs/INSTALL_WIN.md) for set PyTorch and CUDA pairs (`--index-url https://docs.gsplat.studio/whl/ptXXcuYYY`); pick the newest pair that matches Orrun FX's other torch tools (cu128). Building from source on a user's PC needs Visual Studio and is not an option for an installer.
- If no wheel matches, fitting runs on RunPod (already how we do it) and the app only downloads results.
- The app viewport draws surfels as disc impostors in OpenGL, so the app itself never needs gsplat.

Gate: a Windows CI job (GitHub-hosted, no GPU) installs the component and imports gsplat; a fit runs on a Windows CUDA machine once. **The only Windows CUDA machine is Tora's PC, which is also the self-hosted runner with the open security issue.** Until that runner is made safe, the Windows GPU check waits or runs by hand; nothing in this plan registers jobs on it.

### 3. Orrun FX only has box colliders

- **Cloth (now):** cleared by Stage A's collider mesh. `MeshCollider` already poses a skinned mesh per frame. Without code changes the character is a one-way collider (ZOZO needs keyframed colliders), which is right for clothes on a body.
- **Rigid bodies and fluids (next):** add an `SdfColliders` type next to `BoxColliders` in Orrun FX's coupling layer: per collider, a Warp mesh (`wp.Mesh`, refit each frame from the posed skin mesh) for exact closest-point and inside tests, plus the velocity of each vertex. Our anatomy field is a true SDF of bone, muscle and fat, but the skin sheet slides over it, so the posed skin mesh is the honest outer surface; the field stays useful for inner layers (implants, armour sockets). Newton supports mesh shapes, so the rigid solver can take a kinematic mesh body.
- **Two way (later):** tight straps that dent the skin. Lagged two-way: cloth contact forces go back to the skin sheet as external forces. This is the first real coupling of our solver into Orrun FX's coupler and comes after the one-way path works.

Gate: a box dropped on a posed character's shoulder rests on the skin, and an SPH fluid splash runs off the body without leaking through; a shirt drapes on the 48-frame hero shot with no skin poking through (measured like the neck plug test).

### 4. No shadows or SSS

- **Final frames:** Cycles gives both for the mesh path (Principled BSDF subsurface with skin radii, ray-traced shadows). Borrow InsideOut's layered skin model (melanin, blood, fitted to NIST spectra) as the starting material, since InsideOut is frozen and its ideas are free to reuse under the GPL.
- **Splat pass:** shadows depend on what Cycles does with splat point clouds (Stage B test). SSS on splats has no good answer yet; keep it out of scope until splats win the look test.
- **Preview:** our gsplat renderer and Orrun FX's viewport get a cheap shadow map and a screen-space skin blur for look checks. These never feed final frames.

## Phases

Each phase is one PR per repo (Tora's rule), ends at a gate, and is owned here until the Orrun FX side is approved.

| Phase | Work | Repo | Gate |
| --- | --- | --- | --- |
| M0. Library ready | Core and extras split, lazy imports, `warp-lang>=1.20`, CI against Orrun FX's lock, version tag `v0.3.0`, data notices | this repo | `import splatchar` with torch blocked; full test suite on Orrun FX's Warp |
| M1. Mesh export | MHR mesh carried by the skin sheet, rest bake to UDIM, per-frame USD writer with collider marking, skin material script | this repo | Gate A above, run on a 4090 pod |
| M2. Orrun FX adapter | `CharacterSolver`, `Character` object and node, `char_*` MCP groups, skill section, PyInstaller entry, CPU self-test step, field-row posing on the GPU | Orrun FX (after Tora's go) | An agent builds, poses and caches a character through Orrun FX's MCP alone; Windows installer self-test passes |
| M3. Colliders | `SdfColliders` in the coupling layer, rigid and fluid consumers, cloth on the character | Orrun FX | Blocker 3 gate above |
| M4. Look in Cycles | Skin shader from InsideOut's model, consistent colour from one concept image through SDXL and IP-Adapter (already Orrun FX components) | both | Hero rows of the scorecard rerun: mesh-from-sheet vs InsideOut-style polygons |
| M5. Splat pass (R&D) | Blender 5.3 splat export, shadows test, gsplat Windows component | both | Gate B; splats become the final look only if they win |

M0 and M1 need no approval to start (they are work in this repo). M2 onward touch Orrun FX and wait for Tora's go on the move itself. M5 can run in parallel with M3 and M4.

Rough size: M0 one day, M1 two to three days, M2 three days, M3 three to four days, M4 three days, M5 open-ended. GPU use: M1 and M4 on a 4090 pod; M3 tests on CPU in CI plus one 4090 run.

## Risks

| Risk | Likelihood | Effect | What we do |
| --- | --- | --- | --- |
| Warp version clash with Newton's pin | Medium | Kernels fail or both packages can't install together | CI job in this repo installs Orrun FX's lock; we follow their pin, never the reverse |
| Sim cost: 93 ms hero, 55 ms background per frame | High for crowds | Slow previews, too slow for many characters | Offline shots are fine; background tier rides the posed field without the sheet sim; fewer substeps (already on the roadmap) |
| Mesh carried by the sheet tangles at deep creases (elbow, armpit) | Medium | Folded or crossed triangles in Cycles | Gate A poses include the go/no-go's extreme poses; fall back to linear blend skinning per region where the sheet binding fails |
| Splats never win the look | Medium | The splat half of the project stays R&D | Already planned for: the core is renderer-independent; the mesh path ships |
| Blender 5.3 splat rendering is too limited (relight, sRGB, speed) | Medium | Stage B stalls | Keep the mesh path for finals; revisit as Blender's splat support matures |
| gsplat has no Windows wheel for our torch and CUDA pair | Low to medium | No local fitting on Windows | Fit on RunPod; the app doesn't need gsplat to run |
| Private repo as a dependency of a public one | Certain unless decided | Orrun FX CI can't install `splatchar` | Tora decides: make this repo public at the move, or a read-only deploy key |
| Self-hosted runner on a public repo | Already open in Orrun FX | A stranger's PR could run code on Tora's PC | Not touched by this plan; Windows GPU checks wait until it is fixed |
| Two MCP servers drift apart | Low | Agents learn two APIs | One command table in `splatchar`; Orrun FX registers it, never rewrites it |
| 690 MB MHR download | Certain | Slow first run | On-demand component with a progress bar; stub and background tiers work without it |

## What stays here and what moves

- **Stays in this repo:** all of `splatchar` (body, sim, appearance, painter, field modeling), its tests, GPU spikes and research. It is released as a library.
- **Moves to Orrun FX:** the adapter, scene object, node, MCP group registration, render scripts in `orrunfx-blender`, collider types and installer entries. No character science is copied into Orrun FX.
- **InsideOut:** frozen. We read it for the skin shader model and RBF correctives; Orrun FX's `import_character` keeps reading its old packages.

## Decisions for Tora

1. Approve M2 onward (the first writes to Orrun FX), once M0 and M1 pass.
2. How Orrun FX installs `splatchar`: make this repo public at the move (simplest, it is GPL anyway), or keep it private with a deploy key in Orrun FX's CI.
3. When the Orrun FX self-hosted runner is fixed, allow one Windows GPU check for gsplat on it.
