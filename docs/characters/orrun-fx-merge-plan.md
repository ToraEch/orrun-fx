# Plan: moving character generation into Orrun FX

*12 December 2026, revised the same day. Status: plan only. Nothing in Orrun FX changes until the move PR there is opened from the Orrun FX project.*

## Decision and scope

Tora decided (12 December 2026) that character generation moves into [Orrun FX](https://github.com/ToraEch/orrun-fx), the Warp GPU sim app, and that InsideOut is frozen. Later the same day Tora went further: **the whole project moves into Orrun FX**, both as a project (threads, memory, decisions) and as code, so the two stop pulling against each other. The handoff note for the Orrun FX project is [handoff-orrun-fx.md](handoff-orrun-fx.md).

What that changes in this plan:

- **One repo.** `splatchar` moves **into the orrun-fx repo as a package** (a monorepo), with its history. It no longer stays here as a separate library that Orrun FX installs from a git tag. This repo is frozen and archived once the move lands. This also settles the private-repo dependency question (see "Public or private" below).
- **Two pipelines, one core, both first-class.** Orrun FX gets a polygon pipeline and a splat pipeline as two outputs of the same character: the same anatomy field, fat and skin sim and implants feed a posed mesh (for Cycles, Paint on UDIM maps and cloth) and posed surfels (for the splat renderer, the painter and field modeling). Some users will want polygon workflows and some the splat workflows; neither is a second-class export of the other.
- **Splats keep full-speed development.** The go/no-go ([research-and-roadmap.md](research-and-roadmap.md#gono-go-end-to-end-hero-test-12-december-2026), PR 30) said **go** for the inside-out body and **not yet** for splats as the final look. That verdict decides which output is the *default* for hero finals today (the mesh), not how much work splats get. Splat work (film-look skin, painter, field modeling, density, the Cycles splat pass) runs in parallel with the polygon path from the first phase.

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

### Where the code lands in orrun-fx

`splatchar` keeps its own name, `pyproject.toml` and extras, as a workspace member of the orrun-fx repo:

```
orrun-fx/
  src/orrunfx/                 # the app, unchanged
  packages/splatchar/          # this repo's src/, tests/, tools/, scripts/, data notices, pyproject.toml
  blender/splat_painter/       # the painter add-on (or packages/splatchar/blender/ if Orrun FX prefers)
  docs/characters/             # this repo's docs/, incl. research, format spec and images
  .github/workflows/char-*.yml # this repo's CI and gpu-* workflows, path-filtered to packages/splatchar/**
```

- **Why a separate package and not code inside `src/orrunfx`:** the core must stay importable without the app (MCP server, RunPod jobs, the Blender painter's sidecar CLI), its heavy extras (torch, gsplat) must stay out of the frozen app, and its tests and GPU jobs should only run when its files change. A uv workspace member gives all three; Orrun FX depends on it by path (`splatchar = { workspace = true }`), so one commit can change both sides.
- **History:** imported with `git filter-repo --to-subdirectory-filter packages/splatchar` on a fresh clone of this repo, then merged into orrun-fx with `--allow-unrelated-histories` in one PR. `git blame` and the PR numbers in commit messages keep working (PR numbers refer to this repo; the README in `packages/splatchar` says so). Docs move to `docs/characters/` in a follow-up commit in the same PR.
- **What does not move:** `pixel-pop` (a standalone page, not in this repo), the RunPod launcher (`src/splatchar/cloud/runpod.py` was ported *from* Orrun FX; the moved package uses Orrun FX's own launcher instead and the copy is deleted), and anything Orrun FX already has (its CI cancel rule, its licence file).
- **Secrets and images:** `RUNPOD_API_KEY` and `GH_RUNNER_PAT` must be added to orrun-fx before the `char-gpu-*` workflows can run; until then they skip, as they did here. The prebuilt image `ghcr.io/toraech/splatchar-gpu-runner` is public and keeps its name; its build workflow moves with the package.
- **This repo after the move:** README points to orrun-fx, open branches are merged or closed first, then the repo is archived (read-only). Nothing is deleted.

### Public or private

orrun-fx is public (it went public so its heavy Actions use stays free; making it private would turn that into real charges). Moving `splatchar` into it makes the splat code, docs and research **public**. This repo was private by intent; **Tora approved going public on 12 December 2026**. Everything here is already GPL-3.0-or-later and the shipped data is commercial-safe (Apache-2.0 MHR, CC BY-SA 4.0 Z-Anatomy subset), so there is no licence reason against it. Before it goes public, check: no secrets in history (the move PR runs a secret scan on the filtered history), the hero test images in `docs/images/hero/` are synthetic and AI-made (no real people), and the research docs name no private details. The alternative, a private orrun-fx, costs real Actions money and is not recommended.

On a public repo the GPU workflows must stay safe: they trigger only from labels on same-repo branches (never `pull_request_target`, never fork PRs), use RunPod ephemeral runners only, and **never run on the self-hosted runner on Tora's PC**, which has an open security issue on a public repo.

### Packaging

1. **Split `splatchar` into a light core and extras.** The core is numpy, Warp and USD: anatomy field, skeleton and MHR loader, skin sheet, flesh solver, implants, validator, package reader and writer, mesh export, GPU posing. Extras stay as they are: `splat` (torch, gsplat: fitting and our renderer), `spike`, `mcp`. Orrun FX imports only the core.
2. **Make heavy imports lazy.** Any module that imports torch, gsplat or scipy at the top moves those imports inside the functions that need them, so `import splatchar` works in the frozen app. A test imports every core module with torch blocked.
3. **Dependency form.** Orrun FX depends on the workspace member by path, so there are no release tags, no git URL and no deploy key. A change that touches both the core and the adapter lands in one PR with both test suites.
4. **PyInstaller.** Add `splatchar` to `module_collection_mode` as `"py"` (Warp compiles kernels from source) and include `splatchar/data/*.json`. The self-test gains one step: build the stub arm and step it two frames on the CPU.
5. **Data and licences.** `zanatomy_mhr.json` (CC BY-SA 4.0) and `mhr_neutral.json` (Apache-2.0) ship inside the package with their notices; both are compatible with Orrun FX's GPL-3.0-or-later. The full MHR assets (690 MB LOD 1, Apache-2.0) become a `components.toml` entry downloaded on demand, never bundled. Nothing from SMPL, SKEL, FLAME or the non-commercial Z-Anatomy parts goes in, as now.
6. **torch and gsplat** (appearance fitting, our splat preview renderer) become a `python-tool` component: Python 3.12, `torch_backend = "cu128"`, gsplat from its prebuilt wheel index. Orrun FX calls `splatchar` fitting commands in that environment as a subprocess, the same way it runs Qwen3-TTS. The app itself never loads torch.

### Warp, Newton and USD versions

- **Warp.** Raise our floor to `warp-lang>=1.20` to match Orrun FX. In the monorepo there is one lock file, so both packages resolve the same Warp by construction; the `char-ci` job runs our tests against it. Our solver already guards older Warp config names, so this is a floor change plus a test run.
- **Devices and determinism.** Our kernels take a `device` string today; the adapter passes Orrun FX's device through. Orrun FX's deterministic mode and graph replay need our `step` to avoid host syncs and Python loops inside a frame. The 93 ms hero frame already runs on the GPU except posing the field rows from the skeleton (11 ms on the CPU), which moves to a Warp kernel in M2.
- **Newton.** We don't need Newton for the body. Rigid implants stay our own; a later option is to hand them to Newton's rigid solver as kinematic bodies.
- **USD.** Orrun FX makes `usd-core` a required dependency of the app (it is optional today) or we make our USD import lazy so a scene without characters doesn't need it. Requiring it is simpler; `usd-core>=26.3` is needed for the splat schemas.

### Command API and MCP

- **One server, not two.** `splatchar-mcp` keeps working for standalone use, but inside Orrun FX the commands register on Orrun FX's `Engine` and appear on its MCP server, so an agent drives body, cloth and sim through one connection, the same way a person does through the UI.
- **Groups.** New `agent.GROUPS`: `character` (build body, set shape, validate, implants), `character_look` (fit appearance, relight check, paint), `character_model` (cage and field modeling). Names get a `char_` prefix where they clash with Orrun FX names (`validate`, `export_mesh`).
- **Scene objects.** A `Character` object kind in Orrun FX's scene (package path, pose source, LOD tier hero or background), a `character` node in the node graph, and a `CharacterSolver` adapter that owns the skin sheet and implants. `import_character` keeps working for old InsideOut packages.
- **Skill docs.** The `orrunfx://skill` resource gains a character section written from our command docstrings, so an agent learns the body workflow from the same place as the rest.
- **Undo.** Orrun FX's `Engine` snapshots the scene for undo. Characters live as a package path plus parameters in the scene, so snapshots stay small; the 30 MB package is never copied into a snapshot.

## Blender add-on

*Added 12 December 2026 (Tora said yes). Built after X1, as part of the polygon track.*

Animators keep animating in Blender. Orrun FX is where the simulation happens, so Blender needs a
bridge, not a second character tool. That bridge is **one thin add-on, "Orrun FX for Blender"**:

- **Import:** read the character package (MHR rig and the posed mesh from P1; splats later, after
  S3) as an armature with a bound mesh, ready to animate, in metres, Z up, A-pose.
- **Send:** write the animation (joint curves, or a baked UsdSkel clip) and send it to Orrun FX,
  which runs the skin and fat sim, implants, cloth and sound on it, through the same commands the
  MCP server and CLI use. Orrun FX can run headless for this; the add-on never loads Warp or torch.
- **Bring back:** load the results as caches on the same timeline: the simulated skin as a USD or
  mesh cache on the character, cloth caches, and the sound mix as a sound strip. Re-sending after an
  animation change replaces the caches.
- **One add-on, not four:** it merges what is now spread out: the sound bridge
  (`src/orrunfx/audio/blender/`), the Audio2Face import (`src/orrunfx/audio/voice/blender/a2f_import.py`)
  and the Splat Painter (`packages/splatchar/blender/splat_painter`) become panels of the same
  add-on. `orrunfx-blender` (final renders from USD caches) keeps working as it is.
- **Licence and packaging:** GPL-3.0-or-later like the rest, shipped as a Blender extension zip
  built in CI, with a headless Blender test the way `char-ci` tests the painter today.

InsideOut stays frozen; its importer for old packages is not carried over, since Orrun FX's
`import_character` already reads them.

## The four blockers

### 1. Cycles can't render splats

**Stage A: mesh export (first).** Each frame, write a posed skin mesh to the USD cache:

- **Topology:** the MHR LOD mesh (fixed triangles and UVs) carried by the field-riding skin sheet. Each mesh vertex binds to sheet particles exactly as surfels do today (`SheetSplats`, moving-least-squares), so the mesh follows sliding skin, fat and jiggle. No marching cubes per frame, which would flicker. This is the "fallback and export path" Tora kept in PR 8.
- **Colour:** bake surfel albedo, roughness and specular into UDIM textures on the MHR UVs once, at rest. The go/no-go showed both versions get the same colour, so nothing is lost.
- **Collider marking:** the same mesh carries `insideout:collider = true` (or a new `orrunfx:collider`), so Orrun FX's cloth reads it with no new code.
- **Shading in Blender:** `orrunfx-blender` gets a skin material (Principled BSDF with subsurface), which also clears most of blocker 4 for final frames.

Gate A: the go/no-go hero character, posed through 48 frames, renders in Cycles through `orrunfx-blender` with no Orrun FX solver changes; skin-to-implant clipping stays under 0.5 mm; a 200k-triangle hero mesh writes under 0.5 s per frame.

**Stage B: splat pass (splat pipeline, phase S3).** Blender 5.3 (released November 2026) imports Gaussian splats as point clouds from PLY, SPZ, USD and glTF, and **Cycles renders them**: each ray takes the point of highest opacity, so splats appear in reflections and indirect light. The release notes call relighting "rudimentary", performance "not ideal", and say Blender assumes splats were fitted in sRGB ([Radiance Fields](https://radiancefields.com/blender-5-3-ships-with-native-gaussian-splat-support)). So the splat pass is: write our posed surfels per frame as a USD point cloud, swap the emission shader for our albedo through a diffuse and glossy BSDF, and require Blender 5.3 only when the pass is on (Orrun FX needs 4.2 today). Unknowns to test first: whether splats cast and receive shadows in Cycles, whether 2D surfels (zero thickness) import correctly, motion blur on per-frame point clouds, and the colour-space error.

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
- **Splat pass:** shadows depend on what Cycles does with splat point clouds (Stage B test). Shadows and SSS in our own splat renderer are splat-track work (S1, PR 33), not deferred.
- **Preview:** our gsplat renderer and Orrun FX's viewport get a cheap shadow map and a screen-space skin blur for look checks. These never feed final frames.

## Phases

Each phase or workstream is one PR (Tora's rule), with later commits added to it, and ends at a gate. After X1 every PR is in orrun-fx. The polygon track (P) and the splat track (S) run in parallel from X1 on; both build on the same core phases.

**Move**

| Phase | Work | Repo | Gate |
| --- | --- | --- | --- |
| X0. Close out here | Finish or close the open PRs in this repo (26, 27, 33, 34, 35, 36 at the time of writing); docs-only handoff (this PR) | this repo | No open PRs or unmerged `claude/*` branches with unique work |
| X1. Import | `filter-repo` into `packages/splatchar`, docs to `docs/characters/`, workflows renamed `char-*` with path filters, uv workspace entry, secrets added, delete the duplicate RunPod launcher, secret scan on history | orrun-fx | orrun-fx CI green with our tests in it; `char-gpu-tests` runs once on a 4090 pod |
| X2. Archive | README pointer to orrun-fx, archive this repo | this repo | Repo read-only |

**Shared core** (both pipelines need it)

| Phase | Work | Gate |
| --- | --- | --- |
| M0. Core ready | Core and extras split, lazy imports, `warp-lang>=1.20`, data notices, PyInstaller entry; one pod-image recipe with a shared base and two images (`orrun-fx-gpu-runner`, `splatchar-gpu-runner` adds torch, gsplat and MHR assets), built by one workflow (Tora, 12 December 2026: not one merged image, so Orrun FX jobs don't pull the character extras) | `import splatchar` with torch blocked; full suite on Orrun FX's Warp |
| M2. Orrun FX adapter | `CharacterSolver`, `Character` object and node, `char_*` MCP groups, skill section, CPU self-test step, field-row posing on the GPU | An agent builds, poses and caches a character through Orrun FX's MCP alone; Windows installer self-test passes |
| M3. Colliders | `SdfColliders` in the coupling layer, rigid and fluid consumers, cloth on the character | Blocker 3 gate above |

**Polygon pipeline (P)**

| Phase | Work | Gate |
| --- | --- | --- |
| P1. Mesh export (was M1) | MHR mesh carried by the skin sheet, rest bake to UDIM, per-frame USD writer with collider marking, skin material script | Gate A above, on a 4090 pod |
| P2. Look in Cycles (was M4) | Skin shader from InsideOut's measured skin model, consistent colour from one concept image through SDXL and IP-Adapter (already Orrun FX components), Paint on the UDIM maps (our own painter, docs/PAINTER_PARITY.md) | Hero rows of the scorecard: mesh-from-sheet vs InsideOut-style polygons |
| P3. Polygon modeling in | Import a polygon sculpt or a Blender mesh as the target shape for field fitting, so polygon modelers keep their tools and still get the inside-out body | A Blender-sculpted body drives the field fit within the current fit error (2.4 mm RMS) |
| P4. Orrun FX for Blender | One thin add-on (see "Blender add-on" below): import the character package ready to animate, send the animation to Orrun FX for skin, fat, cloth and sound sims, bring the results back as caches. Folds in the existing Blender add-ons | An animator imports a character, animates it in Blender, and gets the simulated skin, cloth and sound back on the same timeline with no other tool open |

**Splat pipeline (S)**, full speed, not R&D

| Phase | Work | Gate |
| --- | --- | --- |
| S1. Film-look skin | Land PR 33 (deferred shading, shadows, SSS, pores, Cycles reference) and stretch density (PR 27) in the moved package | Up-close hero rows (speckle, glassy, wet) rerun against the go/no-go baseline |
| S2. Painter and field modeling in the app | Splat Painter and field modeling commands registered as `char_look` and `char_model` MCP groups; viewport draws surfels as disc impostors | An agent paints and models a prop through Orrun FX's MCP alone |
| S3. Splat pass in Cycles (was M5) | Blender 5.3 splat export, shadows test, gsplat Windows component | Gate B |
| S4. Splats as default look | Rerun the full scorecard, hero and background | Splats become the default hero output only where they win the rows; both outputs stay available either way |

M0, P1 and S1 can start as soon as X1 lands. Rough size: X1 one day, X2 an hour, M0 one day, M2 three days, M3 three to four days, P1 two to three days, P2 three days, P3 two days, S1 to S4 open-ended but staffed in parallel. GPU use: P1, P2 and S1 on 4090 pods; S3 and heavy fits on L40S; M3 tests on CPU in CI plus one 4090 run.

## Risks

| Risk | Likelihood | Effect | What we do |
| --- | --- | --- | --- |
| Warp version clash with Newton's pin | Medium | Kernels fail or both packages can't install together | CI job in this repo installs Orrun FX's lock; we follow their pin, never the reverse |
| Sim cost: 93 ms hero, 55 ms background per frame | High for crowds | Slow previews, too slow for many characters | Offline shots are fine; background tier rides the posed field without the sheet sim; fewer substeps (already on the roadmap) |
| Mesh carried by the sheet tangles at deep creases (elbow, armpit) | Medium | Folded or crossed triangles in Cycles | Gate A poses include the go/no-go's extreme poses; fall back to linear blend skinning per region where the sheet binding fails |
| Splats never win the look | Medium | The splat half of the project stays R&D | Already planned for: the core is renderer-independent; the mesh path ships |
| Blender 5.3 splat rendering is too limited (relight, sRGB, speed) | Medium | Stage B stalls | Keep the mesh path for finals; revisit as Blender's splat support matures |
| gsplat has no Windows wheel for our torch and CUDA pair | Low to medium | No local fitting on Windows | Fit on RunPod; the app doesn't need gsplat to run |
| Splat code becomes public with orrun-fx | Certain if the move goes ahead | Research and code visible to anyone | Tora decides before X1; secret scan on the filtered history; alternative (private orrun-fx) costs Actions money |
| GPU workflows on a public repo | Medium | Secrets or pods used by a stranger's PR | Label triggers on same-repo branches only, no `pull_request_target`, RunPod ephemeral runners only |
| One repo makes CI queues longer | Medium | Slower merges (Free plan, 20 concurrent jobs shared) | Path filters so character jobs run only on `packages/splatchar/**`; docs-only changes skip tests |
| Self-hosted runner on a public repo | Already open in Orrun FX | A stranger's PR could run code on Tora's PC | Not touched by this plan; Windows GPU checks wait until it is fixed |
| Two MCP servers drift apart | Low | Agents learn two APIs | One command table in `splatchar`; Orrun FX registers it, never rewrites it |
| 690 MB MHR download | Certain | Slow first run | On-demand component with a progress bar; stub and background tiers work without it |

## What moves where

- **Into `orrun-fx/packages/splatchar`:** all of `splatchar` (body, sim, appearance, painter, field modeling, implants), its tests, tools, GPU scripts and data, with history.
- **Into one Blender add-on (P4):** the sound bridge, the Audio2Face import and the Splat Painter, plus character import and the send-to-Orrun-FX round trip.
- **Into `orrun-fx/src/orrunfx`:** the adapter, scene object, node, MCP group registration, render scripts in `orrunfx-blender`, collider types and installer entries. Character science stays in the package, not in the app.
- **Into `orrun-fx/docs/characters`:** research, roadmap, format spec, merge plan, InsideOut audit, images.
- **This repo:** frozen and archived after X1.
- **InsideOut:** frozen. We read it for the skin model, view painting, face transfer and RBF correctives (see the [audit](research/insideout-audit.md)); Orrun FX's `import_character` keeps reading its old packages.

## Decisions for Tora

1. **Public code: decided.** Tora approved (12 December 2026) the splat code and research going public in orrun-fx, after the secret scan in X1.
2. Who opens X1: the Orrun FX project, once Tora pastes the handoff note there. No thread in this project writes to orrun-fx.
3. When the Orrun FX self-hosted runner is fixed, allow one Windows GPU check for gsplat on it.
