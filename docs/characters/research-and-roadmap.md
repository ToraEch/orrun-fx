# Anatomical splat characters: research and roadmap

Dec 11, 2026 · Live version: https://claude.ai/artifact/BaNZA2vW7WkDTcub8TmN7o

## Summary

The pipeline is worth building as a sister tool to InsideOut and Orrun FX. It is an independent experiment that owns its whole stack, from bones to splats, and only reads InsideOut and Orrun FX for ideas and reusable code. It reuses their file conventions where that costs nothing, and picks its own body model and splat stack wherever research favors something else for splats. It targets film, cinematic and VR characters, uses free tools only, and is licensed GPL-3.0-or-later like its sister projects. As of December 2026 every layer has a working precedent: biomechanical skeletons (SKEL), muscles inferred under sliding skin (SOMA), Gaussians driven by position based dynamics (PBDyG), relightable full-body Gaussian avatars (Meta), and native rigged splats in Houdini 22. No one has stacked them into one character built from the inside out.

The character is five layers, each driven by the one below it:

1. **Bones**: rigid parts posed by a rig, on an anatomical template, with organ volumes in the chest and belly.
2. **Muscles**: distance-field "clay" volumes attached bone to bone, which bulge with contraction and blend at joints.
3. **Fat and skin**: a simulated layer that slides over muscle and jiggles.
4. **Skin surface**: a sheet of simulated skin particles held to the outer surface of the combined field, with no mesh underneath. It gives normals, stretch and shadowing.
5. **Splats**: Gaussians bound to the skin in rest space, carrying albedo and material, with no UVs.

The main risks are relighting quality under heavy deformation, the lack of a file standard for skinned splats, and licenses on the best anatomical data.

## Status, architecture and conventions

**Status (12 December 2026):** phase 1 spike passes its gate on CPU for both bindings, mesh-bound and field-riding (see the scorecard below); package format v0.2 holds both. GPU renders and timing are next.

**Architecture**

- `core/` is Python on PyTorch: gsplat for splat fitting and rendering, NVIDIA Warp for simulation, sharing GPU arrays. Testable without any host app.
- One command API. The UI, a headless CLI and the MCP server all call the same commands, so agents are never second-class.
- Each character is our own versioned USD package laid out like InsideOut's (body, rig, anatomy, splats, proxy collider), so either project could open the other's files.
- gsplat gives interactive preview and turntables; a Blender add-on shows splat characters inside Blender and lets artists sculpt the anatomy field (see [docs/research/blender-sculpting.md](research/blender-sculpting.md)).

**Design decisions**

| Area | Decision | Why |
| --- | --- | --- |
| Body source | Meta MHR (Momentum Human Rig) for skeleton and target body shape | Apache-2.0; 7 mesh LODs for dense splat binding; differentiable in PyTorch; skeleton separate from shape; SAM 3D Body fits it from one image; converts to SMPL so research code can be reused |
| Host | Own Warp core plus Blender add-on; no Houdini dependency | Free tools only, same as the sister projects; Houdini 22 stays a reference |
| Muscles | Distance-field volumes by origin and insertion joint, constant volume, smooth union at joints | Fast and art-directable; this project owns all its simulation, with a slower hero tier later; muscle sizes and fat thickness are fitted so the outer shell matches a target body shape |
| Appearance | Per-splat albedo, roughness and InsideOut's layered skin parameters (melanin, blood), lit at render time | Relights correctly; borrows the idea of InsideOut's NIST-fitted skin model |
| Splat binding | 2D Gaussian surfels riding a skin particle sheet held to the field's outer surface (particle ids, weights, local frame, offset); 3D Gaussians for hair and fuzz; binding to the MHR mesh is kept as a comparison spike | Field gradients give exact normals for relighting; skin slides freely over muscle; any creature shape works without remeshing; a mesh is extracted from the field only for export and cloth; fitted and rendered with gsplat (Apache-2.0, supports 2DGS and 3DGUT) |
| Agents | MCP over the full command API, with `render` and `validate` returning images and structured errors | Agents check their own work like a person |

**Formats and coordinate conventions** (matching InsideOut's package so files stay interchangeable)

- Metres, Z up, -Y front, character's left on +X, A-pose rest. Skeleton is MHR's, written as UsdSkel and converted to this frame on load.
- Our package adds layers: `anatomy.usda` (muscle prims naming origin and insertion joint paths, profile, volume; fat thickness as a primvar on the body), `splats.usda` (an OpenUSD 26.03 `ParticleField3DGaussianSplat` prim plus binding primvars), `proxy` mesh extracted from the field and tagged `insideout:collider=true` so Orrun FX can collide cloth with a splat character.
- `versions.json` fingerprint in the same style versions each package.
- PLY and SPZ import and export for research tools; static export to glTF `KHR_gaussian_splatting`; neither glTF nor USD defines skinned splats yet, so skinning stays in our binding primvars.

**Licences of models and data**

| Item | Licence | Use |
| --- | --- | --- |
| This project | GPL-3.0-or-later | Code |
| Meta MHR | Apache-2.0 | Body base |
| gsplat | Apache-2.0 | Splat fitting and rendering |
| Z-Anatomy | CC BY-SA, non-commercial parts excluded | Muscle origins, insertions, shapes |
| NVIDIA Warp | Apache-2.0 | GPU kernels |
| OpenUSD | Tomorrow Open Source Technology License (Apache-2.0 based) | Files |
| SKEL, SMPL family, SOMA data | Research or non-commercial | Reading only; never shipped or used to fit anything we ship |
| GenLCA and other image-to-avatar models | Check per model; fail-closed gate like InsideOut's | Optional authoring route |

## State of research

Research covers each layer separately; the gap is the stack, and the muscle tools artists used (Ziva) were discontinued in April 2024.

| Work | What it shows | Layer it informs |
| --- | --- | --- |
| [Houdini 22](https://radiancefields.com/houdini-22-makes-gaussian-splats-a-first-class-citizen-—-rigging-relighting-and-reconstruction) (SideFX, 2026) | Native splats; Bone Deform and Surface Deform work on splats; prototype relighting in Labs; trains splats from Karma renders with known cameras | Host app, splats on skin |
| [Houdini MCP preview](https://www.jonpeddie.com/news/sidefx-and-nvidia-bring-mcp-powered-ai-agents-to-houdini-22s-rigging-workflow-at-siggraph-2026/) (SideFX and NVIDIA, June 2026) | Apex Script MCP server with a validator that checks agent code before it runs | Agent control |
| [KHR\_gaussian\_splatting](https://architosh.com/2026/02/the-khronos-group-announces-gltf-gaussian-splatting-standard/) (Khronos, Feb 2026) | glTF release candidate for static splats: position, rotation, scale, color, opacity; no skinning mentioned | Export |
| [Relightable Full-Body Gaussian Codec Avatars](https://arxiv.org/html/2501.14726v1) (2025) | Per-Gaussian albedo, learned zonal-harmonic light transport that rotates with the body, a shadow network; trained on light-stage data | Relighting |
| [Animatable and Relightable Gaussians](https://arxiv.org/html/2311.16096v4) | Pose-dependent Gaussian maps with relighting | Relighting |
| [PBDyG](https://arxiv.org/html/2412.04433v2) | Gaussians rigged to SMPL, secondary motion with position based dynamics | Fat, skin, jiggle |
| [PhysGaussian](https://arxiv.org/html/2311.12198v3) | Same Gaussians are simulation particles (MPM); covariance follows the deformation gradient | Splat stretch |
| [SKEL](https://arxiv.org/html/2509.06607v1) (MPI) | SMPL re-rigged on a biomechanical skeleton: 24 bone groups, 46 degrees of freedom; research license | Bones |
| [SOMA](https://cg.cs.tu-dortmund.de/publications/2026-soma.pdf) (MPI, TU Dortmund, 2026) | Skeleton, muscle and skin as separate layers; skin slides over bulging muscle; muscles inferred from multi-view video | Muscles, sliding skin |
| [GenLCA](https://arxiv.org/html/2604.07273) (2026) | Diffusion model makes animatable full-body splat avatars from text or images, trained on about 1.1 million identities | Authoring with no photo |
| [Ziva discontinued](https://discussions.unity.com/t/ziva-products-discontinued-no-longer-part-of-unity/943600) (Unity, April 2024) | Leading muscle and fat simulator left the market; tech licensed to DNEG | Demand signal |

## Textures on splats

Splats should carry material, not photographs: albedo, roughness and specular per splat, with lighting computed at render time. Our explicit skin layer is the advantage here. Pure splat avatars must estimate normals and shadowing, which is why Houdini's relighting is still a prototype and breaks under heavy deformation; we get normals, curvature and occlusion from the skin surface itself.

- **Capture in flat light.** Use cross-polarized, evenly lit multi-view capture (or a light stage) so the photos are close to albedo. Fit splats in the rest pose, then remove the remaining shading with the known skin normals. Meta's codec avatars show the split works: albedo per Gaussian, light transport learned separately.
- **No UVs.** Each splat stores which skin particles it rides on and its rest-space position, so it keeps its identity with no UVs and no mesh. Color lives in a rest-space 3D field (sparse voxels or a small neural field), so density can change without reprojecting anything.
- **Density tied to stretch.** Each frame, take the skin's deformation gradient per region. Scale and rotate each splat's covariance by it, as PhysGaussian does, so splats stretch with skin. Where expected stretch is large (elbows, knees, mouth), add splats at build time sized for the maximum stretch, and fade overlaps on compression.
- **Wrinkles and pores.** Drive fine normal detail from compression maps on the skin, not from extra splats.
- **Relighting check.** A character is "done" when it renders correctly under several HDRIs in extreme poses, with no lighting baked into the albedo.

## Anatomical data and staying correct

Anatomy should be a set of rules the body is generated from, not a mesh people sculpt, so a broken body cannot be produced in the first place.

**Where the data comes from**

- **Skeleton and body:** We use Meta's MHR body (Apache-2.0), whose skeleton is separate from its shape. Joint centers and limits are refined on that rig from public biomechanics papers. SKEL and BSM are read for method only: their research licence rules them out of anything we ship.
- **Muscle shapes and attachments:** Z-Anatomy (CC BY-SA, non-commercial parts excluded, the same line InsideOut draws) gives origins, insertions and shapes. Published biomechanics models such as OpenSim's are used for lines of action where their licences allow.
- **Muscle behavior under skin:** SOMA shows muscle bulge and skin sliding can be learned from multi-view video, which is a route to our own data later.

**How humans stay correct**

- Muscles are distance-field primitives defined by origin and insertion on bones, with a profile and volume. Contraction shortens and thickens them at constant volume; smooth unions blend neighbors at joints.
- Artists edit parameters (bone lengths, muscle mass, fat distribution), each clamped to ranges from population data, not free vertices.
- A validator runs after every edit: joint limits, every degree of freedom has an opposing muscle pair, volumes plausible, no interpenetration, symmetry where expected.

**Fitting the body to a target shape**

- Building purely from the inside out gives a believable body but not a precise one. Instead, an optimizer adjusts muscle sizes and fat thickness until the field's outer shell matches a target MHR body shape, so the inside stays anatomical and the outside lands where the artist wants.
- [HIT](https://hit.is.tue.mpg.de/) (CVPR 2024) shows that bone, lean tissue and fat can be predicted inside a body from its surface, learned from MRI. Its licence is research-only, so we use the idea, not the model.

**Organs**

- Organs are simple field volumes under the muscle wall: lungs and diaphragm, heart, liver, stomach and gut.
- They matter on the outside. Breathing moves the ribcage and belly. Fat around the organs (visceral) makes a firm, round belly, while fat under the skin hangs and jiggles. Gut volume adds belly jiggle.
- Splats can also cover organ surfaces for cutaway and medical shots.
- Shapes come from Z-Anatomy (CC BY-SA), leaving out its non-commercial parts (inner ear, kidney).

**How aliens stay correct**

- The body plan is a graph of bones and joints. New limbs reuse limb modules (girdle, upper, lower, hand) from comparative anatomy, so an extra arm brings its shoulder girdle and muscles with it.
- The same validator applies: anything that moves must have muscle to move it and bone to anchor it. That makes aliens "plausibly built" rather than human-correct.

## Building a character with no photo

Because color lives in a rest-space field on the skin, any source that can be projected onto the rest pose works. Four routes, in order of how soon we can support them:

1. **Synthetic capture from a polygon character.** Render a textured mesh character in flat light from known cameras and fit splats to it. Houdini 22 already trains splats from Karma renders this way. It is also how an InsideOut character could be brought over for a side-by-side test.
2. **Painting in rest space.** Artists paint albedo, roughness and procedural detail (pores, freckles, scales) directly on the rest-pose skin, like vertex painting on a dense surface.
3. **AI texture or concept art.** Render the rest-pose body from several views, have an image model generate consistent textured views from the concept, then optimize the albedo field to match them. Generated images carry baked lighting, so a delighting step runs before baking.
4. **Image-to-avatar models.** Models such as GenLCA produce an animatable splat human from text or images, and SAM 3D Body recovers MHR body parameters from a single image. We fit our skeleton and body parameters to its output and transfer only its colors, keeping our anatomy underneath.

## Agent control through MCP

The agent and the artist must use the same door: every UI action is a typed command on a character document, and the MCP server exposes those same commands. Nothing is agent-only or UI-only.

- **Character document:** the anatomy and splat USD layers in the character's own USD package (muscle list, fat maps, skin settings, splat settings, appearance sources). Every command is an undoable edit to it.
- **Commands:** `create_body(template)`, `set_bone(param, value)`, `add_muscle(origin, insertion, profile)`, `set_fat(region, amount)`, `bind_skin()`, `generate_splats(density)`, `bake_appearance(source)`, `pose(clip, frame)`, `render(view, lighting)`, `validate()`.
- **Seeing and checking:** `render` returns images and `validate` returns structured errors, so the agent can look at its work and fix it the way a person would.
- **Precedent:** SideFX's Apex Script MCP preview pairs agent code with a validator before it runs, and Blender has community MCP servers. If we build inside Houdini or Blender, our server sits beside theirs.

## Would people use it

Yes, for a defined group, if it lives inside the tools they already use and can still export a mesh. This is a judgment from the research above, not from user interviews.

| Audience | Why they would | What stops them |
| --- | --- | --- |
| VFX creature and digital-human teams | Ziva's exit left a gap in muscle and fat simulation; splats give photoreal skin without UV and texture work | Must render under their lights; needs to run in Houdini |
| VR and telepresence avatar teams | Splat avatars are already their direction; anatomy fixes bad deformation | Real-time cost of simulation per character |
| Game cinematics | Hero close-ups where skin and muscle matter | Engines mostly expect meshes; no skinned-splat standard yet |
| Indie and hobby character artists | Build a believable creature without anatomy expertise or texture painting | Only if it is free or cheap and runs in Blender |
| Real-time gameplay characters | Little reason yet | Mesh pipelines, performance budgets, tooling |

**Biggest risks:** relighting under deformation (our skin layer is the answer, but unproven); no skinning in glTF splats yet; research-only licenses on SKEL-class data; GPU cost of simulation plus splats.

## Phased roadmap

Build on PyTorch (gsplat for splats, Warp for simulation) with USD packages and a Blender viewer, with the command API and MCP server from the first phase so agents can drive every step. Each phase ends at a gate that must pass before the next starts.

1. **Spike: splats on a skinned body.** Bind splats to the body as 2D surfels in two side-by-side spikes, one on the MHR mesh and one riding a skin particle sheet on the field. Color them from a skin texture, and stretch covariance with the skin. Gate: no holes or smearing at 1.5x local stretch.
2. **Anatomy core.** Bone template, distance-field muscles with origin, insertion and constant volume, parameter ranges, fitting of muscle and fat to a target body shape, and the validator. MCP commands for each. Gate: elbow and shoulder bulge read as believable; the validator rejects deliberately broken bodies.
3. **Fat and skin.** Simulated fat layer and the sliding skin particle sheet over the muscle field, with jiggle. Then organ volumes: lungs and diaphragm for breathing, gut and visceral fat for the belly. Gate: skin slides instead of stretching over a flexing biceps; jiggle settles without jitter; breathing visibly moves ribcage and belly.
4. **Appearance.** Rest-space albedo field, relighting with skin normals, density tied to stretch, compression wrinkles. Gate: one character renders correctly under three HDRIs in extreme poses. *Built 11 December 2026 (see docs/appearance.md): fitting from flat, light-stage, synthetic and AI-made captures, relighting, stretch density and the gate check; on the stub arm the gate's lighting check passes and holes are 0.55% against a 0.5% limit, which phase 1's surfel seeding owns.*
5. **Authoring with no photo.** Synthetic capture from polygon characters, rest-space painting, AI concept to texture, image-to-avatar transfer. Gate: an artist builds a character from one concept image in a day.
6. **Aliens.** Body-plan graph and limb modules. Gate: a six-limbed creature passes the validator and animates cleanly.
7. **Export and reach.** USD splat layer, static glTF, a skinning proposal for the USD and Khronos splat schemas, a proxy collider mesh. Gate: one character plays in a second app.

**Running it fast.** Phases 1 to 4 can start at once as parallel workstreams once the character document schema is fixed (about a day of work), because each layer only needs a stub of the one below. Phase 5 starts as soon as phase 4 has a rest-space albedo field.

| Phase | Needs GPU pods | Why |
| --- | --- | --- |
| 1. Spike | Yes, light | Splat fitting and rendering |
| 2. Anatomy core | No | Geometry and rules; CPU is enough |
| 3. Fat and skin | Yes | Simulation tuning across many poses |
| 4. Appearance | Yes, heavy | Albedo field fitting, relighting tests |
| 5. No-photo authoring | Yes, heavy | Image models, multi-view generation, synthetic capture |
| 6. Aliens | No | Body-plan rules and validator |
| 7. Export | No | Formats and ports |

## Relationship to InsideOut and Orrun FX

The three projects are independent. This one is an untested experiment, so it owns all of its own work, including muscle, fat and skin simulation, and asks nothing of the others. Each project reads the others' pages and code to avoid repeating work and to borrow ideas; if splats prove better, the projects may merge later. Shared conventions keep that merge cheap. [Their briefing page](https://claude.ai/artifact/61NZNWZheMbas1gar7BVWW) has the details.

**Where the work overlaps**

| Area | Already in InsideOut or Orrun FX | What this project does about it |
| --- | --- | --- |
| Body base | Anny body baked for Blender, evaluator matched to 1e-5 m | Uses MHR instead: dense LODs and single-image fitting suit splats better; Anny stays the right choice for InsideOut's quad meshes |
| Package format | Versioned USD package, Z up, metres, A-pose, `versions.json` fingerprint | Copies the layout and units so side-by-side tests are easy |
| Skin look | UDIM layered skin (melanin, blood) fitted to NIST spectra | Borrows the skin model idea for per-splat parameters |
| Anatomy | Planned lifestyle sliders; hero muscles from Z-Anatomy with Hill-type activation | Builds its own distance-field muscles and validator; compares notes |
| Flesh simulation | Orrun FX plans tetrahedral muscle, fat and sliding skin | Builds its own fast field tier and a hero tier later; worth comparing results |
| Agents | One command API with MCP in both tools | Same pattern, so one agent could drive any of them |
| Rules | Free tools only, commercial-safe licences, GPL-3.0-or-later | Adopted unchanged |

**Worth borrowing from them:** the package writer and fingerprint checks, the licence gate for AI models, InsideOut's RBF corrective solver, and Orrun FX's Warp patterns (graph replay, deterministic mode). The full list, with file pointers, is in the [InsideOut audit](research/insideout-audit.md) written before InsideOut was frozen.

**What they might find useful here:** the anatomy validator, distance-field muscles as a fast deformer, rest-space appearance without UVs, and relighting from a skin layer.

**Related research:** [hard-surface props as splats](research/hard-surface-splats.md) (guns, tools, vehicles: conversion from meshes and SDFs, sharp edges, metal, attaching to hands). [Field modeling to replace polygons](research/field-modeling.md) (verdict: a hybrid of polygon-style controls over exact fields), with the [field modeling spike](field-modeling.md) (cage, booleans with fillets, sharp mesh and surfel export, agent-built props through MCP).

## Splats vs polygons scorecard

Polygons lead every row until a test says otherwise; the scorecard is updated at each roadmap gate. Splats are scored in two versions: **mesh-bound** (surfels on the MHR mesh triangles) and **field-riding** (surfels on a skin particle sheet riding the anatomy field). Hero means photoreal humans in close-up; non-hero means crowd, background, game-style or stylized characters, where speed and cost matter more than the last few percent of realism. Every test runs the same character, poses and lights through both pipelines.

| Criterion | Hero photoreal: leader | Non-hero: leader | Test that settles it |
| --- | --- | --- | --- |
| Skin realism up close | Polygons (untested) | Polygons (untested) | 4K turntable of the same face and arm beside real reference video; blind ranking by three viewers |
| Relighting | Polygons (untested) | Polygons (untested) | Render under three HDRIs and one hard key light; check for baked light and color shift |
| Deformation at joints | Polygons (untested) | Polygons (untested) | Fist clench, full shoulder raise, deep knee bend, shirtless; count artifacts per pose |
| Secondary motion (jiggle, sliding skin) | Polygons (untested) | Polygons (untested) | Run and jump cycle; side-by-side review of belly, chest, upper arm |
| Build time from a concept | Polygons (untested) | Polygons (untested) | One concept image to a finished character, timed, by person or agent |
| Render speed | Polygons (untested) | Polygons (untested) | Seconds per frame at 1080p and 4K on the same GPU |
| Memory and file size | Polygons (untested) | Polygons (untested) | Disk size and GPU memory for one character, and for a crowd of 100 |
| Interop (cloth, engines, editing) | Polygons | Polygons | Can it wear simulated cloth, open in a game engine and be edited by an artist without custom tools |
| Anatomy correctness | Polygons (untested) | Polygons (untested) | Validator plus a review of 20 random bodies, including extremes and one alien |

### Phase 1 update (12 December 2026)

No leader changes yet: no row has been run through both pipelines. What phase 1 measured on the MHR body (LOD 1, 200,000 skin surfels, 2.3 mm sigma; field-riding adds 29,600 sheet particles):

| Measure | Mesh-bound | Field-riding | What it means |
| --- | --- | --- | --- |
| 1.5x stretch gate (forearm along; along and around; whole body) | Pass: holes 0.012 to 0.08%, the same as at rest; pattern blur at most 1.04x rest | Pass: the same hole rates; blur at most 1.03x | Stretched skin stays closed and sharp relative to its texture. Surfels that ignore stretch open holes in up to 11% of the skin, so the test is sensitive |
| Real muscle field (stub arm, 90 degree elbow, biceps 1.27x thicker) | Not applicable: skin follows the mesh | Holes 0.04%, blur 1.04x; rest pull cuts the worst skin slide (99th percentile) from 7.2 to 4.0 mm | Field-riding skin slides over bulging muscle without tearing; the rest pull keeps painted detail in place |
| Package size, one body | 21 MB | 30 MB | Splats stored binary in v0.2 (64 MB as text in v0.1). A polygon body with a 4K texture set is likely similar or smaller; not yet measured side by side |
| Render speed and GPU memory (RTX 4090, 1080p, gsplat 2DGS) | 200k surfels: 0.97 ms (about 1,000 fps), 135 MB | The same | Rendering is cheap: see the frame budget below for a full hero |

#### Full-body frame budget (RTX 4090, 12 December 2026)

Measured on the full Z-Anatomy body on the MHR skeleton (11,017 field rows: bones, muscles and organs) with the field-riding skin and phase 3's culled skin sim (about 43 nearby rows per particle), over 24 frames of a walking-style loop.

| Stage, ms per frame | Background (20k particles, 100k surfels) | Hero (200k particles, 1.5M surfels) |
| --- | --- | --- |
| Skin sheet sim (fat and skin, 16 substeps) | 52.7 | 88.7 |
| Posed field rows from the skeleton (CPU) | 11.3 | 11.6 |
| Field distance and normal at every particle | 0.32 nearby rows (5.4 all rows) | 0.44 nearby rows (18.4 all rows) |
| Skinning the particles (GPU) | 0.46 | 0.46 |
| Posing the surfels (GPU) | 0.15 (numpy: 1.3 s) | 0.42 (numpy: 19 s) |
| gsplat render, 1080p, whole body / close-up | 1.4 / 0.9 | 2.9 / 1.3 |
| **Frame on the GPU path** | **55 (about 18 fps)** | **93 (about 11 fps)** |
| GPU memory in use at the end | about 0.5 GB over the baseline | about 1.1 GB over the baseline |

What it shows: splats are cheap. A hero's 1.5M surfels pose in 0.4 ms and render in under 3 ms, so splat count is not what limits speed. **The skin sim is almost the whole frame**, and most of it is a fixed cost from evaluating the 11k-row anatomy field every substep: the background character has a tenth of the particles but still takes 53 ms. Next steps: fewer substeps, a lighter field for background characters (a level of detail with about 1k rows took 29 ms on the earlier proxy run), or skipping the sim for crowds and riding the skin straight on the posed field; and, for heroes, fewer sim particles than surfels (they bind at any ratio). Rebuilding the nearby-row lists takes 12 ms at hero size, so the solver does it every 8 frames.

Early read: hero photoreal stays open, and the deciding tests are skin realism (phase 4 renders) and relighting. For non-hero characters, file size and render speed decide, and splats have not yet shown they can beat a polygon body plus textures. Between the two splat versions, field-riding matches mesh-bound on every measured test and adds sliding skin, so it is the one to carry forward. Mesh-bound remains as a fallback and as the export path.

### Go/no-go: end-to-end hero test (12 December 2026)

One character went all the way through the pipeline on an RTX 4090 (gpu-hero run 48930432615; renders and `report.json` now in `docs/images/hero/pr30/`, script `scripts/hero_e2e.py`). The full Z-Anatomy body on the MHR skeleton, a 52,653-particle field-riding skin sheet and 600k surfels. Colour came from six AI-painted views (Stable Diffusion 1.5 with depth ControlNet, open licences, about 1.5 s per view) and was fitted onto the splats with lighting treated as unknown (131 s). The body was posed by the skin sim and relit under studio, sunset and overcast light. A metal data plug was fixed to the neck spine as a rigid implant. The polygon twin uses the same MHR body (LOD 1 mesh, linear blend skinning), the same colour and the same shading. InsideOut has no polygon character that can be rendered from its repo alone (its skin lookdev needs proprietary CC4 imports), so the twin stands in for it.

GPU check: the 4090 was idle before the run (0% use, 1 MiB used, 210 MHz, no other processes), so it was not shared. A warm-up render ran before each timed render. One number in `report.json` is skewed: `splat_render_ms` (about 2.7 s) includes host-side preparation and upload, not GPU drawing; the benchmark above measured the draw at 2.9 ms.

| Test | Splats (field-riding) | Polygons (same body) | Leader |
| --- | --- | --- | --- |
| Rigid implant, head tilted back | Skin stops 0.35 mm short of clipping the metal, 0% of 157 nearby skin points inside it | Skin goes up to 3.38 mm into the metal, 11% of nearby vertices inside it | **Splats** |
| Look up close (face, back) | Speckle, a see-through glassy look, specular too wet; facial features blur | Smooth and readable, with faceted colour patches | **Polygons** |
| Colour from AI views | Blotchy, because the six views disagree with each other | The same blotches | Neither: the AI view step is the problem, not the surface |
| Relighting | Changes lights without baked shadows, but the specular is too strong | The same shading model, cleaner | Polygons, narrowly |
| Frame time, hero / background | 93 / 55 ms (almost all skin sim, which a polygon body would also need for sliding skin) | CPU twin only; a GPU mesh would be a few ms | Polygons for render; the sim cost is shared |

**Verdict: GO for the inside-out body (anatomy field, skin and fat sim, rigid implants), NOT YET for splats as the final look.** The body and sim are the parts that beat polygons today, and they don't depend on splats: the same skin sheet can drive a mesh, and the field gives an SDF collider for cloth. Splat rendering is cheap and holds up under stretch, but it does not yet look better than a polygon skin with the same colour. It needs denser and more opaque surfels where coverage is thin, a roughness and SSS pass, and consistent multi-view colour (one image plus projection, or a multi-view model) before it can win the hero row. For background characters, splats have shown no advantage over a textured mesh yet.

**Update, film-look pass (PR 33, same day):** the renderer was the main cause of the haze. Deferred shading with culled, opaque G-buffers, shadows from the splats, skin SSS, dual-lobe specular and ACES (see `docs/appearance.md`, "Film look") cut back-of-body leak about 10x and removed blown highlights, and beat the PR 30 renderer against a Cycles path-traced reference (face close-up 24.4 vs 22.6 dB). With the same shading, the polygon twin is still closer to Cycles (26.7 dB), because the skin sheet is smoother than the mesh at the eyes and lips, and the reference is that mesh. Hero row: **polygons still lead, but by geometry detail on the face, not by shading.** Background row: unchanged. Shadows and SSS are no longer a merge blocker.

What blocks a merge into Orrun FX: (1) final frames render in Blender Cycles, which can't draw splats, so the character needs a mesh export from the skin sheet (exists as the fallback path) or a splat render pass; (2) Orrun FX is Windows-first and gsplat's CUDA build on Windows is untested here; (3) Orrun FX colliders are boxes only, so a character needs an SDF collider (our field provides one); (4) shadows and SSS: done in PR 33 (film renderer). What already fits: the flesh solver follows Orrun FX's solver shape (build, step, reset, stats), and both use Warp, USD, Python 3.11+ and GPL. The plan to clear these blockers and move the core into Orrun FX is in [orrun-fx-merge-plan.md](orrun-fx-merge-plan.md).

## Sources

- [Houdini 22 makes Gaussian splats a first-class citizen](https://radiancefields.com/houdini-22-makes-gaussian-splats-a-first-class-citizen-—-rigging-relighting-and-reconstruction) (Radiance Fields)
- [SideFX and NVIDIA bring MCP-powered AI agents to Houdini 22 rigging](https://www.jonpeddie.com/news/sidefx-and-nvidia-bring-mcp-powered-ai-agents-to-houdini-22s-rigging-workflow-at-siggraph-2026/) (Jon Peddie Research)
- [Khronos announces glTF Gaussian Splatting standard](https://architosh.com/2026/02/the-khronos-group-announces-gltf-gaussian-splatting-standard/) (Architosh)
- [Relightable Full-Body Gaussian Codec Avatars](https://arxiv.org/html/2501.14726v1)
- [Animatable and Relightable Gaussians](https://arxiv.org/html/2311.16096v4)
- [PBDyG: Position Based Dynamic Gaussians](https://arxiv.org/html/2412.04433v2)
- [PhysGaussian](https://arxiv.org/html/2311.12198v3)
- [SKEL: From Skin to Skeleton](https://arxiv.org/html/2509.06607v1)
- [SOMA: From Surface Observations to Muscle Anatomy](https://cg.cs.tu-dortmund.de/publications/2026-soma.pdf)
- [GenLCA: 3D Diffusion for Full-Body Avatars](https://arxiv.org/html/2604.07273)
- [Ziva products discontinued](https://discussions.unity.com/t/ziva-products-discontinued-no-longer-part-of-unity/943600) (Unity forum)

* [OpenUSD v26.03 adds Gaussian splat ParticleField schemas](https://aousd.org/blog/openusd-v26-03/) (Alliance for OpenUSD)
* [Anny: a free-to-use 3D human parametric model](https://europe.naverlabs.com/blog/anny-a-free-to-use-3d-human-parametric-model-for-all-ages/) (NAVER Labs Europe)
* [InsideOut and Orrun FX roadmaps](https://claude.ai/artifact/61NZNWZheMbas1gar7BVWW) (sister projects' briefing)

- [MHR: Momentum Human Rig](https://facebookresearch.github.io/MHR) (Meta; code and Apache-2.0 licence on [GitHub](https://github.com/facebookresearch/MHR))
- [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0)
- [GTAvatar: relightable 2D Gaussian avatars with PBR textures](https://arxiv.org/html/2512.09162v2)

* [HIT: Estimating Internal Human Implicit Tissues from the Body Surface](https://hit.is.tue.mpg.de/) (MPI, CVPR 2024)
