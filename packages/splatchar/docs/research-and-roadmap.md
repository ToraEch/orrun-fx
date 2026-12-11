# Anatomical splat characters: research and roadmap

Dec 11, 2026 · Live version: https://claude.ai/artifact/BaNZA2vW7WkDTcub8TmN7o

## Summary

The pipeline is worth building as a sister tool to InsideOut and Orrun FX. It takes bodies from InsideOut's USD character package and adds an anatomical field and splat skin on top. It targets film, cinematic and VR characters, uses free tools only, and is licensed GPL-3.0-or-later like its sister projects. As of December 2026 every layer has a working precedent: biomechanical skeletons (SKEL), muscles inferred under sliding skin (SOMA), Gaussians driven by position based dynamics (PBDyG), relightable full-body Gaussian avatars (Meta), and native rigged splats in Houdini 22. No one has stacked them into one character built from the inside out.

The character is five layers, each driven by the one below it:

1. **Bones**: rigid parts posed by a rig, on an anatomical template.
2. **Muscles**: distance-field "clay" volumes attached bone to bone, which bulge with contraction and blend at joints.
3. **Fat and skin**: a simulated layer that slides over muscle and jiggles.
4. **Skin surface**: an explicit surface that gives normals, stretch and shadowing.
5. **Splats**: Gaussians bound to the skin in rest space, carrying albedo and material, with no UVs.

The main risks are relighting quality under heavy deformation, the lack of a file standard for skinned splats, and licenses on the best anatomical data.

## Status, architecture and conventions

**Status (11 December 2026):** research and roadmap done; no code yet. Next is the phase 1 spike: splats bound to an InsideOut package body.

**Architecture**

- `core/` is pure Python, numpy and NVIDIA Warp, testable without any host app, matching Orrun FX's GPU stack.
- One command API. The UI, a headless CLI and the MCP server all call the same commands, so agents are never second-class.
- The character is a set of USD layers added next to InsideOut's package, never edits to it: an anatomy layer, a splat layer and a proxy collider.
- A Warp splat rasterizer gives interactive preview and turntables; a Blender viewer add-on shows splat characters inside Blender.

**Design decisions**

| Area | Decision | Why |
| --- | --- | --- |
| Body source | InsideOut USD package, pinned by version | Anny base, 104-bone rig, measurements and UDIM skin already exist and are commercial-safe |
| Host | Own Warp core plus Blender add-on; no Houdini dependency | Free tools only, same as the sister projects; Houdini 22 stays a reference |
| Muscles | Distance-field volumes by origin and insertion joint, constant volume, smooth union at joints | Fast and art-directable; pending a decision on splitting work with Orrun FX's hero sim |
| Appearance | Per-splat albedo, roughness and InsideOut's layered skin parameters (melanin, blood), lit at render time | Relights correctly; reuses InsideOut's NIST-fitted skin model |
| Splat binding | Each splat stores rest triangle, barycentric coordinates and normal offset on the package body | No UVs; follows UsdSkel skinning and our skin sliding |
| Agents | MCP over the full command API, with `render` and `validate` returning images and structured errors | Agents check their own work like a person |

**Formats and coordinate conventions** (adopted from InsideOut's package)

- Metres, Z up, -Y front, character's left on +X, A-pose rest. Skeleton is the package's UsdSkel 104-bone rig; we never rename or add bones in it.
- New layers in the same versioned folder: `anatomy.usda` (muscle prims naming origin and insertion joint paths, profile, volume; fat thickness as a primvar on the body), `splats.usda` (an OpenUSD 26.03 `ParticleField3DGaussianSplat` prim plus binding primvars), `proxy` mesh tagged `insideout:collider=true` so Orrun FX can collide cloth with a splat character.
- `versions.json` fingerprint is respected: we pin a package version and record which one each splat layer was built from.
- Static export to glTF `KHR_gaussian_splatting`; neither glTF nor USD defines skinned splats yet, so skinning stays in our binding primvars.

**Licences of models and data**

| Item | Licence | Use |
| --- | --- | --- |
| This project | GPL-3.0-or-later | Code |
| Anny 0.6.2 via InsideOut | Apache-2.0 | Body base |
| ICT-FaceKit via InsideOut | MIT | Face shapes |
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
- **No UVs.** Each splat stores where it sits on the rest-pose skin (a triangle and barycentric coordinates, or a rest-space point). Color lives in a rest-space 3D field (sparse voxels or a small neural field), so density can change without reprojecting anything.
- **Density tied to stretch.** Each frame, take the skin's deformation gradient per region. Scale and rotate each splat's covariance by it, as PhysGaussian does, so splats stretch with skin. Where expected stretch is large (elbows, knees, mouth), add splats at build time sized for the maximum stretch, and fade overlaps on compression.
- **Wrinkles and pores.** Drive fine normal detail from compression maps on the skin, not from extra splats.
- **Relighting check.** A character is "done" when it renders correctly under several HDRIs in extreme poses, with no lighting baked into the albedo.

## Anatomical data and staying correct

Anatomy should be a set of rules the body is generated from, not a mesh people sculpt, so a broken body cannot be produced in the first place.

**Where the data comes from**

- **Skeleton and body:** InsideOut's package gives the Anny body (Apache-2.0) and its 104-bone rig. Joint centers and limits are fitted to that rig from public biomechanics papers. SKEL and BSM are read for method only: their research licence rules them out of anything we ship.
- **Muscle shapes and attachments:** Z-Anatomy (CC BY-SA, non-commercial parts excluded, the same line InsideOut draws) gives origins, insertions and shapes. Published biomechanics models such as OpenSim's are used for lines of action where their licences allow.
- **Muscle behavior under skin:** SOMA shows muscle bulge and skin sliding can be learned from multi-view video, which is a route to our own data later.

**How humans stay correct**

- Muscles are distance-field primitives defined by origin and insertion on bones, with a profile and volume. Contraction shortens and thickens them at constant volume; smooth unions blend neighbors at joints.
- Artists edit parameters (bone lengths, muscle mass, fat distribution), each clamped to ranges from population data, not free vertices.
- A validator runs after every edit: joint limits, every degree of freedom has an opposing muscle pair, volumes plausible, no interpenetration, symmetry where expected.

**How aliens stay correct**

- The body plan is a graph of bones and joints. New limbs reuse limb modules (girdle, upper, lower, hand) from comparative anatomy, so an extra arm brings its shoulder girdle and muscles with it.
- The same validator applies: anything that moves must have muscle to move it and bone to anchor it. That makes aliens "plausibly built" rather than human-correct.

## Building a character with no photo

Because color lives in a rest-space field on the skin, any source that can be projected onto the rest pose works. Four routes, in order of how soon we can support them:

1. **Synthetic capture from a polygon character.** Render a textured mesh character in flat light from known cameras and fit splats to it. Houdini 22 already trains splats from Karma renders this way. This is the bridge for InsideOut characters.
2. **Painting in rest space.** Artists paint albedo, roughness and procedural detail (pores, freckles, scales) directly on the rest-pose skin, like vertex painting on a dense surface.
3. **AI texture or concept art.** Render the rest-pose body from several views, have an image model generate consistent textured views from the concept, then optimize the albedo field to match them. Generated images carry baked lighting, so a delighting step runs before baking.
4. **Image-to-avatar models.** Models such as GenLCA produce an animatable splat human from text or images. We fit our skeleton and body parameters to its output and transfer only its colors, keeping our anatomy underneath.

## Agent control through MCP

The agent and the artist must use the same door: every UI action is a typed command on a character document, and the MCP server exposes those same commands. Nothing is agent-only or UI-only.

- **Character document:** the anatomy and splat USD layers beside a pinned InsideOut package (muscle list, fat maps, skin settings, splat settings, appearance sources). Every command is an undoable edit to it.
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

Build on InsideOut's USD package with our own Warp core and a Blender viewer, with the command API and MCP server from the first phase so agents can drive every step. Each phase ends at a gate that must pass before the next starts.

1. **Spike: splats on a skinned body.** Bind splats to an InsideOut package body in rest space, color them from its UDIM skin, and stretch covariance with the skin. Gate: no holes or smearing at 1.5x local stretch.
2. **Anatomy core.** Bone template, distance-field muscles with origin, insertion and constant volume, parameter ranges, and the validator. MCP commands for each. Gate: elbow and shoulder bulge read as believable; the validator rejects deliberately broken bodies.
3. **Fat and skin.** Simulated fat layer and sliding skin over the muscle field, with jiggle. Gate: skin slides instead of stretching over a flexing biceps; jiggle settles without jitter.
4. **Appearance.** Rest-space albedo field, relighting with skin normals, density tied to stretch, compression wrinkles. Gate: one character renders correctly under three HDRIs in extreme poses.
5. **Authoring with no photo.** Synthetic capture from polygon characters, rest-space painting, AI concept to texture, image-to-avatar transfer. Gate: an artist builds a character from one concept image in a day.
6. **Aliens.** Body-plan graph and limb modules. Gate: a six-limbed creature passes the validator and animates cleanly.
7. **Export and reach.** USD splat layer, static glTF, a skinning proposal for the USD and Khronos splat schemas, proxy collider for Orrun FX. Gate: one character plays in a second app.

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

## Working with InsideOut and Orrun FX

InsideOut already owns the body, rig and skin look, and Orrun FX already plans hero flesh simulation, so this project should add a layer rather than repeat theirs. The handshake is the same versioned USD package; [their briefing page](https://claude.ai/artifact/61NZNWZheMbas1gar7BVWW) has the details.

**Main overlaps**

| Area | InsideOut or Orrun FX has | This project adds or needs |
| --- | --- | --- |
| Body and rig | Anny body, 104-bone UsdSkel rig, measurements, versioned package | Uses it as is; needs stable bone names (pins a version) |
| Skin look | UDIM layered skin (melanin, blood) fitted to NIST spectra, AI view painting | Samples it straight onto splats with no rendering step; gives back a relightable splat version of the same character |
| Anatomy | Planned lifestyle and health sliders; hero muscles from Z-Anatomy with Hill-type activation | Needs those slider definitions; gives a validator and fast distance-field muscles both can use |
| Flesh simulation | Orrun FX plans tetrahedral muscle, fascia, fat and sliding skin for hero shots | Fast field tier for preview and agents; split pending Tora's call |
| Cloth | Orrun FX dresses garments on any mesh tagged `insideout:collider` | Exports that proxy so splat characters can wear simulated cloth |
| Agents | One command API with MCP in both tools | Same pattern and naming style, so one agent drives all three |
| Rules | Free tools only, commercial-safe licences, GPL-3.0-or-later, per-model licence gate | Adopted unchanged |

**What we need from them:** a shared muscle definition format in the package (origin and insertion joint paths, profile, volume), the slider definitions once written, and a test package with a fixed fingerprint for our CI.

**What we can give:** the anatomy validator, a fast muscle and fat field that can drive InsideOut's correctives, relightable splat turntables of InsideOut characters, and a skinned-splat schema proposal.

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
