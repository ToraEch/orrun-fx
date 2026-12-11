# Anatomical splat characters: research and roadmap

Dec 11, 2026 · Live version: https://claude.ai/artifact/BaNZA2vW7WkDTcub8TmN7o

## Summary

The pipeline is worth building, as a toolkit inside Houdini or Blender for film, cinematic and VR characters, not as a standalone app. As of December 2026 every layer has a working precedent: biomechanical skeletons (SKEL), muscles inferred under sliding skin (SOMA), Gaussians driven by position based dynamics (PBDyG), relightable full-body Gaussian avatars (Meta), and native rigged splats in Houdini 22. No one has stacked them into one character built from the inside out.

The character is five layers, each driven by the one below it:

1. **Bones**: rigid parts posed by a rig, on an anatomical template.
2. **Muscles**: distance-field "clay" volumes attached bone to bone, which bulge with contraction and blend at joints.
3. **Fat and skin**: a simulated layer that slides over muscle and jiggles.
4. **Skin surface**: an explicit surface that gives normals, stretch and shadowing.
5. **Splats**: Gaussians bound to the skin in rest space, carrying albedo and material, with no UVs.

The main risks are relighting quality under heavy deformation, the lack of a file standard for skinned splats, and licenses on the best anatomical data.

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

- **Skeleton and joints:** SKEL and its BSM skeleton (fit to the AMASS motion data) give anatomical joint centers and limits. Its license is research-only, so a commercial tool needs a license from MPI or its own fitted template.
- **Muscle shapes and attachments:** open anatomy atlases and biomechanics models (for example OpenSim leg and arm models) give muscle origins, insertions and lines of action. Each source's license must be checked before use; this is an open item.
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

- **Character document:** one versioned JSON file per character (body plan, bone parameters, muscle list, fat maps, skin settings, splat settings, appearance sources). Every command is an undoable edit to it.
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

Build in Houdini first (native splats, rigging and MCP already there), with the character document and MCP server from the first phase so agents can drive every step. Each phase ends at a gate that must pass before the next starts.

1. **Spike: splats on a skinned body.** Bind splats to a rigged skin in rest space; stretch covariance with the skin. Gate: no holes or smearing at 1.5x local stretch.
2. **Anatomy core.** Bone template, distance-field muscles with origin, insertion and constant volume, parameter ranges, and the validator. MCP commands for each. Gate: elbow and shoulder bulge read as believable; the validator rejects deliberately broken bodies.
3. **Fat and skin.** Simulated fat layer and sliding skin over the muscle field, with jiggle. Gate: skin slides instead of stretching over a flexing biceps; jiggle settles without jitter.
4. **Appearance.** Rest-space albedo field, relighting with skin normals, density tied to stretch, compression wrinkles. Gate: one character renders correctly under three HDRIs in extreme poses.
5. **Authoring with no photo.** Synthetic capture from polygon characters, rest-space painting, AI concept to texture, image-to-avatar transfer. Gate: an artist builds a character from one concept image in a day.
6. **Aliens.** Body-plan graph and limb modules. Gate: a six-limbed creature passes the validator and animates cleanly.
7. **Export and reach.** glTF splats plus a skinning proposal for the Khronos extension, Blender port, mesh export fallback. Gate: one character plays in a second app.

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

## Overlap with InsideOut

The two projects should share everything under the surface and differ only in what renders it. The anatomy layer, the rig, the appearance sources and the agent interface are the same problem whether the skin ends in polygons or splats. This list is written without having seen InsideOut's documents yet.

| Area | This project | What InsideOut could reuse, or give |
| --- | --- | --- |
| Anatomy template and validator | Bones, muscle rules, parameter ranges, body-plan graph | Reuse to stop deformed polygon bodies; give any body-shape data it already has |
| Rig and skeleton format | Anatomical joints and limits | One shared rig format lets characters move between projects |
| Muscle and fat deformation | Distance-field muscles, sliding skin | Can drive a polygon mesh as a deformer |
| Appearance sources and delighting | Rest-space albedo, AI concept to texture | Same delighting and concept-to-texture steps apply to UV textures |
| AI concept to character | Image-to-avatar transfer | Share prompts, models and evaluation |
| MCP command layer | Character document plus typed commands | Shared command names and document schema let one agent drive both |
| Polygon to splat bridge | Synthetic capture | InsideOut characters become our input with no photo needed |

**Questions for InsideOut:** which of these does it already have; what rig and file format does it use; does it have an MCP server or command layer we should match.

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
