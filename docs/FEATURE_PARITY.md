# Feature parity checklist: Houdini FX, Nuke, Blender

This maps what the reference tools do to the Orrun FX roadmap, so nothing important is missed. It is built from the tools' **public documentation and release notes only** (links at the end). No binaries were inspected.

Garment features (Marvelous Designer) have their own checklist, [GARMENT_PARITY.md](GARMENT_PARITY.md), kept by the cloth work, and are not repeated here. Texture painting (Substance 3D Painter, for meshes and splats) has its own checklist too, [PAINTER_PARITY.md](PAINTER_PARITY.md).

## How to read it

| Mark | Meaning |
| --- | --- |
| **Covered** | Already in [ROADMAP.md](ROADMAP.md) or built. The phase is named. |
| **Add** | Missing from the roadmap. Added here, with the phase it belongs in. |
| **Better** | We plan to beat the reference, and say how. |
| **Blender** | Blender already does this well and it is not Orrun FX's focus. Use Blender through the live link or USD; don't rebuild it. |
| **Skip** | Not needed for the film or the product. |

**Scope rule:** parity effort goes to simulation, VFX, garments, the node workflow and the pipeline. Modeling, sculpting, general animation, rigging and final rendering stay in Blender.

Versions checked: Houdini 22 (July 2026) and 21, Nuke 17.1 (August 2026), Blender 5.0 to 5.3 (5.2 LTS July 2026, 5.3 November 2026). Re-audited 12 December 2026: see [section 13](#13-re-audit-december-2026-calls-we-got-wrong-or-that-changed).

---

## 1. Houdini: procedural core (SOPs, attributes, HDAs)

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| Procedural node graph with lazy cooking | Every step is a node; only dirty nodes re-cook | **Covered** (core cook engine) | 1 |
| Attributes on points, prims, vertices, detail | Any data on any element, flowing between nodes | **Covered**: typed point / vertex / prim / detail attributes ([GEOMETRY.md](GEOMETRY.md)) | 2 |
| Groups | Named subsets of points or prims used by any node | **Covered**: point, vertex and prim groups; numbers and `!name` in group fields | 2 |
| Wrangles (VEX snippets) | Write a few lines of code per point inside a node | **Better**: Warp kernel wrangle node, compiled to GPU, plus "describe it in words" so an agent writes the kernel | 2 |
| VOPs (visual programming) | Node-based version of wrangles | **Add** later; agents and wrangles cover most use first | 4 |
| For-each loops and compile blocks | Run a sub-network per piece, fast | **Add**: for-each subnet node | 2 |
| Subnets and Digital Assets (HDAs) | Package a network as one reusable node with its own UI | **Covered** in part (subnets in UI track). **Add**: packaged assets with promoted parameters, versioning and help text, shareable as files | 2 to 3 |
| Parameter expressions and channel references | A parameter computed from another, or from time | **Covered**: safe expression subset with `ch()` references ([ANIMATION.md](ANIMATION.md)) | 2 |
| Keyframes and animation curves on any parameter | Animate stiffness, wind, emission rate | **Covered**: keyframes on every number parameter, Curves editor. Solvers reading them per step come with force and emitter nodes | 2 |
| Takes | Variations of parameter values in one scene | **Covered** by wedging and scene version control | 2 |
| Viewport handles and tool states | Drag gizmos in the viewport to edit parameters | **Add**: handles for transforms, emitters, pins, fracture centres | 2 |
| Spreadsheet (geometry inspector) | Table of every attribute value | **Covered**: Spreadsheet panel, `get_geometry` for agents | 2 |
| Display, bypass and template flags; node error and time badges | See any node, A/B a node, show a reference wireframe; spot the broken node | **Covered**: flag strips and Q/W/R hotkeys in the node editor, red error and clock badges, `set_node_flag` and `get_node_status` for agents ([NODE_GRAPH.md](NODE_GRAPH.md#flags-and-badges)) | 2 |
| Modeling SOPs (PolyExtrude, Boolean, Quad Remesh, Subdivide) | General modeling | **Blender** for modeling. **Add** only the few that sims need: boolean, remesh, tetrahedralize, VDB from mesh, scatter, smooth | 2 |
| Heightfield terrain tools | Terrain generation and erosion | **Skip** for now (Blender or World Creator); revisit for Orrun landscapes | later |
| CHOPs (motion channels) | Signal processing on animation | **Skip**; a few filters (smooth, lag, noise) on parameters cover it | later |
| Python scripting and shelf tools | Script everything; one-click presets | **Covered**: command API, MCP, preset library | 1, 5 |
| Help card per node | Docs and examples on every node | **Add**: each node ships with help and an example scene, shared with the agent skill | 2 |

## 2. Houdini: dynamics core (DOPs)

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| DOP network with objects, solvers, relationships | All sims share one container | **Covered**: shared scene, clock and coupler | 1 |
| Multiple Solver / solver interleaving | Several solvers advancing together | **Covered**: scheduler with per-solver substeps | 1 |
| Forces: gravity, drag, fan, wind, point, magnet, field force, buoyancy | Standard forces | **Covered** in part (gravity, buoyancy, drag). **Add** the full set as `ForceEmitter` nodes | 2 |
| Collision relationships and "No Collider" | Who collides with whom | **Add**: a collision matrix by group and per pair | 2 |
| Initial state and caching to disk | Start from a saved frame; cache every frame | **Covered**: checkpoints and USDA caches | 1 to 2 |
| Distributed sims (slice exchange over a network) | One huge sim across many machines | **Skip** for now; farm splits frame ranges and wedges, and the 4090 plus tiled CPU path handle size | later |
| Guided sims and target forces | Steer a sim toward a shape or low-res version | **Add**: target and guide fields for pyro, FLIP and cloth | 3 to 4 |
| Sim to SOP round trip (SOP-level solvers) | Run sims inside the geometry graph | **Better**: no split between geometry and dynamics; sims are ordinary nodes | 1 |

## 3. Houdini: Vellum (cloth, hair, soft bodies, grains)

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| Vellum cloth with stitch, weld, pin, attach constraints | XPBD cloth | **Covered** (VBD / NeDO cloth, pins, attachments) | 2 |
| Vellum Drape | Fit a garment onto a body before the shot | **Covered** by the cloth checklist (pattern and sewing) | 2 |
| Plasticity, breaking constraints, tearing | Cloth that deforms permanently or rips | **Add**: plasticity and tear thresholds on cloth constraints | 2 |
| Pressure and balloons | Inflated soft shapes | **Add** (pressure constraint) | 2 |
| Hair and strands | Curves with bend and twist | **Covered** by Cosserat rods (YarnBall) for straps; **Add** hair grooms as a later use | 2, 5 |
| Tetrahedral soft bodies | Volume-preserving jelly, flesh | **Add**: tet soft bodies via VBD | 2 |
| Muscles and tissue (Otis, Vellum muscles; H22 sliding layers, velocity blending) | Muscle, fat and skin layers driven by a skeleton | **Built** in part: the character package's XPBD skin and fat sim over an anatomical body (docs/characters/flesh.md). **Add**: layers that slide over each other and velocity blending (H22 Otis), impact flesh for injured characters | 2 to 4 |
| Grains | Particle sand and gravel with friction | **Covered** by MPM Lite (better for large volumes) | 4 |
| Vellum fluids | Small-scale PBD liquids | **Skip**; FLIP and MPM cover it | n/a |
| Rest-shape blending and target animation | Blend cloth toward animated shapes | **Add**: soft targets on cloth and soft bodies | 2 |
| ML deformer (trained on sims) | Fast learned deformation for many shots | **In progress**: Orrun Drape, our own small drape network trained on our ZOZO sims (instant garment preview, ZOZO for finals; [NEURAL_CLOTH.md](NEURAL_CLOTH.md)). Training on your own sims comes in phase N4 | 5 |

## 4. Houdini: RBD and destruction

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| Voronoi fracture (3x faster in H22) | Break meshes into pieces | **Covered** (Voronoi pre-fracture) | 2 |
| RBD Material Fracture (concrete, glass, wood) | Fracture styles that look like the material | **Built**: concrete chunks with crumbs, radial glass shards, wood splinters along the grain, stone slabs ([DESTRUCTION.md](DESTRUCTION.md)) | 2 |
| Interior detail on fractured faces | Noisy, displaced inside faces with their own material | **Built**: rough broken faces that still fit their neighbours, flagged for the inside look | 2 |
| Constraint networks: glue, soft, hard, cone twist, hinge, spring | Pieces held together until they break | **Built**: glue, weld seams, bolts and nails that pop one by one, hinge, ball, slider, spring (exact bond forces; breaks by tension, crush, shear, bending), plus sim-ready USD import of UsdPhysics joints with break forces. **Add**: cone-twist and hinge limits | 2 |
| Bullet solver with packed primitives | Fast rigid bodies for many pieces | **Covered**: AVBD rigid bodies (Newton) | 2 |
| Tearing and bending metal in Bullet (H22) | Rigid pieces that bend before breaking | **Built** as true thin metal: metal sheets with an elastoplastic shell (calibrated to plate theory, dents that stay, folds where the plate yields, tearing out of welds), hit two-way by rigid bodies, with their own crumple sound ([DESTRUCTION.md](DESTRUCTION.md)). **Add**: tearing through the plate, sheet-to-sheet contact. **Better** later with Mixed MPM for thick metal | 2, 4 |
| Car destruction tools (H21) | Auto proxies, constraints and fracture for vehicles | **Add** as a preset: "vehicle / ship hull break" with auto proxies | 4 |
| Active / inactive and auto freeze | Pieces wake on impact, sleep when still | **Add** | 2 |
| Debris source (secondary dust and chunks) | Emit dust and small debris where pieces break | **Built**: chunks and dust thrown out at every glue break (per-material dust, bounce and rest on the ground, deterministic, cached as USD Points for pyro and renderers). **Add**: debris from impacts without breaks, chunks hitting pieces | 2 |
| Proxy collision geometry | Simple shapes for sims, high-res for render | **Built** for fracture pieces (padded convex proxies, detailed render meshes); fluid, cloth and metal sheets collide with the same convex shapes through the coupler | 2 |
| RBD Bullet guided by animation | Mix keyframed and simulated pieces | **Add** (kinematic to dynamic switch) | 2 |
| Deforming geometry transfer (post-fracture) | Drive the high-res mesh from the sim | **Covered** in the cache and render export step | 2 |

## 5. Houdini: pyro (smoke, fire, explosions)

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| Sparse Pyro solver | Only active voxels are simulated | **Covered**: sparse grid on dynamic NanoVDB | 3 |
| Combustion: fuel, temperature, flame, burn | Classic fire model | **Covered** | 3 |
| Shaping: disturbance, turbulence, shredding, vortex confinement | Art-directable detail | **Add**: each as a field operator node | 3 |
| Pyro Source and Pyro Spawn | Emit from surfaces, points, curves | **Add** emitter nodes | 3 |
| Pyro Burst and Trail presets, Thruster (H21) | Ready-made explosions, trails, rocket exhaust | **Covered** by the preset library; **Add** thruster preset for the pod | 3, 5 |
| Upres and ML upres (ML Smoke, ML Fire, H21) | Add detail to a low-res sim | **Add**: wavelet / flow-map upres first, learned upres later | 3, 5 |
| Pyro Bake Volume (shading prep) | Turn sim fields into render-ready density, emission | **Add** | 3 |
| GPU Pyro in Copernicus (H22) | Fast 2D/3D GPU pyro | **Better**: our pyro is GPU from the start (Warp), with flow-map advection for longer-lived detail | 3 |
| Minimal OpenCL / gas microsolvers | Build your own solver from small steps | **Add**: "gas" building-block nodes (advect, project, diffuse, buoyancy) for custom effects such as spells | 3 |
| Collision with moving geometry | Smoke flows around moving bodies | **Covered**: smoke samples collider velocity | 3 |
| Volume compression (Zibra, H21) | Shrink VDB caches | **Add**: NanoVDB quantization and lossy compression option | 3 |

## 6. Houdini: FLIP, oceans and whitewater

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| FLIP solver with narrow band | Liquid particles only near the surface | **Covered** (FLIP / APIC, then adaptive phase-field FLIP) | 4 |
| Viscosity, surface tension | Thick or small-scale liquids | **Add** | 4 |
| Whitewater (foam, spray, bubbles) | Secondary particles | **Add** | 4 |
| Ocean spectrum and evaluate | Infinite animated ocean surface | **Add**: ocean spectrum node (Orrun storm seas) | 4 |
| FLIP tank and boundary layers | Simulate a patch that blends into the ocean | **Add** | 4 |
| Particle fluid surface (meshing) | Turn particles into a mesh or VDB | **Add** | 4 |
| Guided ocean sims | Follow a spectrum, simulate only near action | **Add** | 4 |
| Ripple / shallow water | Cheap surface waves | **Add** (HamWave-style height field coupling) | 4 |
| Fluid compression of caches | Store only the surface band | **Add** | 4 |

## 7. Houdini: MPM (H20.5 to H22)

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| MPM solver: snow, mud, sand, metal, jelly, concrete | One solver for many materials | **Covered** (MPM Lite, Mixed MPM) | 4 |
| MPM surface tension, colliders, activation, continuous emission (H21) | Production features around MPM | **Add** each | 4 |
| MPM post fracture (transfer to textured assets) | Break the real asset using the MPM result | **Add**: needed for stone and tree destruction | 4 |
| MPM debris source | Emit dust where material breaks | **Add** (shared with RBD debris) | 4 |
| MPM surface (mesh or SDF with UVs) | Render-ready surfaces | **Add** | 4 |

## 8. Houdini: particles, crowds, other FX

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| POPs: source, forces, attract, spin, collide, kill, stream | General particles | **Add**: particle solver with the same operators as nodes (sparks, embers, rain, magic) | 3 |
| Advect particles by volumes | Embers riding smoke | **Covered** through `FieldSampler` | 3 |
| Sprites and instancing on particles | Render cards or copies on points | **Add** (instancing to USD point instancers) | 3 |
| Flocking and steering | Birds, swarms | **Add** small: flock node for magic swarms | 5 |
| Crowds (agents, states, terrain adaptation) | Thousands of animated characters | **Add** later, small: characters now live in Orrun FX and family batches already make background people, so a background-crowd node (batch, cheap tier, motion from a clip library) is cheap to add. Full agent brains stay out | 5 |
| Filaments and vorticles | Vortex-based smoke detail | **Covered** by vortex particle flow maps | 3 |
| Lightning, fireworks | Procedural effects | **Covered** (lightning in phase 5) | 5 |
| Gaussian splats: create, animate, relight, simulate (H22) | Point-based captured scenes | **Built** in part for characters (surfels on the skin sheet, relightable splat material, Splat Painter). **Add**: import any splat scene (PLY, SPZ, glTF `KHR_gaussian_splatting`, USD `ParticleField3DGaussianSplat`) as collider or background, export the same formats so Houdini 22, Blender 5.3 and Nuke 17 open ours, simulate splat points with MPM | 2 to 5 |
| Magical FX recipes (H22) | Learning recipes for spells | **Covered** by the spell preset library; recipes also go into the agent skill | 5 |

## 9. Houdini: pipeline (TOPs, Solaris, Copernicus, ML)

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| TOPs / PDG: task graphs, wedging, farm | Run many jobs with dependencies | **Covered**: wedging, batch caching, render farm | 2 to 3 |
| Solaris / LOPs (USD stage editing) | Layout, lighting and look dev in USD | **Blender** for layout and lighting. Orrun FX writes clean USD layers that Blender or any USD tool opens | 1 to 3 |
| Karma renderer | Production renderer | **Blender** (Cycles) for finals. An experimental splat-and-mesh path tracer is being built alongside (see ROADMAP), kept separate until it beats Cycles on our shots | n/a |
| Copernicus (GPU image and texture nodes) | 2D GPU compositing and texture work | **Add**, narrower: the built-in painter (poly and splat, Substance-class) needs GPU texture nodes for masks, generators, blur, curvature and bakes. Build those as a 2D node set shared by the painter and the flipbook; full compositing stays out | 3 |
| ML training nodes (ML Deformer, Neural Point Surface); ONNX inference over 2 GB, SAM2 masks, MoGe depth (H22) | Train and run models inside the app | **Add**, sooner: an ONNX inference node (runs our own shipped models, such as the neural cloth trained on our ZOZO drapes) and "train from my sims" nodes. **In progress**: Orrun Drape, `orrunfx-drape gen/train` ([NEURAL_CLOTH.md](NEURAL_CLOTH.md)); its network runs on numpy, so it needs no ONNX runtime. SAM2-style masks help the painter's region masks | 2 to 5 |
| APEX / KineFX rigging | Procedural rigging | **Blender** for custom rigs. Characters made in Orrun FX already carry their own skeleton (MHR), so **Add** retargeting of mocap and Blender actions onto it | 3 |
| Theme editor, searchable preferences, rich tooltips (H22) | UI polish | **Covered** in [UI_DESIGN.md](UI_DESIGN.md); **Add** user themes and searchable prefs | 2 |
| Visual ramp and colour picker editing (H22) | Edit ramps in place | **Add**: ramp widget used by every node with a ramp | 2 |

## 10. Nuke: what Orrun FX needs from compositing

Nuke stays the compositor (or Blender's compositor). Orrun FX only needs to hand it clean data and to review sims well.

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| Multi-channel EXR with AOVs | Separate passes for comp | **Covered** through Cycles render; **Add** sim AOVs (velocity, temperature, ID, depth) in our export | 3 |
| Deep compositing | Mix volumes and geometry per depth sample | **Add**: deep EXR export from Cycles setup scripts for smoke shots | 3 |
| Motion vectors and vector blur | Blur in comp | **Add**: velocity AOV export | 3 |
| Cryptomatte / object IDs | Pick any piece as a matte | **Add**: stable piece IDs on fracture pieces and particles | 2 |
| OCIO / ACES 2.0 | Colour management | **Covered** (OCIO 2.5, ACES) | 3 |
| Version Compare, contact sheets, wipes (17.1) | Compare shot versions | **Covered** by shot review tools | 2 to 3 |
| Annotations on frames | Draw notes on a frame | **Covered** by shot review tools | 2 to 3 |
| Gaussian splat import, render, relight (17.0 / 17.1) | Splats in comp | **Add** splat export compatible with Nuke (PLY / SPZ) | 5 |
| USD 3D system and Hydra viewer (17.x) | 3D in comp | **Covered**: our USD export loads there | 1 |
| CopyCat / BigCat ML | Train image models | **Skip** (Nuke's job) | n/a |
| Roto, keying, tracking, grading, paint | Core comp | **Skip** (use Nuke, Natron or Blender) | n/a |

## 11. Blender: what to use, what to take, what to beat

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| Modeling, sculpting, UV, rigging, character animation | General 3D | **Blender** via USD and live link | n/a |
| Cycles and EEVEE rendering | Final frames | **Blender** (Cycles is our render target) | 1 |
| Geometry Nodes with simulation zones; XPBD Solver node for cloth and hair (5.2 LTS, experimental); volume-grid building blocks for custom fluids (5.3) | Node-based procedural sims | **Better**: GPU solvers, intersection-free ZOZO cloth and real coupling. Blender now has node cloth, so ours must win on contact, garments and coupling, not on simply having nodes. Borrow zones and grid building blocks for custom solvers | 2 |
| Bundles and closures (5.0) | Struct-like sockets; pass a sub-graph as a value | **Add**: bundle sockets and "function" inputs on nodes, useful for custom forces and spell presets | 3 |
| Volume grid nodes, Advect Grid (5.0) | VDB grids in nodes | **Covered** (NanoVDB nodes) | 3 |
| Viewer node and spreadsheet | Inspect any node's data | **Covered**: the display flag shows any node in the viewport, the Spreadsheet shows its values | 2 |
| Mantaflow smoke and liquids | Built-in fluids | **Better**: our pyro and FLIP aim far past it | 3 to 4 |
| Cloth, soft body, rigid body, dynamic paint, particles | Built-in sims | **Better** (but note: Blender cloth beat NeDO on stiff straps in our tests, so it stays a reference for stiff gear; ZOZO now holds stiff leather) | 2 |
| F3 search, Quick Favourites, pie menus | Fast command access | **Covered** in part (Ctrl+K palette). **Add**: favourites and pie menus | 2 |
| Workspaces and editor splitting | Rearrange the screen per task | **Covered** (workspaces) | 1 |
| Asset browser with drag and drop | Reuse materials and setups | **Covered** by preset and material library; **Add** a shared asset browser panel | 2 |
| Node Wrangler shortcuts | Fast node editing (preview, swap, lazy connect) | **Add**: the most-used ones in our node editor | 2 |
| Drivers | Link a parameter to another or a script | **Add** (same as parameter expressions) | 2 |
| Add-on system | Extend the app | **Covered**: one file per node, plus MCP | 1 |

## 12. Space and cosmic effects

None of the three tools has a dedicated space toolkit; Houdini artists build nebulae from pyro and noise, and Blender users rely on add-ons. This is a place to lead.

| Feature | What it is | Orrun FX | Phase |
| --- | --- | --- | --- |
| Volumetric nebulae | Emission, reflection and dark nebulae as volumes | **Better**: dedicated generator with emission channels and palettes, optional solver pass for shock fronts | 3 |
| Planet atmospheres | Limb glow, sunsets, alien skies | **Add**: physically based atmosphere shell, Mie-based colours for non-Earth air | 3 |
| Planet surfaces, gas giants, clouds, rings | Whole planets from orbit | **Add** | 5 |
| Star fields and galaxies | Backgrounds and wide cosmic shots | **Add**: catalogue or procedural stars; density-wave galaxy generator | 3, 5 |
| Comets, auroras, flares, asteroid fields | Common space effects | **Add** as presets | 5 |
| Planet-scale coordinates | No jitter at huge distances | **Add**: floating origin, double precision, log depth | 2 |
| Black-hole lensing | Bent light around a black hole | **Add** as a comp distortion pass (Cycles can't bend rays) | 5 |

## 13. Re-audit, December 2026: calls we got wrong or that changed

Houdini 22, Blender 5.2 LTS and 5.3, and Marvelous Designer 2026.1 all shipped after or during the first pass, and Orrun FX's own scope grew (characters, the painter, a renderer track). Every **Skip**, **Blender** and **Better** call was checked again. The changed rows are updated in place above; new items are below.

**Calls that changed** (now in the tables above): muscles and tissue (built in part), crowds (Skip to Add, small), Gaussian splats (built in part, plus interchange formats), Copernicus (Skip to Add, narrower, for the painter), ML nodes (sooner, with ONNX inference), APEX/KineFX (Add retargeting), Karma (note on the experimental renderer), Geometry Nodes and Blender cloth (still Better, with the bar raised now that Blender has node cloth).

**New items found in the latest releases**

| Feature | Where | Orrun FX | Phase |
| --- | --- | --- | --- |
| Implicit surfaces: colliders, domains and sources from math shapes with booleans | Houdini 22 | **Add**: reuse the character package's exact SDF field ops as light colliders and sim domains for every solver | 2 to 3 |
| Pyro Block workflow with ready configure examples (fire, fireball, candle, billowy smoke, plume, dry ice) | Houdini 22 | **Add** to the smoke and fire work: one pyro block node plus these starting presets | 3 |
| RBD Replicator (copy clusters of pieces and constraints to points), painted constraint strength | Houdini 22 | **Add** to destruction | 2 |
| Metal bend and tear inside material fracture | Houdini 22 | **Covered** (already Add in section 4); now a must for parity | 2 |
| MPM: heightfield colliders, 64-bit positions for very stiff materials | Houdini 22 | **Add** to MPM (planet-scale double precision is already planned) | 4 |
| Vellum hair: quasistatic bend and twist, angular damping | Houdini 22 | **Add** when hair grooms arrive | 5 |
| Vulkan-only viewport (OpenGL removed), GPU subdivision, viewport fog, splat shadows | Houdini 22 | **Add**: plan the move off OpenGL (see [UPGRADE_PATH.md](UPGRADE_PATH.md)) | 3 |
| UI: themeable new skin, OKHSL colour editor and palette recipes, ramp preset gallery, number rolling with arrow keys, panes that follow the network, F11 full screen, spreadsheet panning | Houdini 22 | **Add** to the UI polish work; user themes were already Add | 2 |
| Online asset libraries hosted remotely | Blender 5.2 | **Add**: presets, materials and spells can come from a remote library, downloaded on demand through the Components window | 3 |
| Compositor effects stack (bloom, grain, vignette, chromatic aberration) | Blender 5.3 | **Skip** in Orrun FX (Blender's job); our flipbook may borrow a light version for review | n/a |
| Project system: project root, path templates, per-project colour management (ACES 1.3 or 2.0) and asset libraries | Blender 5.3 | **Add**: an Orrun FX project folder with the same idea, so shots, caches and Blender files share one root and one colour setup | 3 |
| OpenTimelineIO in the Video Sequencer | Blender 5.3 | **Covered**: our sound assembly already writes OTIO, so Blender's sequencer can take it as well as DaVinci Resolve | n/a |
| Native splat import (PLY, SPZ, glTF), rudimentary relighting | Blender 5.3 | **Covered** by the splat row above: we export formats Blender reads, and keep film-quality relighting as our lead | 2 to 5 |
| Brush pinching, seam rip with fraying, variable fold angle, saveable toolbars | Marvelous Designer 2026.1 | **Add**: see GARMENT_PARITY.md and the cloth editing work | 2 |

**Rule from now on:** re-run this audit within a month of each Houdini (yearly, mid-year), Blender (three a year) and Marvelous Designer (two a year) release, and update the rows in place. [UPGRADE_PATH.md](UPGRADE_PATH.md) has the schedule.

---

## Biggest gaps found

These were not in the roadmap and matter most for the film. All are added to the phases shown above.

1. **Attributes and groups on geometry (phase 2).** Houdini's whole power comes from data on every point. Without it, nodes can't pass masks, stiffness maps or IDs to each other.
2. **Parameter animation, expressions and viewport handles (phase 2).** Artists need to keyframe wind or emission and drag gizmos, not type numbers.
3. **Constraint networks with breaking, plus material-aware fracture and interior detail (phase 2).** Needed for stone, trees and the ship damage.
4. **Debris and dust emitters driven by impacts (phase 3).** Every destruction shot needs them.
5. **Particle solver (POP-style) (phase 3).** Sparks, embers, rain and spell effects.
6. **Pyro shaping, emitters, bake and upres nodes (phase 3)**, plus gas building blocks for custom spell solvers.
7. **Ocean spectrum, whitewater, meshing and guided sims (phase 4)** for the storm seas.
8. **Packaged assets (HDA-style) with promoted parameters (phase 2 to 3).** This is how presets and spells get shared.
9. **Render hand-off for comp: sim AOVs, deep EXR, stable IDs for Cryptomatte (phases 2 to 3).**
10. **Soft tissue and impact flesh for injured characters (phase 4)**, building on tet soft bodies.
11. **Space toolkit (phases 2, 3 and 5):** nebulae, atmospheres, planets, star fields, galaxies, and planet-scale coordinates. None of the reference tools has one, so this is a chance to lead.

## Where we plan to be better than all three

- **One graph:** sims are ordinary nodes; no SOP / DOP split.
- **GPU from day one** for every solver, not as an add-on.
- **Real coupling** between every solver, with regression tests per gate.
- **Agents as first-class users:** every feature is an MCP tool; wrangles and presets can be written from a sentence.
- **Learned solvers** built in, not bolted on: our own neural cloth trained on our ZOZO sims, then learned upres. These are small models we train and ship ourselves.
- **Wedging, checkpoints and versioning** built into every sim, not a separate pipeline tool.

## Sources (public docs and release notes)

- Houdini DOP node reference: https://www.sidefx.com/docs/houdini/nodes/dop/index.html
- Houdini 22 what's new: https://sidefx.com/products/whats-new-in-h22/ and VFX page https://www.sidefx.com/products/whats-new-in-h22/vfx/
- Houdini 22 release notes by area (Vellum, RBD, pyro, MPM, muscles, ML, viewport and UI): https://www.sidefx.com/docs/houdini/news/22/index.html
- Blender 5.2 LTS: https://www.blender.org/releases/5-2/ ; Blender 5.3 coverage: https://digitalproduction.com/2026/11/11/blender-5-3-splat-happens-and-everything-else-gets-better/
- Houdini 21 what's new (VFX, MPM, pyro ML): https://www.sidefx.com/products/whats-new-in-h21/vfx/
- Houdini 21 release notes index: https://www.sidefx.com/docs/houdini/news/21/index.html
- Nuke 17.0 release notes: https://learn.foundry.com/nuke/content/release_notes/nuke_17.0.html
- Nuke 17.1 release notes: https://learn.foundry.com/nuke/content/release_notes/nuke_17.1.html
- Blender 5.0 Geometry Nodes release notes: https://developer.blender.org/docs/release_notes/5.0/geometry_nodes/
- Blender bundles and closures: https://code.blender.org/2025/08/bundles-and-closures/
