# Roadmap

**The bar:** better than Houdini for simulation and better than Marvelous Designer for garments. Every gate is judged on how the shot looks and how the tool feels, not only on passing tests. When speed and quality conflict, quality wins.

Feature coverage against Houdini FX, Nuke and Blender is tracked in [FEATURE_PARITY.md](FEATURE_PARITY.md); its "Add" items belong to the phases named there. How Orrun FX keeps up with new tech after 1.0 (scene format versions, versioned nodes, LTS releases, model swaps, the Vulkan move, the re-audit schedule) is in [UPGRADE_PATH.md](UPGRADE_PATH.md).

Each phase ends with a **gate**: a test shot that must pass before the next phase starts. Every gate shot becomes a coupling regression test that all later phases re-run, so new solvers can't silently break old interactions. Durations are left open.

## Phase 1: Coupling framework and agent API

Build the shared scene, unified time-stepping and standard collider / force / field interfaces, with a rigid-body solver and a simple fluid wired through them. MCP server and the first Qt app shell (panels, timeline, viewport).

**Gate:** rigid bodies dropped into a simple fluid tank. Bodies splash, float or sink by density, and the fluid flows around them, all through the coupler. Details in [PHASE1_SPEC.md](PHASE1_SPEC.md).

## Phase 2: Cloth and destruction (first effect)

- **Soft garments:** NeDO (learned cloth optimizer, Apache 2.0, being added to Newton as `SolverNeDO`).
- **Stiff gear** (leather straps, tethers, pouches): VBD with high bending, and Stable Cosserat Rods via YarnBall (GPL-3.0). Solver chosen per object.
- **Pattern-and-sewing node:** garments need flat sewing patterns as rest shapes (lesson from the NeDO tests: draped rest shapes overstretch).
- **Rigid destruction:** Voronoi pre-fracture + AVBD rigid bodies; Mixed MPM for concrete and crumbling soil.
- **Sim-ready modeling:** a small Blender add-on that tags each part of a house, mechanism or prop with a physical material preset from the library, its form (closed solid or thin shell), its thickness and its joints (welded, bolted, glued, hinged, sliding), and exports them as USD physics materials, joints and attributes that orrun-fx reads on import. Destruction then knows how each part should shatter, splinter, dent, crumple or tear without per-shot setup. Parts that break into chunks are modeled as watertight solids with real thickness; parts that bend or tear are modeled as one mid-surface with a thickness attribute. Modeling guide and USD layout: [SIM_READY_MODELING.md](SIM_READY_MODELING.md). Lands with destruction; the material library grows structural presets (sheet steel, cast iron, concrete, brick, glass, timber, plasterboard) with stiffness and strength.
- **ZOZO contact solver (core):** st-tech `ppf-contact-solver` (Apache 2.0, CUDA) is a core cloth backend, not an option. It gives intersection-free contact for hero garments, layered outfits and stiff leather straps, and runs on the RTX 4090. VBD stays the fast interactive backend. Cloth-fit for garment retargeting.
- **Describe an outfit:** type a description ("Kestrel's worn leather jacket with a high collar") or give a reference image, and get flat sewing patterns that our sewing step drapes. Built on a parametric pattern program in the style of GarmentCode (MIT), with image-to-pattern models such as ChatGarment and AIpparel where their licences allow. Accessories and tools (belts, buckles, holsters, pouches, a spell focus) come from the hardware library or imported models and attach through the strap and hardware system. Scheduled after stiff straps and ZOZO.
- **Hardware on garments:** import modeled pieces (buckles, clasps, rings, rivets, armour plates, zips) from FBX, OBJ, USD or glTF and attach them to cloth. Each piece carries physical properties (mass or density, stiffness, how it bends or stays rigid, friction, collision thickness). Rigid parts ride on the cloth through pinned attachments; flexible parts (leather straps, rubber) use rods or stiff VBD. Parts couple both ways: a heavy buckle drags the strap down, and the cloth wraps around it.
- **Physical material library:** reusable presets that pair how a material behaves with how it looks (an OpenPBR / MaterialX shader): steel, brass, aluminium, leather, nylon webbing, rubber, cotton, silk and more. Drag a preset onto any part, tweak it, and save your own.
- **Straps through buckles:** the attachment system is designed from the start for straps that thread through buckles, fold back, latch, and get adjusted on camera. It is built in stages:
  1. Fixed attachments: a strap end pinned to a buckle or plate (phase 2).
  2. Sliding attachments: a strap slides through a loop or buckle frame with friction, so it can be tightened or loosened by pulling (phase 2). **Built** on the ZOZO backend: buckle frames with one or two slots, straps laid through a path (threaded and folded back), fixed buckles; the strap slides by contact friction, a pulled tail cinches a loop.
  3. Switchable constraints: latches, snaps and pins that engage or release at a chosen frame or when parts touch, keyframable or triggered by a character's hand (stretch goal). **Built** in part, by contact on ZOZO: a buckle's prong through a punched strap hole holds the strap, and keyframed hardware (a tongue swinging out of its hole) releases it at a chosen time. Snaps (`Snap`) join two points at a set time or when they meet, hold, and let go on cue. Still to come: triggering by a character's hand, snaps on VBD.
  4. Interactive adjustment: a character tightens or unbuckles a strap in a shot, driven by animation contacts (stretch goal). Until then, animate the adjustment with a rig and let the sim handle the loose parts.

**Progress:** the cloth engine's first milestone is in (pattern garments, sewing, straps, hardware, materials, animated colliders, VBD adapter in the coupler) with its own cloth gate: see [CLOTH.md](CLOTH.md). The ZOZO contact solver is in as the core cloth backend and holds stiff leather at its real stiffness. Describe an outfit is in (a sentence becomes a sewn, belted, layered outfit with hanging items, with its own outfit gate), now with trousers, hoods, stand collars and a JSON Schema for agents and vision models. Straps now slide through buckle frames (stage 2 below). Characters from InsideOut's USD packages are now cloth colliders, skinned per frame through a shot. Garments dress real and animated characters, belts thread through their buckles and hold by the prong, and modeled hardware comes in from OBJ, USD and glTF. Tacks, gathers, curved pattern edges, fold lines, darts, inflation, grain bending, buckling (in Orrun FX's own ZOZO build), snaps that engage on touch and garment layer order with contact offset are in. Destruction has started: material fracture (concrete, glass, wood and stone patterns with rough broken faces) and breakable glue that carries real loads and cracks under impacts are in, with constraint networks (weld seams, bolts that pop one by one, hinges, sliders, springs) and sim-ready USD import of joints with break forces, debris and dust at every break, sound from the breaking pieces, and metal sheets that dent, fold and tear out of their welds when rigid bodies hit them, with their own crumple sound; broken pieces meet fluid, cloth and metal with their real shapes, and the destruction gate (glass shattering into a curtain, a welded hull plate dented) passes ([DESTRUCTION.md](DESTRUCTION.md)). Garment checklist against Marvelous Designer: [GARMENT_PARITY.md](GARMENT_PARITY.md).

**Gate:** the cryo pod hull breaks apart on impact while a pilot in a cryosuit with straps is thrown around inside; cloth collides with debris through the coupler. **Built** as an integration shot of what exists now (rigid hull pieces, cryo liquid, the pilot's sewn suit and restraint straps on ZOZO, Blender render): see [GATES.md](GATES.md). Fracture, two-way cloth and debris, and a ragdoll pilot come with destruction.

## Phase 3: Smoke and fire

- Sparse Eulerian grid on dynamic NanoVDB; classic fuel-temperature pyro.
- Leapfrog Flow Maps (MIT) as the first smoke reference; Vortex Particle Flow Maps for long-lasting swirls.
- Debris and cloth sample the smoke velocity field; smoke sees rigid colliders.

**Progress:** the gas core is in: a sparse 8^3-tile grid on the GPU (tiles are OpenVDB leaves), MacCormack
advection, ideal-gas buoyancy, vorticity confinement, a multigrid-preconditioned pressure solve, sources, and
an OpenVDB writer checked against the OpenVDB library in Blender. Design, method survey with licences, and
the phase plan: [PYRO.md](PYRO.md). Next: combustion, then coupling, preset nodes and the Cycles look test.

**Gate:** burning wreckage of the pod trails smoke; debris pushes the smoke and wind pushes cloth.

## Phase 4: Liquids, grains and scale

- FLIP/APIC in Warp, then Adaptive Phase-Field-FLIP for spray and air; MPM Lite for sand, snow and mud.
- MPM as the shared medium where materials mix.
- CPU and tiled paths (MSBG) for shots beyond 24 GB GPU memory.

**Gate:** the pod skids through mud and shallow water, throwing spray and debris.

## Phase 5: Storm, lightning and presets

- Storm: large-scale wind fields, rain particles, cloud volumes.
- Lightning: procedural branching bolts with emission and flash lighting.
- **Spell preset library:** ready-made node networks for common magic and VFX effects, built from the solvers above.
- Differentiable art direction (`optimize_params`) using Warp autodiff.

**Gate:** the full Orrun crash shot: impact, fire, smoke, storm and lightning, rendered in Cycles.

## Space and cosmic VFX track (December 2026)

Space shots (nebulae, planets, star fields) are mostly volumes and lights, so they build on the phase 3 volume stack and render in Cycles. Details and sources are in the research brief.

- **Phase 2 (engine):** floating origin with double-precision positions, so planet-scale distances don't jitter; logarithmic depth in the viewport.
- **Phase 3:** nebula generator (domain-warped noise into NanoVDB, emission channels for H-alpha / OIII / SII with natural or Hubble palette, dust absorption, stars inside as lights, optional pass through the smoke solver for shock fronts); planet atmosphere node (volume shell with physically based scattering, Bruneton / Hillaire LUTs in the viewport, Mie-based colours for alien air); star field node (catalogue or procedural, blackbody colours).
- **Phase 5:** planet surfaces and gas giants (2D fluid on a sphere), cloud layers, rings (disk plus instanced rocks, shadows both ways), galaxy generator (density-wave spirals with star, gas and dust channels), comets, auroras, solar flares, asteroid fields, black-hole lensing pass for comp, compact Gaussian-primitive nebulae for fast previews. Space presets join the preset library.

**Space gate (phase 5):** a flyby past a ringed planet with a lit atmosphere into a glowing nebula, rendered in Cycles with no visible jitter or banding.

## Physical sound track (approved December 2026)

Sims make their own sound: modal synthesis (finite elements in Warp) driven by contacts recorded every substep, rendered on the GPU into 48 kHz stems per object. Free and open dependencies only. Details: [SOUND.md](SOUND.md) and the [design doc](https://claude.ai/artifact/8qxtN4HwM9yh4A5bav3ADc).

1. **Rigid impacts (built):** acoustic material library, tet meshes, quadratic-element modes (bar and plate pitches within 1.5% of theory), sub-sample impulse events shared with the foley tools, GPU modal synthesis, stems and REAPER/CSV markers, MCP group `sound`, sound gate (five materials). **Gate:** pitches within 2% of textbook values, hits within one or two samples of contact time, and Tora approves the gate stems by ear.
2. **Clicks, floor, friction, tuning tools (built):** loss factors so wood knocks and metal rings, contact damping, the contact click (acceleration noise), a floor that thuds, slide and roll sound, a preview room, tools that fit a material's damping from real recordings, and a one-at-a-time gate. Fracture bursts wait for the destruction solver.
3. **Liquids (built):** air trapped by the SPH fluid becomes bubbles (Minnaert pitch, van den Doel damping, rising chirp, Deane-Stokes sizes), objects plunging into water open an entry cavity, and the fluid gets its own `water` stem plus `bubbles.json`.
4. **Metal shells and polish:** shell modes for hull panels and metal crumple are built (thin-shell solver within 1 % of plate and ring theory, struck panels, crumple snaps and crackle from any mesh animation, metal listening gate). Also built: a sound material per object (drop-down and Sound Material node) and Steam Audio set reverb (baked impulse responses wherever a room is asked for). The OTIO timeline handoff to DaVinci Resolve (free edition; Ardour as fallback) is done by the film sound assembly, which reads the sound engine's reports.
5. **Tuning:** material presets tuned against recordings.
6. **Blender bridge (built):** an add-on that bakes Blender rigid-body motion, runs the same engine on it (impacts, slides, rolls; solids and sheet metal), reads the sim-ready material tags and places stems as speaker objects or the mix in the sequencer. Mantaflow liquids (FLIP particles) make bubble sound and splashes too. The engine core never imports the Qt app.

## Studio features (approved December 2026)

Spread across the phases so each lands when the parts it needs exist.

| Feature | What it does | Lands |
| --- | --- | --- |
| Performance profiler | Per-node and per-solver timings, GPU vs CPU time, memory, and why a step is slow, shown as a heat map on the graph | Phase 2 (basic timings already in the status bar) |
| Scene version control | Every change saved and diffable; roll any shot back to any point, branch a look and compare | Phase 2 |
| Shot review tools | Flipbooks, side-by-side and wipe comparison of cache versions, frame notes and drawings, review sessions | Phase 2 to 3 |
| Motion capture and character input | Import animated characters (FBX, USD, Alembic, BVH mocap) as colliders and attachment targets so cloth and effects react to real performances | Phase 2 |
| Batch caching and render farm | Queue sim and render jobs, split frame ranges across machines on your network, run overnight, resume after a crash | Phase 3 |
| AI-assisted look dev | Describe an effect in words; an agent builds the node setup, runs wedges, and you refine by hand | Phase 3, growing every phase |

Also approved (proposed by Claude):

| Feature | What it does | Lands |
| --- | --- | --- |
| Wedging | Run many variations of a sim (stiffness, wind, seed) in one go and compare them in a grid, the fastest way to find a look | Phase 2 |
| Checkpoints and resume | Save full sim state at any frame; change a parameter and re-sim from there instead of frame 0 | Phase 2 |
| Live link | Stream sims into Blender, Unreal and Omniverse while they cook, for layout and lighting | Phase 3 |
| Scan and photo to garment | Turn a scanned or photographed garment into flat sewing patterns ready for cloth sim | Phase 4 |

## Film audio track (approved December 2026)

| Item | What it does | Status |
| --- | --- | --- |
| Set acoustics | Bake how a Blender set sounds with Steam Audio, from the same material tags as the sims; IRs per camera and source (docs/AUDIO.md) | Built |
| Event-conditioned foley | Sim sound events (hits, scrapes, splashes) become cues; Stable Audio 3 Small SFX (plus a foley LoRA) makes each sound, placed on the exact sample; stems + a DaVinci Resolve timeline (docs/AUDIO.md) | Built; LoRA waits for a licensed dataset |
| Creature voice kit | Voice conversion of the cast's own takes plus a free effects chain, TTS for background roles, Audio2Face lip-sync into Blender shape keys (docs/AUDIO.md) | Built; Humaneness (voice conversion) and Qwen3-TTS install separately |
| Physical sound engine | Modal impact synthesis from the sims (`orrunfx.audio.modal`) | In progress |
| Film sound assembly | Auto-spot dialogue, sim sounds, foley and music at their frames; a first mix (room reverb, music ducked under dialogue, loudness targets); D/M/E stems; plain-language mix changes; OTIO for DaVinci Resolve (free); Ardour or any DAW takes the stems (docs/AUDIO.md) | Built |

## Windows app track (runs alongside every phase)

orrun-fx installs and runs like any Windows program: an installer, a Start menu entry, a desktop icon, double-click to open `.orrun` scene files. Users never see Python.

- **Bundling:** the app ships with its own embedded Python, Warp, Newton and Qt, built into a native `orrunfx.exe` (Nuitka, with PyInstaller as the fallback). No separate Python install needed.
- **Installer:** a signed Windows installer (Inno Setup first, MSIX later) that adds Start menu and desktop shortcuts, the `.orrun` file association and an uninstaller.
- **GPU:** uses the NVIDIA driver already on the PC; no CUDA toolkit install needed. A clear message if no RTX card is found, then CPU mode.
- **Updates:** versioned releases on GitHub with an in-app "new version available" check.
- **Outside tools and models:** one list ([COMPONENTS.md](COMPONENTS.md)) drives the installer (ships what licences allow), a Components window with a progress bar per download (opens on first run and from Help), and a drift test that fails when code downloads something the list does not name. **Done** for Steam Audio, ZOZO and InsideOut's SDXL painting models. Next: ComfyUI itself, installing the InsideOut extension into Blender from the same window, the film audio models as their code lands.
- **From phase 1:** every merged PR builds an installer in CI, so the app is always installable and packaging problems surface early, not at the end. **Done:** see [WINDOWS_APP.md](WINDOWS_APP.md); PyInstaller first, Nuitka and signing later.

## Agent track (runs alongside every phase)

Any AI model can drive orrun-fx through MCP, which is model-neutral: Claude, local models such as a Hermes agent (for example Qwen 4 35B-A3B with a 128k context), or anything else that speaks MCP.

- **Verified clients:** each release is tested end to end with Claude and with a local Hermes agent: build the gate scene, run it, and read the results through MCP alone.
- **Full API by default:** the MCP server always exposes everything the app can do; nothing is held back for any model.
- **Optional small-context mode:** a client can choose to load tools in groups (scene, run, cache, and later nodes, presets, render) and ask for compact results. This is only a loading option for models with small context windows, never a cap on what the API can do.
- **Done (phase 1):** skill, MCP resource, tool groups and in-process MCP tests; see [AGENTS.md](AGENTS.md).
- **Shipped agent skill:** a guide that ships with the app and is readable by any agent. It covers what each node and tool does, step-by-step recipes (fluid tank, cryo pod crash, spell presets) and best practices (units, substeps, coupling choices). The same text is served as an MCP resource and installed as a Claude skill.
- **Agent panel in the UI:** shows every call any agent makes, with one-click undo (see UI_DESIGN.md).

## UI track (runs alongside every phase)

The standalone Qt 6 app grows with the engine, and each gate is run from the app, not only from scripts.

1. Phase 1: app shell, design system, timeline, parameter panel, first GPU viewport.
2. Phase 2: full node editor (network boxes, sticky notes, subnets, colour-coded wires, cook-time badges); cloth and fracture tools in the viewport.
3. Phase 3: volume rendering in the viewport (NanoVDB ray-march), colour management.
4. Phase 4: large-scene performance (GPU-drawn graphs, level of detail for billions of particles).
5. Phase 5: preset browser for the spell library, agent panel showing MCP activity live.
