# orrun-fx agent guide

orrun-fx is a GPU simulation engine for film VFX with a node graph on top. You drive it through its MCP tools; anything an artist can do in the app, you can do here. This guide says how to work with it well. The reference at the end lists every tool and node, generated from the code, so it is always current.

## Working with the artist

When the orrun-fx app is open you work on **the scene the artist is looking at**: they watch each change land,
see your calls in their Agent panel, and can undo any of your edits (they show as "Agent: …" in their
history). The `live_status` tool says whether you are live or on a private headless scene; `attach_live` moves
you onto the app's scene. So:

- Do what you were asked, at the size you were asked. A question or a check needs reads, not edits; build a
  whole scene only when asked to.
- Don't call `new_scene` or `load_scene` on a live scene unless asked: it replaces the artist's work (they can
  undo it, but it is a surprise). Say what you changed, so they can find it.
- If a call is refused because the artist paused agents, stop and tell them; don't retry.

## Look at your work

You can see the scene, not only read numbers. Every picture tool saves a PNG and hands you the picture, plus a
caption with the frame and what is in it. Look after each meaningful change; it catches what numbers hide (a box
inside another, cloth through a body, a splash that never happens).

- `capture_view()`: exactly what the artist sees in the app: their camera, their frame, their selection.
- `scene_image(view="persp")`: the scene now, with every object named next to it; views persp, front, side, top.
- `contact_sheet(frames=24, shots=6)`: runs the simulation forward and shows evenly spaced frames in one grid.
  The best way to judge motion: does the light box float, does the cloth settle, does the strap hold?
- `compare_images(before="...", after="...")`: two pictures side by side and the changed pixels lit up. Take a
  `scene_image` before and after an edit and compare their paths to check the edit did what you meant.
- `graph_image()`: the node graph, with problems outlined in red.

After stepping, call `sim_health()`: it gives a verdict (ok, warning, problem), and each issue names the
object, what is wrong (overstretched cloth, open seams, a body through the floor, leaking or compressing fluid,
NaN), the measured value, the limit and a hint for the fix. `contact_sheet` includes it. Long `step` and
`contact_sheet` calls send progress notifications, and in the app the artist sees a progress bar.

Pictures are capped at 1568 pixels on the long edge. A front or side view is easiest for judging heights and
contact; persp for the overall look.

## Units and axes

- Metres, kilograms, seconds. **Z is up.** Gravity defaults to (0, 0, -9.81).
- Density in kg/m³: water is 1000. A rigid box lighter than the fluid floats, heavier sinks.
- Frame rate defaults to 24 fps. `step(frames)` advances whole frames; solvers substep inside.

## How a scene is made

A scene is **cooked from a node graph**:

```
source nodes (Rigid Box, Breakable, Fluid Block, Tank)  →  modifiers (Array, Transform, Randomize, Merge, Set Density,
    Fracture, Glue)
    →  solver nodes (Rigid Solver, Fluid Solver)  →  Output
```

- Wires carry typed data. `objects` wires carry bodies, fluids and tanks. `solver` wires go from a solver's `state` to the Output's `solvers`. `coupling` wires go from one solver's `coupled out` to another's `coupled in`.
- A node does nothing until a path of wires reaches the Output.
- A source node's id is the name of the object it makes. Array copies are named `name.001`, `name.002`, …
- Coupling between solvers is what makes bodies float, sink and splash. Without a `rigid_solver → fluid_solver` coupling wire, boxes fall through the water as if it were not there.

Two ways to build, and you can mix them:

1. **Object tools** (quick): `new_scene`, `set_tank`, `create_object`, `set_param`, `translate_object`, `set_coupling`. These edit the matching nodes and wire new objects to their solver for you.
2. **Node tools** (procedural): `describe_node_types`, `create_node`, `connect`, `disconnect`, `set_node_param`, `delete_node`, `describe_graph`.
3. **Geometry tools** (attributes and groups): geometry nodes (Grid, Box, Sphere, Line, Scatter, Attribute Create/Randomize/Promote/Delete, Group Create, Blast, Transform Geometry, Merge Geometry, Objects to Points, Copy to Points), read back with `describe_geometry` and `get_geometry`.

## Rules that save time

- **Read before you write.** Call `describe_graph` (or `describe_scene`) before editing an unfamiliar scene, and `describe_node_types` or `describe_params` before guessing a parameter name or range.
- **Every edit is checked.** If an edit cannot work (wrong socket type, a loop, a value past its limits, a node left with nothing wired into it), it is refused with the reason and **nothing changes**. Read the message and fix that one thing.
- **Insert a node in two steps, input first.** Wire the source into the new node, then wire the new node onward, then `disconnect` the old direct wire. Wiring the output first is refused, because the new node would have nothing wired into it.
- **Objects made by a node are edited on that node.** `set_param` on `box.002` is refused and names the Array that made it; change the Array (or the source box) instead.
- **Undo is cheap.** `undo` and `redo` step through every change; `get_history` lists them.
- **Layout is free.** `set_node_layout` never re-runs the simulation.
- **Check what the cook did.** `graph_status` lists the nodes that re-cooked and any warnings (for example a solver ignoring objects that are not its kind).

## Running and reading results

- `build` makes the simulation at frame 0; `step(frames=N)` advances it and returns stats. Editing the scene resets the simulation; step again afterwards.
- `get_scene_stats` returns, per rigid body, its `position` and velocity, and for the fluid its particle count and `surface_height`.
- Particle spacing sets detail and cost: 0.1 m is a fast preview, 0.04 m is the default, 0.02 m is detailed and much slower. Preview coarse, then refine.
- To keep results: `start_recording`, step, then `export_cache(path)` writes USD (`.usda`): rigid bodies as transforms, fluid as points, characters' skin as animated meshes.
- `save_scene(path)` writes a `.orrun` file the app opens; `load_scene(path)` reads one.

## Sound

Rigid boxes ring with physically based impact sound (modal synthesis from their real size and material).

- `render_sound(seconds=2.0, out_dir="...", materials={"crate": "steel"})` simulates the rigid bodies from frame 0 and writes one 48 kHz stem per box, `mix.wav`, `events.json` (every impact, slide and roll, for foley) and REAPER `markers.csv`. Stems are 32-bit float, in pascals at 1 m; normalise in your DAW. Pass `listener=[x, y, z]` for distance and delay. Hits also click and thud the floor (its own stem; `floor_material="wood"` for a hollow floor, `floor=False` for none), slides and drags scrape, and `room="room"` (or booth, workshop, hangar) adds `mix_room.wav` with a preview reverb. For the real set, bake an impulse response with `acoustics_bake` and pass its WAV path as `room` (works for `strike_panel` and `crumple_sound` too).
- `list_sound_materials` lists the acoustic materials (steel, glass, wood, ceramic...). Give a box one with `set_param(name="crate", param="sound_material", value="wood")` or a Sound Material node in the graph; boxes left on `auto` get the material nearest their density.
- `object_modes(name="crate", material="steel")` lists a box's pitches (Hz) and ring times, a quick check before a full render.
- Sheet metal needs no scene. `panel_modes(width=1.2, height=0.8, thickness=0.004, material="steel", edges="clamped")` lists a panel's pitches; `strike_panel(width=1.2, height=0.8, thickness=0.004, strikes=[{"time": 0.0, "at": [0.1, 0.0], "speed": 4.0, "mass": 0.5}], room="hangar")` renders it being hit (debris on a hull plate). `edges` is clamped (welded in a frame), pinned or free (a loose sheet); `radius` curves it. Heavy strikers thump, light ones ping.
- Hull plating: `create_object(kind="metal_sheet", name="hull", position=[0, 0, 1], size=[1, 1], thickness=0.002, material="sheet_steel", welded="all", weld_strength=0)` is a plate that dents, folds and tears out of its welds (weld_strength in N per metre; 0 never lets go). Rigid boxes and breakable pieces hit it on their own. `get_scene_stats()["metal"]["sheets"]["hull"]` gives the dent (`out_of_plane` m, `max_fold` rad, `bend_energy` J); `destruction_sound` adds its crumple stem. Keep `resolution` at 0.05 m or coarser for quick looks.
- `crumple_sound(frames_file="sheet.npz", material="steel", thickness=0.001)` renders metal crumpling from a mesh animation (`frames`, `faces`, `fps` in an .npz); with no file it crushes a demo sheet. It writes `crumple.wav` and `crumple_events.json` (every snap).
- Small chunky objects ring very high (a 6 cm glass cube is above hearing range); thin plates and long bars ring low. That is physics, not a bug.

## Characters

Anatomical characters are built from the inside out: a skeleton (Meta's MHR), bones, muscles and fat as a signed-distance field, and skin that slides over it with fat jiggle. Two kinds of tools:

- **Package tools** (`char_*`, groups `char_body`, `char_look`, `char_model`) make and edit character packages: versioned USD folders in metres, Z up, A-pose. `char_create_stub_character(out_dir="...")` makes a small test arm in a second; `char_create_mhr_character(out_dir="...")` the full body (it needs the MHR assets). Call `char_validate(path=...)` after every change and fix what it reports. `char_list_commands` describes them all. Look tools that fit or render splats need torch and gsplat; without them they say so.
- **In the scene**: `create_object(kind="character", name="hero", params={"package": path, "keys": [{"time": 0.0, "pose": {}}, {"time": 1.0, "pose": {"lowerarm01.L": [0, 0, 70]}}]})` puts a package in the scene. Keys pose the skeleton with joint-local XYZ Euler degrees on top of the rest pose and blend smoothly; the skin and fat follow. `tier` is hero (full sim), background, crowd or far. After `step`, `char_skin(name="hero")` reports the skin (frame, bounds, slide); `export_cache` writes it as an animated mesh.
- Characters are one way for now: cloth, rigid bodies and fluids do not push them.

## Recipes

### The gate scene: boxes of three densities in a tank

```
new_scene(preset="fluid_tank_gate", params={"spacing": 0.06})
step(frames=48)
get_scene_stats()        # light floats near the surface, neutral hovers, heavy rests on the floor
```

### A tank from scratch

```
new_scene()
set_tank(lo=[0,0,0], hi=[1.2,0.6,1.0])
create_object(kind="fluid_block", name="water", params={"lo":[0,0,0], "hi":[1.2,0.6,0.4], "spacing":0.06})
create_object(kind="rigid_box", name="crate", params={"position":[0.6,0.3,0.7], "half_extents":[0.08,0.08,0.08], "density":600})
set_coupling(source="rigid", target="fluid", mode="lagged")
step(frames=48)
```

### A row of floating boxes, procedurally

```
create_node(type="array", name="row", params={"count": 5, "offset": [0.2, 0, 0]})
connect(source="crate", output="objects", target="row", input="objects")
connect(source="row", output="objects", target="rigid_solver", input="objects")
disconnect(source="crate", output="objects", target="rigid_solver", input="objects")
```

Add variety with a Randomize node after the Array (`seed`, `position` jitter, `density` spread as a fraction). The same seed always gives the same result, and adding more copies never moves the ones already there.

### Geometry with attributes: scattered boxes of random size

Geometry wires carry points, primitives (faces and lines) and their attributes, as in Houdini. Attribute and
group nodes change them; Copy to Points turns points into rigid boxes for a solver.

```
create_node(type="grid", name="ground", params={"size": [2, 2, 0], "center": [0, 0, 1]})
create_node(type="scatter", name="pts", params={"count": 50, "seed": 1})
connect(source="ground", output="geometry", target="pts", input="geometry")
create_node(type="attribute_randomize", name="sizes", params={"name": "pscale", "min": [0.5, 0, 0], "max": [1.5, 0, 0]})
connect(source="pts", output="geometry", target="sizes", input="geometry")
create_node(type="group_create", name="left", params={"name": "left", "mode": "bounding box", "lo": [-9, -9, -9], "hi": [0, 9, 9]})
connect(source="sizes", output="geometry", target="left", input="geometry")
create_node(type="attribute_create", name="steel", params={"name": "density", "value": [7800, 0, 0], "group": "left"})
connect(source="left", output="geometry", target="steel", input="geometry")
create_node(type="copy_to_points", name="boxes")
connect(source="steel", output="geometry", target="boxes", input="geometry")
connect(source="boxes", output="objects", target="rigid_solver", input="objects")
```

Read any node's attributes, like the app's Spreadsheet, with `describe_geometry(node)` (counts, attributes, groups,
bounds) and `get_geometry(node, element="point", group="left", start=0, count=100)`. Works on nodes that are not
wired to the Output yet, and on object nodes (one point per object). Copy to Points reads `pscale`, `scale`,
`density`, `v`, `name` and `sound_material` from the points. Group fields take a name, numbers like `0-9 20 40-60:2`,
or `!name` for everything else.

### Animate a parameter: keyframes and expressions

Any number parameter can change over time. A vector is keyed one component at a time.

```
set_keyframe(node="crate", param="position", component="z", frame=0, value=1.0)
set_keyframe(node="crate", param="position", component="z", frame=24, value=0.2, interpolation="ease")
set_expression(node="crate", param="density", expression="800 + 200 * sin(F / 8)")
set_expression(node="crate", param="velocity", component="x", expression='ch("crate.position.z") * 0.1')
get_animation(node="crate")          # keys and expressions per channel
evaluate_param(node="crate", param="density", frame=12)
```

Expressions know F (frame), T (seconds), FPS, value (the keyed value), pi, e, maths and shaping functions
(clamp, lerp, fit, smoothstep, noise, rand) and ch("node.param[.x]"). Nothing else runs, so ask for a function
that is missing instead of trying to import one. Simulations start from the values at frame 0; geometry nodes
(and get_geometry with frame=) follow the frame.

### Change how two solvers interact

```
set_coupling(source="rigid", target="fluid", mode="lagged")   # two-way, one substep late: cheap and stable
set_coupling(source="rigid", target="fluid", mode="one_way")  # boxes push water; water never pushes back
remove_coupling(source="rigid", target="fluid")
```

### Destruction: solids that break

A `breakable` is a solid (a box, or a modeled closed mesh) that is cut into pieces before the shot in its
material's pattern (concrete chunks, glass shards, wood splinters, stone slabs), with touching pieces glued
together. The glue carries the real loads and breaks where a hit, a fall or the weight above pulls, crushes,
shears or bends it past the material's strength, so cracks run on their own. Strength is the real material's
times `strength`; lower it for an easier break. More pieces near the hit (`impact` with `impact_focus`) also
break more easily. A modeled solid breaks too: `"shape": "mesh"` with `"source"` (an OBJ, USD or glTF file) or
inline `"points"` and `"triangles"` (a closed surface).

```
create_object(kind="breakable", name="wall", params={"position": [0, 0, 0.5], "half_extents": [0.6, 0.1, 0.5],
              "material": "concrete", "pieces": 40, "impact": [0, -0.1, 0.6], "impact_focus": 1.5})
create_object(kind="rigid_box", name="ram", params={"position": [0, -0.6, 0.6], "half_extents": [0.15, 0.15, 0.15],
              "density": 7800, "velocity": [0, 10, 0]})
step(frames=24)
get_scene_stats()   # rigid.breakables.wall: pieces, bonds, broken
```

The Fracture node sets piece count, style, impact and rough faces for every breakable on its wire; the Glue
node sets strength and anchoring. `list_materials()["structural"]` lists the materials. Caches export every
piece as a mesh, with its broken faces in a GeomSubset named `interior`.

Joints hold parts together and break at their strength: weld seams (`force_per_metre`), bolts and nails that pop
one by one (`fasteners`, `break_force` each), glue, hinges (`axis`), ball joints, sliders and springs. Without a
`point` a joint goes where the two parts touch. `import_sim_ready(path=...)` reads a sim-ready USD model: its
parts, physics materials and UsdPhysics joints with their break forces.

```
create_object(kind="rigid_box", name="beam", params={"position": [0, 0, 2.0], "half_extents": [0.5, 0.05, 0.05], "density": 7800})
create_object(kind="rigid_box", name="sign", params={"position": [0, 0, 1.85], "half_extents": [0.5, 0.05, 0.1], "density": 7800})
add_joint(name="hold", a="beam", b="world", kind="weld", point=[0, 0, 2.05])
add_joint(name="bolts", a="sign", b="beam", kind="bolt", fasteners=4, break_force=2000)
step(frames=24)
list_joints()   # per joint: bonds and broken
```

Breaks throw out debris chunks and dust (a breakable's `debris` and `dust` scale them; caches write them as
Points). `destruction_sound(seconds=2)` renders the sound of the shot: every broken piece rings with its own
shape and material.

### Garments, straps and hardware

Cloth objects (`garment`, `strap`, `hardware`, `animated_box`) are scene objects, not graph nodes yet. Materials come from `list_materials` (sheets such as cotton, denim, leather, nylon_webbing; rigids such as brass, steel, plastic). A garment is flat sewing-pattern panels plus seams; see the `cloth_gate` preset for a full tunic.

```
list_materials()
create_object(kind="strap", name="belt_tail", params={"start": [0.3, 0.3, 0.9], "end": [0.3, 0.3, 0.7], "material": "leather"})
create_object(kind="hardware", name="buckle", params={"position": [0.3, 0.3, 0.694], "half_extents": [0.02, 0.004, 0.004], "material": "brass"})
attach(object="belt_tail", where="start", target="world", length=0.02)   # riveted patch: holds bending
attach(object="belt_tail", where="end", target="buckle")                   # the buckle hangs on the strap
set_settings(params={"cloth_backend": "auto"})   # zozo (stiff leather, full contact) where installed, else vbd
```

A real character body comes from InsideOut: `import_character(path=...)` takes the character's folder, a package's root `.usda`, or a shot `.usda` that animates it, adds its collision proxy as a `mesh_collider` (skinned with UsdSkel at every time code), and returns its measurements (height_cm, mass_kg, bmi, age_years) and bounds, so you can place garments on it. A moving body needs the zozo backend.

A strap threads through a buckle frame (`shape="frame"`, a ring `bar` wide with its slot along local z) by being laid through it with `path`, the points it passes between `start` and `end`. On the zozo backend it then slides through by contact friction: pull the tail (attach it to an animated box) and the strap tightens. Don't let the strap start touching the frame. For a latch give the strap `holes` ([[distance from start, size], ...]) and the frame a `prong` (its width) where a hole sits in the frame; to release on cue, use a separate fixed piece through a hole with `keys` that swing it out. A `snap` joins two points (a, a_where, b, b_where: a garment's "panel:edge:k", a strap's "start" or "end", or a free hardware piece as b) at `engage_time`, or without one when they come within `distance`; `release_time` opens it again (zozo backend).

```
create_object(kind="hardware", name="slide_buckle", params={"position": [0, 0, 1.0], "half_extents": [0.022, 0.01, 0.003], "material": "steel", "shape": "frame", "bar": 0.005, "fixed": True})
create_object(kind="strap", name="threaded_strap", params={"start": [0, 0, 1.24], "end": [0, 0, 0.815], "across": [1, 0, 0]})   # straight through the slot; add "path" to fold it back
```

A modeled piece (a D-ring, a clasp, a plate) comes from a closed OBJ, USD or glTF/GLB mesh and is placed by its own origin: give `"shape": "mesh"`, `"source"` (the file), `"scale"` (file units to metres, e.g. 0.01 for centimetres; USD is read in metres) and a rigid `"material"`; `"prim"` picks a mesh in a USD file (a prim path) or a glTF file (a node or mesh name); glTF is turned from Y up to Z up. A mesh with holes is refused with the number of open edges.

To dress an imported character instead of the mannequin, add `"character": "<its name>"` to the outfit spec; a character imported from a shot is dressed on its first pose and the shot plays once the outfit is sewn on.

To dress a character, describe the outfit; check the plan first when the wording is loose:

```
plan_outfit(description="a knee-length linen tunic with long sleeves, a leather belt with a brass buckle and a pouch, and a wool cloak")
dress(description="a knee-length linen tunic with long sleeves and a wool cloak", name="kestrel", motion="sway")
step(frames=48)
```

`dress(outfit=...)` takes the plan's `outfit` after you edit it. `dress` reports the words it ignored ("boots: not supported yet"). From a picture, look at it and write the outfit spec
yourself (pieces: top with an optional stand collar or hood, skirt or trousers (`pants`), cape, belt with items pouch,
sheath, canteen); `plan_outfit` returns the spec's JSON Schema as `schema`, so you can fill in every field. Calling
`dress` again with the same name replaces the outfit, so edits are re-sewn cleanly ("add a hood": set the top's
`hood` to true and dress again).

The cloth backend: `zozo` is the ZOZO contact solver (hero quality: real leather stiffness, cloth never passes through cloth; colliders must be keyframed `animated_box` objects). `vbd` is faster and couples two ways with rigid bodies. Garments sew themselves during `sew_time` (gravity and friction off) before they fall onto the body.

### Set acoustics: how a room sounds

The `acoustics_*` tools bake how a set sounds, from the same scene the film uses: every surface is tagged with what it is made of (the sim-ready `orrun_preset`, or the Blender material name such as `Concrete_Wall`), cameras are listeners and Speaker objects are sources. Export a .blend with `acoustics_export_blend`, check `acoustics_status` for labels that fell back to `generic` and fix them with `acoustics_set_material`, then `acoustics_bake` writes impulse responses (mono, stereo, binaural and first-order ambiX WAVs, 48 kHz) and a report with T30, EDT and C50. `acoustics_convolve` places a dry line or foley in the room. `acoustics_estimate` is instant and needs no ray tracing:

```
acoustics_box(lo=[0, 0, 0], hi=[8, 6, 3], material={"floor": "wood_floor", "ceiling": "plaster", "walls": "brick"})
acoustics_place(kind="source", name="actor", position=[2, 2, 1.6])
acoustics_place(kind="listener", name="camera", position=[6, 4, 1.5], ahead=[-1, 0, 0])
acoustics_estimate()
```

Baking needs Steam Audio (Apache 2.0, downloaded once by `acoustics_fetch_steam_audio`). Ray tracing is stochastic, so tails differ slightly run to run; reverb times agree with the Eyring estimate within about 25 % in closed rooms (very live rooms come out shorter).

### Foley from sim events

`foley_spot` turns a shot's sound events (hits, scrapes, splashes from the events export) into a cue sheet; `foley_render` makes every sound with Stable Audio 3 Small SFX (or a folder of recordings with `generator="library"`), places each on its exact sample and writes stems, a mix and `foley.otio` for DaVinci Resolve. Pass `room_ir` (a WAV from `acoustics_bake`) to put the foley in the set. `foley_build_dataset` and `foley_train_plan` prepare the foley LoRA; source folders need a licence.json allowing commercial use and AI training.

### Voice kit: dialogue and creatures

`voice_lines` processes a scene's line sheet with the characters' voice profiles: the cast's takes are levelled to -27 LUFS, creature takes are converted to their reference voice (MeanVC) and run through their effects chain, background lines are spoken by Qwen3-TTS; it writes per-character stems and `dialogue.otio` for DaVinci Resolve. `voice_fx` tries a chain on one take (presets `large_creature`, `small_creature`, `growl`, `hollow`, `radio`, or a dict: `pitch_semitones`, `formant_ratio` under 1 for a bigger throat, `growl`, `breath`, `sub_octave`, `pedalboard` effects). `voice_design_reference` makes a creature's reference voice from a description, once. `voice_a2f_importer` gives the Blender lip-sync importer's path and ARKit names. Keep the film's character names out of anything committed to a public repository.

### Film sound assembly: a first mix

An assembly file (JSON) lists a scene's inputs on buses D (dialogue), M (music) and E (effects): `otio` timelines from foley or the voice kit, `lines` + `voices` or `events` (rendered for you), plain `file`s and `music` cues. `assembly_render` mixes it (room reverb, music ducked under dialogue, loudness targets, -2 dBTP limit) and writes D/M/E stems plus `<name>.otio` for DaVinci Resolve. For a change the user asks for, pass their words to `assembly_change` ("make the crash louder"); if it can't place them, look at `assembly_elements` and send an exact `assembly_edit`. Each change is saved in the file; `assembly_undo` takes it back. Check `warnings` in the result.

### Smoke and fire

Smoke, fire, explosions and magic vapour come from the gas solver: one `gas_domain` (the box of air; only busy parts cost memory) and `gas_source` emitters, added to whatever scene is open. `create_pyro` makes a ready-made, tuned setup. Temperatures are kelvin above the air; fuel burns once it is hotter than the domain's `ignition`.

```
list_pyro_presets()
create_pyro(preset="smoke_column", name="smoke", scale=0.25)
create_object(kind="rigid_box", name="lid", params={"position": [0.3, 0.0, 1.2], "half_extents": [0.1, 0.1, 0.1], "density": 300})
set_coupling(source="rigid", target="gas", mode="lagged")   # boxes push the smoke; the smoke drags the boxes
step(frames=24)
get_scene_stats()
```

Then `export_gas_vdb(path=".../smoke_0024.vdb")` writes the frame as OpenVDB (density, temperature, fuel, flame, velocity) for Blender or any renderer. A source can ride on a moving box (`attach_to`, or `create_pyro(..., attach_to="wreck")`) to trail smoke; `set_coupling(source="gas", target="cloth", mode="field")` lets cloth blow in the gas and the domain's `wind`. Voxel size sets detail and cost: halve it and the work grows about eight times.

## Good practice

- Keep objects inside the tank and above its floor at frame 0; overlapping starts explode.
- Prefer `lagged` coupling. `strong` is reserved for heavy bodies in deep water and is not implemented yet.
- A box with a half size under about the particle spacing barely interacts with the fluid; make it larger or the spacing smaller.
- Use a fixed `seed` in settings and on Randomize nodes for repeatable shots, and `set_settings(params={"repeatable": True})` before recording a cache you need to match exactly later. Scenes run in fast mode by default, which is several times quicker on the GPU but not bit-identical run to run.
- When something looks wrong, read `describe_graph` warnings and `graph_status` before changing numbers.
