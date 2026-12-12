# Physical sound engine

Orrun FX turns its own simulations into sound: every rigid-body hit rings with the pitch, timbre, loudness and
timing that its shape, size, material and impact speed give it. Design and plan: the
[physical sound engine doc](https://claude.ai/artifact/8qxtN4HwM9yh4A5bav3ADc). Code: `src/orrunfx/audio/`.
All dependencies are free and open (Warp, NumPy, SciPy); the core does not import the Qt app, so a Blender
add-on can drive it (phase 6, built).

## Phase 1: rigid impacts (built)

```
rigid solver --(contacts every substep, Warp kernel)--> ContactRecorder --> events.json / .csv / markers.csv
box size + acoustic material --> tet mesh --> FEM (Warp) --> modes (cached) --+
                                                                              +--> modal synthesis (Warp) --> 48 kHz stems
```

| Step | Module | What it does |
| --- | --- | --- |
| Materials | `audio/modal/materials.py` | Young's modulus, Poisson ratio, density and Rayleigh damping (alpha, beta). Seven from Zheng and James 2011, the rest from handbooks with estimated damping (marked `handbook`, to be tuned by ear). Names match the rigid material library. |
| Tet mesh | `audio/modal/tetmesh.py` | Boxes exactly; closed triangle meshes by voxels. Kuhn split, so the mesh is conforming. |
| FEM | `audio/modal/fem.py` | Quadratic 10-node tets (default) with consistent mass: element stiffness is a Warp kernel, assembly is SciPy. Linear tets are kept but lock badly on thin parts. |
| Modes | `audio/modal/model.py` | Shift-invert Lanczos for the lowest audible modes; rigid modes dropped; shapes mass-normalised; results cached on disk (`ORRUNFX_MODAL_CACHE`, default `~/.cache/orrunfx/modal`). |
| Events | `audio/events.py` | One record per touching contact per substep, written on the device (frame graphs keep working), drained per frame, grouped into `impact`, `slide` and `roll` events with both objects, both materials, position, normal, impulse, normal and slip speeds, duration. Shared with the foley tools. |
| Synthesis | `audio/modal/synth.py` | Each mode is an exact damped two-pole resonator, one Warp thread per mode; hits start at their sub-sample time. Hertz contact time low-passes soft hits. Radiation: monopole plus dipole far field, capped by the piston limit. |
| Output | `audio/modal/render.py`, `audio/wav.py` | One stem per box plus `mix.wav`. 32-bit float in pascals at 1 m, or 24/16-bit with one shared gain (loudest peak at -1 dBFS) recorded in `report.json`. Optional listener position for distance falloff and delay. |

### Checked against theory (tests in `tests/audio/`)

- Free steel bar: first bending mode 3.3% under Euler-Bernoulli (the shear and rotary inertia correction for a
  10:1 bar); a slender 30:1 bar is within 1.5%.
- Free steel plate, 4 mm: first mode within 0.6% of Leissa's plate value with one quadratic element through the
  thickness. Linear tets ring it 2x too high, which is why order 2 is the default.
- Frequencies scale exactly with 1/size and with the speed of sound sqrt(E/rho).
- A single mode matches the closed-form damped sine to 1e-5, with sub-sample onset; pitch and decay read back
  from the signal match the mode; hits add linearly.
- Recorded impacts: a dropped cube's hit lands at sqrt(2h/g) with speed g*t and impulse between m*v and 2*m*v; a
  sliding box gives one slide lasting v/(mu*g); a box dropped on a resting box reports the full impulse.
- End to end: the mix starts within 1.5 samples of the impact, its loudest pitch is one of the object's modes, and
  a listener 3.43 m away hears it 10 ms later at 1/3.43 the level.

### Using it

```
python -m orrunfx.audio.modal.gate --out sound_gate        # five materials dropped on concrete, 24-bit stems
```

MCP tools (group `sound`): `render_sound(seconds, out_dir, materials, listener, max_modes)`,
`object_modes(name, material)`, `list_sound_materials()`. In Python:
`orrunfx.audio.modal.render.simulate_and_render(scene, seconds, out_dir, materials)`.

## Phase 2: clicks, floor, friction, tuning tools (built)

First listen to phase 1: "tinny", "like a xylophone", every material "like little pieces of metal". A struck free
bar *is* a xylophone bar; what a real drop adds was missing. Phase 2 adds it:

| Part | Module | What it does |
| --- | --- | --- |
| Loss factor | `materials.py` | `eta`, internal friction that is the same at every pitch: `xi = alpha/(2w) + beta*w/2 + eta/2`. Wood, plastic and concrete knock; metal and glass ring. Handbook orders of magnitude until fitted to recordings. |
| Contact damping | `synth.contact_decay` | An object rings freely in flight and loses energy at `contact_damping` (80 1/s) while it touches anything, from the per-object contact intervals in the event list. A bar that comes to rest goes quiet. |
| Click | `synth.click` | Acceleration noise (Chadwick, Zheng and James 2012): the pulse radiated by the whole body being knocked, as a compact sphere, with a Hann force pulse over the Hertz contact time. Scaled by `x^2/(1+x^2)`, `x = lowest mode x contact time`, so stiff chunky bodies click and bendy ones do not count the energy twice. |
| Floor | `render.floor_model` | A 2 m patch of floor (concrete slab 0.25 m, wood boards 22 mm, ...) with its own modes, damped at `floor_damping`, hit at the contact point. Its own stem, named `ground` or `tank`. |
| Friction | `synth.friction_force`, `Drive` | Slides and rolls carry a track of (time, speed, normal force). The contact reads a fractal surface profile at the distance travelled, so pitch rises with speed; the force drives the modes through the same resonators (exact impulse-invariant input). Rolling uses a patch-smoothed profile and a lower roughness. |
| Room | `room.py` | `room="booth" / "room" / "workshop" / "hangar"` writes `mix_room.wav`: the dry mix through a synthetic impulse response. A preview only; real set acoustics come from `audio/acoustics` (Steam Audio). |
| Measuring | `reference.py` | `partials` reads pitches and decay rates out of a recording; `fit_damping` turns them into a material's (alpha, beta, eta) by non-negative least squares; `describe` gives brightness and length. Tested by recovering known tones and by measuring our own render of a wooden bar and getting wood's damping back. |
| Gate | `gate.py` | Eight clips, one object each, laid end to end in `sequence.wav` with `sequence.csv`: steel bar, aluminium sheet, wood plank, glass pane, ceramic tile, plastic crate, a wood block on a wood floor, a steel plate dragged across concrete. |

Checked: contact damping removes exactly `rate x time` of level and nothing in flight; one sample of force equals
an impulse; a steady force at resonance reaches `1/(2 xi w^2)`; the click integrates to zero and scales with the
impulse; a dragged plate's normal force is its weight and it sounds only while it slides; wood rings less than a
third as long as steel.

### Limits

- Only rigid boxes ring (arbitrary meshes are meshed by `tetmesh.voxelize` but not wired to the solver yet).
- Levels of click, floor and ring against each other come from first-principles estimates, not measurements;
  the reference-recording fit and the final ear-tuning phase set them.
- A body touching two things in one substep splits its momentum change by contact normal.
- Radiation is a far-field estimate, not precomputed acoustic transfer (KleinPAT is patented: do not copy it).
- No fracture bursts yet: Orrun FX has no fracture solver to drive them. They land with destruction.
- Mode cache is `.npz` files by content hash; moving it into USD comes with the Blender bridge.

## Liquids (phase 3)

Water sounds come from bubbles. Each frame, `bubbles.BubbleRecorder` scores every SPH particle near
the free surface for trapped air (a GPU kernel on the fluid's hash grid: how much neighbours move
towards each other, how fast, and how close to the surface). Particles past the thresholds spawn
bubbles whose radii follow the Deane-Stokes split (r^-1.5 below 1 mm, r^-10/3 above). An object that
plunges through the surface also opens an entry cavity whose pinch-off makes one large bubble.

Each bubble rings at its Minnaert frequency (with surface tension), decays with the van den Doel
damping law, and its pitch rises slightly as it nears the surface. All bubbles are rendered on the
GPU, one thread per bubble, into a `water` stem, scaled by the water-to-air transfer
(`SoundSettings.water_to_air`, 0.03). `bubbles.json` lists every bubble for foley.

## Sheet metal (phase 4)

Thin metal is meshed as a surface, not a solid. `shell.py` solves its modes with flat shell
triangles (Discrete Kirchhoff bending plus constant-strain stretching, six unknowns per vertex), so a
4 mm hull plate metres across costs a few thousand unknowns. Checked against theory: simply
supported, clamped and free plates within 1 % of the exact and Leissa values, a thin ring within
1 %, and the solid solver on a 6 mm plate within 1.5 %.

- **Supports.** `edges="clamped"` (welded in a frame), `"pinned"` or `"free"`; extra pinned or
  clamped vertices model stiffeners. Curved panels (`radius`) ring higher, as they should.
- **Many modes.** A big thin panel has thousands of audible modes. With `spread=True` the lowest
  half of the mode budget is exact and the rest are sampled in bands up to the mesh's limit, each
  standing for its neighbours with the energy they would carry.
- **Radiation.** The surface is cut into patches that pump air; patches moving in opposite
  directions less than a wavelength apart cancel, so panels radiate poorly below coincidence. A
  loose sheet also radiates from its back and is quieter still at low pitch.
- **Blows.** A sheet gives way under a striker and stops it in about `mass / (8 sqrt(D rho t))`
  seconds: heavy things thump, light things ping, and the panel never takes in more energy than the
  striker had.

`crumple.py` makes the sound of metal being crushed from any mesh animation. Each interior edge is
a plastic hinge (moment `yield stress * t^2 / 4` per metre). The work done folding it past its
elastic range is split into snaps whose energies follow a power law, as measured for crumpling
sheets. Each snap rings the sheet's modes with exactly its energy and is also heard directly as a
click, a copy of the push itself (the radiation of a point-driven plate), whose length is the time
a bending wave takes to cross the patch that snapped. The sheet rings less the further it folds.

`metal.py` is the front door: `Panel`, `Strike`, `strike_panel`, `crumple_sheet`, and the metal
listening gate (`python -m orrunfx.audio.modal.metal --out DIR`). Agents use `panel_modes`,
`strike_panel` and `crumple_sound`.

Limits and guesses, to settle in the tuning phase:

- The share of folding work that becomes sound (1 %) and the snap energy spread are guesses.
- Crumple modes are those of the flat sheet; a crushed sheet's real modes shift as it folds.
- Hull panels are not yet struck by scene objects: a panel is rendered on its own from a list of
  strikes. Wiring panels and crumple into scenes comes with the sound nodes and the Blender bridge.
- A panel in a wall is treated as radiating into open air, about 3 dB quieter than a true baffle.

## Sound materials and real set acoustics

Every rigid box has a `sound_material` (a drop-down in its properties, `auto` = the material nearest
its density). The **Sound Material** node sets it for everything on its wire, so a whole array of
crates can be wood in one step. `render_sound`'s `materials` argument still wins when given.

Wherever a room is asked for (`render_sound`, `strike_panel`, `crumple_sound`, the gates), the path
of an impulse-response WAV baked with `acoustics_bake` (Steam Audio, from the Blender set) can be
given instead of a preset name. The mix is then placed in the real set, in stereo, binaural or
ambisonics if the impulse response is. It must be baked at 48 kHz.

## Blender bridge (phase 6)

The same engine makes sound for Blender rigid-body simulations.

- **Add-on:** `src/orrunfx/audio/modal/blender/orrunfx_sound.py` (bpy and NumPy only, Blender 4.2 or
  later). Install it from Edit > Preferences > Add-ons > Install from Disk, and set **Orrun FX
  Python** in its preferences to the Python that has Orrun FX (or set `ORRUNFX_PYTHON`).
- **Sound materials:** Object properties in the sidebar's **Orrun Sound** tab, or the sim-ready tags
  `orrun:sound_material` / `orrun:preset`. Sheet-metal parts are **Sheet** (or `orrun:form = shell`)
  with a thickness, taken from a Solidify modifier when not set. Untagged objects are steel when they
  move and concrete when they don't.
- **Bake Sound** steps the simulation over the scene's frame range and writes `sound_bake.npz` (each
  object's triangulated, scaled mesh, its rigid motion per frame, mass, material, fps and gravity).
  It then runs `python -m orrunfx.audio.modal.bridge` on it, which finds impacts, slides and rolls
  from the motion (a single bounce between two frames is rebuilt exactly from the free-flight arcs),
  computes modes (solids are voxelised into at most 512 quadratic-tet cells, sheets use the shell
  solver) and writes stems, a mix, events and `report.json` like `render_sound`.
- **Placing:** one speaker per sounding object, parented to it, its sound strip starting on the first
  baked frame (collection "Orrun Sound"), or the mix in the Video Sequencer. **Clear Sound** removes
  them. The film sound assembly reads the same `report.json`.

The engine side runs without Blender too: `python -m orrunfx.audio.modal.bridge BAKE --out DIR
[--room workshop|IR.wav] [--max-modes N] [--device cuda]`.

**Liquids.** A Mantaflow liquid domain keeps its FLIP particles in a particle system of type FLIP;
the add-on bakes those (or any particle system on an object tagged `orrun:liquid`) frame by frame.
The engine scores them for trapped air exactly like Orrun FX's own fluids (phase 3) and gives the
liquid its own stem, named after the domain. The bubble rate is set per unit of water surface, so
coarse and fine liquids make a similar amount of sound (within 2x in the tests; finer liquids
resolve more folding). Rigid bodies plunging in make a plop (a cavity bubble a third of their size
plus small ones by energy) and a `splash` event. The particle spacing is measured (median nearest
neighbour) unless the liquid object sets `orrun:particle_spacing`.

## Next phases

The OTIO handoff to DaVinci Resolve belongs to the film sound assembly (it reads each `report.json`).
Still to come: 5. tuning by ear, last.

### Ear tuning (phase 5): the blind listening pack

Some numbers are guesses no paper or recording settles. `python -m orrunfx.audio.modal.listening pack OUT`
renders each one as the same scene with a low, the current and a high value, saved as `OUT/<guess>/A.wav`,
`B.wav`, `C.wav` in shuffled order (the answer is in `OUT/key.json`; all clips of one guess share one gain).
Listen, pick the letter that sounds most real, then
`python -m orrunfx.audio.modal.listening answer OUT crumple_loudness=B bubble_rate=none ...` prints the
values to put in the code. The guesses: crumple loudness (`CrumpleSettings.acoustic_fraction`), snap
energy range and exponent, two-sided radiation of loose sheets, bubble rate and bubble chirp.
Absolute levels (hull strike, rolling ball, `water_to_air`) need a real sound at a known distance beside
them and are listed in the pack's README.

## Tuning against real recordings

`orrunfx.audio.modal.objectfolder` streams the Stanford ObjectFolder Real impact archives (100 real
objects, struck at many points, 48 kHz microphone recordings), measures each recording's partials
(pitch, decay, level) and fits Rayleigh damping plus a loss factor per material. The
`sound-reference` workflow runs it on Tora's PC runner (`pc-ci`) by hand or for PRs labelled
`sound-reference`. Each archive (about 36 GB per ten objects; there is no audio-only download) is
downloaded once into a dataset folder on the PC's local disk (`--keep`, default
`C:\Datasets\ObjectFolderReal`, resumable) and read from there on later runs, so the data is paid for
once and kept for other uses. Every struck point is measured. The workflow prints per material the
fitted `alpha`, `beta`, `eta` and `library_decay_ratio` (above 1 means our library's sounds die away
faster than the real objects) and the measured rows. The dataset's licence is not stated, so it is
used for private tuning only: the recordings are never committed or redistributed.

`orrunfx.audio.modal.realimpact` does the same with RealImpact (Stanford, CVPR 2023: 50 objects, 5
struck points, 600 microphone positions each). Its recordings come one zip per object and are already
divided by the measured hammer force, so it is the default source: the workflow (`source: realimpact`)
checks every object's size first (HEAD requests), downloads the smallest `per_material` objects of each
material within `max_gb` into `C:\Datasets\RealImpact`, keeps them, and fits from the nearest
microphones. Materials come from the object names (its numbers are not ObjectFolder Real's); objects
whose names don't say are left out. Same private-use rule.
