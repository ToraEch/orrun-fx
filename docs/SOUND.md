# Physical sound engine

Orrun FX turns its own simulations into sound: every rigid-body hit rings with the pitch, timbre, loudness and
timing that its shape, size, material and impact speed give it. Design and plan: the
[physical sound engine doc](https://claude.ai/artifact/8qxtN4HwM9yh4A5bav3ADc). Code: `src/orrunfx/audio/`.
All dependencies are free and open (Warp, NumPy, SciPy); the core does not import the Qt app, so a Blender
add-on can use it directly (phase 6).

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

## Next phases

4. Metal shells and polish
(nodes, OTIO handoff to DaVinci Resolve free, Steam Audio reverb). 5. Tuning by ear.
6. Blender bridge add-on.

## Tuning against real recordings

`orrunfx.audio.modal.objectfolder` streams the Stanford ObjectFolder Real impact archives (100 real
objects, struck at many points, 48 kHz microphone recordings), measures each recording's partials
(pitch, decay, level) and fits Rayleigh damping plus a loss factor per material. The
`sound-reference` workflow runs it on GitHub runners for PRs labelled `sound-reference` or by hand,
and prints per material the fitted `alpha`, `beta`, `eta` and `library_decay_ratio` (above 1 means
our library's sounds die away faster than the real objects). The recordings never leave the runner:
only the numbers do. The dataset's licence is not stated, so it is used for private tuning only.
