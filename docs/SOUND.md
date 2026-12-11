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

### Limits of phase 1

- Only rigid boxes ring; the ground and tank walls are silent (they are the "infinitely heavy" side).
- Slides and rolls are recorded as events but make no sound yet (phase 2: friction and rolling excitation).
- A body touching two things in one substep splits its momentum change by contact normal; good for hits from
  one side, approximate when a box is pinched.
- Radiation is a far-field estimate, not precomputed acoustic transfer; level is right to within a few dB, not
  per direction. A patent-free acoustic transfer method is a later phase (KleinPAT is patented: do not copy it).
- Small chunky objects ring very high: a 6 cm glass cube's first mode is above hearing. That is physics.
- Mode cache is `.npz` files by content hash; moving it into USD next to the asset comes with the Blender bridge.

## Next phases

2. Slide, roll and fracture excitation; debris clicks. 3. Liquids (bubbles). 4. Metal shells and polish
(nodes, OTIO handoff to DaVinci Resolve free, Steam Audio reverb). 5. Tuning against recordings.
6. Blender bridge add-on.
