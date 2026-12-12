# Gate shots

Each roadmap phase ends with a gate shot ([ROADMAP.md](ROADMAP.md)). A gate runs the solvers together, prints
its checks and exits non-zero if any fails; every gate then stays as a coupling regression test.

| Gate | Command | Test |
| --- | --- | --- |
| Phase 1: boxes in a fluid tank | `python -m orrunfx.gate` | `tests/coupling/test_fluid_tank_gate.py` |
| Phase 2 cloth: tunic and buckles | `python -m orrunfx.cloth.gate --backend zozo` | `tests/coupling/test_cloth_gate.py` |
| Phase 2: cryo pod crash | `python -m orrunfx.gates.pod_crash --out shot/` | `tests/coupling/test_pod_crash_gate.py` |

## Phase 2: cryo pod crash

The pod flies in, hits the ground, skids into a rock and its hull breaks apart while a pilot in a suit, strapped
to the pod's bed, is thrown around inside. Source: `src/orrunfx/gates/pod_crash.py`.

It runs in two passes, because the ZOZO cloth solver takes keyframed colliders only:

1. **Hull and cryo liquid:** Newton rigid bodies and SPH, coupled two-way through the coupler. The pod is a bed
   with two-piece side walls, nose and tail caps and a two-piece glass canopy resting on it. Nothing joins
   the pieces: in free fall nothing pushes them apart, and the impact throws them off. Each canopy pane is a
   glass `Breakable` (destruction): pre-fractured into about 16 shards glued together (annealed strength,
   x0.1), which fly as a pane and shatter where the crash loads the glue. The pod is full of cryo
   liquid (which starts moving with the pod: `FluidBlock.velocity`). The hull breaks apart but does not
   crumple.
2. **Pilot, suit and straps (ZOZO):** the pilot is the InsideOut base body (`gates/data/pilot_body.npz`, the
   Anny/MakeHuman collision proxy, Apache-2.0 and CC0), carried by a USD shot whose root transform rides the
   bed. The suit is drafted and sewn by the outfit tools (shirt with stand collar, trousers, belt with a brass
   buckle and a pouch). Two leather restraint straps arch over the pilot, riveted to the bed. Every hull piece
   from pass 1 becomes a keyframed collider; the glass shards together are one moving mesh collider (a USD
   mesh whose points follow every shard's collision hull), so the cloth meets their real broken shapes. In pass 1 the pilot is a box welded to the bed (`RigidBox.weld`), so
   debris and liquid stop at the pilot instead of passing through where the body will be. Before the shot the pass runs a set-up that is not rendered:
   sewing on the standing body, laying the body down and sliding it in under the straps through the open
   tail, closing the hull, and speeding the pod up smoothly to its flight speed.

**Checks:** pass 1 stays finite; the hull holds together in flight (< 1 cm) and breaks apart on impact (5 of 8
pieces off by > 30 cm, a pane counting as off when most of its shards are; pieces against the pilot stay there); the glass canopy shatters (> 30 % of its glue breaks); the liquid spills (> 40 % outside the walls) and never enters a solid; the pod reaches
the rock and the rock stays put. Pass 2 stays finite; the suit is sewn shut once dressed (95 % of seam points within 1 cm; one trouser crotch point stays 1-2 cm open on this body, a fit issue for the outfit tools) and its seams hold through the crash (95 % of seam points within 1 cm); the
restraints stretch < 10 % and their rivets hold (< 5 mm); no cloth enters the hull or the bed (5 mm); the bed
carries the suit every frame (< 1.5 cm); hull debris passes the cloth (< 5 cm; where pieces fly is chaotic); the suit stays on the pilot.

**Output:** `shot/manifest.json`, one `shot/frames/fNNNN.npz` per 24 fps frame (hull transforms, liquid points,
body and cloth points), `shot/report.json`. Render it in Blender:

    blender -b --factory-startup --python src/orrunfx/gates/pod_crash_render.py -- --shot shot/ --movie

**On the 4090:** the `pod-crash-gate` workflow simulates on CUDA, renders in Cycles and uploads the frames,
`shot.mp4` and the report (on the PC it copies the frames to `C:\orrun_data\renders\pod_crash_gate`, and only the movie and previews to `NewBeginnings\orrun_renders\pod_crash_gate`, since big data stays out of OneDrive).
It prints a contact sheet and key frames into its log as base64 (`python -m orrunfx.gates.contact_sheet`).

**Not covered yet:** the suit cannot push debris back (one-way, baked); the pilot is rigid on the bed (no
ragdoll) and the liquid sees only a box for the pilot; only the glass is pre-fractured (the
aluminium pieces are boxes, and the pod never crumples); no fire or smoke. Those land with two-way ZOZO colliders
and the phase 3 pyro solver.
