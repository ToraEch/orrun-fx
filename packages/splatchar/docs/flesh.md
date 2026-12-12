# Fat and skin (phase 3)

A layer of fat and skin that slides over the muscles and jiggles, written in Warp
(`src/splatchar/flesh/`). It runs on CUDA and on CPU, so CI tests it without a GPU.

## How it works

Every body point is a skin particle. Each frame the rig gives it an anchor (its
linear-blend-skinned position) and the bones and muscles give a distance field it
rides on. Its rest point is the anchor pushed along the field normal to its rest fat
depth, where skin glued to the muscle would sit. The rest point depends only on the
rig, so measuring depth, slide and compression from it (never from the field at the
particle) keeps skin in folds from chattering. Each substep (XPBD with small steps, one Jacobi pass per constraint, so
everything runs in parallel):

| Step | What it does | Setting |
| --- | --- | --- |
| Inertia | Particles keep their velocity: this is the jiggle | |
| Skin edges | Resist stretch firmly and compression hardly at all (skin wrinkles rather than buckles; phase 4 draws the wrinkles) | `skin_stretch_hz`, `skin_compress_hz`, `edge_iterations` |
| Fat depth | Spring along the normal to the rest point's depth, so a bulging muscle pushes skin out; thicker fat is softer | `normal_hz` at `ref_thickness` |
| Sliding | Loose tie to the rest point along the surface up to `slide_slack`, firm beyond | `slide_hz`, `slide_slack`, `slide_limit_hz` |
| Contact | Fat squashes at most `max_compression` of its depth | `max_compression`, `contact_hz` |
| Damping | Only relative to the anchor, so moving limbs drag nothing | `damping_ratio` |

Normals blend the field's rows over at least `normal_blend` (1 cm), so they turn smoothly
where muscles, tendons and bones meet; the distance itself is exactly the muscle field's.

Springs are natural frequencies in hertz, so they do not depend on mass, substeps
or frame rate. Defaults are in `FleshSettings` (`splatchar flesh-settings`).

The output is posed body points; `splats.pose(rest, simulated_points, splats)` puts the
surfels on them, so splats slide and jiggle with the skin. `slide_offsets()` gives how
far each point slid, for phase 4's wrinkle and stretch maps.

## The field

By default (`surface="body"`) the skin rides the outer surface of phase 2's field body,
`splatchar.body.BodyField`: bones, organs and muscles with each row grown by its fat and
blended with a wide `skin_k`, so fat fills the hollows between muscles and the skin is the
field's zero set. `surface="muscle"` rides bones and muscles only. Both come from
phase 2's `splatchar.muscles.MuscleField`. Its `PosedField.primitives()` gives
round-cone rows `a, b, ra, rb, k` folded in row order with a polynomial smooth minimum;
the Warp kernel evaluates exactly those rows (exact round-cone distance, analytic
gradient), and `flesh/field.py` is its numpy reference, tested against `PosedField.sdf`.
`BodyField` hands over its outer rows the same way, already grown by their fat.

**Row culling.** The full Z-Anatomy body has about 11,000 rows, and a smooth minimum over
all of them per particle per substep is far too slow. At build, and every `cull_refresh`
frames (8), each particle keeps only the rows whose distance is within `dmin + 3k +
cull_margin` (3 cm) of its nearest row, stored as a CSR list on the device. A row that far
out changes the smooth minimum by nothing (the polynomial smin is exact beyond `k`), so
results match the all-rows field to 5e-5 m. On the full body that is about 130 rows per
particle instead of 11,000. The margin covers how far a row can move in 8 frames of fast
motion; raise it or lower `cull_refresh` for very fast shots.

**Skinning on the device.** Anchors are skinned in a Warp kernel (joint weights are
normalised at build), so `set_pose` only uploads the joint matrices and the posed rows.
Building the sheet's rest depths and normals also runs in Warp.

## Posed skin for rendering and export

`splatchar.flesh.pose` hides the solver for callers that only want positions:

```python
from splatchar.flesh.pose import pose_skin, simulate_skin

skin = pose_skin(ch, {"lowerarm01.L": [90, 0, 0]})  # settled: slide and sag, no jiggle
view = make_view_fn(rest_points_of(ch), ch.sheet)(skin.points, skin.normals, ch.splats)

for frame in simulate_skin(ch, poses):  # one result per frame, jiggle included
    ...
```

Poses use the appearance commands' `{joint: [x, y, z] degrees}` form, or joint world
matrices. `pose_skin` eases in from rest over `ramp_s` (0.5 s) and holds until the fastest
particle is under `settle_speed` (1 mm/s). Results index `ch.sheet` when the character has a
skin sheet, otherwise `ch.body.points`.

## Gate

`splatchar run-flesh-gate` (also an MCP tool): the stub arm flexes the elbow 110
degrees and swings the shoulder 35 degrees in 0.35 s, then stops dead and holds.

| Check | Measure | Threshold | Stub arm, CPU |
| --- | --- | --- | --- |
| Slides, not stretches | Mean edge strain over the biceps, sim / glued skin | <= 0.6 | 0.14 |
| | Mean slide over the biceps | >= 1 mm | 4.2 mm |
| Jiggles | Largest overshoot of the biceps skin after the stop | >= 1 mm | 2.9 mm |
| Settles | Kinetic energy below 0.1 % of peak | <= 1 s | 0.29 s |
| No jitter | Largest back-and-forth motion per frame in the last 0.5 s | <= 0.01 mm (1/30 of a pixel in a 4K close-up at 1 m) | 0.0002 mm |
| Stable | No NaN; distance from anchor | <= 30 mm | 17 mm |

It also passes on denser copies of the arm: 7.5k points (strain ratio 0.36) and 30k
points (0.51; sliding spreads more slowly through a finer Jacobi mesh, which the GPU
sweep over `edge_iterations` looks at).

"Glued skin" is the no-slide baseline: each anchor pushed out along the field normal
to its rest fat depth.

`--settings '{"normal_hz": 5}'` overrides any setting; `--cache-path arm.usda` writes the
run as a USD point cache (stub body mesh with time-sampled points) for usdview, Blender
or another simulator.

## Known limits

- **Elbow crease.** At 110 degrees the inner elbow skin folds into itself; it is stable
  (`crease_jitter_mm` about 0.001 mm) but interpenetrates, which needs skin self-collision.
  Settling and jitter are gated outside 5 cm either side of the elbow, and the crease is reported.
- **Bowstringing biceps.** The stub biceps runs straight from origin to insertion, so at
  full flex it cuts through the inner elbow. Via points would fix it.
- **Several edge passes per substep** stiffen XPBD edges a little beyond their nominal
  hertz. Graph-coloured Gauss-Seidel would remove that; not needed yet.

## Orrun FX

`FleshSolver` has Orrun FX's solver-adapter shape (`name`, `substeps`, `build`,
`step(dt)`, `reset`, `stats`) and takes anchors and field rows through
`set_targets`, so an Orrun FX adapter can wrap it without changes here. It imports
nothing from Orrun FX. On CUDA one frame of substeps is captured as a graph and replayed.

## GPU tuning

The gpu-tests workflow runs `scripts/tune_flesh.py` on a RunPod RTX 4090: timing at
464, 7.5k and 30k points, and a sweep over `normal_hz`, `damping_ratio`, `slide_hz`,
substeps and edge passes. Results come out as check-run notices and a `flesh-tuning`
artifact.

## Meshless skin sheet

`FleshSolver.build(character, sheet=SkinSheet)` runs on phase 1's meshless sheet
(`splatchar.sheet`): its own particles, kNN neighbour edges, anchor skin weights, fat depth
and pinned flags; the character supplies only the skeleton and the field. `normals()` gives
each particle's blended normal for the surfels. `splatchar run-flesh-gate --sheet-spacing 0.01`
runs the gate on a sheet seeded over the stub arm (1.4k particles; passes).

## RTX 4090 numbers (RunPod, December 2026)

| Skin | Particles | Edge passes | ms per frame (16 substeps) | Gate |
| --- | --- | --- | --- | --- |
| Stub arm | 464 | 4 | 0.9 | passes |
| Dense arm | 7.5k | 7 | 1.2 | passes |
| Dense arm | 30k | 15 | 3.5 | passes with a 4 s hold (a 0.004 mm wobble outlasts 2 s) |

Edge passes default to `edge_iterations=0`, which picks 4 to 32 from the median edge length:
sliding has to cross more edges on denser skin.
