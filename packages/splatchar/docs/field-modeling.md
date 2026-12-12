# Field modeling (spike)

Status: 12 December 2026, spike. Code in `src/splatchar/model/`, commands `model_*` on the CLI and MCP server, experiments in `scripts/field_spike.py`. The research that led here is [research/field-modeling.md](research/field-modeling.md).

A field model is a **recipe**: named shapes and operations in a tree, saved as `.splatmodel.json` with an undoable edit history. The recipe is the source of truth. Meshes, surfels and pictures are all made from it at whatever resolution is asked for, and none of them can have flipped normals, holes or broken booleans, because the field is always one closed solid.

## What is in the recipe

| Layer | Node kinds | Notes |
| --- | --- | --- |
| Control cage | `cage` | A closed polygon cage box-modeled with polygon verbs (`extrude`, `inset`, `move`, `scale`, `mirror`, `crease`, `crease_faces`). Catmull-Clark subdivision with sharp creases gives the surface. Face winding is repaired first, so a flipped face cannot make a bad solid. Shading uses interpolated vertex normals, kept hard at creases |
| Primitives | `box`, `sphere`, `cylinder`, `torus`, `capsule`, `cone` | Exact distances, with optional edge rounding |
| Profiles | `profile` (extrude or revolve) | Any closed 2D polygon, concave included, with exact distance |
| Feature operations | `union`, `subtract`, `intersect` | Each seam can be `sharp`, `smooth`, `round` (fillet) or `chamfer`, with a radius |
| Modifiers | `groove`, `shell`, `offset`, `mirror`, `array`, `radial`, `displace` | Displacement patterns: `knurl`, `ripples`, `bumps` |

Every shape has an optional transform (`translate`, `rotate` in degrees XYZ, uniform `scale`). Units are metres.

**Click the result.** Evaluating the field also returns which shape owns each surface point, through every operation, mirror and array. `model_pick` turns a pixel of `model_render` into the cage, primitive or cutter behind it, which is what a Blender front end needs for direct editing.

## Commands

| Command | Does |
| --- | --- |
| `model_new`, `model_add`, `model_set`, `model_remove`, `model_set_root`, `model_undo`, `model_info` | Build and edit the recipe |
| `model_cage_new`, `model_cage_faces`, `model_cage_edit` | Box-model a cage: list faces with centres and normals, then apply polygon verbs |
| `model_render` | CPU sphere tracing of the exact field to PNG, optional per-shape tint and supersampling |
| `model_pick` | The shape under a pixel |
| `model_check` | One closed piece, plausible size, no walls thinner than a limit, shapes that ended up invisible |
| `model_export_mesh` | OBJ by dual contouring (`sharp=True`) or surface nets (`sharp=False`) |
| `model_to_splats` | 2D surfels on the exact surface, written as 3DGS PLY, with overhang and hole measures |

## How edges stay sharp

- **Mesh export.** Dual contouring with exact Hermite data: each grid edge crossing is found by bisection on the exact field and gets its gradient as normal. Each cell's vertex solves a small least-squares fit to the tangent planes (truncated SVD, biased to the mass point, clamped to the cell). Corners and edges land where the planes meet, at any angle to the grid.
- **Surfels.** Samples are projected onto the exact zero set and take the gradient as normal. Crease edges (dihedral angle over 30 degrees) get rows of thin surfels on both faces. Row *k* has across-edge sigma `spacing/40 * 2^k` and sits two sigma in from the edge. Every footprint is then shrunk, axis by axis, until its 2 sigma ellipse stays inside the solid, using the exact field. That one rule handles creases, corners and curved silhouettes. A final pass adds small surfels wherever coverage drops below 0.6.

## Results

Run with `python scripts/field_spike.py OUT_DIR` on a 4-core CPU. The object fills a 1080 pixel frame (a hero close-up). Mesh voxel is 1/200 of the object's size, and surfel spacing is 1/100.

| Shape | Mesh edge error p99, smooth / sharp (px) | Mesh surface error p99, sharp (px) | Surfel overhang p99, plain / crease (px) | Holes, crease | Surfels, plain / crease |
| --- | --- | --- | --- | --- | --- |
| rotated box | 3.21 / 0.15 | 0.00 (max 1.0, 0.00% over 1 px) | 14.5 / 0.27 | 0.00% | 21,022 / 46,697 |
| hex prism | 3.09 / 0.11 | 0.00 (max 1.2, 0.00% over 1 px) | 13.9 / 0.26 | 0.00% | 17,362 / 45,533 |
| box minus cylinder | no analytic edges | 0.04 (max 3.1, 0.05% over 1 px) | 14.4 / 0.26 | 0.00% | 24,168 / 58,566 |

![Plain versus crease-aware surfels](images/field-modeling/surfel_edges.png)

![Mesh export: surface nets versus dual contouring](images/field-modeling/mesh_edges.png)

Gate (experiment 2): sharp mesh edges within 1 px, surfel overhang under 1 px, holes under 0.5%. **Passed on all three shapes.**

**Experiment 1b, agent through MCP.** An AI agent (Claude) wrote call lists for five briefs, using `model_check` and `model_render` to see its work. The briefs were a panel with three chamfered cut-outs, a pipe with flanges and bolts, a sci-fi helmet from a cage, a pistol grip with a knurled panel, and a creature horn with a hard cap. `scripts/field_agent_tasks.json` holds the calls, including the agent's fixes. The script replays them through the real `splatchar-mcp` server over stdio.

| Task | MCP calls | Tool errors | Failed checks the agent fixed | Final check | Replay time (s) |
| --- | --- | --- | --- | --- | --- |
| panel | 9 | 0 | 0 | ok, 1 piece | 3.6 |
| pipe | 17 | 0 | 1 | ok, 1 piece | 26.8 |
| helmet | 16 | 0 | 0 | ok, 1 piece | 41.0 |
| pistol grip | 19 | 0 | 1 | ok, 1 piece | 21.8 |
| horn | 14 | 0 | 0 | ok, 1 piece | 6.2 |

Gate (agent half of experiment 1): all five done through MCP with no human edits and no invalid geometry. **Passed.**

![The five agent-built props, rendered from the exact field](images/field-modeling/agent_tasks.png)

`model_check` caught both mistakes. In the pipe, the bolts sat in mid-air, so the check reported 9 separate pieces. In the grip, a knurl that was too deep left walls under 0.5 mm. The agent fixed each with one or two `model_set` calls.

## Known limits

- Dual contouring puts one vertex per cell. Where a curved cut meets a flat face (the rim of a drilled hole), about 0.05% of vertices land 1 to 3 pixels off at the 1/200 voxel (up to 6 at 1/100). The fix is the iterative refinement of Carrera et al. 2026 or a vertex split per cell.
- Crease rows about double the surfel count on hard-surface props. That is cheap next to a body, but it should be reduced with fewer, longer rows on straight edges.
- Cage fields are exact distances to the subdivided cage, so cost grows with subdivision level. Rendering a level 3 helmet takes about 10 s on CPU. A baked sparse grid or a Warp kernel is the next speed step.
- Displacement (`knurl`) breaks the distance property a little. Sphere tracing slows down by 10%, and the thickness check reads the knurl's peaks as thin walls if it is very deep.
- No Blender front end yet. Tora skipped the hands-on comfort test (experiment 1a), so no human has modeled with this. Proposed front end if one is built: Blender's own mesh tools as the cage editor and Boolean modifiers as the operations, read into a recipe.
- Experiment 5 (live speed on a 4090) is not run yet. Experiment 3 was replaced by the mesh and UV checks below; Substance itself was not opened.

## Reality check (12 December 2026)

Tora asked for more testing and an honest view of reality against hype. Four kinds of test were run: a blind agent, a head-to-head with Blender 5.3 polygons, stress tests, and fixes for what they found. The setups are described with each table so they can be rerun.

### Blind agent test

A fresh agent got only the MCP tools and their descriptions (no examples, no recipes) and five props to build. It finished all five: desk lamp 8/10, wrench 8, game controller 8, gear 7.5, mug 9 (its own scores against the brief). It also found six real bugs, all fixed in PR 24: renders and picks went through round and chamfer blends; a bad `axis` value saved a broken file that undo could not repair; `model_info` had no node list; cage faces had no vertex indices; `describe` could not look up one command; radial bounds were loose. Its most important remark: `model_check` passed models whose render was broken. The cause (tunnelling) is fixed, but the check still does not compare against a render.

### Head-to-head with Blender polygons

The same panel in both: a 30 x 20 x 2 cm plate with a stadium slot, a 60 mm round hole and a hex hole, with 3 mm chamfers. Blender uses Boolean modifiers and a Bevel modifier.

| | Blender Manifold | Field, exported at 1.5 mm |
|---|---|---|
| Build time | 0.02 s | 1.0 s |
| Triangles | 1,180 | 121,560 (5,304 after Blender's planar dissolve, which took 30 s) |
| Non-manifold edges | 0 | 0 |
| Sliver triangles (under 5 degrees) | 84% (n-gon fans) | 0.07% (12% after dissolve) |
| Distance from the true surface | exact planes, faceted curves | p99 0.14 mm, max 0.23 mm |
| Automatic UVs (xatlas) | 35 charts, 0.03 s | 41 charts, 10 s (17 charts, 0.4 s without chamfers) |

Broken cutters, the problem Tora named:

| Cutter | Blender Manifold | Blender Exact | Blender Float | Field |
|---|---|---|---|---|
| Normals flipped | wrong result, no warning (volume off by 11%) | wrong result, no warning (hole not cut) | 242 non-manifold edges | correct (faces reoriented) |
| One face flipped | not tested | not tested | not tested | correct |
| Open (one face missing) | **empty mesh, no warning** | correct | 226 non-manifold edges | refused with a clear message |

Primitive cutters (box, cylinder, profile) can not be flipped or open at all. Only cages can, and they are repaired or refused.

### Stress tests

400 cylindrical cutters in a 30 x 30 cm plate, CPU only:

| | Blender Manifold | Blender Exact | Field before | Field now (cutter culling) |
|---|---|---|---|---|
| Re-evaluate after moving one cutter | 0.24 s | 4.8 s | 13.3 s (256 px preview) | 1.4 s |
| Final mesh | 0.26 s, 52k tris | 4.8 s | 91 s at 1.5 mm | 13 s, 377k tris |

Cutter culling (PR 24) bins points into a grid once and lets each cutter see only points inside its padded box. The surface is unchanged (the test compares it to brute force), and only deep-inside values are clamped.

Thin walls: a 1 mm shell exported at 1.5 mm breaks into 4,313 pieces; 0.5 mm into 5,992. Any feature under about 2 voxels is lost or shattered in every sampled output (mesh, surfels, preview). `model_check` now reports this as `under_resolved` and says what voxel to use. A 0.4 mm voxel over a 20 cm part needed more memory than the machine had; the contourer now refuses grids over 40 million cells with a clear message instead of crashing.

### Verdict: reality against hype

| Claim | Reality |
|---|---|
| "No more bad normals or broken booleans" | **True.** Every export was closed and manifold. Blender's fastest solver silently returned an empty mesh or a wrong cut for broken cutters; the field cannot. |
| "Sharp, clean edges in splats and meshes" | **True.** 0.1 to 0.15 px edge error, no overhang, no holes. |
| "An AI agent can model through MCP" | **True for simple and medium props** (10 of 10 built, scored 7.5 to 9). Not shown for complex assemblies, where published text-to-CAD agents still fail most of the time. |
| "Unlimited resolution" | **Half true.** The recipe is exact at any scale, but every output is sampled. Thin walls and fine details need a fine voxel, and the dense CPU grid tops out near 0.5 mm on a 20 cm part. A sparse, narrow-band contourer is needed. |
| "Fast enough to replace polygons" | **Not yet.** Even after culling, CPU is about 6 times slower than Blender Manifold for an edit and 50 times slower for a final mesh. Interactive speed needs the GPU (experiment 5, not run). |
| "Polygon-like control" | **Not yet.** Missing: bevel any edge, loop cut, edge slide, and a smooth union of flush faces leaves a ridge. No human has tried it. |
| "Clean meshes for Substance" | **True for painting, not for games or rigs.** The dense mesh gets automatic UVs in seconds and is fine to paint. Low-poly, animation-ready topology still needs retopology, which this does not solve. |

Bottom line: this is a real improvement for robust, AI-driven hard-surface props that end up as splats or painted high-poly meshes. It is not yet a replacement for polygon modeling by hand. The three gaps that decide that are GPU speed, edge-level tools (bevel, loop cut), and a sparse contourer for fine detail.
