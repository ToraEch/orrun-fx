# Field modeling with splats: can it replace polygon modeling?

Research note, 12 December 2026. Research only, nothing built. Living copy: [Claude Doc](https://claude.ai/artifact/WjaL2g5MUEoRF3QS15sBaa). Asked by Tora: can field (SDF) modeling with relightable splats on top replace polygon modeling, hard surface included?

## Verdict

Worth building as a **hybrid**: polygon-style controls on top, exact fields underneath, splats for display and material, and a clean mesh exported on demand. Not worth building as a pure field modeler that asks polygon modelers to give up their habits. That has been tried at least six times since 2015 (Dreams, Medium, Clayxels, Claybook, Womp, Unbound). Each found a niche in sculpting, concept work, stylised games or 3D printing, and none replaced polygons for hard-surface or film assets.

What fields really fix is the failure class Tora named. A field has no face orientation, so normals cannot flip. It is always closed, so there are no holes or non-manifold edges. A boolean is a `min` or `max`, so it never fails and leaves no slivers, and the seam can take a fillet or chamfer for free. What fields do not fix: razor-sharp edges (they soften when meshed or splatted unless handled specially), thin and open surfaces (cloth, leaves, paper), exact vertex-level and numeric control, and memory for fine sculpted detail. "Unlimited resolution" is true only for the analytic parts.

The gap is real. Every major DCC and renderer added splats in 2026 (OpenUSD 26.03, RenderMan 28, Arnold 7.5.2, 3ds Max 2027.2, Blender 5.3, Houdini 22), but only as a render or capture type. Nobody ships fields as the modeling truth with relightable splats as the skin. Dreams was the closest, and it was a closed console game with no export.

**Recommendation:** a two to three week spike inside splatchar, with five gates (last section). Most important is a comfort test: Tora does five standard tasks in the hybrid and in plain Blender, and an AI agent does them through MCP. Build further only if Tora is no more than 1.5 times slower and prefers the hybrid on most tasks, and the agent finishes all five. The users most likely to adopt it are our own character pipeline, creature and organic-hard-surface artists, concept and kitbash work, and AI agents, because a field recipe is short text an agent can write and check. Game-ready assets, CAD precision work and thin-surface objects should stay polygons.

## What fields fix, and what they don't

A field (signed distance field, SDF) stores, for any point in space, the distance to the surface: negative inside, positive outside. The surface is where the value is zero. A model is a recipe of shapes and operations (box, sweep, sculpt layer, union, subtract, fillet), evaluated exactly or baked into a sparse voxel grid. In this project the anatomy is already a field, and the splats already ride its outer surface.

| Polygon problem | Field answer | Still a problem? |
| --- | --- | --- |
| Flipped or inconsistent normals | The normal is the field's gradient, so it always points outward | Fixed |
| Holes, non-manifold edges, self-intersections | A field is always one closed, watertight solid | Fixed |
| Boolean cutters leave slivers, n-gons, shading artefacts | Union, subtract and intersect are `min` and `max`, and never fail | Fixed |
| Bevelling along a boolean seam | Fillet, chamfer or groove at the seam is a parameter of the operation (Houdini 22, Substance 3D Modeler 1.15) | Fixed, and better than polygons |
| Resolution fixed by vertex count | Analytic parts have no resolution; display density is chosen per shot | Partly: sculpted detail still costs memory |
| Retopology and UVs before texturing | Splats carry material with no UVs | Only until you export a mesh |
| Crisp hard edges | Smooth blends are easy; razor edges round off in meshing and splatting | Needs work (Gotchas) |
| Thin or open surfaces | Fields need an inside and an outside | Worse than polygons |
| Exact vertex, edge and dimension control | No vertices exist | Worse unless the UI adds it (next section) |

Polygons have also improved where it hurts most. Blender 4.5's Manifold boolean solver is as fast as or faster than the old float solver and succeeds where it failed, provided the input is manifold. So "booleans break" is a weaker argument in 2026 than in 2020. "Bad input breaks booleans" still holds.

## Polygon-style control on top of fields

Polygon modelers stay with polygons because the controls are predictable. Click a face, extrude 20 mm, add an edge loop, bevel two segments, type a number, snap to a vertex, mirror. The result is the same every time and undo always works. Field tools so far offered either primitives with sliders (Modeler, Womp, Dreams) or clay brushes, and neither feels like box modeling. The answer is to keep the polygon verbs and change what they act on.

**Five layers, from coarse control to fine detail:**

1. **Control cage.** The artist box-models a low-poly cage with the usual verbs: extrude, inset, loop cut, bevel, crease weights, mirror and snapping. The cage never renders. Its subdivision limit surface becomes a field. Inside and outside come from the generalised winding number, so a cage with flipped faces, holes or overlaps still gives a clean solid. Bad normals stop mattering instead of needing a fix.
2. **Feature operations.** Booleans, cutters, shells, offsets and patterns are field operations with a fillet, chamfer or groove on every seam. A cutter is any cage or primitive, and it never leaves bad geometry behind. This is where hard-surface work gains most over polygons.
3. **Profiles and sweeps.** 2D sketches extruded, revolved, lofted or swept along curves, with numeric dimensions. This covers the precise, CAD-like parts that Plasticity users like, without a NURBS kernel.
4. **Sculpt layers.** Sparse displacement or additive field layers with masks and opacity, stacked like Substance layers: dents, wear, cast-metal texture, creature skin over armour. Detail lives only where it is painted, at any density.
5. **Material and splats.** Surfels are seeded on the final surface at the density the shot needs. Material is painted with the Splat Painter, with no UVs.

**Click the result, not the recipe.** Every surface point records which cage face, primitive or operation produced it. Houdini 22's `implicitsurface` already returns a shape ID with the distance. Clicking a spot on the finished, splatted object selects the cage face or cutter behind it and shows the polygon gizmo there. The artist works on what they see, like direct modeling, and the field stays exact underneath. This is the piece that makes fields feel like polygons, and no shipping tool found does it.

**Stability rules.** The recipe is an ordered list of operations (Dreams called it an edit list), so a rebuild is deterministic and undo is exact. Each edit re-evaluates only the region it touches. Numeric fields, units, grid snapping, symmetry and vertex snapping to cage points are standard. A "freeze" bakes any branch of the recipe to a sparse grid when it gets slow.

**What this gives the artist.** The comfort of box modeling and the cutters of hard-surface work. Booleans never produce bad normals. Bevels follow every seam. Detail can be added at any resolution. Paint goes straight on with no UVs. A clean mesh at any density is one export away when Substance Painter or a game engine needs it.

**Honest limits.** The cage is only as precise as subdivision allows. For exact CAD dimensions, profiles do the work. Editing a single vertex of the result is not possible, only vertices of the cage. Thin sheets need an explicit thickness.

## Gotchas

Most of these have known fixes. Three have none yet: thin open surfaces, true vertex-level edits, and memory for very fine sculpting.

| Gotcha | What goes wrong | Fix or mitigation |
| --- | --- | --- |
| Sharp edges | Marching cubes and Gaussian splats both round off a 90 degree edge. Smooth blends are easy, razor edges are not | Mesh export: dual contouring on SDF samples recovers sharp features, including ones not aligned to the grid ([Carrera et al. 2026](https://arxiv.org/html/2604.00157v1): edge error 0.038 against 0.107 for the next method at 50³). Display: crease-aware surfel seeding and clip lines (hard-surface note). Ray-marching the exact field shows true edges in the viewport |
| Exact versus baked | An analytic recipe is exact but costs O(number of operations) per lookup and slows down past a few thousand operations. A baked sparse grid is fast but resolution-bound, and loses corners smaller than a voxel | Hybrid: exact evaluation near the edit, cached bricks elsewhere, and per-branch freeze. Dreams and Modeler both bake |
| Distances after booleans | After `min`/`max`, interior distances are only a lower bound (Houdini 22 docs). Offsets, shells and thickness checks drift | Re-distance (fast sweeping or a jump flood) before any offset, shell or collision use |
| Thin and open surfaces | Cloth, leaves, paper, decals and single-sided cards have no inside. TRELLIS.2 left SDF and FlexiCubes for exactly this reason | Give them a modelled thickness, use an unsigned field, or keep them as mesh parts |
| Vertex-level control | No vertices. You cannot nudge one point of the result | The cage and "click the result" provenance (previous section). Accept that final-vertex tweaking is gone |
| Memory for fine detail | Analytic parts cost nothing. Sculpted detail costs voxels. Estimate for a 3 m² prop with a 6-voxel narrow band in half floats: 0.5 mm voxels need about 72 million voxels (about 150 MB); 0.1 mm needs about 1.8 billion (about 3.6 GB) | Detail only where painted (sparse), displacement layers in surface space instead of volume, out-of-core bricks (NanoVDB) |
| Animation and deformation | Bending a field means mapping every lookup back to rest space, which is costly and breaks distances. Parts that come close can merge by accident | Hard-surface parts are mostly rigid, so each part keeps its own field and transform. Characters already use per-bone fields plus the skin sheet. Keep parts in separate groups so they never blend unless asked |
| UV quality on export | An isosurface mesh is dense and irregular. Auto-UV on it gives many islands and seams, and Modeler's sci-fi helmet came out as 11 UDIM texture sets | Remesh to quads first (AutoRemesher, now MIT; Quadify), then unwrap (xatlas), or skip UVs by baking the splat material straight onto the export mesh |
| No standard recipe format | nTop's `.implicit` is proprietary. Houdini stores implicits as point attributes. USD has no SDF-recipe schema | Keep our own recipe JSON as the source, and always ship baked results in standard forms: USD mesh or subdiv, OpenVDB level set, ParticleField splats |
| Collision and physics | Engines want convex hulls or meshes | Fields are excellent colliders (one lookup), and the skin sheet already uses them. For engines, export hulls |

A judgement call: the hardest gotcha is not technical. It is that artists must trust the tool on day one. Polygon tools earned that over 30 years, and a hybrid that sometimes rounds an edge or merges two parts will be dropped fast. The gates in the last section test for that.

## Film and VFX standards it must meet

A studio will not take the recipe. It takes standard files that its farm can render without our software installed. So the field is the authoring truth, and every delivery is a bake into a standard format. In 2026 every format needed exists, including one for splats.

| Standard | What the studio expects | How a field-plus-splat asset meets it | Status |
| --- | --- | --- | --- |
| OpenUSD | Assets and shots as USD layers and variants | Mesh or subdiv prims for geometry, `ParticleField3DGaussianSplat` (added in [OpenUSD 26.03](https://digitalproduction.com/2026/03/26/openusd-v26-03-gets-the-splats/)) for splats, Volume prims for VDB. Our format already uses this | Ready |
| OpenVDB / NanoVDB | Level sets for volumes, collisions and effects | Bake the field to a narrow-band level set at a chosen voxel size | Ready (Blender 5.0 and Houdini read and write it) |
| Splat renderers | The farm's renderer must draw splats | [RenderMan 28](https://radiancefields.com/renderman-28-renders-gaussian-splats-natively) (December 2026, via the USD schema), [Arnold 7.5.2](https://www.cgchannel.com/2026/06/autodesk-releases-arnold-7-5-2-with-support-for-gaussian-splatting/) (relighting shader, preliminary USD support), Karma in Houdini 22. Our 2D surfels with a per-splat PBR material are not in any of them yet | Gap: our relightable material needs a mesh fallback or a renderer plug-in |
| MaterialX and OpenPBR | Look development in a renderer-neutral material graph | Map per-splat channels (albedo, roughness, specular colour, normal) to OpenPBR parameters on export. Adobe is moving Substance to "OpenPBR everywhere" ([July 2026](https://blog.adobe.com/en/publish/2026/07/21/adobe-substance-3d-unveils-new-innovations-deliver-faster-workflows-openpbr-everywhere-digital-twins-scale)) | Small work item |
| ACES and OCIO | Linear ACEScg working space, OCIO colour management | Splat albedo is already stored as linear ACEScg | Ready |
| UDIM textures | Hero meshes textured across UDIM tiles in Mari or Substance | Export mesh, auto-UV to UDIMs, bake the splat material into the tiles | Needs the export pipeline (experiment 3) |
| Alembic or USD caches | Baked animation for lighting and effects | Rigid parts: animated transforms. Deforming characters: cache the skin mesh or the posed splats | Ready for rigid, open for splats |
| LOD | Several detail levels per asset | Re-seed splats and re-mesh at any density from the same field, which is a real advantage | Better than polygons |
| Farm rules | Deterministic CPU renders with no licence calls and no GPU requirement | Bake everything before it reaches the farm. The farm never evaluates the recipe | Ready if we always bake |

The one gap that matters for film is the splat material. Today's renderers relight captured splats approximately, while our relightable surfel material lives only in our own gsplat path. Until that changes, film delivery for a field-modeled prop means a mesh with UDIM textures, and splats stay for our own renders, previews and real-time.

## Cutting edge: tools and papers, 2024 to 2026

The tools converge on one pattern: build with fields, then hand a mesh to the rest of the pipeline. The research has now solved most of the sharp-edge problem on the meshing side.

**Tools**

| Tool | Representation | What is new | Lesson for us |
| --- | --- | --- | --- |
| [Houdini 22 implicit surfaces](https://www.sidefx.com/docs/houdini/model/implicitsurfacesworkflow.html) | Analytic SDF recipe stored as points, evaluated on CPU or GPU | Box, sphere, torus, tube, plane; union, subtract, intersect, shell, offset; smooth, round or chamfer fillets; shape ID returned with the distance | Same design as ours. SideFX aims it at sim colliders and sources, not hero modeling ([technical page](https://www.sidefx.com/docs/houdini/model/implicitsurfacestechnical.html)) |
| [Blender 5.0 volume grids](https://code.blender.org/2025/10/volu) | OpenVDB grids in Geometry Nodes | SDF grid booleans with smooth transitions, SDF filters, field-to-grid | A free host can already do baked-field booleans. Our add-on can lean on it |
| [Substance 3D Modeler 1.15](https://helpx.adobe.com/substance-3d-modeler/release-notes/v1-15-release-notes.html) | Baked voxel clay plus parametric primitives | Inset, extrude, groove, tongue, repel and avoid combine modes; chamfered blends; edge-detecting up-res | Hard surface came late, as primitives plus blends. Exports a mesh to Painter |
| [nTop 5](https://develop3d.com/3d-printing/ntop-5-adds-interoperability-for-major-systems/) | Implicit engineering kernel | Partners simulate on the implicit model with no meshing (Intact, Cloudfluid) | Fields win where the downstream tools accept fields |
| [3DCoat 2026.11](https://digitalproduction.com/2026/07/28/3dcoat-2026-11-lets-the-nodes-loose/) | Voxel sculpting plus retopo | Lofted surfaces from curves for armour panels and vehicle forms; retopo meshes as sculpt guides | The voxel-sculpt plus retopo pipeline is the nearest working production analogue |
| [Womp](https://www.womp.com/blogs/a-new-liquid-3d-future-my-perspective-on-the-future-of-3d-design) | SDF ("Liquid 3D") in the browser since 2021 | 2025: Spark AI and chat bar ([changelog](https://www.womp.com/changelog)) | Easy for beginners. Sells to hobby and print users, not studios |
| Plasticity 2026 | NURBS / B-rep | Artist-friendly CAD that hard-surface artists adopted fast | The counterexample: what hard-surface artists wanted was precise, predictable edges, which is why the hybrid keeps profiles and cages |
| [Blender 4.5 Manifold booleans](https://www.cgchannel.com/2025/07/blender-4-5-lts-is-out-check-out-its-5-key-features) | Polygons | Robust and fast mesh booleans | Polygons are fixing their own boolean pain |
| [3ds Max 2027.2](https://digitalproduction.com/2026/07/23/3ds-max-2027-2-adds-editable-splats/) | Splats as editable points | Select, recolour, deform and soft-select splats; relight in Arnold | DCCs edit splats as point data, not as a modeling medium |

**Papers**

| Paper | Year | What it adds |
| --- | --- | --- |
| [Dual Contouring of Signed Distance Data](https://arxiv.org/html/2604.00157v1) (Carrera, Wang, Batty, Stein, Sellán) | 2026 | Sharp features from plain SDF samples with no normals or training. Weak on noisy data |
| [Occupancy-Based Dual Contouring](https://arxiv.org/html/2409.13418v1) | 2024 | Sharp, watertight meshes from occupancy functions such as neural fields |
| [SharpNet](https://arxiv.org/html/2601.19683) (ACM TOG, July 2026) | 2026 | Neural fields with exact creases where you put them; beats NH-Rep on ABC CAD models |
| [INST-Sculpt](https://arxiv.org/html/2502.02891v1) | 2025 | Interactive stroke-based sculpting directly on neural SDFs |
| [ITS: Implicit Thin Shell](https://arxiv.org/html/2411.01488v1) | 2024 | Sparse spline field that wraps any mesh, including self-intersecting and non-manifold ones |
| [Patch-Grid](https://arxiv.org/html/2308.13934v2) | 2023 to 2024 | Feature-preserving neural implicit surfaces for CAD shapes |
| [Gaussian Sculpting](https://gamedev.net/news/5040-gaussian-sculpting-end-to-end-controllable-surface-reconstruction-via-field/) | 2026 | Gaussians tied to an evolving SDF, the same idea as our field-riding skin |
| [TRELLIS.2](https://huggingface.co/microsoft/trellis.2-4b) (Microsoft, MIT) | 2025 to 2026 | Generative 3D on sparse "O-Voxels". It dropped SDF fields because of open and non-manifold shapes |
| [Text2CAD-Bench](https://arxiv.org/html/2605.18430v1) | 2026 | LLMs writing CadQuery fail on 11 to 25% of simple parts but 70 to 90% of complex ones (L3). Agents need a render-and-check loop |
| [ArtisanGS](https://research.nvidia.com/labs/sil/projects/ArtisanGS/) (NVIDIA) and [Splatshop](https://www.cg.tuwien.ac.at/research/publications/2025/schuetz-2025-splatshop/) | 2025 to 2026 | Selection and editing tools for large splat scenes: editing splats as captured data |

## Who uses field modeling in production today

Field modeling is in production in engineering, effects and early-stage art. No source found shows a film or AAA studio using it as the final source for hero hard-surface assets. There, it feeds a mesh.

| Who | How they use fields | Final deliverable |
| --- | --- | --- |
| Engineering and additive manufacturing (nTop users such as [Cobra Golf's LIMIT3D irons](https://ntop.com/resources/case-studies/cobra-golf-designed-their-limit3d-irons-50-faster-with-ntop): about a year off time to market, 33% of head mass moved to the perimeter) | Lattices, blends and field-driven thickness that B-rep CAD cannot do | Printed parts, simulated without meshing |
| VFX effects departments | OpenVDB level sets for fluids, destruction, collisions and meshing ([DNEG's OpenVDB AX](https://www.dneg.com/openvdb-ax/)) | Meshes and VDBs for render |
| Sculptors (ZBrush DynaMesh, Blender voxel remesh, 3DCoat voxels) | Volumetric remeshing as a step to merge and re-flow clay | A sculpt mesh, then retopology, UVs and Substance or Mari |
| Concept and look-dev artists (Substance 3D Modeler) | Fast blockouts and hard-surface concept, for example a [sci-fi helmet from primitives in about a day](https://www.adobe.com/products/substance3d/magazine/hard-surfaces-arent-hard-sci-fi-sculpting-in-modeler.html) | Mesh with auto-UVs into Painter (11 UDIM sets in that example) |
| Houdini artists | SDF boolean modeling for procedural props ([SideFX forum example](https://www.sidefx.com/forum/topic/89598/)) and the new implicit SOPs for sim setup | Meshes |
| Hobby, education and 3D print (Womp) | Browser SDF modeling with blends | Prints and renders |
| Dreams creators (2020 to 2023) | Everything: characters, props, worlds, all SDF edits | Stayed inside Dreams |

The pattern is consistent. Fields are used upstream because they are easy and robust. Polygons remain the exchange format because every downstream tool, renderer and engine speaks them. A field-modeled asset succeeds when it can leave as a clean mesh or a standard volume. That is why export quality (sharp edges, quad remesh, UVs) is not a side feature here.

## Already tried: what stalled, and where others think this is going

The direction "fields as the truth, splats as the look" has been tried once at scale (Dreams), and it worked technically. The parts that failed were reach and pipeline, not the idea. Nothing found shows a team trying our exact combination and dropping it as useless.

| Effort | What it tried | What happened | Lesson for us |
| --- | --- | --- | --- |
| Dreams (Media Molecule, PS4, 2020) | SDF edit lists for every asset, rendered as point splats. Alex Evans's 2015 talk surveys "mostly abandoned renderers" on the way there ([slides](https://advances.realtimerendering.com/s2015/AlexEvans_SIGGRAPH-2015-sml.pdf)) | Loved by its creators. Live support ended on 1 September 2023 because the studio found no "sustainable path" ([Game Developer](https://gamedeveloper.com/business/media-molecule-ending-live-support-for-dreams-in-september-2023)). Creations could not leave the console | Fields plus splats can carry a whole creative suite. A closed tool with no export dies with its platform. Ship USD, VDB and mesh export from day one |
| Oculus Medium, now Substance 3D Modeler | VR clay sculpting on voxel fields | Survived by becoming a front end to Substance Painter, adding primitives and chamfer blends for hard surface | Field modelers live as front ends. Painting happens on an exported, UV'd mesh |
| Clayxels and Unbound | SDF clay for Unity, then a standalone SDF game editor | Unbound was released free in January 2025, then pivoted in 2025 to an online platform with generative AI ([thread](https://blenderartists.org/t/unbound-sdf-editor-and-game-editor/1394911)) | A modeler alone was not a business. AI generation became the hook |
| Claybook (Second Order) | Fully simulated SDF clay game world | Shipped as a game; the tech did not become a general modeler (from memory, not re-checked for this note) | SDF sim and deformation are strong. Tooling around it is the hard part |
| Womp | Moved from B-rep and mesh to SDF in 2021 for ease | Consumer and print niche; added AI in 2025 | Beginners love blends. Pros ask for precision |
| Generative 3D (TRELLIS.2) | SDF and FlexiCubes fields as the generation target | Moved to sparse O-Voxels to handle open and non-manifold shapes | Pure SDF cannot represent everything. Plan thickness or mesh parts for thin things |

**Where others expect this to go.** These are readings of public positions, not interviews.

- **CAD and AI vendors** expect AI to generate editable, structured geometry and humans to refine it. Autodesk's neural CAD outputs B-reps and command sequences, not meshes, and argues that neural plus parametric beats either alone ([Autodesk](https://www.autodesk.com/design-make/articles/neural-cad)). That supports a recipe-based source of truth that an agent writes and a person edits.
- **LLM-to-CAD research** shows agents can write simple parts but fail on 70 to 90% of complex ones without feedback ([Text2CAD-Bench](https://arxiv.org/html/2605.18430v1)). A field recipe never fails to evaluate, which removes the biggest failure class (code that does not run or builds invalid solids). A render-and-check loop over MCP is still needed for shape correctness.
- **DCC and renderer makers** are adding splats as a data type for captured scenes: OpenUSD, RenderMan, Arnold, 3ds Max, Blender, Houdini. None treats splats as a modeling medium. The authored, relightable splat asset is unclaimed ground.
- **Implicit-CAD practitioners** stress the same weak spots this doc lists: distances break after booleans, `smin` fillets are "a blunt instrument" next to targeted fillets, and edge detection is unsatisfying ([Incoherency, March 2025](https://incoherency.co.uk/blog/stories/sdf-thoughts.html)).

Directions already shown not to work, to avoid repeating: modeling by moving splats directly (no connectivity, holes open; see the Blender sculpting note); a closed field tool with no export (Dreams); a pure-SDF representation for open, thin geometry (TRELLIS.2); and field modelers sold as a standalone business without AI or a pipeline hook (Unbound, Womp's pivot).

## Proposed design and experiments

Build it as a module of splatchar, next to the anatomy field and the Splat Painter, with one command API shared by the CLI, MCP server and Blender add-on. Sculpting, hard-surface modeling and painting then become three modes of one add-on.

**Pipeline:** recipe (cage, operations, profiles, sculpt layers) → field (exact near edits, cached bricks elsewhere) → surfels seeded at shot density with crease handling → material from the Splat Painter → exports: USD ParticleField splats, OpenVDB level set, sharp-feature mesh → quad remesh → UVs → baked UDIM textures for Substance Painter.

**MCP commands** (people and agents use the same door):

- `model_new`, `model_add_cage`, `cage_edit(op=extrude|inset|loop_cut|bevel|crease|mirror, ...)`
- `model_add_primitive`, `model_add_profile(sketch, op=extrude|revolve|loft|sweep)`
- `model_boolean(a, b, mode, fillet=smooth|round|chamfer, radius)`, `model_shell`, `model_pattern`
- `sculpt_layer_add`, `sculpt_stroke`, `model_freeze(branch)`
- `pick(screen_xy)` returns the cage face or operation behind a pixel
- `model_to_splats(spacing, crease_angle)`, `model_export_mesh(voxel, sharp=True, remesh=quads, uv=udim)`, `model_export_vdb`
- `render`, `validate` (thin walls, accidental merges, overhanging crease surfels)

**Experiments, each with a gate.** Run 1 and 2 first, because they decide whether the rest matters.

1. **Comfort test.** Five tasks: a panel with three boolean cut-outs and bevelled seams, a pipe with flanges and bolts, a sci-fi helmet, a pistol grip with knurling, and a creature horn with a hard metal cap. Two testers: Tora, by hand in the hybrid and in plain Blender 5.3, and an AI agent through MCP only. Gate: Tora takes at most 1.5 times the Blender time and prefers the hybrid on at least three of five tasks; the agent finishes all five with no human edits and no invalid geometry.
2. **Edge fidelity.** Field to mesh with dual contouring on SDF samples, and field to surfels with crease seeding, compared with a path-traced reference of an exact mesh. Gate: edge error within 1 pixel at 1080p close-up.
3. **Substance round trip.** Field → mesh → AutoRemesher → xatlas UDIMs → Substance Painter → textures baked back onto surfels. Gate: no seams visible in a turntable, texel density within 20% across the asset, under 2 minutes of compute for a pistol.
4. **Agent build.** An agent builds ten props from text briefs through MCP, checking with `render` and `validate`. Gate: 8 of 10 done with no human edit.
5. **Live speed.** Cage edits and booleans on a 2 million surfel prop on a 4090. Gate: 15 fps or better during an edit, with local re-evaluation only.

Assumed effort is two to three weeks for experiments 2 to 5 and a rough cage UI for experiment 1. This is an estimate, not measured.

## Worth it, and for whom

Yes for the hybrid, and only behind the comfort gate. The table is a judgement from the research above, not from user interviews.

| Who | Would they use it? | Why | What would stop them |
| --- | --- | --- | --- |
| This project's character pipeline | Yes | Anatomy is already a field and splats already ride it. Props, armour and creature parts in the same medium give one renderer, one material and contact for free | Nothing new: it reuses our field, surfel and painter code |
| Creature and organic-hard-surface artists (armour on skin, horns with metal caps, weathered props) | Likely | Booleans, bevels and sculpt layers in one non-destructive stack, with paint and no UVs | Viewport speed; trust in edges |
| Concept, kitbash and look-dev artists | Likely | Fast, never-breaking booleans and blends; any resolution later | Must export cleanly to the main DCC |
| AI agents through MCP | Yes | A recipe is short text that always evaluates, and a render-and-check loop catches shape errors | Shape correctness on complex parts (Text2CAD-Bench) |
| Film hero hard-surface modelers | Maybe, as a front end | The robustness is real, but final delivery stays mesh plus UDIM until renderers take our splat material | Studio pipelines, renderer support, 30 years of polygon habits |
| Game artists | No, for final assets | Engines want low-poly meshes, LODs and baked maps. Export can serve them, but polygon tools are faster for that | Budgets and engine formats |
| CAD and product designers | No | B-rep CAD (Plasticity, Fusion) gives exact dimensions and drawings | Precision and manufacturing formats |
| Thin-surface work (cloth, foliage, paper) | No | Fields need thickness | Representation limit |

**Scorecard row for the roadmap.** Hard-surface props: polygons lead today for non-hero and for delivery. For hero props held by a splat character, the field-plus-splat hybrid is the better fit if experiments 1 and 2 pass. Until then the row stays open.

## Spike results

Experiment 2 (sharp edges) and the agent half of experiment 1 passed on 12 December 2026. A blind agent test, a head-to-head with Blender polygons and stress tests followed the same day. Short version: robust booleans, sharp edges and agent modeling are real; speed, edge-level tools, fine-detail export and low-poly topology are not there yet, and no human has tried it. See the reality check in [field-modeling.md](../field-modeling.md).

## Sources

Pages opened for this note, December 2026. The Dreams slides PDF and the Plasticity 2026.2 page could not be opened; claims about them are marked or come from other pages. Builds on the repo notes `docs/research/hard-surface-splats.md`, `docs/research/blender-sculpting.md` and `docs/painter.md` (PR 21).

**Tools and vendors**

- [Houdini 22: implicit surfaces workflow](https://www.sidefx.com/docs/houdini/model/implicitsurfacesworkflow.html) and [technical notes](https://www.sidefx.com/docs/houdini/model/implicitsurfacestechnical.html) (SideFX)
- [Volume grids in Geometry Nodes](https://code.blender.org/2025/10/volu) (Blender, October 2025)
- [Blender 4.5 LTS key features: Manifold booleans](https://www.cgchannel.com/2025/07/blender-4-5-lts-is-out-check-out-its-5-key-features) (CG Channel, July 2025)
- [Substance 3D Modeler 1.15 release notes](https://helpx.adobe.com/substance-3d-modeler/release-notes/v1-15-release-notes.html) (Adobe)
- [Hard surfaces aren't hard: sci-fi sculpting in Modeler](https://www.adobe.com/products/substance3d/magazine/hard-surfaces-arent-hard-sci-fi-sculpting-in-modeler.html) (Adobe)
- [Substance 3D at SIGGRAPH 2026: OpenPBR everywhere](https://blog.adobe.com/en/publish/2026/07/21/adobe-substance-3d-unveils-new-innovations-deliver-faster-workflows-openpbr-everywhere-digital-twins-scale) (Adobe, July 2026)
- [nTop 5 adds interoperability](https://develop3d.com/3d-printing/ntop-5-adds-interoperability-for-major-systems/) (Develop3D)
- [Cobra Golf LIMIT3D irons case study](https://ntop.com/resources/case-studies/cobra-golf-designed-their-limit3d-irons-50-faster-with-ntop) (nTop; a vendor case study)
- [3DCoat 2026.11](https://digitalproduction.com/2026/07/28/3dcoat-2026-11-lets-the-nodes-loose/) (Digital Production, July 2026)
- [Womp: A new Liquid 3D future](https://www.womp.com/blogs/a-new-liquid-3d-future-my-perspective-on-the-future-of-3d-design) (March 2024) and [Womp changelog](https://www.womp.com/changelog)
- [Unbound SDF editor thread](https://blenderartists.org/t/unbound-sdf-editor-and-game-editor/1394911) (Blender Artists)
- [AutoRemesher final goes MIT](https://digitalproduction.com/2026/07/28/autoremesher-final-goes-mit.md) (Digital Production, July 2026)
- [3ds Max 2027.2 adds editable splats](https://digitalproduction.com/2026/07/23/3ds-max-2027-2-adds-editable-splats/) (Digital Production, July 2026)
- [Arnold 7.5.2 with Gaussian splatting](https://www.cgchannel.com/2026/06/autodesk-releases-arnold-7-5-2-with-support-for-gaussian-splatting/) (CG Channel, June 2026)
- [RenderMan 28 renders Gaussian splats natively](https://radiancefields.com/renderman-28-renders-gaussian-splats-natively) (Radiance Fields, December 2026)
- [OpenUSD 26.03 gets the splats](https://digitalproduction.com/2026/03/26/openusd-v26-03-gets-the-splats/) (Digital Production, March 2026)
- [Neural CAD foundation models](https://www.autodesk.com/design-make/articles/neural-cad) (Autodesk)
- [TRELLIS.2 model card](https://huggingface.co/microsoft/trellis.2-4b) (Microsoft)
- [OpenVDB AX](https://www.dneg.com/openvdb-ax/) (DNEG)
- [SDF boolean modeling example](https://www.sidefx.com/forum/topic/89598/) (SideFX forum)

**Dreams**

- [Media Molecule ending live support for Dreams in September 2023](https://gamedeveloper.com/business/media-molecule-ending-live-support-for-dreams-in-september-2023) (Game Developer)
- [Learning from Failure talk](https://mediamolecule.com/blog/article/alex_at_umbra_ignite_2015_learning_from_failure_video) (Media Molecule) and [SIGGRAPH 2015 slides](https://advances.realtimerendering.com/s2015/AlexEvans_SIGGRAPH-2015-sml.pdf) (not opened)
- [SDF rendering in Dreams, pros and cons](https://forum.beyond3d.com/threads/signed-distance-field-rendering-pros-and-cons-as-used-in-ps4-title-dreams-spawn.57006) (Beyond3D forum; second-hand)

**Papers and essays**

- [Dual Contouring of Signed Distance Data](https://arxiv.org/html/2604.00157v1) (Carrera et al., 2026)
- [Occupancy-Based Dual Contouring](https://arxiv.org/html/2409.13418v1) (2024)
- [SharpNet](https://arxiv.org/html/2601.19683) (ACM TOG 45(4), 2026)
- [INST-Sculpt: interactive stroke-based neural SDF sculpting](https://arxiv.org/html/2502.02891v1) (2025)
- [ITS: Implicit Thin Shell for polygonal meshes](https://arxiv.org/html/2411.01488v1) (2024)
- [Patch-Grid](https://arxiv.org/html/2308.13934v2)
- [Gaussian Sculpting](https://gamedev.net/news/5040-gaussian-sculpting-end-to-end-controllable-surface-reconstruction-via-field/) (2026)
- [Text2CAD-Bench](https://arxiv.org/html/2605.18430v1) (May 2026)
- [ArtisanGS](https://research.nvidia.com/labs/sil/projects/ArtisanGS/) (NVIDIA, 2026) and [Splatshop](https://www.cg.tuwien.ac.at/research/publications/2025/schuetz-2025-splatshop/) (2025)
- [Thoughts on signed distance functions for CAD](https://incoherency.co.uk/blog/stories/sdf-thoughts.html) (Incoherency, March 2025)
