# Sculpting splat characters in Blender (research)

12 December 2026. Research only: no add-on code yet. Asked by Tora: can an artist sculpt splat characters inside Blender, and can the same idea cover hard-surface props (a gun) and a Substance Painter style paint tool for splats?

## Summary

Yes, and our design makes it easier than sculpting splats directly. A splatchar character's splats ride on the anatomy field, so an artist sculpts the field (bones, muscles, organs, fat, body shape) and the skin of splats follows. Three findings shape the plan:

1. **Blender 5.3 (released 10 November 2026) draws Gaussian splats natively.** A `PointCloud` now has a type, `POINTS` or `GAUSSIAN_SPLAT`, and renders in Workbench, EEVEE and Cycles. We measured on Blender 5.3.1 that pushing 2 million posed splats into one from numpy takes 30 to 40 ms on a 4-core cloud CPU. Getting splats into Blender is no longer the hard part.
2. **Posing splats is the hard part.** Our numpy reference poses sheet-bound surfels at about 8 µs each, so 2 million take about 16 s. Live sculpting needs the Warp version of `pose_sheet_splats` (GPU, or Warp's compiled CPU path), and should only re-pose the splats near the brush.
3. **Python add-ons cannot add new sculpt-mode brushes.** Blender's sculpt brushes are C++. An add-on gets custom brushes through a modal operator that raycasts and paints, plus gizmos. The cheapest first version uses Blender's own sculpt brushes on a proxy mesh and then fits the field to it, which `fit_body_shape` already does.

Recommended path: a thin GPL add-on that talks to a `splatchar` sidecar process (the same command API the CLI and MCP server use), with three levels of sculpting built in this order: sculpt a proxy mesh and fit, then anatomy handles, then live field brushes. Hard-surface props should be modelled as meshes and converted to surfels, not sculpted as splats. A layered splat paint tool is worth building as a second add-on, because no free tool paints PBR layers onto splats today.

Would artists use it? Character and creature artists probably would, if it stays interactive (15 fps or better at preview density), has a free-form sculpt layer for detail anatomy cannot explain, and still exports a mesh. This is a judgment from the research below, not from interviews.

## What Blender can draw today

| Tool | How it draws | Licence | Notes |
| --- | --- | --- | --- |
| Blender 5.3 native splats | `PointCloud.type = 'GAUSSIAN_SPLAT'`; attributes `position`, `scale`, `rotation` (quaternion), `radiance:base`, `radiance:sh_N`, `opacity` | GPL (Blender) | Imports PLY, SPZ up to v4, USD `ParticleField3DGaussianSplat`, glTF; no export yet. Default emissive shader; swapping in a Diffuse BSDF gives "rudimentary" relighting. EEVEE and Workbench use dithered transparency (noisy). Assumes sRGB-trained colour. Apply Transform does not yet fix scale and rotation. Developers say performance is "not ideal" yet; the target is 10M points, later 100M |
| KIRI 3DGS Render (v5) | EEVEE material on a mesh per splat | Apache-2.0 code, free | Colour painting through auto-generated UVs (v3), animation baked from a proxy mesh (v5); its makers say performance "isn't great yet" |
| BlendSplat | Geometry Nodes plus EEVEE shader | Free (Codeberg) | Editing through Geometry Nodes; dithered alpha; no received shadows; SH up to degree 2 |
| FastSplatting | `gpu` module billboards, CPU covariance, per-block incremental sort | GPL-3.0 | Shown with 1.4M splats on an M1 MacBook Air (no frame rate given); first sort after a big camera move takes several frames |
| SuperSplat for Blender 0.1 | Native 5.3 splats | MIT | Moves splats between Blender and PlayCanvas SuperSplat; needs 5.3 |
| Paid add-ons (SplatForge, Splat Studio, SplatPilot and others) | Various | Commercial | Reference only; we use free tools |

**Our own measurements** (Blender 5.3.1 as the `bpy` wheel, Python 3.13, 4-core Xeon at 2.3 GHz, no GPU):

| Step | 2M splats |
| --- | --- |
| Write `position` only (`foreach_set` from a float32 array) | 3 to 6 ms |
| Write position, scale, rotation and colour, then update the depsgraph | 28 to 38 ms |
| Read positions back | 5 ms |
| numpy `argsort` of 2M depths (for a back-to-front sort) | 57 ms |
| Pose sheet-bound surfels with the numpy reference (`pose_sheet_splats`) | about 16 s (7.8 µs each, measured at 100k and 300k) |

Notes: `PointCloud.points` has no `add()`; use `pc.resize(n)`. Setting the type to `GAUSSIAN_SPLAT` does not create `scale`, `rotation` or the radiance attributes; the add-on creates them. Drawing speed needs a GPU and was not measured here.

### Three ways to show our characters

| Option | How | Good | Bad |
| --- | --- | --- | --- |
| A. Native 5.3 splats | Sidecar poses splats, add-on writes them into a `GAUSSIAN_SPLAT` point cloud | Least code; lives with the rest of the scene; renders in Cycles and EEVEE; other add-ons and Geometry Nodes can read it | 3D Gaussians, not our 2D surfels (fake it with a tiny z scale); relighting is rudimentary and ignores our roughness, specular and normals; dithered transparency; speed not yet tuned |
| B. Own `gpu` draw handler | GLSL that draws surfels as ray to disc intersections and shades with our model (albedo, roughness, specular, normal; SH9 plus suns) | Matches our material; skin surfels are mostly opaque, so a depth pre-pass plus a thin blended layer avoids a full sort | Most code; viewport only, so F12 renders need option A or C; `gpu.compute.dispatch` exists, but sorting on the GPU from Python is awkward |
| C. Sidecar renders with gsplat | Sidecar renders colour and depth with gsplat at viewport size; add-on draws the image and composites it by depth | Exactly what the final render shows; fast on CUDA | Needs a local NVIDIA GPU (Macs could use a RunPod sidecar, with a frame of lag); does not appear in Blender's own renders |

**Recommendation:** start with A, because it is days of work and Blender's own team will keep making it faster. Add C for hero look development on NVIDIA machines. Keep B in reserve if A stays slow or relighting stays wrong.

## How the add-on talks to splatchar

`splatchar/commands.py` already says the Blender add-on will call the same commands as the CLI and MCP server. The add-on should not import torch, gsplat or Warp into Blender. Blender extensions bundle wheels, and torch alone is gigabytes.

- **Sidecar process.** The add-on starts `splatchar serve` (new) with its own Python environment, and talks to it as an MCP client over stdio. It reuses the tool schemas that agents already use. Bulk arrays (posed splats: 2M × about 56 bytes = 112 MB) go through `multiprocessing.shared_memory`, and the add-on calls `foreach_set` straight from that buffer.
- **Live session, then commit.** Today every edit command publishes a new package version. That is right for agents, but too heavy for brush strokes. The sidecar needs a session API: `open_session(path)`, `stroke(...)` and `set_*` that edit in memory and return the region that changed, and `commit(note)` to publish a version. Blender undo maps to session undo.
- **Agents in the same scene.** An agent drives splatchar through `splatchar-mcp` and Blender through Blender Lab's official MCP server, at the same time. When a session is open, both should go through the sidecar, so the artist sees the agent's edits live and the agent can screenshot the viewport.
- **Remote GPU.** The sidecar can run on a RunPod pod for users without CUDA. Splats are too big to stream each frame, so a remote sidecar should send rendered frames (option C) or decimated preview splats.

## Sculpting the field: three levels

Each level ships on its own. Strokes edit field parameters, never splats, so anatomy stays valid and every pose still deforms correctly.

**Level 1: sculpt a proxy, then fit (works today).** `export_body_surface` writes the field skin as a mesh. The artist sculpts it with any of Blender's native brushes and multires. `fit_body_shape` then sizes muscles (0.5x to 2x) and fat (1 to 80 mm) to match. Results come back in seconds, not live. The fitter refuses implausible shapes by hitting its limits, which doubles as an "anatomy guard" the artist can see. Missing: detail the anatomy cannot explain, such as a scar or a bony bump.

**Level 2: anatomy handles.** Gizmos on what the field is made of: drag a muscle's origin, insertion and via points; scale a muscle's radius profile with a curve widget; set activation with a slider in a pose; drag organ chains. This is ZSpheres-like editing for muscles, and maps one-to-one onto `set_muscle`, `add_muscle` and `add_organ`. Every release runs `check_anatomy` and shows issues as viewport labels.

**Level 3: live field brushes.** A modal operator raycasts the field's skin (`BodyField.project`) and turns strokes into parameter edits:

| Brush | Edits | Feels like |
| --- | --- | --- |
| Muscle inflate or deflate | Volume of the muscles under the brush, weighted by how close each is to the surface | Clay buildup that stays anatomical |
| Fat | A fat-thickness map stored on the skin sheet, smoothed like fitting's pass two | Soft sculpt; also drives jiggle |
| Grab | Via points, attachments or bone length near the brush | Move brush |
| Detail | A small free-form offset field stored on the sheet (signed millimetres along the normal), for scars, veins and bony landmarks | Draw or crease brush |
| Smooth | Blends any of the above toward neighbours | Smooth brush |
| Pose test | Scrubs a pose or flexes a muscle while sculpting | Sculpting in pose, without corrective shapes |

To stay live: evaluate the field only near the brush (the field code already drops rows that cannot change a point), re-ride only the sheet particles in that patch (the Warp solver does 30k particles in 3.5 ms on a 4090), and re-pose only the splats bound to them. Show a decimated preview (about 200k splats) during a stroke and refine to full density on release. This needs the Warp splat posing kernel; the numpy reference is a few hundred times too slow for 2M live splats.

**Direct splat brushes** (a second mode, for appearance rather than shape): paint albedo, roughness and specular onto splats under the brush; "stamp" brushes that add splats, like NVIDIA and Toronto's Painting with 3D Gaussian Splat Brushes (SIGGRAPH 2025), for pores, stubble and scales; and densify under the brush when paint is finer than splat spacing. These are covered in the paint tool below.

## Hard-surface objects (a gun, armour, props)

Splats are a poor modelling medium for hard edges. Mesh tools for hard-surface work (bevels, booleans, modifiers) are already excellent and free in Blender. So the right tool is a converter, not a splat modeller:

1. Model the prop as a mesh with ordinary Blender materials.
2. Convert: seed 2D surfels on the mesh (our `surfels.py` seeding), more densely along sharp edges and with surfels split at creases so they do not round the edge. Bake albedo, roughness and specular from the material into each surfel. Bind them to the mesh triangles (format v0.1 triangle binding), which already handles rigid and skinned props.
3. Optionally refine against renders with `fit_appearance` (synthetic capture: render the mesh in flat light from known cameras).

For organic props (a carved handle, a creature-bone weapon), the SDF route fits: build the prop from field primitives (round cones, boxes, smooth unions) and let surfels ride it, as on the body. Research to watch for sharp edges: Triangle Splatting+ (2025) trains opaque triangles that game engines can use directly, and the format could add a triangle kernel later. The value splats add to a prop is the look (scanned wear, photo detail), not the modelling.

## A Substance Painter style tool for splats

Worth building as a separate add-on (working name **Splat Paint**), because it works on any splat asset, not only our characters, and nothing free does layered PBR painting on splats. KIRI 3DGS Render paints colour only, through generated UVs. SuperSplat and Splatshop edit colour and selection. SplatPainter (2025) makes 2D paint-overs propagate into 3D in about 0.3 s, but changes appearance only and has no layer stack.

**Design:**

- **Per-splat channels, no UVs.** Albedo (linear ACEScg), roughness, specular, normal and, for skin, melanin and hemoglobin. These are the material primvars our format already defines.
- **Layer stack.** Fill and paint layers with blend modes and masks, stored as their own USD layers so they stay non-destructive. The final material is flattened into the splat primvars on export.
- **Masks and generators from geometry.** Curvature, cavity and thickness come from the field or the sheet (exact gradients, no baking), plus ambient occlusion and world-space directions. These drive "smart materials" such as dirt in cavities, wear on edges and veins under thin skin.
- **Brushes.** Screen-space projection onto the splats under the cursor, weighted by each splat's footprint. Where the brush is finer than splat spacing, densify locally first (`densify_for_stretch` already splits splats). Stamp brushes add splats for real geometry detail.
- **Painting in rest space, seen posed.** Paint on a character in any pose: strokes map back to rest-space splats through the binding.
- **From images.** "Project from concept" runs `make_concept_kit` and `fit_appearance`, so an AI-made texture or concept becomes a fill layer.
- **Lit preview.** The material needs our relighting (option B or C above), because Blender 5.3's native splat shading ignores roughness and specular.

The catch: most splat scans have lighting baked into their colour, so painting PBR channels on them mixes lit and unlit colour. Delighting first (`fit_appearance` with unknown lighting) fixes this for our characters. For arbitrary scans, Splat Paint should offer an "unlit colour only" mode.

## Licences

- Blender add-ons that use `bpy` must be GPL-compatible. Ours is GPL-3.0-or-later like the rest of the project, so this is fine. The Blender Extensions platform also requires GPL-compatible bundled wheels.
- Sidecar dependencies: gsplat, Warp and MHR are Apache-2.0, and torch is BSD-3; all are GPL-3.0-compatible. They are installed into the sidecar's environment, not bundled in the extension.
- Ideas only, no code copied: FastSplatting (GPL-3.0, could be reused), KIRI 3DGS Render (Apache-2.0, could be reused), SuperSplat for Blender (MIT). Licences for the SplatPainting and Splatshop code were not confirmed; their papers are used as references only.
- No paid add-ons, Houdini or Substance products in the stack, as in the rest of the project.

## Would people use it

| Who | Why they would | What stops them |
| --- | --- | --- |
| Creature and character sculptors in Blender | Sculpt once and it deforms right in every pose; no retopology, UVs or texture bakes; photoreal skin | Anatomy-first can feel slower than free sculpting; needs the detail layer and mesh export |
| Indie and hobby artists | Believable bodies without studying anatomy; free and inside Blender | Needs an NVIDIA GPU for live speed; first characters need a full human muscle set (the Z-Anatomy work) |
| Studios | A muscle and fat character tool in a free host, since Ziva's exit | Pipelines run Houdini and Maya; they will ask for USD export and render-engine support |
| Hard-surface modellers | Little reason; meshes already work | Splats add looks, not modelling power, so the converter is the useful part |
| Look-dev and texture artists (Splat Paint) | Layered PBR painting on splat scans and characters, which nothing free does | Baked lighting in scans; viewport relighting must be right |

**Verdict.** The character sculpting add-on is worth prototyping, starting with level 1 (it needs almost no new code) on Blender 5.3's native splats. The splat paint tool has the widest audience, because it works on any splat, and should follow once the viewport can show our relit material. A splat hard-surface modeller is not worth building; a mesh-to-surfel converter is.

## Next steps, if Tora wants a build

1. Warp kernel for `pose_sheet_splats`, matched to numpy within 1e-5 m (already a format requirement). This is the blocker for anything live.
2. `splatchar serve`: a sidecar with a session API, an MCP client and shared-memory arrays.
3. Add-on v0: open a package, show posed splats as a native 5.3 point cloud, level 1 sculpt-and-fit, pose scrubbing. Measure the viewport frame rate at 200k and 2M splats on a 4090.
4. Level 2 handles, then level 3 brushes with local updates.
5. Mesh-to-surfel converter for props.
6. Splat Paint prototype: layer stack plus curvature and cavity masks.

## Sources

- Blender 5.3 native splats: [Radiance Fields, release](https://radiancefields.com/blender-5-3-ships-with-native-gaussian-splat-support), [Cinevva, details of the merge](https://app.cinevva.com/news/2026-09-16-blender-5-3-gaussian-splats), [Digital Production](https://digitalproduction.com/2026/09/22/blender-5-3-brings-gaussian-splats-home/)
- [SuperSplat for Blender 0.1.0](https://radiancefields.com/playcanvas-releases-supersplat-for-blender-0-1-0)
- KIRI 3DGS Render: [v3 painting](https://www.cgchannel.com/2025/03/3dgs-render-3-0-lets-you-paint-3d-gaussian-splats-in-blender), [v5 animation](https://80.lv/articles/animate-gaussian-splats-in-blender-using-3dgs-render-5-0)
- [BlendSplat](https://blenderartists.org/t/blendsplat-native-gaussian-splatting-toolkit-for-blender/1639642), [FastSplatting](https://github.com/kazama666/FastSplatting)
- [Blender `gpu.compute`](https://docs.blender.org/api/5.2/gpu.compute.html)
- Blender MCP: [Blender Lab MCP server](https://www.blender.org/?p=96198), [comparison with the community server](https://mcpplaygroundonline.com/blog/blender-mcp-server.md)
- [Painting with 3D Gaussian Splat Brushes (SIGGRAPH 2025)](https://splatpainting.github.io/)
- [Splatshop: editing large splat models](https://graphics.tu-bs.de/publications/schutz2025splatshop)
- [SplatPainter: 3D Gaussians from 2D edits](https://arxiv.org/pdf/2512.05354)
- [Triangle Splatting+](https://arxiv.org/abs/2509.25122v1)
- Our measurements: Blender 5.3.1 `bpy` wheel from PyPI, script in the PR description.
