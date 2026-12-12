# Paint feature checklist: Substance 3D Painter (and what Blender and Houdini add)

This maps what Substance 3D Painter does to **Paint**, Orrun FX's own texture painter, so nothing important is missed. Paint has no product name of its own: it is the Paint window and toolbar inside Orrun FX. It is the painting companion to [FEATURE_PARITY.md](FEATURE_PARITY.md) and [GARMENT_PARITY.md](GARMENT_PARITY.md). It was built from Substance 3D Painter's **public user guide and release notes only** (links at the end), plus the public Blender and Houdini docs. Every feature is our own code, with our own UI and our own presets. No Substance assets, smart materials, file internals or interface designs are copied, and nothing in Orrun FX needs a Substance licence.

Marks are the same as in FEATURE_PARITY.md: **Built** (already in the code), **Covered** (in the roadmap), **Add** (new, added here with its phase), **Better** (we plan to beat Substance, and say how), **Blender** (use Blender), **Skip**.

Versions checked: Substance 3D Painter 10.x, 11.0 and 11.1 (Nov 2025); Blender 5.0 to 5.3; Houdini 21 and 22 Copernicus.

**The rule that makes parity cheap.** Paint has **one layer stack and two kinds of sample**. On a polygon mesh every UDIM texel is a sample (`TexelScene`); on a splat asset every surfel is a sample (`PaintScene`). A texel looks to the stack exactly like a flat surfel one texel wide: a position, a tangent frame, a uv and a footprint. So every layer, mask, generator, smart material and brush works on both without a second implementation, and a parity test renders the same stack on a mesh and on its splats side by side. That is the "Poly and Splat at feature parity" promise, enforced by the code shape rather than by discipline.

**Where we start ahead.**

- Splats. Nothing else, free or paid, does layered PBR painting on Gaussian splats or surfels. Substance needs UVs; Paint does not.
- One stack for a character's mesh and its splats (`PaintLink`): a stroke lands on both; a layer added on one side exists on the other; paint made on one side only (an import, an AI layer) is carried across by a normal-aware resampler. A parity report says how far the two results are apart.
- Paint lives in the scene. Characters are painted in any pose (strokes map back to rest space), next to the simulation, the cloth and the renderer, without exporting to another app and back.
- Every action is an MCP command, so an agent can drive the painter. AI is an optional helper that writes ordinary editable layers; it is never required.

---

## 1. Projects, meshes and texture sets

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| New project from a mesh (FBX, OBJ, glTF, USD) | Start painting a mesh | **Built**: `paint_new_mesh` from OBJ with UVs; splat projects from character packages, 3DGS PLY and field model recipes (`paint_new`). **Add**: USD, glTF and FBX import (USD first, through the scene importer) | 1, 3 |
| UDIM tiles and UV tile workflow | Many 0-1 tiles per material | **Built**: every tile the UV layout touches, with its own resolution (`resolution={tile: size}`); maps named `<name>_<channel>.<tile>.<ext>` | 1 |
| Texture sets (one per material) | Separate stacks per material on one mesh | **Add**: a texture set per material id on the mesh, each with its own stack and tiles; the same split for splats by part id | 3 |
| Resolution independence (change 1K to 4K any time) | Procedural layers re-render at the new size | **Built** for fill layers and generators (they are functions of position, so a new texel grid re-evaluates them). **Add**: resampling painted layers when resolution changes | 3 |
| Mesh re-import keeping the paint | Update the mesh mid-project | **Built** for splats (`paint_remodel`). **Add**: mesh re-import carrying paint by uv, then by position for changed uvs | 4 |
| Project file | Saves the whole stack | **Built**: `.splatpaint.npz` for both domains (stack JSON + arrays; meshes keep the mesh and texel map) | 1 |
| Pixel density and UV tile resolution per tile | Texel density control | **Built** per tile. **Add**: a texel-density readout per island in the UV view | 3 |

## 2. Layer stack

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| Paint layers | Hold brush strokes per channel | **Built**: per-channel painted values and coverage (`Layer(kind="paint")`) | built |
| Fill layers | A material or colour over everything, shaped by masks | **Built**: per-channel sources: constant, 3D noise, triplanar image, bump, UDIM maps | built |
| Folders (groups) with their own masks | Organise and mask many layers at once | **Add**: folder layers that evaluate their children and blend the result through the folder's own masks | 2 |
| Blend modes per channel, opacity per channel | How a layer combines | **Built**: normal, multiply, add, subtract, screen, overlay, detail (normal-map detail blending), per channel. **Add**: per-channel opacity, colour dodge/burn, linear light, darken/lighten, replace, passthrough for folders | 2 |
| Instance layers and folders (11.0 era: linked across texture sets) | One layer used in many places | **Add**: instanced layers by uid (already used to pair mesh and splat layers) across texture sets | 4 |
| Anchor points (reference a layer's result further up) | Effects that react to painted height or colour below | **Add**: anchors as named stack snapshots that a mask or filter can read | 4 |
| Layer effects: filters, generators, levels, fills, paint inside a mask | The non-destructive mask stack | **Built**: mask stacks with generators, levels (lo, hi, contrast, invert), opacity and combine ops (multiply, add, subtract, max, min, replace). **Add**: filters inside masks (blur, warp, sharpen, slope blur), compare mask | 2 to 4 |
| Undo history | Undo any step | **Add**: command-level undo shared with the app's undo stack (every paint action is already a command) | 2 |
| Layer thumbnails, solo, show mask | Read the stack at a glance | **Add** in the Paint window | 2 |

## 3. Masks, generators and filters

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| Curvature, AO, cavity, thickness, position, world-space normal generators | Drive wear and dirt from the bakes | **Built**: curvature, ao, cavity, thickness, height, facing, region, constant and part (ID) masks; on meshes, position and world_normal bakes too | 1 |
| Mask Editor / smart masks | Saved mask stacks | **Built** as part of smart materials. **Add**: smart masks saved alone and dropped on any layer | 2 |
| Dirt, edge wear, light, metal edge wear, sand, rust generators | Ready generators with parameters | **Built** in part (smart materials: painted metal worn, rust, dust, cavity dirt, skin). **Add**: our own generator set with exposed parameters (edge width, spread, breakup noise, light direction) | 3 |
| Levels, HSL, blur, sharpen, warp, slope blur, MatFinish filters | Image-style adjustments in the stack | **Add**: filter layers per channel (levels, HSL, blur, sharpen, warp, slope blur, clamp), working on samples so they run on surfels too | 3 |
| Colour selection / ID mask | Mask by a baked colour ID | **Built**: `part` mask (field model parts own each splat). **Add**: ID bakes from mesh materials, vertex colours and polygroups | 4 |
| UDIM image masks | Mask from a painted or AI-made map | **Built**: `udim` mask kind (the AI painter's confidence map uses it) | 1 |
| Geometry mask (by UV island, polygon, mesh part) | Restrict to geometry | **Add**: geometry fill/mask by UV island, face set or part | 3 |

## 4. Smart materials and libraries

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| Smart materials | Saved stacks that adapt to any mesh through the bakes | **Built**: built-ins plus user-saved JSON (`paint_smart_material`, `paint_save_smart_material`); the same file works on meshes and splats | built |
| Material library, shelf, search, tags, presets | Browse and drop | **Add**: a Paint shelf with search, tags and thumbnails rendered by our previewer | 2 |
| .sbsar procedural materials | Parametric materials from Designer | **Skip** (paid format). **Better**: node-graph materials from Orrun FX's own node editor as fill sources | 5 |
| Substance Source / asset store | Paid content | **Skip**. **Add**: a free starter library made in-house; import of CC0 PBR texture sets (e.g. ambientCG, Poly Haven) as triplanar fills | 3 |

## 5. Brushes and tools

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| Paint brush with size, flow, spacing, hardness, alpha, stroke opacity | Basic painting | **Built**: size, strength, hardness, screen-space falloff, visible-only (no paint through the model). **Add**: flow vs stroke opacity, spacing, jitter, brush alphas (images), angle, follow-path | 2 |
| Pen pressure and tilt | Tablet control | **Add**: pressure to size/flow/opacity curves, tilt to angle (Qt tablet events) | 2 |
| Eraser | Remove paint | **Built** (erase mode on paint layers and masks) | built |
| Projection tool (screen-space projection of an image or material) | Paint through an image laid over the view | **Built**: stencil brush and project-from-view (`project_image`, `stencil_values`), on both domains through `PaintLink.project`. **Add**: moveable/rotatable projection stencil in the viewport | 1, 2 |
| Smudge, clone (with source offset) | Retouching | **Add**: smudge (push samples along the stroke) and clone (copy from an offset view) | 3 |
| Polygon fill (triangle, quad, UV island, mesh) | Fill selected geometry | **Add**: geometry fill by island, face set, part or connected surfels | 3 |
| Path tool and Ribbon path tool (11.1) | Strokes and repeating textures along curves (stitches, zips, text) | **Add**: curve strokes with per-point size and opacity, ribbons repeating an image along a path (stitches and seams also feed the cloth seams) | 4 |
| Symmetry (mirror, radial; 11.1: for fill layers and effects) | Paint once, mirror | **Add**: mirror and radial symmetry for strokes and for 3D projection fills, in rest space, so it stays symmetric on a posed character | 2 |
| Lazy mouse, stroke smoothing | Clean lines | **Add** | 2 |
| Particle brushes (physics-driven drips, dust, scratches) | Simulated strokes | **Better**: particles from Orrun FX's own solvers (rain, drips, sparks) deposit paint, so weathering comes from a real sim of the shot | 5 |
| Decals and text | Logos, labels | **Built**: projection of an image with alpha. **Add**: text tool and decal layer kept editable (move, scale) | 3 |

## 6. Projection modes for fills

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| UV projection | Image in UV space | **Built**: `udim` source (any map set) | 1 |
| Triplanar | Seamless tiling without UVs | **Built** (works on meshes and splats alike) | built |
| Planar, spherical, cylindrical projection | Directional placement | **Add** | 3 |
| Warp projection | Bend a decal over curved forms | **Add** with the decal layer | 4 |
| Tri-planar blending sharpness, offsets, rotation, scale per axis | Placement control | **Built** in part (scale, sharpness). **Add**: rotation, offset, hex-tile anti-repetition (Houdini 22 has Triplanar Hex Tile) | 3 |

## 7. Bakers (mesh maps)

Substance bakes mesh maps from a high-poly to a low-poly with a cage. Paint already bakes from the surface itself (curvature, AO, cavity, thickness on meshes and splats); the high-to-low bakers are new work.

| Substance baker | What it does | Paint | Phase |
| --- | --- | --- | --- |
| Normal (tangent space) from high poly | Detail from a sculpt | **Add**: ray bake high to low with cage or distance, MikkTSpace-compatible tangents (Blender and game engines agree) | 4 |
| World-space normal | Direction masks | **Built** (`world_normal` bake on meshes; splats use their normals directly) | 1 |
| Ambient occlusion (with self-occlusion and ground plane options) | Contact shadows | **Built**: voxel AO on splats and meshes. **Add**: ray-traced AO on the GPU (Warp BVH) at texel resolution, ground plane, by-mesh-name grouping | 1, 4 |
| Curvature (from normal map or mesh) | Edges and creases | **Built** from the surface. **Add**: from the baked normal map (picks up sculpt detail) | 1, 4 |
| Cavity | Fine crevices | **Built** | 1 |
| Thickness | Thin areas (SSS, translucency) | **Built** (1 = thick, 0 = thin) | 1 |
| Position | Gradients over the object | **Built** (normalised position bake) | 1 |
| ID (from vertex colour, material, polygroup, mesh) | Masks by part | **Built** for splats (`part`). **Add** for meshes | 4 |
| Height | Displacement from high poly | **Add** | 4 |
| Bent normals, opacity, colour map from mesh (transfer high poly colours) | Lighting and colour transfer | **Add**: colour transfer from a high-poly mesh or from splats (a splat scan baked onto a clean mesh: the "scan to game asset" route) | 4 |
| Match by mesh name, cage, max frontal/rear distance, antialiasing | Bake quality controls | **Add** with the high-to-low bakers | 4 |
| GPU raytraced baking (Vulkan in 11.1) | Fast bakes | **Better**: Warp on CUDA (and CPU fallback); bakes run on the RunPod GPU CI as well | 4 |
| Bake splats to mesh / mesh to splats | n/a in Substance | **Better**: `PaintLink.share_bakes` carries mesh bakes to surfels; `push` carries any layer either way | 1 |

## 8. Channels and materials

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| Base colour, roughness, metallic, normal, height, emissive, opacity, AO channels | Standard PBR | **Built**: albedo (linear ACEScg), roughness, specular, normal; any extra named channel (paint layers create it). **Add**: metallic, height, emissive, opacity, transmission as first-class channels with their own defaults | 2 |
| User channels | Custom data | **Built**: any channel name; skin has melanin and hemoglobin multipliers (the AI painter writes them) | built |
| Shader presets (PBR metal-rough, spec-gloss, skin, Iray/MDL) | How the viewport shades | **Built**: the shared skin and PBR model of the splat renderer drives both previews. **Add**: metal-rough preset, and Orrun Render as the final preview when it lands | 2, 5 |
| Colour management (OCIO, ACES) | Correct colour | **Built**: linear ACEScg inside, sRGB/Rec.709 out. **Add**: OCIO config selection for display | 3 |

## 9. Viewport and display

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| Live 3D viewport with PBR and IBL | See the result while painting | **Add**: the Paint window in the app: GL viewport drawing the mesh with live textures and the surfels with live colours, updated per dab | 2 |
| 2D UV view (paint in UV space) | Paint flat | **Add**: UV view per tile with island outlines and painting on the flat layout | 3 |
| Channel solo, mask view, material view | Inspect | **Built** in previews (`paint_render` channel=albedo/normal/mask/bake). **Add** in the live viewport | 2 |
| Iray path-traced render | Final look | **Covered**: Cycles through the poly track; Orrun Render (our own path tracer) later | 5 |
| Environment maps, rotate light | Lighting check | **Built**: studio, sunset, overcast, flat presets and rotation | built |

## 10. Export

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| Export presets (engines, renderers), channel packing | Maps in the layout a target wants | **Built**: EXR (linear) and PNG UDIM maps per channel, tangent-space normal maps, island padding (dilation). **Add**: presets for Cycles, USD Preview Surface, glTF metal-rough, Unreal/Unity packing (ORM), Houdini Karma | 1, 3 |
| Padding / dilation, bit depth, file formats | Clean mips | **Built**: padding, EXR half/float, PNG 8/16-bit. **Add**: TIFF, 16-bit RGB PNG | 1, 3 |
| Send to (Blender, Unreal, ...) | Live links | **Add**: live link to Orrun FX's own scene (no export at all) and USD export with the material bound | 3 |
| Splat export | n/a | **Built**: 3DGS PLY with painted material, USD character package | built |

## 11. Automation, scripting and AI

| Substance feature | What it does | Paint | Phase |
| --- | --- | --- | --- |
| Python API and plugins | Scripted pipelines | **Built**: every action is a command (CLI and MCP: `paint_*`). **Add**: Paint window actions as app commands with undo, plugin hooks | 2 |
| Automation toolkit / batch (paid tier) | Batch texturing | **Better**: smart materials applied in batch over many characters or props through MCP, run on GPU CI | 3 |
| AI features (none comparable in Substance) | | **Built** contract: AI layers are ordinary layers with `meta.made_by = "ai"` and a recipe, using the `udim` source and mask. AI assist tools (seam fill, delight, region masks) write layers or masks on the active domain. Owned by the AI painter thread | 1 to 3 |
| Agents seeing the canvas | | **Covered** by the shared live scene with vision (agents get captures of the viewport) | 2 |

## 12. Splat-only features (no Substance equivalent)

| Feature | Paint | Phase |
| --- | --- | --- |
| Paint without UVs, on any splat scan | **Built** | built |
| Posed painting (strokes map back to rest space) | **Built** | built |
| Delight scans before PBR painting (unlit colour mode) | **Covered** (appearance fitting), **Add**: one button in Paint | 3 |
| Densify where a brush is finer than the splats | **Add** (uses `densify_for_stretch`) | 4 |
| Stamp brushes that add surfels (real geometry detail) | **Add** | 5 |

---

## What Blender and Houdini have that Substance lacks (and whether we take it)

| Feature | Where | Take it? |
| --- | --- | --- |
| Painting directly in the 3D scene app, next to animation and sim | Blender texture paint, Houdini Copernicus Paint 3D COP (beta, H22) | **Yes, by design**: Paint is a window of Orrun FX, so a character is painted in its shot pose next to its cloth and sim |
| Procedural texture networks (node-based, re-cook on change) | Houdini Copernicus (COPs), Blender shader nodes | **Yes, phase 5**: Orrun FX node graph outputs usable as fill sources and masks, so a stack can contain a live network |
| Bake from geometry inside a node network, UDIM-aware cables | Houdini 22 Bake Geometry Textures 2.0, UDIM Pack, adjacency COPs for seam-aware filtering | **Yes**: bakers are commands and nodes; seam-aware filters (sample across UV seams by adjacency) are in phase 3, because plain blur leaks at seams |
| Seam-aware operations (adjacency across UV islands) | Houdini 22 adjacency COPs | **Yes, phase 3** (filters and smudge use 3D neighbours, which surfels already need) |
| Clone from another object or image, stencil with transform in viewport | Blender texture paint | **Yes** (phase 2 to 3) |
| Vertex paint and attribute paint | Blender, Houdini | **Yes, cheap**: an "attribute" domain (mesh vertices) is a third sample kind on the same stack; useful for sim weights (cloth pin, fat thickness) | 4 |
| Cavity and view-normal automasking on brushes | Blender 5.3 sculpt/paint automasking | **Yes, phase 2**: brush automask by cavity, facing and part, using the masks we already have |
| Cycles bake (combined, diffuse, glossy, selected to active) | Blender | **Blender** for lighting bakes; our own bakers cover mesh maps |
| Brush assets shared across files | Blender 4.3+ brush assets | **Yes, phase 2**: brushes, smart materials and smart masks are library files |

Things we checked and chose not to copy: Substance's .sbsar and Iray/MDL (paid or closed formats), Blender's one-image-per-paint-slot model (Paint keeps a real layer stack), Houdini's per-pixel COP painting as the main workflow (beta, and it does not cover splats).

---

## Phase plan

One PR per finished phase, auto-merge on green, screenshots at every phase.

| Phase | What | Gate |
| --- | --- | --- |
| **1. One stack, two domains (this PR)** | `TexelScene` (UDIM texels as samples), mesh bakes (curvature, AO, cavity, thickness, position, world normal), EXR reader/writer, UDIM map export with padding, `udim` source and mask, `PaintLink` (paired layers, strokes and projection on both, push, shared bakes, parity report), `paint_new_mesh`, `paint_export_maps`, `paint_sync`, mesh previews in `paint_render`, "Substance" removed from the Poly workspace | Parity demo: smart materials, a hand stroke and a decal render the same on a mesh and its splats (mean albedo difference under 0.01) |
| **2. Paint window** | Paint workspace window in the app: layer panel (folders, blend, opacity, masks, thumbnails), live viewport painting on meshes and surfels, brush panel (size, flow, spacing, hardness, alphas, pressure, lazy mouse, symmetry), undo, Paint shelf, new channels (metallic, height, emissive, opacity), UI monkey test entries | Paint a prop and a character head in the app headless; screenshots of each panel |
| **3. Tools and filters** | Smudge, clone, geometry fill, planar/spherical/cylindrical projection, decal and text layers, filter layers (levels, HSL, blur, sharpen, warp, slope blur) with seam-aware sampling, generator set with parameters, texture sets, UV view, export presets, OCIO, CC0 texture import, delight button | Same stack exported to Cycles and USD looks the same as the live view |
| **4. Bakers** | High-to-low ray bakes on Warp (normal, height, AO, curvature from normal, ID, colour transfer incl. splats to mesh), cage and distances, anchors, instance layers, path and ribbon tools, mesh re-import, attribute domain | Bake a sculpt to a game mesh and match a reference within tolerance |
| **5. Beyond** | Node-graph fills, particle brushes from our solvers, stamp brushes on splats, Orrun Render final preview | |

---

## After 1.0: the upgrade path

Paint is built so the parts most likely to change can be swapped without touching artists' files.

- **The stack format is the contract.** Projects store layers as JSON plus arrays, with sources and masks named by kind. New sources and masks are additions; old files keep loading (Layer `meta` and new mask kinds were added in phase 1 without a format version bump). A format version and migrations live in `scene.py`.
- **New sample kinds plug in.** The stack only needs positions, frames, uvs and footprints. When a new representation becomes common (3DGS with learned textures, neural textures, sparse voxel surfaces, meshlets with micro-displacement), it becomes another sample kind and inherits every tool.
- **GPU path.** Phase 1 is numpy so it runs everywhere, including Blender's Python. Hot paths (evaluate, dabs, bakes) move to Warp kernels behind the same functions; the numpy path stays as the reference that tests compare against.
- **Rendering follows the renderer.** Previews call the shared shading model, so when Orrun Render or a newer Cycles lands, Paint's viewport gets it without Paint changes.
- **AI models are replaceable.** AI layers record their recipe (model, version, inputs), so a better model can re-run a layer later, and an artist's hand layers above it are kept. No layer depends on a model being installed to open the file.
- **Standards we track.** MaterialX and OpenPBR for export presets, USD for materials and texture sets, OCIO for colour, MikkTSpace for tangents, KTX2/BCn for game export. Each is an exporter or a preset, not a change to the stack.

---

## Sources

- Substance 3D Painter user guide: <https://helpx.adobe.com/substance-3d-painter/home.html>
- Substance 3D Painter release notes, version 11.1 (Nov 2025): <https://experienceleague.adobe.com/en/docs/substance-3d-painter/using/release-notes/version-11-1>
- Substance 3D Painter release notes, version 11.0: <https://experienceleague.adobe.com/en/docs/substance-3d-painter/using/release-notes/version-11-0>
- Substance 3D Painter, all changes: <https://experienceleague.adobe.com/en/docs/substance-3d-painter/using/release-notes/all-changes>
- Houdini 22 Copernicus what's new: <https://www.sidefx.com/docs/houdini/news/22/copernicus.html>
- Houdini 21 Copernicus what's new: <https://www.sidefx.com/docs/houdini/news/21/copernicus.html>
- Baking with Copernicus (H22 talk): <https://www.sidefx.com/learn/talks/baking-with-copernicus/>
- Blender 5.3 sculpt, paint, texture release notes: <https://developer.blender.org/docs/release_notes/5.3/sculpt/>
- Blender 5.2 sculpt, paint, texture release notes: <https://developer.blender.org/docs/release_notes/5.2/sculpt/>
