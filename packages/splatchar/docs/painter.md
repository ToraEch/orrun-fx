# Splat Painter: Substance-style texturing for splats

Status: 12 December 2026, prototype. Engine in `src/splatchar/paint/` (numpy only), Blender add-on in `blender/splat_painter/`, commands `paint_*` on the CLI and MCP server.

## Why splats need their own painter

A polygon painter (Substance Painter, Blender texture paint, ArmorPaint) paints into UV textures. Splats have no UVs: every splat already sits at a point on the surface and carries its own material. So the painter writes **straight into per-splat channels**, the same ones the phase 4 appearance model renders and relights:

| Channel | Type | Meaning |
| --- | --- | --- |
| `albedo` | RGB, linear ACEScg | Diffuse colour |
| `roughness` | 0..1 | Perceptual GGX roughness |
| `specular` | 0..1 | 0.5 = 4% F0 (skin); metals use 1.0 and a dark albedo for now |
| `normal` | unit vector | Shading normal, stored in world rest space while painting and converted to each binding's frame on export |
| any extra | 0..1 | Free channels such as `melanin`, `hemoglobin` or `metallic`, written as `primvars:splatchar:<name>` |

Because splats are indexed, not mapped, painting is resolution-free in one sense (no seams, no texel density, no stretching across UV islands) and bound in another: detail cannot be finer than the splats. Fine detail is either splats (densify where you paint, later) or shading normals (already here).

Painting happens in the **rest pose** (the A-pose for characters). Because a splat keeps its index when the body moves, the paint follows every pose, stretch and jiggle for free.

## Pieces

### Layers

A Substance-style stack, evaluated bottom to top over a base:

- **Fill layer**: each channel is a constant, a procedural (3D noise between two values), or a triplanar image.
- **Paint layer**: per-splat values set by brush strokes. Unpainted splats are transparent.
- Each layer has an opacity, a blend mode per channel (`normal`, `multiply`, `add`, `screen`, `overlay`; normals use `normal` or `detail`, which tilts the normal below), and a switch per channel, so a layer can change only roughness, for example.
- Layer data is non-destructive: the stack and painted arrays are saved in the project; the base channels are never overwritten until you **apply**.

### Masks

Each layer has a mask stack, multiplied, added, subtracted, or combined by min or max, Substance-style:

- `paint`: per-splat values from the brush.
- `curvature`: convex edges (positive) or concave creases (negative), from the bake.
- `ao`: ambient occlusion from the bake (cavities and dirt).
- `noise`: 3D fractal noise at a scale in metres.
- `height`: gradient along an axis (dirt rising from the floor, tan lines).
- `facing`: how much the surface faces a direction (dust on top, snow, sun-fade).
- `region`: inside a sphere or box (a quick selection without painting).

Every generator goes through **levels** (low, high, contrast, invert), the knob that does most of the work in Substance's generators.

### Smart materials

A smart material is a saved list of layers with their masks, as JSON, that adapts to whatever it is applied to because its masks come from the bakes. Built in:

- `skin_base`: skin tone with subtle mottling, redness in creases (AO), shinier on convex areas.
- `painted_metal_worn`: steel under paint, paint worn off convex edges with noise breaking up the wear (a gun or prop).
- `bare_steel`, `rust`, `dust` (on upward faces), `dirt_cavities`.

Users save their own from any layer stack (`save_smart_material`).

### Brushes

- **Paint brush**: screen-space radius, strength, falloff; paints colour into the active layer's active channel, or into its mask. Only **visible** splats are hit: the brush builds a small depth buffer from the splats themselves, so it does not paint through the body. No proxy mesh is needed.
- **Stencil (projection) brush**: an image laid over the viewport; strokes copy its colour onto the splats under them, as in Substance's stencil projection.
- **Project from view**: projects a whole image (a concept painting, an AI-made texture, a photo) through the current view onto every visible splat, weighted by how directly each splat faces the camera. Run from several views to cover a character, the quick, lighting-unaware cousin of `fit_appearance` (use that one when the image has real lighting to remove).
- **Triplanar fill**: tiles an image onto splats by position and normal, the no-UV way to put a fabric or metal texture on a whole object.

### Bakes

Splats have no mesh, so the bakes work on a voxel grid built from the splats. Both need outward normals; splats imported from a PLY get them oriented by casting short rays both ways along each normal (inside a closed surface they hit the far wall), which gets 98.6% right on the demo prop after random flips.

- **Curvature**: divergence of the splat normal field, sampled at each splat. Positive on convex edges, negative in creases. Scale-aware: the blur radius sets how broad an "edge" is.
- **Ambient occlusion**: rays from each splat over the hemisphere, marched through an occupancy grid of the splats.
- **Thickness** (later): for subsurface scattering, once the renderer has it.

Bakes run in the rest pose, once, and are saved with the project.

### Export

- **Apply to package** (`paint_apply`): evaluates the stack and publishes a new character package version with the new albedo, roughness, specular, normals and extra channels. Triangle-bound splats store the normal in their triangle frame (`primvars:splatchar:normal`, as now). Sheet-bound splats (format v0.2) have no normal attribute yet: the painter writes `paint_normal_t/b/n` extras in the splat's rest frame, and the format should adopt a proper `normal` for sheet splats in v0.3.
- **PLY** (`paint_export_ply`): the common 3DGS PLY with albedo as the degree-0 colour, so any splat viewer shows it.
- **Project file** (`.splatpaint.npz`): positions, frames, bakes, the base channels, the layer stack (JSON) and painted arrays. Both the Blender add-on and the command line read and write it, so an artist and an agent can take turns on the same file.

## How the pieces fit

```
character package (USD) --paint_new--> project.splatpaint.npz <--> Blender add-on (artist)
        any 3DGS .ply  ---/                   |      ^
                                              |      +--- paint_* commands (CLI / MCP, an agent)
                                              v
                                 paint_apply -> new package version   |  paint_export_ply -> .ply
```

The engine is plain numpy so the same code runs in Blender's bundled Python, in CI and on the MCP server. The add-on zip carries its own copy of `src/splatchar/paint` (minus `commands.py`). Blender has no USD Python module (`pxr`) in its add-on environment, which is why the add-on talks to packages through the project file and the commands, not directly.

## The Blender add-on

Blender 5.3 or newer (tested on 5.3.1). It builds on Blender 5.3's native Gaussian splats: a point cloud of type `GAUSSIAN_SPLAT` with `position`, `scale`, `rotation` and `radiance:base` (the degree-0 colour plus opacity), drawn by Workbench, EEVEE and Cycles. The add-on writes the channel being viewed into `radiance:base`, so the viewport and renders show the paint without a custom renderer. Any splat point cloud works: Blender's own PLY/SPZ/USD import, a `.splatpaint.npz` project, a 3DGS `.ply`, or the built-in demo prop. Install `dist/splat_painter-<version>.zip` (built by `scripts/build_blender_addon.py`) from Preferences. Panels in the 3D view sidebar (tab **Splat Paint**):

- **Layers**: list with add fill, add paint, add smart material, delete, reorder, visibility, opacity, blend.
- **Layer**: channel values and switches; mask stack with add generator, levels and invert.
- **Brush**: mode (colour, value, stencil, erase, mask reveal, mask hide), radius, strength, hardness; **Paint Splats** starts a modal brush (left mouse paints, `[` `]` radius, Ctrl+Z undoes a stroke, Esc finishes). Python add-ons cannot add Sculpt Mode brushes, so this is a modal operator, like other custom-brush add-ons.
- **Bake**: curvature and AO.
- **View**: which channel the viewport shows (final albedo, roughness, specular, normal, a mask, curvature, AO).
- **Project and export**: project image from view, save project, export PLY.

An AI agent drives the same thing two ways: through `splatchar-mcp` (the `paint_*` tools on project files, no Blender needed), or through a Blender MCP server calling the add-on's operators (`bpy.ops.splatpaint.*`), exactly as an artist would.

## Free tools only

Everything is GPL-3.0-or-later and uses only numpy and Blender. Inspirations whose ideas (not code) are used: Adobe Substance 3D Painter (layer/mask/generator model), ArmorPaint (open-source painter, zlib), Blender's own texture paint. No Substance file formats are read or written.

## Would people use it?

Texture artists already think in layers, masks and generators, so the model is familiar; the new parts are no UVs and no seams. What they will miss at first is resolution: a 4K texture holds more detail than a splat character holds splats, so fine detail must live in shading normals or come from densifying where painted (next). For a pipeline where characters are captured or fitted from images, the painter is the touch-up and stylisation tool on top of `fit_appearance`, which matches how Substance is used on scanned assets. For props (a gun, a crate) the smart materials with edge wear and cavity dirt are the main value.

## Next

- Densify-on-paint: split splats under strokes finer than the splats.
- GPU brush for million-splat characters (the numpy brush is fine to a few hundred thousand splats).
- Relit viewport preview through the phase 4 shading. Blender's native splat shading is emissive, so the viewport shows channels, not lit results (option B or C in docs/research/blender-sculpting.md).
- Paint on a posed character: strokes map to rest-space splats through the binding (the add-on paints in the rest pose now).
- Thickness bake and subsurface once the renderer has SSS.
