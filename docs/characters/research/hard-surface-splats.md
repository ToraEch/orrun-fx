# Hard-surface objects as splats: props, weapons and vehicles

Research note, 12 December 2026. Not built yet; this proposes how to do it and judges whether it is worth doing.

## Summary

Hard objects should be **converted to splats, not modeled as splats**. The source of truth for a gun, a sword or a car stays a polygon mesh or an SDF (signed distance field) CSG tree. A converter turns it into 2D Gaussian surfels carrying PBR material, with extra-small surfels along creases so edges stay sharp. The surfels hang off one rigid transform, so attaching a prop to a hand is a parent constraint plus a grip pose, and the prop's SDF becomes a collider that the skin sheet presses against.

Almost everything needed already exists in this repo or in free tools: the field and surface code that seeds skin surfels, the phase 4 material and renderer, the fitting from synthetic renders, and gsplat. Two things are missing. The first is **metal**: the phase 4 material is dielectric only, with a scalar `specular` for a 4% F0. It needs a coloured F0 and sharp environment reflections. The second is **crease-aware surfel seeding**.

Would people use it? Not as a replacement for polygon props. Polygons win for props in games, CAD precision, file size and engines. Splat props earn their place in three cases: when the character is a splat character and the prop must sit in the same render with matching lighting and anti-aliasing; when the prop comes from a scan or a splat-native generator; and in offline or VR shots that already render splats. So the recommendation is a small converter and an attachment system, about a week of work. A splat-native hard-surface modeler is not recommended.

## Why hard surfaces are hard for splats

- **Soft edges.** A Gaussian has no hard boundary. A surfel that straddles a 90 degree edge overhangs it, so edges look rounded or fuzzy up close. Research that wants hard edges changes the primitive: [3D Convex Splatting](https://orbi.uliege.be/bitstream/2268/324936/1/Held20253DConvex.pdf) (CVPR 2025) uses smooth convexes, and [Triangle Splatting](https://arxiv.org/html/2505.19175v1) and [Triangle Splatting+](https://arxiv.org/html/2509.25122v1) (2025) end with opaque triangles that load into game engines. They are good on edges, but they are reconstruction methods for captured scenes and give up the soft splat look that skin needs.
- **Flat surfaces.** 3D Gaussians make lumpy planes. 2D surfels lie exactly in a plane, so a flat panel is exactly flat with an exact normal, which is one reason this project already chose 2DGS.
- **Metal and gloss.** Most prop materials are metal, paint, plastic or glass. Splats that store view-dependent colour (spherical harmonics) bake reflections in, and those do not move when the object turns. Relightable glossy splats need a material and an environment lookup. [Spec-Gloss Surfels](https://arxiv.org/html/2510.02069v3) (2025) does this on 2D surfels: per surfel it stores diffuse albedo, an RGB specular F0, roughness and a normal, shaded with split-sum image-based lighting from a prefiltered cubemap. It beats metallic-roughness parameterisations on glossy objects, but it still fails on mirror finishes. [RGS-DR](https://arxiv.org/html/2504.18468v4) does deferred reflections in 2DGS.
- **Glass.** Transparent and refractive parts (scopes, windscreens, headlights) remain weak in every splat method found, Triangle Splatting+ included. These stay as small mesh parts or are faked.
- **No capture.** Props in a film or game are designed, not photographed, so the splats must come from something an artist made.

## Authoring routes with no photo

Ranked by how well each fits this project.

| Route | How | Fits when | Status of tools |
| --- | --- | --- | --- |
| 1. Mesh to splats (main route) | Sample the mesh triangles directly, write one surfel per sample with the material read from its PBR textures; no training | Any polygon prop: Blender models, free kits, CAD exports, AI meshes | [Mesh2Splat](https://radiancefields.com/mesh2splat-instant-3d-mesh-conversion-to-3d-gaussian-splatting) (EA SEED, 2025) converts in under 0.5 ms on the GPU ([paper](https://www.arxiv.org/pdf/2502.07754); licence described as permissive, to check). [Gaussian Splat Patch](https://radiancefields.com/gaussian-splat-patch-turns-blender-meshes-into-splats) 0.2 (GPL-3.0-or-later, Nov 2026) bakes Blender materials and writes one flat splat per texel. PlayCanvas [GsplatMesh](https://developer.playcanvas.com/user-manual/gaussian-splatting/building/procedural-splats/mesh/) does the same in the browser. All three bake colour, not a relightable material |
| 2. Fit to synthetic renders | Render the mesh from known cameras in flat light, then run our `fit_appearance` | When the mesh has detail that the direct conversion misses (procedural shaders, displacement) | Already built in phase 4; Houdini 22 does the same with [Karma renders](https://www.sidefx.com/docs/houdini/ml/train_solutions/ml_traingsplatsfromkarma.html) |
| 3. SDF and CSG modeling | A tree of primitives (box, cylinder, rounded box, chamfer, extrusion), hard booleans (min, max) and smooth blends; surfels seeded on the zero isosurface | Procedural and agent-built props, quick variants, blockouts | Our own field code (anatomy field, surface extraction, skin sheet) already does this for muscles. [Gaussian Sculpting](https://gamedev.net/news/5040-gaussian-sculpting-end-to-end-controllable-surface-reconstruction-via-field/) (Aug 2026) ties Gaussians to an evolving SDF, which is the same idea in reconstruction |
| 4. Text or image to 3D | Generate a mesh with PBR materials, then route 1 | Concepts, background props, fast variants | [TRELLIS.2](https://huggingface.co/microsoft/trellis.2-4b) (Microsoft, MIT) outputs a GLB mesh with PBR materials. [TRELLIS](https://github.com/microsoft/TRELLIS) (MIT) also outputs 3D Gaussians, but two of its submodules have their own licences. [TripoSplat](https://wavespeed.ai/blog/ja/posts/triposplat-vs-hunyuan-3d/) (VAST, MIT, May 2026) outputs up to 262,144 3D Gaussians directly, with baked lighting and no material |
| 5. Scan | Photogrammetry to 3DGS, then convert to 2D surfels and delight | Real props only | Outside "no photo"; listed for completeness |

Notes on the choice:

- **Route 1 is the backbone** because the mesh already knows everything a splat converter needs: exact normals, exact creases (from the dihedral angle between faces), and the PBR material. Splat generators throw that away and must guess it back.
- **Prefer mesh-output generators over splat-output ones.** TripoSplat's splats look good straight away, but they are 3D Gaussians with lighting baked in and no material, so they would need delighting and re-seeding as surfels before they could relight. TRELLIS.2's mesh with PBR goes through route 1 and comes out relightable. Each model passes the fail-closed licence gate before use: TRELLIS.2 and TripoSplat are MIT, but dependencies must be checked one by one (nvdiffrast and Inria's diff-gaussian-rasterization are non-commercial). Tencent's [Hunyuan3D licence](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE) excludes the EU, the UK and South Korea, so it fails the gate.
- **Route 3 is the agent route.** A CSG tree is short, readable text, so an agent can write one through MCP, render it, look and edit, the same loop it uses for muscles. It is also the only route where the prop has an exact SDF for free, which attachment and contact use (below).

## Sharp edges and flat surfaces with 2D surfels

Plan, in order of cost. Build the first step, measure, and go further only if the gate fails.

1. **Crease-aware seeding (build first).** Find crease lines: from the mesh, edges with a dihedral angle above a threshold (30 degrees, for example); from an SDF, places where a hard min or max switches operand, where the two operands' gradients disagree. Along a crease, place thin surfels stretched along the edge and very narrow across it, with their centre set in from the edge by about one across-edge sigma, so nothing overhangs. Away from creases, surfel size follows curvature and texture detail: large on flat panels, small on knurling and engraving. This is how Gaussian Splat Patch's `margin` and PlayCanvas's 0.65 margin keep splats off triangle edges, done adaptively.
2. **Clipped surfels.** Give each crease surfel a clip line in its own tangent frame and zero its opacity past it, so a surfel can sit right up to an edge. This needs a change in the rasterizer: gsplat would need a small custom kernel, or a bounded kernel such as [Deformable Beta Splatting](https://arxiv.org/html/2501.18630) could be used.
3. **Exact normals, not fitted.** Normals come from the mesh or the SDF gradient, never from optimisation, so flat panels shade flat and edges catch a crisp highlight. Bevels the modeler made stay as real geometry; tiny bevels can be faked by bending the shading normal in the crease surfels.

**Splat budget.** One surfel per 2 mm of spacing is close to Gaussian Splat Patch's default of 1/400 of the object's size. At that spacing:

| Object | Surface area (approx.) | Surfels at 2 mm | At 1 mm (hero close-up) |
| --- | --- | --- | --- |
| Pistol | 0.06 m² | about 15,000 | about 60,000 |
| Rifle | 0.25 m² | about 60,000 | about 250,000 |
| Body (for comparison) | about 1.9 m² | 200,000 in phase 1 | |
| Car | about 20 m² | about 5 million | 20 million |

Hand props are cheap next to the body. Vehicles are not: a car costs as much as 25 characters at hero density. They need distance-based detail levels, adaptive density (large surfels on flat body panels), or to stay as meshes.

## Material, PBR and relighting

The phase 4 model (see [appearance.md](../appearance.md)) is per-splat albedo, roughness, scalar specular and normal, with Lambert plus GGX shading. Lighting is nine spherical-harmonic coefficients plus directional suns. That covers paint, plastic, rubber and wood. Props need four additions:

| Addition | Why | Proposal |
| --- | --- | --- |
| Coloured F0 | Metals have coloured specular and no diffuse | Add `splatchar:specularColor` (RGB F0, linear ACEScg), the spec-gloss form that Spec-Gloss Surfels argues for. glTF metallic-roughness converts exactly: `albedo = baseColor * (1 - metallic)`, `F0 = lerp(0.04, baseColor, metallic)`. Skin keeps the scalar `specular` |
| Sharp reflections | Nine SH coefficients cannot reflect an HDRI in polished steel | Split-sum image-based lighting: a GGX-prefiltered cubemap mip chain looked up by roughness, as Spec-Gloss Surfels does. The HDRI splitting in phase 4 already loads the map |
| Emission | Lights, screens, muzzle flash | `splatchar:emission` (RGB, linear) |
| Shadows | The prop shadows the hand and the hand shadows the grip | Already an open phase 4 item; props make it more urgent |

Optional later: anisotropic roughness for brushed metal and clearcoat for car paint. Glass and other transmissive parts are not handled; keep them as mesh parts composited by depth, or fake them.

**Relight gate for props:** the same three-HDRI check as the character, plus one polished-metal prop under a rotating HDRI. Reflections must move with the environment, not with the object. Compare against a path-traced render of the source mesh, so the reference is exact.

## Attaching props to a character's hands

A rigid prop is the easy case for splats: every surfel moves by one transform, so there is no simulation and no per-splat binding.

- **Sockets.** A prop package defines named frames: `grip`, `support` (second hand), `muzzle`, `holster`. The character defines matching frames on joints (right palm, left palm, hip). Attaching sets the prop transform each frame to `joint world transform × hand socket × inverse(prop socket)`. Switching parent (draw from a holster, drop, hand-off) changes the joint without a jump.
- **Grip.** Fingers come from a grip-pose library (power grip, pistol grip, pinch) and are then refined by IK, which pulls fingertip contact points onto the prop's surface along its SDF. Two-handed weapons drive from the primary hand and solve the support hand by IK to the `support` socket.
- **Contact, where this project is unusually strong.** The prop's SDF (exact from route 3, computed from the mesh otherwise) joins the anatomy field as a collider. Skin-sheet particles are pushed outside it, so palm and finger flesh visibly compresses around a handle instead of passing through it. Polygon pipelines usually fake this with corrective shapes. Research on hand-object splats ([Interaction-Aware 4D Gaussian Splatting](https://arxiv.org/html/2511.14540v1), 2025) only reconstructs captured grasps with loose rotation and contact losses; it does not author them.
- **Vehicles invert the relationship.** The character attaches to a seat socket on the vehicle, and hands attach to the wheel by IK.

**Exporting is easy.** Because a prop is a ParticleField prim under an animated `Xform`, it plays in any USD app and as static glTF `KHR_gaussian_splatting` with an animated node, with none of the skinned-splat format gaps that characters have.

## Sculpting: sculpt a field, see splats

A sculpting workflow (Blender sculpt mode, ZBrush-style brushes) is worth supporting, in one specific form.

- **Splats are not unlimited resolution by themselves.** Detail is capped by splat count, just as a sculpt is capped by polygon count. Moving splats with a brush also opens gaps, because splats have no connectivity. That is the problem our skin sheet exists to solve.
- **The field is the resolution-free part.** Sculpt into an SDF (brushes add, subtract, smooth and crease the distance field, stored sparsely so detail costs memory only where it is), then seed surfels on its surface at whatever density the shot needs. That decouples the sculpt from the display resolution. A close-up gets more surfels without resculpting, and a background shot gets fewer. This is how SDF sculpting tools such as Adobe Medium and Womp already work, and it is the same machinery as our muscle field and skin sheet.
- **It suits organic and damaged surfaces more than clean hard surfaces:** creatures, armour wear, dents, battle damage, cast or forged metal, rock. Clean machined parts still come out better from booleans and bevels (route 1 or 3).
- **Material paints on in the same pass,** because surfels carry albedo, roughness and F0 with no UVs to unwrap after sculpting.

So the recommendation stays "no splat-native hard-surface modeler", but an SDF sculpt mode with live splat display is a good candidate tool. It also fits the separate material-painter idea.

## Format and commands

- **Prop package.** The same versioned USD package layout as a character: `prop.usda` with an OpenUSD `ParticleField3DGaussianSplat` prim, the new material primvars, sockets as `Xform` prims, the source (mesh path or CSG tree) and an SDF or proxy mesh tagged as a collider. A character references props, and attachment is stored as `splatchar:attach:joint`, `splatchar:attach:socket` and an offset.
- **MCP commands**, on the same command API as the character, so agents and people use the same door:
  - `import_prop(path)`, `create_prop_sdf(tree)`, `convert_prop_to_splats(spacing, crease_angle)`
  - `add_socket(prop, name, frame)`, `attach_prop(prop, joint, socket)`, `set_grip(hand, prop, pose)`
  - `render` and `validate`, as before
- **Validator rules for props:** scale is plausible in metres; every attach names an existing socket; no skin-sheet particle sits inside the prop's SDF after contact; material values are in range (F0 between 0.02 and 1, no albedo on pure metal); crease surfels do not overhang their edge.

## Free tools to use

| Tool | Licence | Use |
| --- | --- | --- |
| Blender 5.3 (release due 10 Nov 2026) | GPL | [Native splats](https://digitalproduction.com/2026/09/22/blender-5-3-brings-gaussian-splats-home/): imports PLY, SPZ and USD ParticleField, renders in EEVEE and Cycles, Geometry Nodes access; no splat export yet. Where artists model the source mesh |
| Gaussian Splat Patch 0.2 | GPL-3.0-or-later | Mesh-to-splat reference inside Blender; its texel-per-splat bake is a baseline to beat |
| gsplat | Apache-2.0 | Our renderer and fitter; needs the split-sum lookup and, later, a clip-line kernel |
| Mesh2Splat (EA SEED) | Permissive, exact licence to check | Reference for direct GPU conversion |
| TRELLIS.2 | MIT (check dependencies) | Image to PBR mesh, then route 1 |
| TripoSplat | MIT | Image to 3D Gaussians; concept or background props only |
| Poly Haven models | CC0 | Free, commercial-safe test props with PBR textures |
| Houdini 22 | Paid | Reference only, as for the character pipeline |

## Would people use this over polygons?

| Use | Splats or polygons | Why |
| --- | --- | --- |
| Props held by a splat hero character in film, cinematics or VR | **Splats** | One renderer, one lighting model, matched anti-aliasing and depth. Compositing a mesh prop into a splat character gives fringes where the hand overlaps the grip, because splat edges are semi-transparent. Contact compression works in both directions |
| Scanned real props (a real rifle, a real helmet) | **Splats** | Splats are where scans already live |
| Splat-generated background props in splat scenes | **Splats** | No conversion step |
| Game-ready props, interactive weapons | **Polygons** | Engines, physics colliders, LOD, decals, tiny files; splat props are larger and cost more to draw |
| CAD-precise or product shots with mirror finishes and glass | **Polygons** | Mirror and transmission stay weak in splats |
| Large vehicles and environments | **Polygons**, or splats only at a distance | Millions of surfels per vehicle |
| Modeling the object in the first place | **Polygons or SDF** | Hard-surface modelers are mature and free; a splat-native modeler would recreate them badly. Convert at the end |

So the converter is worth building because the hero-character case needs it: a splat character holding a polygon gun undercuts the whole look. A splat modeler is not worth building. For the scorecard: props do not change the character rows; if a row is added for hard-surface props, polygons lead for non-hero and the hero row is open until the composite-versus-native test below is run.

## Proposed experiments

Small enough to fit after phase 4. Each has a gate.

1. **Convert a prop.** Take a CC0 Poly Haven prop with metal parts and convert it with crease-aware seeding, the coloured F0 and the split-sum lookup. Gate: edge spread no more than 1 pixel wider than the path-traced mesh reference at 1080p in close-up; the three-HDRI relight check passes; reflections on metal track the environment.
2. **Hold it.** Attach it to the MHR right hand with a pistol grip on the field-riding skin, then animate a draw and aim. Gate: no skin-sheet particle inside the prop's SDF; visible palm compression; no pop on parent switches.
3. **Native versus composite.** Render the same hand and prop both ways, native splats and a mesh composited by depth. Gate: a blind A/B by three viewers. This settles whether the converter is worth maintaining.
4. **Agent-built prop.** An agent builds a simple prop (a knife or a flashlight) from a text brief through `create_prop_sdf`, checking its work with `render` and `validate`. Gate: done with no human edits.

## Related

- The rest-space painting and material work also feeds the separate idea of a Substance Painter-style material painter for splats. Prop surfels carry the same material primvars, so one painter would serve skin and props.
- [research-and-roadmap.md](../research-and-roadmap.md), [appearance.md](../appearance.md), [format/character-package.md](../format/character-package.md).

## Sources

- [3D Convex Splatting](https://orbi.uliege.be/bitstream/2268/324936/1/Held20253DConvex.pdf) (Held et al., CVPR 2025)
- [Triangle Splatting](https://arxiv.org/html/2505.19175v1) and [Triangle Splatting+](https://arxiv.org/html/2509.25122v1) (2025)
- [Spec-Gloss Surfels and Normal-Diffuse Priors for Relightable Glossy Objects](https://arxiv.org/html/2510.02069v3) (2025)
- [RGS-DR: Deferred Reflections and Residual Shading in 2D Gaussian Splatting](https://arxiv.org/html/2504.18468v4) (2025)
- [Deformable Beta Splatting](https://arxiv.org/html/2501.18630) (2025)
- [Mesh2Splat: instant mesh to 3DGS conversion](https://radiancefields.com/mesh2splat-instant-3d-mesh-conversion-to-3d-gaussian-splatting) (EA SEED; [paper](https://www.arxiv.org/pdf/2502.07754))
- [Gaussian Splat Patch turns Blender meshes into splats](https://radiancefields.com/gaussian-splat-patch-turns-blender-meshes-into-splats) (Radiance Fields, Nov 2026)
- [PlayCanvas GsplatMesh: procedural splats from meshes](https://developer.playcanvas.com/user-manual/gaussian-splatting/building/procedural-splats/mesh/)
- [Gaussian Sculpting: controllable surface reconstruction via field](https://gamedev.net/news/5040-gaussian-sculpting-end-to-end-controllable-surface-reconstruction-via-field/) (Aug 2026)
- [TRELLIS.2 model card](https://huggingface.co/microsoft/trellis.2-4b) and [TRELLIS](https://github.com/microsoft/TRELLIS) (Microsoft)
- [TripoSplat vs Hunyuan 3D](https://wavespeed.ai/blog/ja/posts/triposplat-vs-hunyuan-3d/) (WaveSpeedAI, June 2026; a vendor blog)
- [Houdini 22 Gaussian splats](https://www.sidefx.com/products/whats-new-in-h22/gaussian-splats/) and [training splats from Karma](https://www.sidefx.com/docs/houdini/ml/train_solutions/ml_traingsplatsfromkarma.html) (SideFX)
- [Blender 5.3 brings Gaussian splats home](https://digitalproduction.com/2026/09/22/blender-5-3-brings-gaussian-splats-home/) (Digital Production)
- [Tencent Hunyuan 3D 2.0 community licence](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE)
- [Interaction-Aware 4D Gaussian Splatting for Dynamic Hand-Object Interaction Reconstruction](https://arxiv.org/html/2511.14540v1) (2025)
