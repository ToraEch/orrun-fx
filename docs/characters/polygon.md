# Polygon output: characters as meshes in Cycles

*Polygon track (P), phase P1. The mesh is today's default hero output; the splat output rides the same skin sheet.*

## How the mesh moves

The flesh solver never sees the mesh. It moves the **skin sheet** (particles that ride the
muscle-and-fat field: slide, fat sag, jiggle, rigid implants). The render mesh follows the sheet:

| Step | Where | What it does |
| --- | --- | --- |
| Bind (once) | `splatchar.polymesh.bind_mesh` | Each vertex hangs from the same-side sheet particles within 1.8 particle spacings, with smooth (Wendland) weights. |
| Pose (per frame) | `MeshPoser` (Warp), `pose_mesh` (numpy) | Fits the sheet's local deformation around the vertex (moving least squares in the tangent plane, plus the turn of the field normal) and applies it to the vertex's rest offset. Fixed topology and UVs, so nothing flickers. |
| Creases | `untangle` | Triangles that fold over against the linear-blend-skinned mesh get the sheet's offset from skinning replaced by a harmonic blend from the surrounding offsets (smooth, no seam); what still folds is pinned to skinning. |
| Implants | `push_out_of_cylinders` | Mesh vertices that were outside a rigid part at rest are kept out of it. |
| Look | `bake_textures` | Surfel albedo, roughness and specular baked once into UDIM textures on the mesh's UVs (albedo 8-bit sRGB in Rec.709 primaries, the rest 16-bit non-colour). |
| Cache | `splatchar.mesh_cache.MeshCacheWriter` | USD: `/World/<Name>/Skin` (points per frame, `orrunfx:collider`, `insideout:collider`), `Implants/<part>`, `/World/Cameras/*`, plus `<cache>.look.json`. |
| Render | `orrunfx-blender cache.usdc --camera face` | A portrait studio: random-walk skin subsurface (Jensen skin1 radii), UDIM textures, steel implants, key, fill and rim softboxes. |

Two things that were wrong at first and why:

- **Reference normals.** The solver reports the field gradient as the skin normal. It differs from the
  mesh normals the sheet was seeded with by tens of degrees at lips and ears. Posing against the mesh
  normals moved vertices there by up to 20 mm even at rest. `bind_mesh(..., sheet_normals=pose_skin(ch, None).normals)`
  makes the rest pose exact.
- **Nearest-k weights.** Weights from the k nearest particles jump where the k-th neighbour changes. On a
  mesh finer than the sheet (MHR LOD 0: about 3 mm edges on a 6 mm sheet) those jumps folded hundreds
  of triangles. Radius weights vary continuously.

## Gate A

`packages/splatchar/scripts/poly_gate.py`, run on a 4090 pod by `.github/workflows/char-gpu-poly.yml`
(PR label `char-gpu-poly`). The go/no-go hero (Z-Anatomy field body on MHR, rigid neck plug), MHR LOD 0
(73,639 vertices, 147,274 triangles) carried by the sheet through 48 frames: rest, into the extreme pose
(elbow 120, hip 90, knee 110 degrees, neck extended against the plug) and back. Renders and the report are
committed to `docs/characters/images/poly/`.

| Target | Result |
| --- | --- |
| Renders in Cycles through `orrunfx-blender` | see the pod run |
| Skin-to-implant clipping under 0.5 mm | CPU run (LOD 1 and 0, 24 frames): 0 mm after the push-out; 3.2 mm before it, all on crease-fallback vertices; the polygon twin (plain skinning) 4.7 mm |
| A 200k-triangle hero mesh writes under 0.5 s a frame | 147k triangles: 4.5 ms a frame to a `.usdc` (CPU run) |

Known limits: the crease fallback leans on linear blend skinning in self-contact creases (groin at 90
degrees of hip flexion, under the chin), which is no better than skinning there; real contact between
skin surfaces is later work (M3, two-way). The look is a procedural stand-in until P2.
