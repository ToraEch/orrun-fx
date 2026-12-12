# Character package format, v0.2

Status: draft, 12 December 2026 (v0.2 adds field-riding skin: the skin sheet and sheet-bound splats; v0.1 packages still read). The code in `src/splatchar/` is the reference: `package.py` writes and reads it, `validate.py` checks it, and `splats.py` defines the splat binding maths. Where this page and the code disagree, the tests decide and this page is fixed.

## Why it looks like this

Choices are made for the best splat character first. InsideOut's package layout is kept only where it is also the right choice for splats, and an adapter to its files can come later.

| Choice | Why it is best for splats | Shared with InsideOut |
| --- | --- | --- |
| OpenUSD, one folder per version | OpenUSD 26.03 has native Gaussian splat prims (`ParticleField`); layers let anatomy, splats and looks change separately | Yes |
| Metres, Z up, character faces -Y, left on +X | Physical units for simulation and lighting; any body model is converted on load | Yes |
| A-pose rest | Least skin stretch at the shoulders, so splats bound at rest need the least redistribution | Yes |
| Skin splats are 2D Gaussian surfels | Surfels have a real normal, so they relight and stay in the skin under deformation (2DGS, GTAvatar). 3D Gaussians only for hair and fuzz | No (polygons) |
| Splats bound to body triangles in rest space | No UVs; posing is exact and cheap; density can follow stretch | No |
| Body model is recorded, not fixed | MHR is the planned default (dense LODs, skeleton separate from shape, Apache-2.0); Anny and creatures stay possible | InsideOut uses Anny |
| Linear values: scales in metres, opacity 0..1, albedo in linear ACEScg | No log or logit conversions to get wrong between tools; same colour space as InsideOut textures | Colour space shared |

## Folder layout

```
<Name>/
  versions.json            every publish: number, date, note, breaking changes, fingerprint
  <name>_v003/
    <name>.usda            root: format, body model, measurements; sublayers the rest
    geo.usda               body mesh (rest pose) and collision proxy
    rig.usda               UsdSkel skeleton and skin weights
    anatomy.usda           muscles; fat thickness on the body          (optional)
    splats.usdc            skin surfels and fuzz Gaussians, binary     (optional; .usda in v0.1)
    looks.usda             appearance sources, e.g. UDIM textures       (optional, not written yet)
```

- `<Name>` is a valid USD prim name; `<name>` is its snake_case slug (`HeroA` gives `hero_a`).
- A version folder is never edited after it is written. Writing is atomic: the folder appears under its real name only when every file is written.
- Every layer sets `metersPerUnit = 1`, `upAxis = "Z"`, `timeCodesPerSecond = 24` and `defaultPrim = "<Name>"`.

## Prims

| Prim | Type | Contents |
| --- | --- | --- |
| `/<Name>` | `SkelRoot`, kind `component` | `splatchar:format = "splatchar.package/1"`, `splatchar:formatVersion`, `splatchar:version`, `splatchar:source`, `splatchar:restPose = "A-pose"`, `splatchar:bodyModel` (`mhr`, `anny`, `stub`, `custom`), `splatchar:bodyPlan` (`human` or `creature`, optional, default `human`), `insideout:measure:*` (height_cm, mass_kg, ...) |
| `/<Name>/Geo/Body` | `Mesh` | Rest-pose points, any polygon faces, right-handed, no subdivision. `primvars:st` only if UDIM sources are used; splats never need UVs. `primvars:splatchar:fatThickness` (float, vertex, metres) from the anatomy layer |
| `/<Name>/Geo/Body_Proxy` | `Mesh`, inherits `Body` | `purpose = "proxy"`, `insideout:collider = true`, `insideout:proxyOf = "Body"`. Orrun FX collides cloth with it |
| `/<Name>/Skel` | `Skeleton` | Joints as slash paths of sanitised names, parents first; world-space `bindTransforms`; parent-relative `restTransforms`; `insideout:jointNames` keeps the original names (`upperarm01.L`) |
| `/<Name>/Geo/Body` (rig layer) | `SkelBindingAPI` | `skel:skeleton`, identity `geomBindTransform`, `jointIndices` and `jointWeights` with up to 8 influences per point, summing to 1 |
| `/<Name>/Anatomy/Muscles/<muscle>` | `Scope` | See Muscles below |
| `/<Name>/Anatomy/Joints/<joint>` | `Scope` | Optional. Degrees of freedom and limits, see Joints below |
| `/<Name>/Geo/SkinSheet` | `Points`, purpose `guide` | v0.2 field-riding skin particles, see Skin sheet below |
| `/<Name>/Anatomy/Organs/<organ>` | `Scope` | Optional. Soft volumes under the muscles, see Organs below |
| `/<Name>/Anatomy/Fat` | `Scope` | Optional. Fat layer of the field body, see Fat below |
| `/<Name>/Splats/Skin` | `ParticleField` with `ParticleFieldKernelGaussianSurfletAPI` | Skin surfels, see Splats below |
| `/<Name>/Splats/Fuzz` | `ParticleField3DGaussianSplat` | Full 3D Gaussians for vellus hair, fuzz, lashes; same binding primvars |

## Skeleton

- Joint names come from the body model and are recorded in `splatchar:bodyModel`. For `anny`, the 104 joints in `src/splatchar/data/anny_skeleton.json` (Anny's default rig, CC0 data, the same set InsideOut builds). For `mhr`, MHR's own 127 joints (`body_world`, `root`, `l_uparm`, ...) in MHR's order, read from its `rig.npz` by `src/splatchar/mhr.py`; bind matrices are MHR's inverse bind pose, inverted and converted to metres and Z up.
- Names are sanitised for USD by replacing anything outside `[A-Za-z0-9_]` with `_` (`upperarm01.L` becomes `upperarm01_L`).
- Matrices are stored the USD way (row vectors). In our numpy code they are column-vector matrices, `M @ p`; the writer transposes.
- Creatures may add joints. The validator only warns about names outside the reference list.

## Muscles

Each muscle is a distance-field volume along a path from an origin, through optional via points, to an insertion, each a point fixed in a joint's local frame. The field, contraction and validator are described in [docs/anatomy/README.md](../anatomy/README.md).

| Attribute | Type | Meaning |
| --- | --- | --- |
| `splatchar:muscle:name` | string | Original name, e.g. `biceps_brachii.L` |
| `splatchar:muscle:origin`, `:insertion` | token | Joint paths in `/<Name>/Skel`; must differ |
| `splatchar:muscle:originOffset`, `:insertionOffset` | float3 | Metres, in the joint's bind frame |
| `splatchar:muscle:profile` | token | `fusiform`, `parallel`, `pennate`, `convergent`, `sphincter`, `custom` |
| `splatchar:muscle:radii` | float[] | Radius profile sampled evenly from origin to insertion, metres |
| `splatchar:muscle:restVolume` | float | Cubic metres; kept constant under contraction |
| `splatchar:muscle:blendRadius` | float | Smooth-union radius with neighbours, metres |
| `splatchar:muscle:group` | token | `flexor`, `extensor`, ... (informational; the validator measures actions from geometry) |
| `splatchar:muscle:tendonFraction` | float | Optional, default 0. Share of the rest length that is tendon, which does not stretch |
| `splatchar:muscle:viaJoints`, `:viaOffsets` | token[], float3[] | Optional. Via points the path bends through, in order: joint paths and metres in each joint's bind frame |

## Field detail

On the root prim. They say how many round cones each muscle gets in the field body.

| Attribute | Type | Meaning |
| --- | --- | --- |
| `splatchar:muscleSegments` | int | Round cones per muscle, evenly spaced along its path (default 10) |
| `splatchar:muscleTolerance` | float | Metres. When above 0, each muscle gets as few cones as keep its rest shape within this distance, and `muscleSegments` is ignored. The background level of detail uses 3 mm |

## Joints

Optional, one `Scope` per joint that moves or that needs bone geometry. Angles are degrees from the rest pose.

| Attribute | Type | Meaning |
| --- | --- | --- |
| `splatchar:joint:joint` | token | Joint path in `/<Name>/Skel` |
| `splatchar:joint:role` | token | `girdle`, `shoulder`, `elbow`, `forearm`, `wrist`, `hip`, `knee`, `ankle`, `spine`, `neck`, `finger`, `toe`, `other`; human limits and proportions are checked by role |
| `splatchar:joint:dofNames` | token[] | e.g. `flexion`, `abduction`, `internal_rotation`, `pronation`; a positive angle moves the way the name says |
| `splatchar:joint:dofAxes` | float3[] | Unit rotation axis per dof, in the joint's bind frame, right-hand rule |
| `splatchar:joint:dofMin`, `:dofMax` | float[] | Limits per dof, degrees from rest |
| `splatchar:joint:dofRest` | float[] | Anatomical-position angle of the rest pose per dof (A-pose shoulder abduction is 45) |
| `splatchar:joint:boneRadius` | float | Optional, metres; otherwise estimated from bone length |
| `splatchar:joint:extraSegments` | float3[] | Optional pairs of points (joint bind frame) for bone that is not a joint-to-child line, such as a scapula blade or sternum |
| `splatchar:joint:boneChainPoints`, `:boneChainRadii`, `:boneChainCounts` | float3[], float[], int[] | Optional real bone shapes: round-cone chains in the joint's bind frame, metres, with the number of points in each chain. When present they replace the joint-to-child bone (the full Z-Anatomy body uses them for every bone, rib and cartilage) |

## Organs

Each organ is a chain of round cones (one point = a sphere) fixed in one joint's frame. It is part of the field body.

| Attribute | Type | Meaning |
| --- | --- | --- |
| `splatchar:organ:name` | string | Original name, e.g. `lung.L` |
| `splatchar:organ:joint` | token | Joint path the organ rides on |
| `splatchar:organ:points` | float3[] | Chain points, metres, in the joint's bind frame |
| `splatchar:organ:radii` | float[] | Radius at each point, metres |
| `splatchar:organ:kind` | token | `cavity` (the body wall under the ribs), `lung`, `heart`, `liver`, `stomach`, `intestine`, `kidney`, `spleen`, `bladder`, `brain`, `muscle` (passive muscle tissue that moves no joint, such as face and hand muscles that sit on one bone), `other` |
| `splatchar:organ:density`, `:softness` | float | kg/m3, and 0 (rigid) to 1 (very soft): hints for the fat and skin simulation |
| `splatchar:organ:blendRadius` | float | Smooth-union radius with what came before, metres |

## Fat

The body's outer surface is every field row grown by its fat thickness, all blended by `skinBlend`. Thickness 0 marks a buried part (ribs inside the body wall, organs) that never shapes the skin.

| Attribute | Type | Meaning |
| --- | --- | --- |
| `splatchar:fat:default` | float | Metres, for any part not listed |
| `splatchar:fat:owners`, `:thickness` | string[], float[] | Thickness per part: a muscle name, `bone:<joint>` or `organ:<name>` |
| `splatchar:fat:rowOwners`, `:rowCounts`, `:rowThickness` | string[], int[], float[] | Optional, written by shape fitting: thickness per field row of a part, in row order |
| `splatchar:fat:skinBlend` | float | Smooth-union radius of the outer surface, metres |

## Splats

Every splat is bound to one triangle of the rest body. Positions, orientations and scales in the standard `ParticleField` attributes hold **rest-pose world values**, so any USD splat viewer shows the character in its A-pose. The binding primvars (interpolation `vertex`, one value per splat) say how to pose them.

| Primvar | Type | Meaning |
| --- | --- | --- |
| `splatchar:bind:triangle` | int3 | Body point indices (p0, p1, p2). Point indices, not face indices, so quads and n-gons need no triangulation rule |
| `splatchar:bind:barycentric` | float3 | Weights of p0, p1, p2; each >= 0, sum 1 |
| `splatchar:bind:offset` | float | Metres along the triangle normal |
| `splatchar:bind:localOrientation` | quatf | Rotation in the triangle frame |
| `splatchar:bind:localScale` | float3 | Standard deviations in metres in the splat's own axes; for surfels z is exactly 0 |
| `splatchar:albedo` | color3f | Linear ACEScg reflectance, no lighting baked in |
| `splatchar:roughness`, `splatchar:specular` | float | 0..1 (specular 0.5 means the usual 4% F0 for skin) |
| `splatchar:normal` | float3 | Optional shading normal in the triangle frame, unit; absent means (0, 0, 1) |
| `splatchar:melanin`, `splatchar:hemoglobin` | float | Optional layered-skin parameters |

Also on each splat prim: `splatchar:kernel` (`surfel` or `gaussian`), the relationship `splatchar:bind:body` to `Geo/Body`, `opacities` linear 0..1, and degree-0 `radiance:sphericalHarmonicsCoefficients` equal to the albedo as a flat-lit preview for viewers that cannot relight.

**Triangle frame.** For a triangle (p0, p1, p2): tangent `t = normalize(p1 - p0)`, normal `n = normalize((p1 - p0) x (p2 - p0))`, bitangent `b = n x t`. The frame matrix has columns (t, b, n).

**Posing.** Given posed body points with the same topology:

1. Position: `x = sum(bary_i * p_i') + offset * n'`.
2. Deformation gradient of the triangle: `F = [e1' e2' n'] [e1 e2 n]^-1`, where `e1 = p1 - p0`, `e2 = p2 - p0`.
3. Surfels: the two in-plane axes `F R0 s` are orthogonalised (polar decomposition); their lengths are the posed scales, z stays 0 and the normal is the posed skin normal.
4. 3D Gaussians: covariance `F R0 S S^T R0^T F^T`, as in PhysGaussian.
5. `stretch = sqrt(posed area / rest area)` per triangle drives density changes and compression wrinkles.

GPU and torch implementations (Warp, gsplat) must match `splatchar.splats.pose` within 1e-5 m.

## Skin sheet and field-riding splats (v0.2)

Skin can ride the anatomy field instead of a mesh. The skin is a sheet of particles with no faces: the fat and skin solver holds each one at its rest fat depth on the combined field of bones, muscles and fat, lets it slide along the surface, and pulls it back toward its rest point (its skinned anchor pushed to that depth) so painted detail does not drift. The body mesh is then only the target shape the sheet was seeded from, and the source of collision proxies and previews.

`/<Name>/Geo/SkinSheet` is a `Points` prim:

| Attribute | Type | Meaning |
| --- | --- | --- |
| `points`, `normals` | point3f[], normal3f[] (vertex) | Rest particle positions and unit rest normals (the field gradient) |
| `primvars:splatchar:sheet:edges` | int2[], constant | Neighbour pairs for the sheet's springs: rest k-nearest neighbours (k = 8), symmetrised, never across sheets; rest lengths come from the rest points |
| `primvars:splatchar:sheet:fatDepth` | float, vertex | Rest signed distance to the muscle and bone field, metres (optional) |
| `primvars:splatchar:sheet:pinned` | bool, vertex | Particles the solver must not move (optional) |
| `SkelBindingAPI` (rig layer) | | Anchor skin weights, up to 8 per particle, like the body |

A splat prim says how it is bound with `splatchar:bind:mode`: `triangle` (the v0.1 binding above, and the meaning when the attribute is absent) or `sheet`. Sheet-bound splats replace the triangle primvars with:

| Primvar | Type | Meaning |
| --- | --- | --- |
| `splatchar:bind:particles` | int[], elementSize K | Sheet particle ids (K = 8) |
| `splatchar:bind:weights` | float[], elementSize K | Gaussian weights of those particles, >= 0, sum 1 |
| `splatchar:bind:restDelta` | float3 | Rest position minus the weighted rest centroid of the particles |
| `splatchar:bind:restOrientation` | quatf | Rest orientation in world space; its z axis is the surfel's rest normal: the normal of the surface it was sampled on (the sheet's weighted normal for packages bound before S1); posing carries its tilt from the sheet |
| `splatchar:bind:localScale` | float3 | As for triangle binding; z is 0 for surfels |

and a relationship `splatchar:bind:sheet` to `Geo/SkinSheet`. Material primvars are the same in both modes.

**Posing a sheet-bound splat** (`splatchar.sheet.pose_sheet_splats` is the reference). From the posed particle positions `x` and normals `n` (the solver's smoothed field normals):

1. Weighted centroids `Xc`, `xc` and normals `n0`, `n1` of the splat's particles.
2. Tangent offsets `dX = T0 (X_i - Xc)`, `dx = T1 (x_i - xc)` (T projects onto the plane of the normal).
3. Deformation gradient `F = (sum w dx dX^T + n1 n0^T) (sum w dX dX^T + n0 n0^T)^-1`: stretch and shear of the sheet, normal to normal.
4. Position `xc + F restDelta`; surfel axes `F R0 S`, laid in the posed tangent plane and orthogonalised as for triangles; `stretch = sqrt(area ratio)` as before.

On a flat patch any affine deformation is reproduced exactly.

## Versions

`versions.json` has `format`, `formatVersion`, `character` and a list of `versions`. Each entry records number, version, date, note, files, breaking changes and a fingerprint: body topology hash, point count, joint names, muscle names, skin and fuzz splat counts. A new version is breaking if the topology changes (bindings and weights would no longer line up), a joint or muscle is removed or renamed, or joint order changes. Breaking versions are refused unless allowed. The fingerprint also records the sheet particle count.

## MHR bodies

`splatchar.mhr` loads MHR's converted release assets (`rig.npz`, `lod<N>.npz`) with numpy alone and matches Meta's torch model to under 1e-5 m. MHR is centimetres, Y up, facing +Z; on load points and matrices are rotated +90 degrees about X, scaled by 0.01 and lifted so the lowest rest point is on Z = 0. MHR's zero pose is already an A-pose (upper arms about 48 degrees below horizontal), so it is the rest pose. Pose correctives are not baked into the rest mesh. Faces are triangles, so `bind:triangle` uses MHR's own faces.

## Not in v0.2 yet

- `looks.usda` with appearance sources (UDIM textures, painted rest-space fields, AI-made views). Fitted material already lives on the splats (`splatchar:albedo`, `roughness`, `specular`, `normal`); capture folders are described in docs/appearance.md.
- Import and export of PLY and SPZ splats, and static glTF `KHR_gaussian_splatting`.
- Animation layers and simulation caches (fat and skin results), and their hand-off to Orrun FX.
