# Appearance: relightable material on skin splats (phase 4)

Status: 11 December 2026. Code in `src/splatchar/appearance/`, tests in `tests/appearance/` (CPU) and `tests/gpu/` (gsplat on CUDA).

## The idea

Splats carry material, not photographs. Every skin surfel stores linear ACEScg **albedo**, **roughness**, **specular** and an optional **shading normal** in its triangle's frame (all already in the package format). Light is applied at render time, so a character relights under any environment and in any pose. There are no UVs: each splat already knows where it sits on the skin.

Rendering is shade-then-splat: each splat's outgoing radiance toward the camera is computed from its material, its normal and the lighting, then the splats are alpha-composited. The skin BRDF is Lambert diffuse plus GGX specular (Smith height-correlated visibility, Schlick Fresnel; `specular` 0.5 is the usual 4% F0). Lighting is nine spherical-harmonic coefficients per colour for the soft environment plus directional "suns" for sharp sources; HDRIs are split into both automatically. Subsurface scattering is not modelled yet.

Because a splat's colour is `albedo * D + S` (D and S from lighting and geometry), the image is linear in the albedo once the lighting is known. That is what separates colour from lighting: whatever the lighting explains cannot end up in the albedo.

## Independent of binding

Fitting and rendering only need each splat's posed placement, shape and local frame (`render.SplatView`), and a neighbourhood for smoothing. `appearance.bindings` provides both for the two bindings of format v0.2:

- **Triangle binding** (`SplatSet`): splats ride body-mesh triangles; neighbours share body points; shading normals live in the triangle frame.
- **Sheet binding** (`SheetSplats`, field-riding skin, the main path): splats ride skin-sheet particles; neighbours share particles; shading normals live in the surfel's own frame (`splatchar:normal` is written for both).

Fitting, rendering, captures and the gate work on sheet-bound skin at rest and posed. A pose on sheet skin goes through the flesh solver (`bindings.posed_nodes`, which calls `splatchar.flesh.pose.pose_skin`): the skin eases into the pose and settles, so slide and fat sag are in the render but jiggle is not. That needs Warp (CPU works, CUDA is fast). `load_captures` solves each distinct pose once and fills `Capture.posed_points` and `posed_normals`; `render_captures` takes a `pose` and records it per capture. Triangle-bound splats still follow linear blend skinning. `densify_for_stretch` works on both bindings; compression wrinkles are triangle-binding only for now.

## Getting texture onto the splats

`fit_appearance` fits the material from images with known cameras. The splat geometry is fixed (the skin is already bound), so only appearance is solved:

| What | When it is fitted | How |
| --- | --- | --- |
| Albedo | Always | Sparse linear least squares (conjugate gradients) through the rasterizer's blend weights, with smoothing over splats that share body points so unseen splats are filled from neighbours |
| Roughness, specular | Some captures have directional lights | Grid search per splat against the full image residual, then smoothed |
| Shading normal | A splat is seen under 4 or more light directions | Photometric stereo in the triangle frame, tilt capped at 35 degrees |
| Lighting | A capture's lighting is unknown | One shared SH environment plus one sun (searched over 96 directions), alternating with the albedo |

With every capture's lighting unknown, brightness and tint are ambiguous (bright skin in dim light, or the reverse). `albedo_reference` (a grey card or skin swatch measured in the capture) fixes it; otherwise the mean albedo is set to a mid skin tone and the light's average colour is assumed neutral.

### Capture routes

1. **Flat light (the ideal).** Cross-polarised, evenly lit multi-view photos are close to albedo. Mark them `"lighting": "flat"`; if the exposure is unknown, use `null` and the light is estimated.
2. **Light stage.** Add frames lit by one light each (`light_stage` lighting). These give roughness, specular and fine normals.
3. **Synthetic capture.** `render_captures` renders any character (for example a polygon character converted to a package, or a ground-truth test) into a capture folder. This is also how the code is tested.

A capture folder holds `captures.json` plus images (8 or 16-bit PNG in sRGB, or float `.npy`):

```json
{"colorspace": "srgb", "background": [0, 0, 0], "albedo_reference": [0.42, 0.30, 0.24],
 "captures": [{"image": "front.png", "mask": "front_mask.png",
               "camera": {"K": [[...]], "world_to_camera": [[...]], "width": 1024, "height": 1024},
               "lighting": "flat", "pose": {"lowerarm01.L": [0, -90, 0]}}]}
```

Cameras are OpenCV style (x right, y down, z forward), as gsplat uses. Lighting is a preset name (`flat`, `studio`, `sunset`, `overcast`), an `.hdr` file, `{"preset" or "hdr", "rotate_deg", "intensity"}`, explicit `{"sh", "suns"}`, or `null` for unknown. A pose lets captures of a moving person be used.

## Building a character with no photo

`make_concept_kit` renders the rest body from several cameras and writes, per view, a normal map, a depth map and a mask (what multi-view image models and ControlNet-style pipelines take) plus a `captures.json` with lighting `null`. Generate one image per view from the concept with any image model, save it under the listed name, and run `fit_appearance` on the folder: the lighting baked into the generated images is estimated and removed. If a delighting (intrinsic image) model is run first, mark the captures `"flat"` instead.

Polygon characters with a UV texture (for example InsideOut's) skip all of this: `albedo_from_uv_texture` samples the texture at each splat's own UV.

## Density tied to skin stretch

- **Build time:** `densify_for_stretch` finds each triangle's largest principal stretch over a set of extreme poses and splits its splats so that at full stretch they are no bigger than at rest (count times stretch squared, scales divided by its square root). Material is inherited.
- **Field-riding (sheet) skin:** the skin is posed by the flesh solver in each extreme pose and each surfel's deformation gradient (from its sheet particles) gives its principal stretches s1 >= s2 and the rest direction that stretches most. The surfel is split into a ceil(s1) x ceil(s2) grid laid along that direction (at most 9), children hang from the parent's particles with offset rest deltas, and each child's scale is the parent's divided by the count on that axis. Splitting along the stretch costs about s1 times the splats instead of s1 squared: on the stub arm's 120-degree elbow, 25% more splats bring the 99th-percentile posed splat size from 1.6x to 1.04x its rest size.
- **Slack skin:** the extra splats are real spare skin, like the loose skin on the back of the elbow or over the knuckles. Split surfels carry a `slack` value (the stretch they were planned for); at render time their shading normals fold across the stretch direction, deepest at rest and flat once the skin is stretched that far. Folds are fixed on the rest skin, shading only, and off while fitting. `measurements["age_years"]` adds slack with age (1x up to 25, 1.5x by 75: deeper folds that need more stretch to flatten), and fold depth is capped (`MAX_FOLD_TILT`), so slack never reads as loose flaps.
- **Compression:** opacity becomes `1 - (1 - a)^(stretch^2)` where skin is squashed, so crowded surfels keep the same coverage per area.
- **Wrinkles:** shading normals fold across the direction of greatest compression, with depth growing with compression; folds are fixed on the rest skin so they do not swim. No extra splats.

## The phase 4 gate

`relight_check` renders the character under three lightings (studio, sunset, overcast by default; pass `.hdr` files for real HDRIs) in extreme poses from two views, writes a contact sheet, and reports holes inside the posed body's silhouette (alpha under 0.9, open borders excluded), lighting baked into the albedo (`shading_leak`, correlation of albedo with the light direction) and the stretch range. It passes with holes at most 0.5% and leak at most 0.3.

The gate also reports `splat_growth`, each pose's 99th-percentile in-plane splat size over the rest pose's, and fails above 1.5x; and it adds close-up rows of the bent elbow and knee (skin within 12 cm of the joint), which count toward holes and growth. Default poses: the stub arm's elbow and shoulder; on a human with MHR joints, elbow flexion 120 degrees, shoulder abduction 60 with elbow 60, and hip flexion 90 with knee 110, built from the joint specs' anatomical DOF axes (`gate.dof_euler`). Sheet skin is posed by the flesh solver and the coverage mask follows the posed sheet. `renderer="gsplat"` renders the gate on the GPU. `scripts/appearance_full_body.py` runs the gate and a posed-capture fit on the full body (`gpu-appearance` workflow, task `full-body`).

## Commands (CLI and MCP)

`render_captures`, `fit_appearance`, `make_concept_kit`, `densify_for_stretch`, `render_character`, `relight_check`. Fitting and densifying publish a new package version. Structured arguments (poses, lighting) are JSON strings.

## Results so far (synthetic, stub arm, CPU reference)

| Setup | Albedo error (mean abs) | Other |
| --- | --- | --- |
| Known flat light, 8 views | 0.017 | Lighting leak 0.03 |
| Flat plus light-stage frames | 0.020 | Roughness error 0.02 to 0.06; normals within 6 degrees median; relit error halves with fitted normals |
| Unknown flat light, 8 views, albedo reference given | 0.03 | |
| Unknown overcast sky | 0.04 | Sky direction recovered |
| Unknown sunset (low sun) | 0.075 | One sun estimated; the hardest case |

The gate on the fitted stub: no lighting leak (0.06), but holes of 0.55% at the shoulder end at grazing view in the 120 degree elbow pose, just over the 0.5% limit. That is splat coverage, which the phase 1 surfel seeding owns, not appearance.

## GPU path

`gsplat_backend.fit_appearance_gsplat` optimises the same model end to end through `gsplat.rasterization_2dgs` (exact ray-surfel intersection) with Adam, for real captures with thousands of images and a million splats. `tests/gpu` checks gsplat and the numpy reference render the same image and that the GPU fit recovers albedo. It needs `pip install -e .[splat]` or the prebuilt RunPod image.

## First L40S run (12 December 2026)

`gpu-appearance` on an NVIDIA L40S: 30,720 surfels on the stub arm, 144 synthetic captures (36 views at 384 px, each flat plus three light-stage frames), ground truth with patterned albedo, graded roughness and normal detail.

| | gsplat on L40S (4,000 Adam steps) | CPU reference (3 outer iterations) |
| --- | --- | --- |
| Time | 27 s | 551 s |
| Albedo error | 0.019 | 0.013 |
| Roughness error | 0.069 | 0.026 |
| Normal error (median) | 7.1 degrees | 4.5 degrees |
| Relit error under new light | 6.7% | 4.7% |

- gsplat's exact 2D Gaussian render and the numpy reference agree to 0.005 mean absolute difference away from silhouettes.
- 1080p render: 82 ms a frame including the copy back to the CPU; peak GPU memory 654 MB.
- Unknown overcast light on the CPU: albedo error 0.046.

The GPU fit is 20 times faster and a little less accurate, because it fits every parameter at once from a cold start. The next step is to start it from a short CPU solve, or to add the CPU's closed-form albedo step on the GPU.

## Posed full body on an RTX 4090 (12 December 2026)

`gpu-appearance` task `full-body` (run 48926796356, prebuilt image, pod up in about 4 minutes, job 5.5 minutes, pod terminated by the cleanup job). Z-Anatomy-on-MHR full body, 150,000 surfels on a 28,827-particle skin sheet, posed by the flesh solver.

| | Result |
|---|---|
| Relight check (4 poses x 2 views x 3 lightings, 384 px, gsplat) | passes: holes 0.0% in every pose, shading leak 0.020, 51.5 s |
| `pose_skin` per pose (ease-in plus settle) | elbow 120: 8.4 s (includes Warp kernel load), shoulder: 2.1 s, hip and knee: 3.0 s |
| Posed fit (gsplat, 48 flat-light captures: rest, elbow 120, hip and knee) | albedo error 0.0084 mean, 0.0043 median, 0.032 p95, in 200 s |

The stretch range reaches 3.2 at the elbow and knee creases and down to near 0 where the sheet folds; `densify_for_stretch` on sheet skin (below) handles the stretched side.

## Stretch density on the full body (L40S, 12 December 2026)

`gpu-appearance` task `full-body` (run 48935408746). 150,000 surfels on 28,827 sheet particles, gate at 384 px with close-ups of the bent elbow and knee, posed by the flesh solver. `splat_growth` is the 99th-percentile posed splat size over rest.

| | Before densifying | After `densify_for_stretch` |
|---|---|---|
| Splats | 150,000 | 192,604 (26% of surfels split, at most 9 children, 12 s) |
| Splat growth, elbow 120 close-up | 1.68x | 1.05x |
| Splat growth, shoulder raised close-up | 1.21x | 1.08x |
| Splat growth, hip 90 / knee 110 close-up | 2.17x | 1.02x |
| Holes, full-body views | 0% | 0% |
| Holes, close-ups (worst) | 1.4 to 2.3% | 1.3 to 2.3% |
| Shading leak | 0.020 | 0.016 |

Posed fit on the densified skin (gsplat, 48 captures): albedo error 0.009 mean, 0.004 median. The gate still fails on close-up holes, and densifying does not change them. They are thin coverage (alpha 0.3 to 0.9) at the knee and elbow creases where the flesh solver's sheet bunches, plus internal contours. A local check put most of them below the knee and along the inner elbow. The next step is on the sheet side: particle spacing that stays even in deep flexion, or surfels seeded from the posed sheet's coverage.

## Limits and next steps

- Unknown lighting with a strong low sun still leaks some light into albedo; a diffusion delighting model in front (phase 5) will help.
- No subsurface scattering, shadows or occlusion in the renderer yet; fits from captures with strong cast shadows will bake them in. Next: shadow maps from the body mesh, and InsideOut's layered skin (melanin, haemoglobin) as the diffuse model.
- Fine normals need light-stage frames; flat photos alone give albedo only.

## Research this follows

- GTAvatar (Eurographics 2026, arXiv 2512.09162): relightable Gaussian avatars with 2D surfels on a mesh, material in texture space.
- Relightable Gaussian Codec Avatars (Meta): albedo per Gaussian, light transport learned separately.
- 2DGS and gsplat (`rasterization_2dgs`): surfels with real normals.
- PhysGaussian: covariance deformed by the deformation gradient.
- RGB-X and NVIDIA DiffusionRenderer: diffusion models that split images into albedo, normals and lighting; candidates for delighting AI-made views.
- Ramamoorthi and Hanrahan 2001 (SH irradiance); Karis 2013/2014 (GGX, split-sum environment BRDF).
