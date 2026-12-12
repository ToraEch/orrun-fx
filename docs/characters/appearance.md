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

## Film look: deferred shading, shadows, SSS (PR 33, 12 December 2026)

The go/no-go renders looked hazy and glassy. Five causes were found and fixed:

1. **See-through.** Surfels are a little transparent and coverage dips between them, so the background and the far side of the body blended in. Fix: back-facing skin surfels are culled, a second pass drops splats behind the first surface, and the G-buffer is divided by coverage, so skin is opaque and only true silhouettes are soft.
2. **Speckle.** Colour was fixed per splat before blending, so per-splat noise became per-splat highlight noise. Fix: deferred shading (`appearance/film.py`). Splats write material (albedo, roughness, F0, normal, rest position, skin flag, depth) and shading happens per pixel.
3. **Oil-slick colour.** The AI views disagree, so neighbouring splats got blue, green and purple. Fix: AI masks are eroded before fitting, the fit is colour only (gloss frozen, 5-degree normal tilt cap), and `appearance/skin.py` clamps chroma to the body's own skin band in optical density and denoises chroma over neighbours (brightness detail is kept).
4. **Wet highlights.** One GGX lobe at F0 4%, with gloss fitted to highlights baked into the AI images. Fix: dual-lobe skin specular (F0 2.8%, lobes at 0.75x and 1.3x roughness 0.5).
5. **No shadows, no SSS, no tone curve.** Fix: sun shadow maps and 32-direction environment visibility rendered from the splats themselves, screen-space SSS with the measured skin profile (d'Eon and Luebke's sum of Gaussians on Jensen 2001 data), procedural pores and fine wrinkles at rest-space positions (no UVs), 2x2 supersampling and an ACES filmic view transform.

A **Cycles path-traced reference** (`appearance/cycles_ref.py`, `scripts/cycles_reference.py`, bpy 5.3.1, random-walk skin SSS) renders the polygon twin of the same shot with the same colour and lights. That is the bar. On the stub arm, the film renderer matches Cycles at 37 dB PSNR, SSIM 0.98.

### Full hero on an RTX 4090 (gpu-hero run 48940237479)

The 4090 was not shared (one process, ours). nvidia-smi was recorded before and after each film timing, and the GPU ran at 99% and 2.7 GHz during them. Renders are in `docs/images/hero/` (`compare_*.jpg` show before, after, polygon twin and Cycles side by side). The PR 30 renders are in `docs/images/hero/pr30/`.

| Face close-up, studio light | Before (PR 30 renderer) | After (film splats) | Polygon twin, film shading | Cycles |
| --- | --- | --- | --- | --- |
| Skin colour leaking from the far side of the body | 2.5% | 0.25% | n/a | n/a |
| Pixels inside the skin with background showing | 0.75% | 0.31% | n/a | n/a |
| PSNR vs Cycles | 22.6 dB | 24.4 dB | 26.7 dB | ref |
| SSIM vs Cycles | 0.904 | 0.898 (0.925 without pores) | 0.913 | ref |
| Fine speckle (luminance high-pass) | 0.0041 | 0.0097 (0.0061 without pores) | 0.0095 | 0.0048 |
| Blown highlights | 0.10% | 0% | 0% | 0% |

Neck back after the head tilt: back-of-body leak went from 9.9% to 0.6%, and background showing through from 9.1% to 3.9%. Film render time per 1080p frame (2x2 supersampled, 600k surfels plus the implant) is 1.0 to 1.2 s, almost all of it torch shading and SSS. The 35 shadow and visibility maps per light setup take 3.0 s. Neither is optimised. The legacy path took 2.8 s, mostly host-side preparation. A Cycles frame at 256 spp with OptiX took 6 to 9 s.

### What PR 33 left short of film

- **Geometry, not shading, now limits the splats up close.** The skin sheet (52k particles, 6 mm spacing) is smoother than the MHR mesh: eyelids, lip lines and nostrils blur. That is why the polygon twin beats the splats against Cycles (26.7 vs 24.4 dB). The reference itself is the polygon mesh, so this comparison favours polygons. Next: finer sheet spacing on the face, or seeding the sheet from the mesh's detail.
- **The colour source.** SD 1.5 views disagree, which gives a black blob for a moustache and no eyes. Both renderers inherit it. A multi-view-consistent generator, or one image projected and inpainted, is the fix.
- **Pores read as wet wrinkles in hard light.** The wrinkle term is too strong in grazing specular (sunset close-up). It needs tuning against a real close-up and a lower wrinkle amplitude.
- **Missing pieces**: SSS transmission through ears and thin parts, eyes (cornea, wet line), hair and peach fuzz (3DGS strands), ray-traced or contact shadows finer than about 1 mm, and temporal stability in motion (untested).
- **Body-distance shots** still show splat-scale colour noise (speckle 0.035 vs Cycles 0.016), because the reference's per-vertex colour is blurrier than the per-splat fit. That is partly the reference's own limit.

## S1: film-look skin up close (orrun-fx, 12 December 2026)

The go/no-go said NOT YET for splats as the hero look up close: speckle, glassy skin, wet highlights. S1 found three causes beyond PR 33's, fixed them, and added a test that can tell.

**A test that judges the renderer, not the colour.** `scripts/skin_closeup.py` holds the colour fixed: one procedural skin albedo (tone, mottling, redder cheeks and lips) evaluated at rest positions and shared exactly by every renderer, so the SD 1.5 colour problems (a painter matter, handled in its own thread) cannot hide or cause anything. It renders a face shot and a beauty close-up under studio light and a low sunset sun four ways: `before` (the go/no-go settings), `after` (S1), the polygon twin with the same shading, and Cycles. The Cycles reference now has the same skin: the film renderer's dual-lobe specular (two mixed Principled BSDFs) and its pore and wrinkle bump built from shader nodes on the rest positions (Voronoi F1 as `cellular_f1`; Perlin noise scaled to `value_noise`'s standard deviation). Cycles also writes its glossy and diffuse passes, so `image_metrics.light_metrics` can put numbers on the three complaints: `wet` (fine-scale highlight energy over brightness), `spec_share` (glassy: how much of the skin's light is sheen) and `highlight_peak` (hot spots). It runs in `char-gpu-hero` before the hero test, and on the CPU at low resolution (`--renderer numpy`).

**Causes and fixes**

1. **Blurred eyelids, lips and nostrils.** `bind_to_sheet` replaced each surfel's normal with the 6 mm sheet's averaged normal and laid every disc in the sheet's plane, so the face's creases were lost however many surfels there were. Now each disc faces the normal of the surface it was sampled on (`detail_normals`, the default), and posing carries that tilt through F^-T instead of flattening it back onto the sheet (numpy and the Warp kernel both). The appearance fits tilt the shading normal around that base normal, so the hero's 5-degree cap limits what the AI views add, not the geometry.
2. **Wet highlights.** The dual lobe put 85% of the specular energy at GGX alpha 0.14 (roughness 0.5 x 0.75). Measured faces are broader (Weyrich et al. 2006: Torrance-Sparrow m of about 0.3 to 0.45). Skin roughness is now 0.6 with lobes at 0.85x and 1.25x (70/30), and the skin clamp is 0.5 to 0.8.
3. **Speckle and glints.** Detail finer than a pixel sparkled or vanished. Specular anti-aliasing now widens the lobe by the normal spread inside a pixel (the composited normal's shortfall from unit length: Toksvig), by how fast the normal turns between pixels (Kaplanyan and Tokuyoshi), and by the pore and wrinkle slope that the footprint fade removes. Wrinkles are 20 um deep instead of 30.
4. **Denser surfels where the skin curves.** `surfels.detail_density` gives triangles whose radius of curvature is under four surfel widths up to 16 times the surfels (a quarter of the size); the total stays the same.
5. **Shadow specks on the CPU path.** The numpy G-buffer now drops splats behind the first surface like the gsplat one, which removed self-shadowing specks beside the nose.

**Results on an RTX 4090 (gpu-hero run 48949068818, 1080p, 2x2 supersampled, 600k surfels, Cycles 256 spp OptiX).** Images: `images/closeup/compare_*.jpg` (before, after, polygon twin, Cycles); the CPU run at 480 x 270 is in `images/closeup/cpu/` and agrees.

| Shot | Row | Before | After | Polygon twin | Cycles |
| --- | --- | --- | --- | --- | --- |
| Close-up, studio | PSNR / SSIM vs Cycles | 27.3 dB / 0.937 | 30.5 dB / 0.967 | 30.1 dB / 0.969 | ref |
| | wet | 0.0126 | 0.0028 | | 0.0034 |
| | glassy (spec share) | 0.073 | 0.056 | | 0.063 |
| | highlight peak | 0.94 | 0.29 | | 0.29 |
| | speckle | 0.0052 | 0.0028 | | 0.0037 |
| Close-up, sunset | PSNR / SSIM vs Cycles | 24.8 dB / 0.935 | 24.7 dB / 0.955 | 24.6 dB / 0.955 | ref |
| | wet | 0.032 | 0.0068 | | 0.0084 |
| | glassy (spec share) | 0.147 | 0.106 | | 0.128 |
| | highlight peak | 2.86 | 0.99 | | 1.12 |
| Face, studio | PSNR / SSIM vs Cycles | 27.5 dB / 0.932 | 29.1 dB / 0.960 | 28.8 dB / 0.966 | ref |
| | wet | 0.030 | 0.0063 | | 0.0056 |

Film render of a 1080p close-up: 1.9 to 2.4 s with shadow maps (Cycles: 7 to 10 s at 256 spp on the same 4090).

What it shows: wet and glassy are gone. Highlights went from 3 to 4 times Cycles' to within about 20% of it (a little softer), speckle is now at or under the reference, and with the creases back the splats match the polygon twin against Cycles (PSNR equal or better, SSIM within 0.006), where the go/no-go had them 2.3 dB behind.

**Bounce light.** The remaining gap was light level: under sky light the film renderer was 16% darker than Cycles in diffuse (studio 3%, sunset 20%), because ambient occlusion removed the light that bounces between nearby skin. Multi-bounce occlusion (Jimenez et al. 2016) puts it back: on the CPU close-ups, overcast went from 0.84 to 0.90 of Cycles' diffuse and the sunset close-up from 24.5 to 26.0 dB (polygon twin 26.3).

**Still short of film, honestly:**

- Under the low sun both our renderers are still darker than Cycles (diffuse 0.83 of it after multi-bounce occlusion), and environment reflections are 0.64 to 0.71 of Cycles': Cycles carries light across the shadow edge and through thin parts (nose, ears) with random-walk SSS, and its environment specular is exact where ours is a split-sum on spherical harmonics. That is the film shader, not splats (the polygon twin shares it).
- Speckle is a little under Cycles: the Cycles reference's per-vertex colour and Perlin wrinkles are not pixel-identical to ours, so the speckle row is a sanity check, not a target.
- Eyes, hair, peach fuzz, thin-part transmission (ears) and motion stability are untested, as before. The AI colour source is the painter thread's.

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
