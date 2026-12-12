# InsideOut audit before the freeze

Status: 12 December 2026. Read-only audit of [ToraEch/InsideOut](https://github.com/ToraEch/InsideOut) at `main` 3055d5e (13 commits, about 11,000 lines of Python). Nothing was written to InsideOut and nothing here depends on it.

Context: Tora is freezing the InsideOut Blender add-on and moving character generation into Orrun FX, built on this repo's `splatchar` core (PR 30 go/no-go: GO for the anatomy field, skin and fat sim and implants; NOT YET for splats as the final look). This page says what in InsideOut is worth carrying into that work, what to keep only as an idea, and what to drop.

Both repos are GPL-3.0-or-later, so InsideOut code can be copied in with a note naming its source file and commit. Its third-party data stays under its own licence (see the last section).

## Summary

InsideOut is strongest exactly where we are weakest: **skin colour and the face**. Our hero test failed the up-close look on blotchy AI colour and glassy, wet skin, and we have no face rig, eyes or teeth at all. InsideOut has a measured skin colour model, a view-painting route that keeps AI views consistent, procedural pores and wrinkles, a working ARKit face with eyes, teeth and tongue, and a pose-space corrective solver. Those are worth porting first. Its body base (Anny sliders), Blender UI and the CC4 film scripts are the parts to leave behind.

Before the freeze: the branch `claude/fit-hands-1797042800` holds 5 commits that never reached `main` (micro-detail about 6x faster, a release workflow, a flush mask limited to cheeks, nose and ears, closed lip line, gate 7 face fixes). Freezing `main` alone loses them. Either merge that branch first or pin the audit to it when porting `core/microdetail.py` and the face fixes. The other three `claude/*` branches are already in `main` (squash merges).

## Carry over (port the code)

Ordered by how much each closes a known gap in our pipeline.

| # | What | InsideOut files | Why it beats what we have | Where it goes |
| --- | --- | --- | --- | --- |
| 1 | **AI view painting that keeps views consistent**: guides (depth, normal, seam lines) per view, the first painted view used as IP-Adapter reference for the others, projection weighted by (n · view)^8 with a depth test, a confidence mask, UV-space fill, and low-frequency delighting with an outlier-robust SH fit | `insideout/core/viewpaint.py`, `insideout/wrap/viewpaint.py`, `tools/diagnose_bake.py` | Our hero verdict says "colour from AI views is blotchy because the six views disagree" (`docs/research-and-roadmap.md`, scorecard). InsideOut solved the disagreement at the generation step (reference view) and at the blend step (confidence weights). `diagnose_bake.py` is a ready per-stage detail-loss probe | `splatchar/appearance/concept.py`: keep our splat fit, but generate views InsideOut's way and blend with its weights and confidence before fitting |
| 2 | **Skin colour from measured skin**: melanin and blood absorption fitted to the NIST skin reflectance set (public domain), spectral fit pinned to melanin's λ^-3.33 law and haemoglobin extinction, ACEScg under D65; deoxy term for cold or low oxygen | `insideout/core/skin_spectra.py`, `insideout/core/texstack.py` (`skin_albedo`, `blood_controls`, constants), `tools/fit_skin_nist.py` | Our `appearance/shading.py` is plain Lambert plus GGX, and its docstring already plans "InsideOut's layered model with melanin and haemoglobin". `conventions.py` reserves `primvars:splatchar:melanin` but nothing fills it | Per-splat melanin and blood primvars; albedo computed from them, so flush, pallor, cold and tan are animatable controls |
| 3 | **Pigment split**: inverts the skin model per texel so painted freckles and lips become melanin and blood multipliers plus a small residual | `insideout/core/pigments.py`, `insideout/wrap/pigments.py` | Turns any painted or AI colour into physically meaningful per-splat pigments, which our fitted albedo cannot follow when the character flushes or tans | Run on fitted splat albedo after #1 |
| 4 | **Face: ICT-FaceKit transfer** (light model, MIT): similarity alignment from eye, teeth and nose anchors, non-rigid ICP onto any head, 53 ARKit-named expressions as deltas, inner parts (eyeballs, cornea, teeth, gums, tongue, lashes) carried along, mouth interior, gaze | `insideout/core/face_transfer.py`, `insideout/wrap/face.py`, `tools/bake_ict_face.py`, `insideout/licenses/ICT-FaceKit-MIT.txt` | We have no face rig, eyes or teeth. MHR has 72 expression blend shapes, but they are not ARKit-named, and MHR ships no eyes or mouth interior. ARKit names are what Audio2Face and phone capture drive. The transfer took seven gate runs to get right (lids, pupils, lip corners, mouth holes): reuse those fixes | Muscles of the face stay ours; ICT gives the expression targets and inner parts. Expression deltas drive the skin sheet's target shape |
| 5 | **Non-rigid ICP** (Amberg 2007 with annealed stiffness, point-to-plane, landmarks, matrix-free CG, numpy only) and Umeyama similarity | `insideout/core/nricp.py` | Generic and dependency-free. Needed by #4 and useful for fitting MHR or the field body to scans and concept sculpts (our HIT-style fitting item) | `splatchar/fit.py` neighbour |
| 6 | **Pose fit before shape fit**: Gauss-Newton joint rotations by LBS, then `unpose` offsets back to rest | `insideout/core/pose_fit.py` | Scans and AI-made bodies rarely stand in A-pose. Works with any skeleton and weights, so it fits MHR as is | With #5 |
| 7 | **Pose-space correctives (RBF)**: quaternion features sign-fixed to rest, swing-only option, Gaussian kernels with no affine part so a fix fades away from its poses | `insideout/core/rbf.py` (`wrap/correctives.py` is the Blender half) | Our roadmap already lists it as worth borrowing. Use it for the mesh-bound fallback and export path, and as an art-directed override on top of the sim (a sculpted fix the field cannot produce) | Fallback/export path; optional sheet target offsets |
| 8 | **Procedural micro-detail**: pores by region (large on nose and cheeks, none on lips) and the furrow network of real skin, in millimetres | `insideout/core/microdetail.py` (take the faster version on `claude/fit-hands-1797042800`) | Our painter only has a noise bump for pores (`paint/smart.py`). Real micro-normal detail is what breaks up the "glassy, wet" highlights from the hero test | Per-splat normal perturbation or a micro-normal channel in the splat material |
| 9 | **AI model licence gate**: fail-closed allow-list, per-file licence notes, sidecar JSON per output (workflow, models, seed, prompt, licence) | `insideout/core/licenses.py`, `insideout/film_tools/nb_gen/licenses.json`, `nb_gen/core.py` (`_log_licence`) | Our hero run names the SD 1.5 licence only in a comment (`scripts/hero_e2e.py`); nothing checks it. The table is already researched (SDXL route cleared for commercial work; Qwen-Image 2.1 research-only) | `splatchar/appearance/` before any generated image becomes a shipped albedo |
| 10 | **ComfyUI client**: dependency-free, graphs checked against `/object_info` so a renamed node fails early, resumable jobs, GPU lock, `free()` before renders | `insideout/film_tools/nb_gen/comfy.py`, `nb_gen/flows.py` | Lets an agent drive image generation through MCP with clear errors. Needs one change: it only talks to `127.0.0.1`; point it at a RunPod ComfyUI instead | A RunPod image job behind an MCP command |
| 11 | **Measurements**: volume to mass, BMI, age in years, height | `insideout/core/measure.py` | We only fill `height_cm`; the package already reserves `insideout:measure:*` for Orrun FX's pattern maker. The field body gives volume directly | `package.py` measurements on publish |
| 12 | **Test layers**: golden bodies, Hypothesis property tests, seeded monkey sessions, crash tests with clear errors, time-budget crowds, install self-test on Linux and Windows | `docs/TESTING.md`, `tests/property/`, `tests/blender/test_monkey.py`, `tests/blender/test_crash.py`, `tools/package_selftest.py`, `.github/workflows/nightly.yml` | We have no Windows run, and "gsplat untested on Windows" is a merge blocker for Orrun FX. The self-test pattern and monkey seeds port straight to MCP commands | Our CI, especially a Windows job for the renderer |

## Keep the idea, not the code

| Idea | InsideOut files | How it fits here |
| --- | --- | --- |
| **Named sliders with real units, symmetry, locks, search, seeded randomise** | `insideout/core/catalogue.py`, `core/presets.py`, `ui/panels.py` | MHR's 45 identity components have no names. Either map named controls onto them by regression, or keep Anny as a slider front end and fit MHR to the Anny shape with #5. Presets as plain JSON with locks are worth copying either way |
| **Pose-test strip** (rest, T-pose, arms up, elbows, squat, twist) | `insideout/core/poses.py` | Same six poses as a gate for the skin sim; translate bone names to MHR's |
| **Lookdev controls as animatable channels** (wet, sweat, oil, watery eyes, flush, pale, cold, lip moisture, tears, fuzz, freckles, pore depth) and per-vertex zones for them | `insideout/film_tools/nb_lookdev.py` (`zones`, `skin`, `eyes`, `tears`, `sweat`) | A good list of what a hero needs. Rebuild as per-splat zone primvars and material controls; the node graphs themselves are CC4 and Cycles specific |
| **Strands bound to cards by barycentric points**, rebuilt from the evaluated mesh each frame | `insideout/film_tools/nb_groom.py` | Same binding idea works for 3D Gaussian hair riding the skin sheet |
| **Turntable gate**: fixed lights, orbiting camera, close-up of one region | `insideout/wrap/turntable.py` | Adopt it, with its three light setups (three-point, hard key, backlight for subsurface) as the standard look gate |
| **UDIM layout by skinned region** | `insideout/core/udim.py` | Only for the mesh export to Substance; splats need no UVs |
| **Texture stack as ordered layers per map, colour in ACEScg, data raw** | `insideout/core/texstack.py` | Our Splat Painter already has layers; align its colour-space rules |
| **Headless CLI mirroring every button** | `insideout/cli.py`, `tools/io_headless.py` | We already do this through MCP commands; nothing to add |

## Drop

| What | Files | Why |
| --- | --- | --- |
| CC4 film lookdev, groom and texture scripts as code | `insideout/film_tools/nb_lookdev.py`, `nb_groom.py`, `texture_pass.py`, `insideout/wrap/film.py`, `tests/blender/cc4_fixture.py` | Need Character Creator 4 imports (paid, proprietary) and Cycles node trees. Keep only the ideas above |
| Anny base as the body | `insideout/core/anny_eval.py`, `insideout/base/builder.py`, `tools/bake_anny_base.py`, `docs/ANNY_BASE.md` | MHR is our body (dense LODs, single-image fitting). Revisit only if Anny is kept as a slider front end |
| Anny slider fit | `insideout/core/body_fit.py` (`fit_sliders`) | Anny-specific Gauss-Newton; `fit_detail` is just #5 |
| Blender UI, workspace, props, prefs, extension packaging | `insideout/ui/`, `insideout/props.py`, `insideout/prefs.py`, `insideout/blender_manifest.toml`, `tools/build_extension.py`, `tools/ui_screenshots.py` | Character generation moves to Orrun FX. Our own Blender add-ons (painter) already have their own packaging |
| Planned tabs | `insideout/core/roadmap.py` | Placeholders only |
| Its plain-text USD writer | `insideout/core/usd_package.py` | Already ported: our `package.py` follows its layout, versioning and fingerprint rules but writes with usd-core, which we need for `ParticleField`. Its `udim_files` and texture-copy helpers are the one piece left to take when the mesh export gets textures |
| Hard-coded local paths | `nb_gen` (`127.0.0.1:8188`, `NB_AI/gpu.lock`) | Tied to Tora's PC, which Tora rarely has. Replaced by RunPod |

## Licences of what we would bring

| Piece | Licence | Note |
| --- | --- | --- |
| InsideOut code | GPL-3.0-or-later | Same as ours: copy with a source note |
| ICT-FaceKit light model | MIT | Ship its licence file. The full ICT model has a separate USC licence: never use it |
| NIST skin reflectance | Public domain | Only fitted numbers are stored |
| Anny code / MakeHuman data | Apache-2.0 / CC0 | Only if Anny stays as a slider front end. Never build its SMPL topologies |
| SDXL route (RealVisXL, xinsir ControlNet, IP-Adapter, CLIP-ViT-H) | Open RAIL++-M, Apache-2.0 | Cleared for commercial textures |
| Qwen-Image 2.1 family | Qwen Research Licence | Concepts only, never a shipped texture |

## Suggested order

1. Skin model (#2, #3) and micro-detail (#8): directly attack the "glassy, wet skin" finding, no new dependencies.
2. Consistent AI views (#1) with the licence gate (#9) and a RunPod ComfyUI (#10): attacks the blotchy colour.
3. Face (#4, #5, #6): the largest missing piece for a hero character.
4. Correctives (#7), measurements (#11) and a Windows test job (#12) as part of the Orrun FX merge.
