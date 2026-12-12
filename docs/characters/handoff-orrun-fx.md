# Handoff: Anatomical splat characters into Orrun FX

*12 December 2026. Written for the Orrun FX project's coordinator and memory. Paste it there as is.*

## What happened

Character generation now lives in Orrun FX. InsideOut (the Blender polygon character add-on) is frozen. The "Anatomical splat characters" project (repo `ToraEch/Anatomical-splat-character`, private, package `splatchar`) moves in whole: its code becomes a package inside the orrun-fx repo, and its open work continues in the Orrun FX project. The move plan is `docs/orrun-fx-merge-plan.md` in that repo (moves to `docs/characters/` in orrun-fx).

## What was built (all in `splatchar`, Python, Warp, USD, MCP)

- **Inside-out body.** Meta MHR skeleton and target shape (Apache-2.0) plus a full Z-Anatomy body (CC BY-SA 4.0 subset: bones, muscles, organs) as a signed-distance field: round-cone muscles with constant volume, fat layer, organs, an anatomy validator, and fitting of muscle and fat to a target shape (2.4 mm RMS to MHR).
- **Fat and skin sim.** Warp XPBD skin particle sheet that slides over the field, with jiggle, levels of detail (hero, background, crowd = skinned field, far = plain skinning), spare skin over elbows, knees and knuckles that grows with age (never flaps), and rigid implants. RTX 4090, full Z-Anatomy body, whole frame (host posing + GPU): hero 30 ms (200k particles; was 93 ms), background 6 ms (20k particles on the 5k-row background anatomy; was 55 ms). Every GPU benchmark now records whether the card was idle (`splatchar.cloud.gpu_state`).
- **Rigid implants.** Rigid parts on a joint with skin sliding around a pinned rim. Neck plug test: 0.35 mm, 0% clipping vs 3.4 mm, 11% for the polygon twin.
- **Splats.** 2D Gaussian surfels riding the skin sheet with no mesh underneath (main path); a mesh-bound binding is kept as the fallback and export path. Relightable material (albedo, roughness, specular, normal), fitting from flat, light-stage, synthetic or AI-made captures, gsplat renderer.
- **Splat Painter.** Substance-style layered painting on splats, with a Blender 5.3 add-on.
- **Field modeling.** Hard-surface modeling as cages plus exact field operations (booleans with fillets, bevels, cuts, drag gestures that edit the recipe), GPU preview, clean mesh and surfel export. An agent built 5 of 5 test props through MCP with no tool errors.
- **Agents.** Every step is a command shared by the CLI and an MCP server (about 90 commands).
- **Format.** USD package per version: MHR body, surfels as USD ParticleField bound to the skin sheet (format v0.2), 3D Gaussians for hair, metres, Z up, A-pose.

**Go/no-go (PR 30):** GO for the body core (anatomy field, skin and fat sim, implants). NOT YET for splats as the final hero look up close (speckle, glassy skin, wet highlights). The core is renderer-independent.

## Decisions and rules

- **Both pipelines are first-class on one shared core.** Same character, two outputs: a posed mesh (Cycles, Substance, cloth colliders) for polygon users, and posed surfels (splat renderer, painter, field modeling) for splat users. Neither is a second-class export.
- **Splats keep full-speed development.** The go/no-go decides the default hero output today (mesh), not how much work splats get.
- **Code lives in one repo:** `orrun-fx/packages/splatchar` as a uv workspace member, imported with history. No separate library or git-tag dependency.
- No Houdini and no paid products. Free tools and commercial-safe licences only, GPL-3.0-or-later. Nothing from SMPL, SKEL, FLAME or the non-commercial Z-Anatomy parts.
- Best quality wins: don't keep a convention only because InsideOut used it.
- Merge PRs without asking when they are ready and CI is green.
- One PR per phase or workstream; add commits to it rather than opening new PRs.
- Docs-only changes don't run the full tests (CI `paths-ignore` for docs and markdown).
- Agents test their own work and judge reality, not hype. No hands-on tests by Tora, who is rarely at their computer.
- Thread titles name what the thread delivers (for example "Port InsideOut skin colour model"), not a research topic.
- Nothing gets set up (connectors, services, secrets) without Tora's go.
- GPU: RunPod, RTX 4090 for light work, L40S for heavy work, using the public prebuilt image `ghcr.io/toraech/splatchar-gpu-runner`. Pods are ephemeral runners that shut down after each job. The API key is the Actions secret `RUNPOD_API_KEY` (plus `GH_RUNNER_PAT`); both must be added to orrun-fx before the character GPU workflows run there.

## Open work

- **The move itself (phase X1):** import the package into orrun-fx, workflows as `char-*` with path filters, secrets, delete the duplicate RunPod launcher, secret scan of history. Then archive the old repo (X2). Plan: `docs/orrun-fx-merge-plan.md`.
- **Then, in parallel:** shared core (M0 core/extras split, M2 Orrun FX adapter and `char_*` MCP groups, M3 SDF colliders), polygon track (P1 mesh carried by the skin sheet into Cycles, P2 skin look in Cycles, P3 polygon sculpt as fit target), splat track (S1 film-look skin, S2 painter and field modeling in the app, S3 splat pass in Blender 5.3 Cycles, S4 scorecard rerun).
- **Fat and skin, still to run in Orrun FX (PR 26 merged without its last pod run, at Tora's call):** one 4090 run of `scripts/tune_flesh.py` on the final code (joint slack on, background preset at 10 substeps, implants). The numbers above come from the run just before those changes. Also validate `docker/gpu-runner/Dockerfile.slim` (two-stage, about 3 GB less to pull; some fresh 4090 hosts took over 15 minutes pulling the 10 GB image) and then make it the image. `wait-runner` already allows 25 minutes.
- **Skin bunching in deep creases (fat and skin sim):** in deep elbow and knee bends the simulated skin bunches into the crease, which leaves 1.3 to 2.3% holes in close-up splat renders (appearance PR 27, at hip 90 / knee 110 and elbow flexion 120, 384 px; splat density is not the cause; reproduce with gpu-appearance task=full-body, relight_check close-up rows). Needs skin self-collision in creases (the known limit in `docs/flesh.md`), and should be re-checked with joint slack on, which changes how the crease folds.
- **Open PRs in the old repo at handoff** (finishing there before the move): 26 skin sim levels of detail, 27 stretch-tied splat density, 33 film-look splat skin (shadows, SSS, pores, Cycles reference), 34 Splat Painter phase 2, 35 skin sheet resting on the field surface, 36 field modeling GPU meshing, bevels and loop cut.
- **Unmerged InsideOut branch `claude/fit-hands-1797042800`:** 5 commits never reached InsideOut `main` (micro-detail about 6x faster, release workflow, cheek/nose/ear flush mask, closed lip line, face gate fixes). Merge it before the freeze is final, or port from that branch, not `main`.
- **Orrun FX self-hosted runner security fix:** the runner on Tora's PC is registered to a public repo, so a stranger's PR could run code on it. Fix this first. Until then, no character workflow may use it, and the one Windows GPU check for gsplat waits.
- **Ports from InsideOut** (ranked in `docs/research/insideout-audit.md`): consistent AI view painting, NIST melanin and blood skin model, pigment split, ICT face transfer with non-rigid ICP, pose-space RBF correctives, procedural micro-detail, AI model licence gate.

## Decisions waiting on Tora

- **Decided (Tora, 12 December 2026):** the splat code and research may go public in orrun-fx. Run a secret scan of the filtered history before the import.

1. Allow one Windows GPU check for gsplat on the self-hosted runner once its security issue is fixed.

## Links

- Old repo: https://github.com/ToraEch/Anatomical-splat-character (docs: `research-and-roadmap.md` with the splats vs polygons scorecard, `orrun-fx-merge-plan.md`, `research/insideout-audit.md`, `appearance.md`, `flesh.md`, `painter.md`, `field-modeling.md`, `format/character-package.md`)
- Research and roadmap page: https://claude.ai/artifact/BaNZA2vW7WkDTcub8TmN7o
- Field modeling research page: https://claude.ai/artifact/WjaL2g5MUEoRF3QS15sBaa
- Sister briefing page (InsideOut and Orrun FX): https://claude.ai/artifact/61NZNWZheMbas1gar7BVWW
- InsideOut (frozen): https://github.com/ToraEch/InsideOut
