# Orrun Render (experimental)

Our own path tracer for **Gaussian splats and polygon meshes in one scene**, written in NVIDIA Warp.
The goal is to beat Blender Cycles on the shots our film depends on: splat skin close-ups (Cycles renders
SSS on splats black), splats and meshes lit together, and spectral skin. Design, targets and roadmap:
[the design page](https://claude.ai/artifact/Mn8kL1bkNykU59k4HSRrd1).

**Kept separate on purpose.** This folder is its own package (`orrunrender`) with its own tests and its own
workflows (`renderer-tests`, `renderer-bench`), which run only when this folder changes. Nothing in
`orrunfx`, the app or the character code imports it, and the main test suite skips `experimental/`. It
joins Orrun FX only if Tora decides it has earned it (the R8 hero gate). Its benchmark-only dependencies
(`bpy`, `flip-evaluator`) are dev tools, not app components; they go in `components.toml` only if the
renderer joins the app.

## What R0 + R1 do

- **Hybrid trace.** Triangles in a Warp mesh BVH, Gaussians in a second Warp BVH (boxes around each 3-sigma
  ellipsoid). A ray stops at a Gaussian with probability equal to its opacity at the ray's closest point
  (the 3DGRT response); the nearest accepted Gaussian or triangle wins. Each Gaussian is accepted
  independently, so this equals front-to-back compositing in expectation, with no sorting. Shadow rays
  use the exact product of (1 - alpha). Flat 2D surfels (third scale 0) get an exact ray-disc test.
- **Path tracing.** Two-sided Lambertian surfaces, two-sided emissive triangles, constant sky, light
  sampling with MIS (power heuristic), Russian roulette. `max_bounces` counts like Cycles' Max Bounces.
- **Benchmark harness.** `orrunrender.bench.cycles` rebuilds any scene one to one in Cycles through `bpy`
  (surfels as disc meshes whose shader mixes a Transparent BSDF by the same Gaussian alpha), and
  `orrunrender-bench` scores converged agreement (FLIP), equal-time noise (relMSE) and samples per second,
  plus white furnace tests.

## What R2 adds: spectral colour

- `Renderer(scene, spectral=True)` (CLI `--spectral`) carries four wavelengths per path (hero-wavelength
  sampling, 360-830 nm) and accumulates CIE XYZ; `image("srgb" | "acescg" | "xyz")` converts at the end.
  `--exr --space acescg` writes a float OpenEXR tagged with ACEScg chromaticities.
- RGB colours become smooth spectra with the Jakob-Hanika sigmoid-polynomial model, fitted per colour
  (`orrunrender.spectral.uplift`; it matches Mitsuba's spectra within 0.002). RGB lights follow
  Mitsuba's uplift-times-D65 rule; `add_material(..., blackbody_k=2856)` makes a blackbody light
  (tungsten, CIE illuminant A) normalised to the given luminance.
- CIE 1931 colour matching functions and D65 live in `src/orrunrender/data/cie.npz`, exported from
  Mitsuba 3's tables by `tools/export_cie_tables.py`.
- Mitsuba 3 (`pip install mitsuba`, BSD-3), a spectral research renderer, is the accuracy reference:
  `orrunrender.bench.mitsuba` rebuilds mesh scenes one to one (two-sided emitters by a back-facing copy,
  since Mitsuba's area lights shine one way), and `orrunrender-bench` reports CIEDE2000 on a 24-patch
  colour chart under daylight and tungsten.

## What R3 adds: subsurface scattering through splat skin

- `add_material(albedo, subsurface=1, subsurface_radius=(r, g, b), subsurface_ior=1.4,
  subsurface_roughness=1)` and, per Gaussian, `Gaussians.subsurface` / `subsurface_radius`: a random-walk
  subsurface material written to match Cycles' "Subsurface Scattering" node, Random Walk method (van de
  Hulst albedo mapping, rough refractive entry, Dwivedi-guided walk with MIS, diffuse exit). On a test
  sphere it agrees with Cycles within 0.6% per channel. Spectral renders walk each hero wavelength with
  its own mean free path.
- **The walk's boundary is whatever `trace` accepts, splats included.** Surfels with subsurface form a
  closed, outward-facing shell: from outside they are seen only from the front, and a walk stops only
  where it crosses a surfel from back to front. Without that rule the skin's overlapping discs (it is
  several discs deep) trapped walks between layers and the shell came out about 40% too dark.
- **Light choice by distance.** Next-event estimation now picks among up to 64 emissive triangles by
  power over squared distance at the shading point (Cycles' light tree does this and more). On the
  backlit ear this cut noise 7.7x; a real light tree stays in R6.
- B4 `skin` bench scene: a head-sized sphere and a thin ear lit from behind, as meshes (both renderers)
  or as surfel shells (`kind="surfel"`). The bench scores the splat skin against the converged Cycles
  mesh render by mean CIEDE2000 over the skin pixels (target 4: <= 2), and does the same for Cycles
  rendering those surfels as disc meshes.

## Use

    pip install -e "experimental/orrun-render[dev,bench]"     # bench extra: bpy 5.3 needs Python 3.13
    orrunrender cornell --spp 1024 --res 256 --out cornell    # cornell.png + cornell.npy
    orrunrender-bench --res 256 --ref-spp 4096 --seconds 10 --device cuda:0 --out bench-out
    cd experimental/orrun-render && python -m pytest -q       # ORRUNRENDER_GPU=1 runs them on CUDA

On a GPU, run the benchmark from the Actions tab (`renderer-bench`) or label a pull request
`renderer-bench`: it uses the local 4090 when idle, else a RunPod 4090.

## Findings so far

- **Splat skin scatters like the mesh it stands for.** At 8000 surfels a subsurface surfel sphere matches
  the mesh sphere within 0.3%, 0.2% and 2.4% (R, G, B) in a white sky (CPU, 1024 spp). Cycles, given the
  same surfels as disc meshes with its Random Walk subsurface, is off by mean CIEDE2000 8.3 on the B4 skin
  (ours 3.5, the same as our own mesh at that low sample count; CPU, 48 px, 256 spp).

- **Tungsten light shows what spectral rendering buys.** On the colour chart under a 2856 K blackbody,
  Orrun Render's spectral mode is within mean CIEDE2000 0.24 of Mitsuba 3, while RGB rendering, in both
  Cycles and our own RGB mode, is off by 2.9 on average and 8.75 on the worst patch (CPU, 96x64). Under
  daylight all three stay below 0.4.

- On the CPU at 64x64 and 2048 spp, Orrun Render and Cycles 5.3 agree to 0.16% brightness on the Cornell
  box and 0.15% (FLIP 0.017) on the splat-and-mesh room.
- **Cycles counts exactly coplanar, overlapping transparent faces only once.** A 5x5 sheet of overlapping
  60%-opacity discs in one plane let through 0.43 of the light in Cycles instead of the correct 0.08
  (Orrun Render: 0.080). With every disc at its own depth, Cycles agrees (0.078). Benchmark scenes keep
  surfels off a shared plane for this reason.
