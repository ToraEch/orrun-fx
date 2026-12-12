# Anatomical splat characters

A character pipeline built on Gaussian splats instead of polygons, and built from the inside out.

> **Part of Orrun FX.** This package moved here on 12 December 2026 from the private repo
> `ToraEch/Anatomical-splat-character`, with its history (`git log -- packages/splatchar`). PR numbers
> in the imported commit messages are written as `ToraEch/Anatomical-splat-character#N` and refer to
> that repo, not to orrun-fx. Its docs are in [docs/characters](../../docs/characters/), its CI is the
> `char-*` workflows in `.github/workflows/` (they run only when files here change), and GPU jobs
> start RunPod pods through Orrun FX's own launcher (`src/orrunfx/cloud/runpod.py`). The plan for
> what comes next (core split, Orrun FX adapter, colliders, polygon and splat tracks) is
> [docs/characters/orrun-fx-merge-plan.md](../../docs/characters/orrun-fx-merge-plan.md).

## The idea

1. **Bones**: rigid bones driven by a standard rig.
2. **Muscles**: signed-distance-field "clay" shapes attached to the bones that bulge, slide and blend smoothly at joints.
3. **Fat and skin**: a simulated layer over the muscles that slides, stretches and jiggles.
4. **Splats**: Gaussian splats riding on the outer skin surface for a photoreal look, with no UVs.

## Open questions this project works through

- **Getting appearance onto splats**: capture in flat light, separate albedo from lighting so characters relight, and tie splat density to skin stretch.
- **Anatomical data**: where reference anatomy comes from, and how to keep humans or invented creatures anatomically plausible without deformed results.
- **Authoring without photos**: how a modeler or animator builds a splat character from a concept or an AI-made texture.
- **Agent control**: an MCP interface so an AI agent can drive the whole pipeline the same way a human artist would.
- **Adoption**: whether artists and studios would actually use it, judged against current research.

## Status

Foundation in place: the character package format (v0.1), a reference writer, reader and validator,
the splat binding maths, a stub character to build against, and one command API shared by a CLI and
an MCP server. No real body, muscles, simulation or rendering yet.

- Format spec: [docs/format/character-package.md](../../docs/characters/format/character-package.md)
- Research and roadmap: [docs/research-and-roadmap.md](../../docs/characters/research-and-roadmap.md)
- Splat Painter (Substance-style layered painting on splats, Blender 5.3 add-on): [docs/painter.md](../../docs/characters/painter.md)

## Try it

```sh
pip install -e ".[dev]"
splatchar create-stub-character --out-dir out
splatchar validate --path out/StubArm/stub_arm_v001/stub_arm.usda
splatchar-mcp            # the same commands as MCP tools, over stdio
pytest
```

## Core and extras

Orrun FX imports only the light core (`splatchar.core.CORE_MODULES`: anatomy field, skeleton and MHR
loader, skin sheet, flesh solver, implants, validator, package reader and writer, GPU posing), which
needs numpy, Warp and OpenUSD and nothing else. Everything else is an extra with its heavy imports
inside the functions that use them:

| Extra | Installs | For |
| --- | --- | --- |
| (none) | numpy, `warp-lang>=1.20`, `usd-core>=26.3` | the core, inside the Orrun FX app |
| `look` | Pillow | captures, condition maps, the Splat Painter |
| `splat` | Pillow, torch, gsplat | appearance fitting and our splat renderer (RunPod image, or a `python-tool` component) |
| `spike` | scipy | coverage metrics, some fits |
| `mcp` | mcp | the standalone `splatchar-mcp` server |
| `dev` | pytest, ruff, Pillow, mcp, scipy | tests |

`tests/test_core_split.py` imports every module with torch, gsplat, scipy, mcp, Pillow and mhr
blocked, and checks the core never loads an extra.

## Layout

| Path | What |
| --- | --- |
| `src/splatchar/conventions.py` | Units, axes, prim names, attribute names |
| `src/splatchar/package.py` | Write and read versioned USD packages |
| `src/splatchar/splats.py` | Splat binding and posing (numpy reference for GPU code) |
| `src/splatchar/skinning.py` | Forward kinematics and linear blend skinning |
| `src/splatchar/anatomy.py` | Muscle data |
| `src/splatchar/validate.py` | Structured checks, the same for people and agents |
| `src/splatchar/stub.py` | Stub arm character for building layers in parallel |
| `src/splatchar/commands.py` | The one command API; `cli.py` and `mcp_server.py` wrap it |
| `src/splatchar/family/` | Family traits (numpy only): relatives inherit face regions, proportions, height and colours from their parents; `family_*` commands; see [family-traits.md](../../docs/characters/family-traits.md) |
| `src/splatchar/paint/` | Splat Painter engine (numpy only): layers, masks, bakes, smart materials, brushes; `paint_*` commands |
| `blender/splat_painter/` | Splat Painter Blender add-on (thin UI on the engine); build with `scripts/build_blender_addon.py` |
| `char-gpu-*` workflows | RunPod GPU jobs from Actions, light (4090) and heavy (L40S) tiers, through `orrunfx.cloud.runpod`; see [CLOUD_GPU.md](../../docs/characters/CLOUD_GPU.md) |

Licensed GPL-3.0-or-later. Two data files carry their own licences: `src/splatchar/data/zanatomy_mhr.json` is CC BY-SA 4.0 (derived from Z-Anatomy and BodyParts3D) and `src/splatchar/data/mhr_neutral.json` is Apache-2.0 (Meta MHR). See [docs/anatomy/README.md](../../docs/characters/anatomy/README.md#data-sources-and-licences).
