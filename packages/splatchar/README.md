# Anatomical splat characters

A character pipeline built on Gaussian splats instead of polygons, and built from the inside out.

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

- Format spec: [docs/format/character-package.md](docs/format/character-package.md)
- Research and roadmap: [docs/research-and-roadmap.md](docs/research-and-roadmap.md)
- Splat Painter (Substance-style layered painting on splats, Blender 5.3 add-on): [docs/painter.md](docs/painter.md)

## Try it

```sh
pip install -e ".[dev]"
splatchar create-stub-character --out-dir out
splatchar validate --path out/StubArm/stub_arm_v001/stub_arm.usda
splatchar-mcp            # the same commands as MCP tools, over stdio
pytest
```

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
| `src/splatchar/paint/` | Splat Painter engine (numpy only): layers, masks, bakes, smart materials, brushes; `paint_*` commands |
| `blender/splat_painter/` | Splat Painter Blender add-on (thin UI on the engine); build with `scripts/build_blender_addon.py` |
| `src/splatchar/cloud/runpod.py` | RunPod GPU jobs from Actions, light (4090) and heavy tiers; see [docs/CLOUD_GPU.md](docs/CLOUD_GPU.md) |

Licensed GPL-3.0-or-later. Two data files carry their own licences: `src/splatchar/data/zanatomy_mhr.json` is CC BY-SA 4.0 (derived from Z-Anatomy and BodyParts3D) and `src/splatchar/data/mhr_neutral.json` is Apache-2.0 (Meta MHR). See [docs/anatomy/README.md](docs/anatomy/README.md#data-sources-and-licences).
