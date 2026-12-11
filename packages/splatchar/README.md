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

Early research and design. Nothing to build or run yet.
