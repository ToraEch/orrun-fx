# Upgrade path after 1.0

How Orrun FX keeps up as the technology under it changes, without breaking artists' scenes. It is written before 1.0 on purpose: several of these rules need hooks in the code now, and they cost far more to add later.

## What will change under us

| Layer | What we use now | What is likely to change | How we stay ready |
| --- | --- | --- | --- |
| GPU compute | NVIDIA Warp, Newton | New Warp and Newton releases every few weeks; new RTX generations | Solvers sit behind the coupler's solver interface, so one solver can be swapped without touching the others. Warp is pinned per release and tested on the 4090 nightly |
| Viewport | OpenGL through PyOpenGL | Houdini 22 removed OpenGL and Blender 5.3 made Vulkan the default; OpenGL drivers will get less care | All drawing goes through one viewport backend interface. Before 1.0 a Vulkan backend (Slang shaders, as ARCHITECTURE.md plans) runs next to OpenGL. OpenGL stays as the fallback for one LTS cycle after Vulkan becomes the default |
| UI toolkit | Qt 6 (PySide6) | Qt minor releases twice a year | Pin the PySide6 version in each installer; move up once per minor release after the UI monkey and screenshot tests pass |
| Python | 3.12 and 3.13 | A new CPython every October | Support the two newest CPython versions that Warp, Newton and PySide6 all support. The installer embeds one |
| Scene data | OpenUSD (usd-core), our `.orrun` files | USD releases each quarter; new schemas (Gaussian splats arrived in 26.03) | Write standard USD schemas where they exist and keep our own attributes namespaced, so new USD versions read old caches |
| Solvers | ZOZO (our own build), VBD, SPH, XPBD | Better published methods each year (SIGGRAPH, papers with code) | A new solver joins as an extra backend next to the old one, must pass every gate shot the old one passes, and becomes the default only when it is better on those shots |
| AI models | Third-party models listed in `components.toml`, then our own small models | Better open models every few months; licences change | See "Models" below |
| Agent protocol | MCP 2.x | The MCP spec keeps growing (images, streaming, tasks) | The server reports its version; tools are added, never silently changed (see "Promises") |

## Promises to artists

These are the rules that let people trust a 1.0.

1. **Old scenes always open.** Every `.orrun` scene, character package and cache carries a format version. Each release ships migration steps from every earlier version. CI keeps a corpus of saved scenes from each release and opens all of them on every PR. *Needed now: `.orrun` files have no format version yet; add one before 1.0.*
2. **Nodes are versioned, not changed.** When a node's behaviour must change, a new version of the node type is added (the way Houdini ships "Voronoi Fracture 2.0") and old scenes keep the old version until the artist upgrades it with one click. *Needed now: node types need a version field.*
3. **Tools and commands are stable.** MCP tools and commands keep their names and arguments within a major version. A tool to be removed is marked deprecated for at least two minor releases, and the agent skill says what replaces it.
4. **Results stay the same on purpose.** A sim's result changes between releases only when the release notes say so. Golden tests catch accidental changes.
5. **Updates never surprise.** The app checks for new versions and component updates (already built), shows what changed, and never updates a model or solver in the middle of a project unless asked. A project can pin its versions.

## Releases

- **Versions:** semantic versioning. Major = scene format or API break (rare, with migrations); minor = features; patch = fixes.
- **Cadence:** a minor release about every three months, patches as needed.
- **LTS:** one release a year is long-term support with two years of fixes, like Blender's LTS, for productions that must not change mid-film.
- **Channels:** stable, plus an opt-in preview channel built from main.

## Models

Every AI feature is a task (paint skin, background voice, voice conversion, neural cloth, upres) behind one interface, never tied to one model.

- **Swap rule:** a new model replaces the current one only when it beats it on that task's gate set (the same images, lines or drapes, scored the same way) and its licence passes our check (free, commercial use, redistribution if we bundle it).
- **Our own models are re-trainable:** the data generators (for example the ZOZO drape generator for neural cloth), training recipes and evaluation sets live in the repo, so when a better architecture or GPU arrives we retrain instead of starting over. Weights ship through `components.toml` like any other component.
- **Third-party models leave when we can replace them:** each one in `components.toml` notes which own-model step would remove it.
- **AI stays optional:** by default the AI helps with setup, checks and busywork; generating whole models or garments is there when asked, never forced.

## Watching the field

| What | When | Output |
| --- | --- | --- |
| Feature parity re-audit (Houdini, Blender, Marvelous Designer, Nuke) | Within a month of each release: Houdini yearly (mid-year), Blender three times a year, MD twice a year | Rows updated in FEATURE_PARITY.md and GARMENT_PARITY.md |
| Component and dependency check | Weekly (already automated: link, size and checksum checks, update check) | Issues for anything outdated or broken |
| Tech radar: papers with code, new open models, licence changes | Every three months | A short report with "adopt, try, watch, drop" for each item, and roadmap changes it proposes |
| Hardware | With each new NVIDIA generation | Benchmarks of the gate shots on the new card; CPU fallback stays working |

## Before 1.0 checklist

- [ ] Format version in `.orrun` files and migrations, with an old-scene corpus test in CI
- [ ] Version field on node types, and a one-click upgrade
- [ ] Viewport backend interface, then a Vulkan backend beside OpenGL
- [ ] MCP server and command API version reported, plus a deprecation path in the agent skill
- [ ] Project pinning of components and solver versions
- [ ] Release channels (stable, preview) and the first LTS plan
