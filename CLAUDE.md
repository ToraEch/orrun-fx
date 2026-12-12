# Notes for contributors and coding agents

- **Outside tools and models are listed in `src/orrunfx/components/components.toml`.** When a change makes
  Orrun FX download, install or depend on something outside this repo (a solver, a native library, an AI
  model, a release asset), add or update its entry in the same change, plus its row in
  `docs/COMPONENTS.md`. The installer, the setup window (per-tool progress bars) and
  `orrunfx-components` all read that list. `pytest tests/components` fails when a module downloads
  something the list does not name or a pinned version disagrees with the code.
- Only free tools. Ship a tool inside the installer (`bundle = true`) only if its licence allows
  redistribution; models with use rules get `accept_licence = true`.
- Tests: `pytest -q` (see docs/TESTING.md). UI actions added to the app also go into the UI monkey test.
