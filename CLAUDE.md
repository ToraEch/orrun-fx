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
- **CI heals itself; don't nurse it.** Failed jobs from outside causes are re-run once and stuck jobs are
  cancelled by the CI doctor; flaky tests are quarantined through `flaky` issues (docs/TESTING.md "Self-healing
  CI"). Every job needs `timeout-minutes`; speed limits in tests use `check_speed`/`assert_fast`, never a raw
  time assert. **One owner per shared failure:** if a failure isn't from your change, check the open
  `ci-broken` and `flaky` issues before fixing it. If one is assigned, wait or rebase; if none, open one, assign
  yourself, and fix it in its own small PR, so parallel PRs don't fix the same bug three times.
