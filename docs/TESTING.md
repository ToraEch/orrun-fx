# Testing

Everything is unit tested and CI runs on Windows and Linux with Python 3.12 and 3.13 (`.github/workflows/tests.yml`). GPU runs go to the local RTX 4090 first, then a RunPod pod (`gpu-tests.yml`, [CLOUD_GPU.md](CLOUD_GPU.md)).

## UI stress tests

`tests/stress/test_ui_monkey.py` drives the whole window the way a hurried user would, in seeded random sessions: viewport clicks and drags with every tool, keyboard shortcuts, undo and redo bursts, property edits (some past their limits), adding, wiring, dragging and deleting nodes, timeline scrubbing and cooking, resizing and moving the window, minimizing, workspaces (tabs and Ctrl+PgUp/PgDn/number keys), the character Show switch, importing and picking characters, panel juggling (floating, moving floating panels half off screen, re-docking to any side, tabbing, splitting, dragging splitters, closing and reopening panels), the command palette and loading scenes. `test_rearranging_panels_while_playing_and_cooking` does the panel juggling nonstop while the simulation plays and the graph cooks. Commands are queued faster than the worker runs them, so races between the UI and the engine show up.

A session fails on:

- any exception raised inside Qt (slots, paint events) or a direct call,
- a worker crash (a refused command is fine; it is a message to the user),
- any drift between the engine, the node editor, the outliner and the viewport, or a graph that no longer validates or re-cooks to the same scene.

The failure message names the seed and the last actions, so it reproduces:

```
ORRUNFX_STRESS_SEEDS=37 ORRUNFX_STRESS_STEPS=250 python -m pytest -q tests/stress
```

Every PR runs three short sessions plus targeted bursts (rapid undo/redo, 60 nodes, keys hammered while cooking). `ui-stress.yml` runs 30 fresh seeds of 300 actions on Windows and Linux nightly and on every merge to main.

Bugs it found when it was added: a property field for an object that a queued undo had removed, a stale selection after a node edit, fast repeated adds picking the same name, the viewport drawing a scene the worker was changing, and `create_object` changing the graph and then reporting failure when the solver was cut off from the Output.

## What runs where (CI)

To keep pull requests to about 10 minutes:

| | Pull request | Merge to main and nightly |
| --- | --- | --- |
| Linux tests | full, Python 3.13 | full, Python 3.12 and 3.13 |
| Windows tests | Python 3.13, `-m "not slow"` | full, Python 3.12 and 3.13 |
| Installer build, install, self-test | only if `packaging/`, `pyproject.toml`, `src/orrunfx/app/`, `src/orrunfx/components/` or the workflow changed | always |

Pull requests that only touch docs or notes (`*.md`, `docs/`, `LICENSE`) skip every test job; the required
checks still report (as skipped), so they merge in about a minute.

Windows tests run on the PC's spare runner when it is free (see docs/CLOUD_GPU.md). Main's branch
protection requires only the checks every pull request reports; a skipped installer job counts as passed.

## Running fast

CI runs the suite in parallel with pytest-xdist, one worker per core. Tests marked `serial` measure time or
speed (soak, huge scenes, "the UI never blocks"), so they run alone afterwards where nothing else slows them.
On pull requests their speed limits only warn (see "Self-healing CI").
ZOZO tests share one worker, because ZOZO runs one simulation per machine at a time. Coverage is measured on
one CI job only (it slows a run by about a fifth), and compiled Warp kernels are cached between CI runs.
No test is skipped to save time.

Every night the whole suite also runs in a new shuffled order (pytest-randomly, seeded with the run
number), so a test that only passes after another one shows up. CI fails if line coverage drops
below 80% (measured without the ZOZO, Blender and GPU jobs, which test their code separately).

## Self-healing CI

CI should not need a person, or a Claude thread, to nurse it. What does the nursing instead:

- **Every job has `timeout-minutes`** (about 2-3x its usual time), and every CPU/GPU test run has
  pytest-timeout (10 minutes per test, thread method), so a hang fails with the stuck test's stack instead of
  holding a runner for hours. On the PC the Windows CPU job hides the RTX 4090 (`CUDA_VISIBLE_DEVICES=-1`) so
  its workers never open CUDA contexts beside the GPU runner's job.
- **One rerun of a failed test** (pytest-rerunfailures, `--reruns 1`). A test that fails and then passes is
  reported as a `flaky test` warning on the job.
- **Flaky tests are quarantined, not retried forever.** The CI doctor turns each `flaky test` warning into an
  issue titled `Flaky test: <test id>` (label `flaky`). While it is open, the `tests` workflow skips that test
  on pull requests and pushes (`ORRUNFX_QUARANTINE`); the nightly run still runs it. Fix the cause, close the
  issue, and the test is back.
- **No wall-clock asserts in PR tests.** Shared runners slow a job 2-5x at random. Speed limits go through
  `check_speed` / `assert_fast` (`tests/orrunfx_testing.py`): they fail on the nightly run
  (`ORRUNFX_STRICT_TIMING=1`, or `--nightly`) and only warn on pull requests. `tests/cloud/test_ci_health.py`
  rejects a raw `assert time.time() - t < N`. A loop that waits for something with a deadline is fine.
- **CI Python is 3.12/3.13 only**, from setup-python or uv, never a machine's own Python (the PC has 3.14,
  where some dependencies have no wheels). apt installs retry three times (mirrors sometimes answer 403).
- **The CI doctor** (`.github/workflows/ci-doctor.yml`, `src/orrunfx/cloud/ci_doctor.py`) runs on GitHub's
  runners every 15 minutes, on every merge to main, and at the end of every `tests` run (its last job wakes
  the doctor). GitHub's cron never fired in this repo until December 2026, so the schedule alone can't be
  trusted. Each tick it:
  - cancels a run whose job is far past its usual time (2.5x its median, at least 20 minutes over) and re-runs
    it once;
  - re-runs once a run that failed for an outside reason: a lost runner, apt or download errors, a pod that did
    not start, a crash (exit 137/139/134). A test that is still red after pytest's own rerun is a real failure
    and is not retried;
  - opens the `flaky` issues above;
  - keeps one `CI broken on main` issue (label `ci-broken`) while **any** workflow's newest finished run on
    main is red: failing tests, a failed build or install step, or a workflow file so invalid it never started
    (it then shows up under its path instead of its name). The issue lists each red workflow and why, and is
    closed when all of them are green again;
  - starts a nightly workflow by hand (`tests`, `gpu-tests` with `nightly`, `ui-stress`, `mutation`) when its
    last nightly run is over 26 hours old, so a schedule that doesn't fire can't silently skip the nightly
    tests;
  - once a day writes a short report (green first try, green after retry, failures by cause, stuck jobs,
    queue wait, PR run time, quarantined tests) to the `CI health` issue.
- **A running check on main always finishes.** On a pull request a newer commit cancels the older run; on main
  only a run still *waiting* is replaced by the newer merge (one at a time per workflow). Cancelling running
  main runs at every merge left main with no finished `tests` or `gpu-tests` result for hours.
- **Workflow files are checked before they land** (`tests/cloud/test_workflow_runs.py`): every workflow has a
  name, and expressions only use contexts GitHub allows at that key (for example no `runner.temp` in a job's
  `env`; set it in a step through `$GITHUB_ENV` instead).
  Try it by hand: `GITHUB_TOKEN=... python -m orrunfx.cloud.ci_doctor tick --repo ToraEch/orrun-fx --dry-run`
  or `... report --hours 24`.

**One owner per shared failure.** When a failure is not caused by your own change (it fails on main or on
other PRs too), check the open `ci-broken` and `flaky` issues first. If one exists and is assigned, do not fix
it again in your PR: wait for it, or rebase once it lands. If none exists, open one, assign yourself, and fix
it in a small PR of its own.

## Extreme tests

"A buggy tool is a bad tool." Besides the unit, UI and gate tests, Orrun FX has
eight kinds of extreme tests. The fast versions run on every pull request
(Windows and Linux); the heavy versions run every night on the RTX 4090.

| Kind | Where | Every PR | Nightly (4090) |
|---|---|---|---|
| Fuzzing: commands, MCP calls, damaged scene files, cache export, whole simulations | `tests/fuzz` | ~1,500 random cases | x100 cases, failures remembered between nights |
| Property tests: random editing sessions; undo/redo exact, save/load identical, graph sound | `tests/property` | 60 sessions x 40 steps | x100 |
| Physics sanity: free fall, momentum, energy, still water, extreme settings, determinism | `tests/physics` | yes | + CPU vs GPU agreement |
| Golden images: viewport render (exact) and simulated reference shots | `tests/golden` | yes | + GPU viewport |
| Huge scenes: 1k objects edited one at a time, undo memory | `tests/huge` | yes | 10k objects, 10k rigid bodies and 1M-30M particles on the GPU |
| Crash safety: hard-kill mid-save, mid-edit, mid-simulation; autosave recovery | `tests/crash` | 6 kills each | 40 kills each |
| Soak: hours of scene switching, simulating, undo, export, save/load; memory and speed watched | `tests/soak` | 20 s | 2 h CPU + 2 h GPU |
| AI agent tester: Claude drives the engine through MCP looking for bugs | `tests/agent` | harness only | 40 turns (needs the `ANTHROPIC_API_KEY` secret) |

### Running them

```bash
pytest                          # everything fast, one process
pytest -n auto --dist loadgroup -m "not serial" && pytest -m serial
                                # the same, in parallel (what CI runs; about 2.5x faster on 4 cores)
pytest --nightly                # add the heavy tests
pytest --gpu                    # add CUDA tests (CPU vs GPU, GPU limits, GPU viewport)
ORRUNFX_FUZZ_SCALE=100 pytest tests/fuzz tests/property   # fuzz harder
ORRUNFX_SOAK_MINUTES=120 pytest tests/soak --nightly
python tests/agent/agent_tester.py --turns 40             # AI tester (ANTHROPIC_API_KEY or `ant auth login`)
```

### Mutation testing

`mutmut` (free, `pip install mutmut`) changes one small thing at a time in the
core input checks (`core/validate.py`) and the coupling scheduler, then runs
the tests. A change that no test notices ("survived") marks code the tests run
but do not really check. The `mutation` workflow runs it every night on GitHub's
runners and lists survivors in the run summary; it never blocks a PR. Locally:
`python -m mutmut run --max-children 4 && python -m mutmut results`. The first
run (December 2026) found that nothing checked error messages, bools passed as
numbers, the scheduler's exact step order and clock, or a typo in a parameter
kind (which used to check nothing and now raises). `tests/core/test_validate_edges.py`
and `tests/coupling/test_scheduler_edges.py` pin those down. Mutants that only drop
`strict=True` from a `zip` survive on purpose: the lengths are already checked.

### The GPU job

The GPU job (4090 or a pod) runs the suite in parallel with `--gpu`, minus tests
marked `cpu_heavy`: slow tests pinned to `device="cpu"` that the CPU jobs already
run on every PR (the list is `_CPU_HEAVY` in `tests/conftest.py`). The full sound
gate on the GPU (~12 minutes on a pod) runs in the nightly step only. Each run
prints its 30 slowest tests; add a test to `_CPU_HEAVY` or mark it `nightly` when
it grows past a minute there.

A Hypothesis failure prints the shortest input that breaks the rule and a
`@reproduce_failure(...)` line that replays it exactly.

### Golden images

References live in `tests/golden/images/<platform>/`. The viewport render must
match pixel for pixel on the platform that made it. Simulated shots allow a
tiny fraction of pixels to differ (CPUs round floats slightly differently and
SPH is chaotic); moving a box by 1 cm already fails them. On a failure the new
render and a red diff image go to `tests/golden/_out/` (uploaded by CI). When a
change is intended:

```bash
pytest tests/golden --update-goldens
```

### The engine's contract (what the tests enforce)

* A command either works or raises `CommandError` with a readable reason. It
  never crashes, and a refused command changes nothing (no half edits, no
  undo step). An unexpected failure inside a command is reported as
  `InternalError`, the scene is put back exactly as it was, and the tests fail.
* MCP agents always see the reason a call was refused.
* No NaN or infinity can enter a scene, a saved file or a result. If a solver
  ever goes unstable, stepping stops with a clear error instead of handing out
  NaN.
* Saves are atomic: a crash or a kill mid-save keeps the previous file.
* With autosave on (`Engine.enable_autosave(path)`), every finished edit
  survives a crash; `Engine.recover(path)` brings the scene and cooked frame back.
* Undo restores exactly the previous scene; save then load is identical.

### What these tests found and fixed (December 2026)

* ~15 inputs that crashed commands instead of being refused (wrong types,
  lists where names go, `inf` positions, empty tank corners, bad devices and
  seeds, preset options, node layouts) and fields that could be set to
  nonsense (`solver`), coupling of unknown solvers or a solver to itself.
* Loading a damaged or hand-edited scene file could crash or load invalid data.
* Saving was not atomic: killing the app mid-save destroyed the scene file.
* MCP agents only saw "Error executing tool" instead of the reason.
* Cache export wrote invalid USD for some names (non-ASCII, or two names that
  clean up the same).
* Very light or tiny boxes in water, very dense water and 1 fps exploded or
  went NaN (lagged coupling ignored the fluid's added mass; impacts treated the
  box as infinitely heavy; long frames broke the fluid's stability limit).
  Sideways or zero gravity froze the fluid. Overlapping light boxes spun up to NaN.
* Editing big scenes slowed down quadratically and the undo history would
  have used gigabytes at 10k objects; now ~200 KB per step and ~4x faster.
