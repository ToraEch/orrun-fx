# Testing

Everything is unit tested and CI runs on Windows and Linux with Python 3.12 and 3.13 (`.github/workflows/tests.yml`). GPU runs go to the local RTX 4090 first, then a RunPod pod (`gpu-tests.yml`, [CLOUD_GPU.md](CLOUD_GPU.md)).

## UI stress tests

`tests/stress/test_ui_monkey.py` drives the whole window the way a hurried user would, in seeded random sessions: viewport clicks and drags with every tool, keyboard shortcuts, undo and redo bursts, property edits (some past their limits), adding, wiring, dragging and deleting nodes, timeline scrubbing and cooking, resizing, workspaces, floating docks, the command palette and loading scenes. Commands are queued faster than the worker runs them, so races between the UI and the engine show up.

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
| Linux tests (Python 3.12, 3.13) | full | full |
| Windows tests | Python 3.13, `-m "not slow"` | full, Python 3.12 and 3.13 |
| Installer build, install, self-test | only if `packaging/`, `pyproject.toml`, `src/orrunfx/app/`, `src/orrunfx/components/` or the workflow changed | always |

Pull requests that only touch docs or notes (`*.md`, `docs/`, `LICENSE`) skip every test job; the required
checks still report (as skipped), so they merge in about a minute.

Windows tests run on the PC's spare runner when it is free (see docs/CLOUD_GPU.md). Main's branch
protection requires only the checks every pull request reports; a skipped installer job counts as passed.
