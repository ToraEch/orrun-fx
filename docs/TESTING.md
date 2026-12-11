# Testing: making Orrun FX hard to break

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

## Running them

```bash
pytest                          # everything fast (what CI runs)
pytest --nightly                # add the heavy tests
pytest --gpu                    # add CUDA tests (CPU vs GPU, GPU limits, GPU viewport)
ORRUNFX_FUZZ_SCALE=100 pytest tests/fuzz tests/property   # fuzz harder
ORRUNFX_SOAK_MINUTES=120 pytest tests/soak --nightly
python tests/agent/agent_tester.py --turns 40             # AI tester (ANTHROPIC_API_KEY or `ant auth login`)
```

A Hypothesis failure prints the shortest input that breaks the rule and a
`@reproduce_failure(...)` line that replays it exactly.

## Golden images

References live in `tests/golden/images/<platform>/`. The viewport render must
match pixel for pixel on the platform that made it. Simulated shots allow a
tiny fraction of pixels to differ (CPUs round floats slightly differently and
SPH is chaotic); moving a box by 1 cm already fails them. On a failure the new
render and a red diff image go to `tests/golden/_out/` (uploaded by CI). When a
change is intended:

```bash
pytest tests/golden --update-goldens
```

## The engine's contract (what the tests enforce)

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

## What these tests found and fixed (December 2026)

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
