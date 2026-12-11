# Performance

How orrun-fx stays fast, and the numbers behind each choice. Timings are the gate scene
(`fluid_tank_gate`, spacing 0.04, 4,500 particles, 3 boxes, 48 substeps), 24 frames after one warm-up
frame, on Obelisk (RTX 4090, i9-14900KF).

## Fast or repeatable runs

`Settings.repeatable` (default off) chooses between fast runs and bit-identical re-runs. Repeatable CUDA
runs make Warp record every atomic scatter and read a count back to the host after each launch, so
the CPU waits for the GPU about a thousand times a frame. Use repeatable for film caches, renders and
regression tests; leave it off while working. Code: `core/determinism.py`.

| Run | 24 frames | Per frame |
| --- | ---: | ---: |
| 4090, before the switch (always repeatable) | 32.15 s | 1,340 ms |
| 4090, repeatable | 10.90 s | 454 ms |
| 4090, fast | 3.05 s | 127 ms |
| CPU, fast | 14.79 s | 616 ms |

## Frame graphs

A frame is about 2,300 small kernel launches (mostly the rigid solver's 48 substeps). On a fast GPU,
launching them one by one from Python costs more than running them. So the scheduler records the
second frame as a Warp graph and replays every later frame with a single launch
(`coupling/scheduler.py`). Warp records graphs on the CPU too, so CPU runs gain as well.

Rules for a solver that wants its frames replayed (`graph_safe()` returns True):

- No reads back to the host during `step`, `colliders`, `set_colliders`, `reaction_forces` or `apply_forces`.
- No new buffers after the first frame: write into buffers made in `build`, `reset` or the first frame.
- A frame ends with the same buffers in the same Python attributes it began with (the rigid solver
  swaps two states each step, so it needs an even step count per frame).
- Nothing in a step depends on the clock (keyframed solvers read the time on the host, so scenes with
  them step directly).

Scenes that break a rule step directly, as before. Repeatable CUDA runs also step directly, because
their host reads cannot be recorded. If recording fails anyway, the run rewinds, redoes that frame
directly and stays direct, and the log says why. `reset()` drops the graph; it is recorded again.

Replayed frames are bit-identical to stepped frames (tests/core/test_frame_graph.py).

| Run (CPU, spacing 0.1, 12 frames) | Stepped | Replayed |
| --- | ---: | ---: |
| fast | 1.39 s | 0.68 s |
| repeatable | 1.56 s | 0.80 s |

Gate scene on Obelisk (spacing 0.04, 24 frames):

| Run | 24 frames | Per frame |
| --- | ---: | ---: |
| 4090, fast, frame graphs | 0.82 s | 34 ms |
| 4090, fast, stepped | 3.15 s | 131 ms |
| 4090, repeatable (always stepped) | 10.15 s | 423 ms |
| CPU, fast, frame graphs | 13.73 s | 572 ms |

On the 4090 that is 39x faster than before the fast/repeatable switch and 17x faster than the CPU.
On the CPU the gain shrinks as scenes grow (about 7% here), because CPU time is kernel work, not launches.
On CUDA, fast runs with and without graphs differ only by the usual noise of unordered atomics.

## Rigid substeps

Rigid bodies now take 24 substeps a frame and the fluid keeps 48 (`Simulation(rigid_substeps=24)`); the
rigid solver was most of a frame's kernel launches. The gate's box heights after 10 s (CPU, spacing
0.05) barely move:

| Rigid substeps | light | neutral | heavy | surface |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 0.396 | 0.287 | 0.107 | 0.379 |
| 24 | 0.405 | 0.284 | 0.107 | 0.377 |
| 16 | 0.402 | 0.285 | 0.107 | 0.378 |

On the CPU it changes nothing (fluid kernels are 90% of the time); the gain is on the GPU.

## Next

- Cloth: VBD steps read the clock on the host (sewing, keyframed bodies), so cloth scenes step directly.
  Moving that time onto the device would let them replay too. ZOZO runs in its own process.
