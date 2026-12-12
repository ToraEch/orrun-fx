# Orrun Drape: our own fast neural cloth

ZOZO makes film-quality cloth, but sewing and settling a garment takes it from tens of seconds to minutes.
Orrun Drape is a small neural network that shows the same garment draped in well under a second, so the
pattern window can preview every edit at once. ZOZO still makes the final cloth.

It is ours from end to end:

- **Trained only on our own simulations.** `orrunfx-drape gen` drafts random garments with the outfit
  code (cloth/outfit.py), sews and settles each on a mannequin with ZOZO, and saves the result. No outside
  dataset, no outside model, no licence to track.
- **Small.** About 0.3 to 1.3 MB of weights, depending on the size picked when training.
- **No PyTorch in the app.** PyTorch trains the network (on the 4090 or a pod). The app runs it with
  numpy, which Orrun FX already ships.

Code: `src/orrunfx/cloth/neural/`. Tests: `tests/cloth/test_neural_cloth.py`.

## How it works

A garment becomes a graph: one node per cloth vertex, and edges for the triangle sides, for bending
(the far corners of each pair of neighbouring triangles) and for seams (sewn vertex pairs, rest length 0).
The body becomes a cloud of surface points with outward normals, so any body works: the box mannequin
today, a character's mesh later.

Each vertex sees where the nearest body point is, which way the body faces there, how far it moved last
step, its fabric (areal density, stretch and bend stiffness, thickness), whether it is on a seam or an
outline, and how far through the drape it is. Each edge sees its current vector and length, its flat
pattern length and its strain. World up is +z; nothing depends on where the garment stands.

The network is a mesh graph network (encode, a few rounds of message passing, decode). It predicts how
far each vertex moves in one step. A drape is a few steps (8 by default) from the pattern laid around the
body to the sewn, settled garment, the same steps the training samples are cut into. A short clean-up then
pulls seam pairs together, limits stretch to 3 % and keeps every vertex outside the body, so a preview
never shows cloth through the character.

## Making data and training

```
orrunfx-drape gen DATA --start 0 --count 2000 --backend zozo --seconds 3 --steps 8
orrunfx-drape train DATA drape.npz --iterations 20000 --latent 64 --passes 8
orrunfx-drape eval drape.npz DATA
orrunfx-drape info drape.npz
```

- Sample `i` always uses the same random garment (seed `seed * 1000003 + i`), so a run can stop and carry
  on, and two machines can share one dataset by splitting the id range. Samples already in the folder are
  kept. A sample whose seams did not close (wider than 15 mm) is kept but marked not ok, and training
  leaves it out.
- `--batch N` puts N garments in one simulation, each on its own mannequin 2.5 m apart (stored as if it
  stood alone). Measured on the 4090 (2026-12-12) it saves no time: ZOZO's cost grows with the garments in
  the run, and one garment blowing up slows the whole batch. Keep 1 there. A simulation past `--time-limit` seconds (default 600,
  times the square root of the batch size) is stopped, and its garments are retried one at a time.
- Every 20th sample is held out. `eval` drapes them with the network and reports the mean distance to
  ZOZO's result, the widest seam gap after clean-up and the time per drape.
- Training writes a checkpoint (`drape.npz.ckpt`) every 1000 iterations; running the same command again
  resumes from it.
- Training needs `pip install -e .[train]` (with a CUDA build of PyTorch on the 4090).

The GitHub workflow **neural-cloth** (Actions tab, run by hand) does all of this on a GPU: the 4090 when it
is idle, else one RunPod 4090 pod. On the PC the samples stay in the runner's tool cache between runs. The
weights and report are published as a pre-release `drape-<run id>`. Tell Tora before starting a run (what
runs on the PC, and for how long).

| Machine | Speed |
| --- | --- |
| Data, ZOZO on the 4090 | about 85 s per sample (3 s simulated), so about 400 a night; a few take 200 s, and a blown-up garment can run for half an hour, hence the time limit. About 1 in 8 random tops does not sew shut and is left out |
| Data, VBD on the CPU (tests only) | about 35 to 60 s per sample (1 s simulated, 500 to 1100 vertices) |
| Network on the CPU, numpy | about 0.3 s (width 32) to 0.7 s (width 64) per drape of 1100 vertices; the clean-up adds about 35 ms |

## Phases

| Phase | What | State |
| --- | --- | --- |
| N1 | Data generator, network (numpy and PyTorch, checked to agree), training, clean-up, eval, GPU workflow | done |
| N2 | First real dataset (about 2000 ZOZO drapes, overnight on the 4090), first trained network, accuracy report against ZOZO; ship the weights in the installer (`components.toml`) | next |
| N3 | Instant preview in the app: an engine command and MCP tool that drape a garment with the network, used by the pattern window on every edit; a GPU path to bring a drape under 50 ms | |
| N4 | Train from my sims: fine-tune on a user's own ZOZO runs (their bodies, fabrics, garments); real character bodies and layered garments in the data | |

## Limits for now

- One garment at a time on a still body. Layers (a cape over a tunic) and moving bodies come with N4.
- Belts, straps and hardware are not in the training data.
- The box mannequin is the only body in the data until N4 adds character meshes.
