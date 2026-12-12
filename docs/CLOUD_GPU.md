# Cloud GPU (RunPod)

**Rule: the local RTX 4090 comes first.** RunPod is used only when the local
GPU is busy or offline, or when a job needs more than one GPU (for example a
render split across several pods).

- GPU CI: Tora's PC is a self-hosted GitHub runner labelled `local-gpu`. If it
  is online and idle, GPU tests run there for free; otherwise a RunPod pod.
  To keep the PC free (gaming, heavy Blender work), stop the runner services;
  tests then fall back to RunPod. Manual runs have a `force_cloud` switch.
- Renders: render locally in Blender; `orrunfx-render` is for multi-GPU
  overflow when a deadline needs it.

## Cost guide (December 2026 list prices, per GPU-hour, billed per second)

| GPU | RunPod | Use |
|---|---|---|
| RTX 4090 (24 GB) | $0.89 | GPU tests, most renders |
| L40S (48 GB) | $1.09 | big sim caches that need VRAM |
| H100 PCIe (80 GB) | $2.89 | rarely needed |

A GPU test run takes about 10 minutes on a 4090, so roughly $0.15 per run.

## One-time setup

1. Create a RunPod account and add credit (set a low auto-top-up or none).
2. RunPod console -> Settings -> API Keys -> create a key with **pods: write**
   (read/write). Save it as the repository secret `RUNPOD_API_KEY`
   (GitHub -> Settings -> Secrets and variables -> Actions).
3. GitHub -> Settings -> Developer settings -> Fine-grained tokens -> new token,
   repository access **only orrun-fx**, permission **Administration: Read and
   write** (needed to register a self-hosted runner). Save it as `GH_RUNNER_PAT`.

`GH_RUNNER_PAT` is needed for both paths (it checks whether the local runner is
free). Without `RUNPOD_API_KEY` there is no cloud fallback.

## Prebuilt pod image (fast boot)

A plain CUDA pod spends ~14 paid minutes before a job starts (about 8 to boot, install system
packages and register the runner, about 6 to pip-install Warp, Newton and Qt). The prebuilt images
have the GitHub runner, all Python dependencies (in `/opt/venv`) and Blender already inside, so a
job only checks out the code and installs Orrun FX itself (`pip install --no-deps -e .`, seconds).

One recipe, `docker/gpu-runner/Dockerfile`, builds two images on a shared base (CUDA runtime,
system packages, runner, Blender):

| Image | Target | Adds | Used by |
| --- | --- | --- | --- |
| `ghcr.io/toraech/orrun-fx-gpu-runner` | `orrunfx` | Orrun FX's runtime and dev dependencies, plus the character core's (numpy, Warp, USD) | `gpu-tests`, renders |
| `ghcr.io/toraech/splatchar-gpu-runner` | `splatchar` | everything above, plus PyTorch (CUDA 12.8), gsplat with kernels compiled ahead of time, Meta's MHR assets, every `splatchar` extra | `char-gpu-*` |

The character image is built `FROM` the Orrun FX one, so their layers match up to that point and a
pod host that already has one image pulls only the difference. They stay two images (Tora, 12
December 2026) so Orrun FX jobs never pull the character extras. gsplat compiles in a separate
CUDA devel stage; only its wheel reaches the image, so neither image carries nvcc.

- Built by the `gpu-image` workflow (both images, one job) whenever `pyproject.toml`,
  `packages/splatchar/pyproject.toml` or `docker/gpu-runner/` changes on main, and weekly (keeps
  the runner version current; GitHub rejects runners that fall too far behind). Only main pushes
  `:latest`.
- A pull request that touches the recipe pushes both images as `:pr-<number>`. To try the character
  image on a pod before merging, run `char-gpu-tests` by hand on the PR branch with
  `image: ghcr.io/toraech/splatchar-gpu-runner:pr-<number>`.
- Pods use an image automatically when it can be pulled without a login (`python -m orrunfx.cloud.runpod
  pick-image`); otherwise they fall back to the plain CUDA image, so nothing breaks.
- **One-time step (done for both):** a package starts private and RunPod can't pull it.
  Make it public once: GitHub, your profile, Packages, the package, Package settings,
  Change visibility, Public. They only hold open-source third-party software (and MHR's Apache-2.0
  assets), no Orrun FX code.

## Local runners (Tora's PC, Windows)

Needs Python 3.12+, Git for Windows (for bash) and an NVIDIA driver. The PC has two runners:

| Runner | Folder | Extra label | Used for |
| --- | --- | --- | --- |
| `obelisk` | `C:\actions-runner` | `local-gpu` | GPU tests and renders (one at a time on the 4090) |
| `obelisk-2` | `C:\actions-runner-2` | `pc-ci` | CPU CI jobs, to cut the hosted-runner queue |

Only `obelisk` carries `local-gpu`, so the GPU routing never sees two free 4090s.

`tests.yml` sends its Windows test jobs to `obelisk-2` when it is online, idle and has nothing queued
(`runpod.py pick-ci`); otherwise they run on GitHub's `windows-latest`, so a busy or switched-off PC never
holds them up. On the PC, Python comes from uv (no MSI installer, no admin).

**Security (public repo).** A job on these runners runs as Tora's Windows account. Fork pull
requests never route to them (`gpu-tests` checks the PR's head repo), but a fork PR can edit the
workflow itself, so the real guard is the repo setting Actions -> General -> "Require approval for
all external contributors": read a fork PR's changes before approving its run. The SYSTEM watchdog
script lives in `C:\Program Files\orrun-fx-runners`, which only administrators can change.

Both run as Windows services (`packaging/runners/setup-runner-services.ps1`, started by
double-clicking `Set up PC runners.cmd` and accepting the admin prompt). They:

**Fork pull requests never run on the PC.** orrun-fx is public, and a fork's pull request brings its own
workflow files, so it could ask for the PC's runner labels. Three layers stop it: the repository requires
approval before any outside contributor's workflow runs; workflows only route same-repo work to the PC; and,
the one no pull request can change, each runner's job hook (`packaging/runners/job-guard.ps1`, installed in
the admin-only `C:\Program Files\orrun-fx-runners` and set in each runner's `.env`) fails any job that is not a
push, schedule, manual run or same-repo pull request of ToraEch/orrun-fx, before its first step.

- start at boot, before anyone signs in;
- restart after a crash (service recovery: 30 s, 1 min, 2 min);
- are restarted by the `GitHubRunners-watchdog` task (SYSTEM, every 5 minutes) if they stop cleanly.

The script asks once for the Windows password, so the services run under Tora's account with
the same Python, caches and drivers as before. It is safe to run again. Logs:
`C:\Users\Public\orrunfx-runner-setup.log` and `orrunfx-runner-watchdog.log`.
To free the PC for a while, stop the services in services.msc (`actions.runner.ToraEch-orrun-fx.*`);
set them to Disabled to keep the watchdog from starting them again.

## When GPU tests run

- every push to `main`
- pull requests with the `gpu` label
- by hand: Actions -> gpu-tests -> Run workflow (GPU type and deadline are inputs)

## Which GPU a job gets

Tora's rules (December 2026): only big renders, expected to run longer than 30 minutes, wait for the
free local 4090. Nothing else waits for it.

| Job | Kind | Where it runs |
| --- | --- | --- |
| Checks, nightly, soak, big sims (`gpu-tests`), renders up to 30 min (`look-test`) | short | the local 4090 if it is idle with no job queued for it; otherwise its own 4090 pod at once |
| Renders over 30 min (`look-test` with render_minutes > 30) | long | the local 4090, waiting for it if busy; a pod only if it is offline or force_cloud is set |

- No cap on pods running at once: each short run starts its own. A newer commit cancels the
  older run of the same PR or of main (the cleanup job still stops its pod), so back-to-back merges
  don't stack up GPU runs; hand-started runs never cancel each other.
- Pod card: an RTX 4090. A faster card (`FAST_GPU`, an RTX 5090; H100 or B200 only by hand and never for renders) only for a job estimated at over an hour on
  a 4090 (`est_minutes` input, `runpod.py pick-gpu`). If it would still run over 30 minutes on the
  faster card, ask Tora first and go ahead if there is no reply within 10 minutes (`approved` input);
  without approval the job stays on a 4090.
- No free 4090 (RunPod answers "no longer any instances available"): `start-runner` tries a 4090 in the
  secure cloud, then a community-cloud 4090, then an L40S ($1.09/h, about 5 cents more per 30-minute run)
  only when no 4090 is free anywhere (Tora, 2026-12-12). A card chosen by hand or by `pick-gpu` is never
  swapped. If nothing starts, the CI doctor re-runs the run once (docs/TESTING.md "Self-healing CI").
- Routing code: `pick_target` and `pick_gpu` in `src/orrunfx/cloud/runpod.py`.

## Safety rails

- The runner is **ephemeral**: it takes exactly one job, then the pod terminates
  itself (`restarts.terminateOnExit`).
- Every pod has a hard `stopAt` deadline (default 60 minutes).
- A cleanup job terminates the pod again whatever happened.
- The runner registration token is passed as an environment variable, masked in
  logs and unset before the runner starts.

## Rendering Blender frames on pods

Frames are split across several RTX 4090 pods that share a RunPod network
volume. Each pod renders its chunk with Cycles (OptiX), writes the frames to the
volume and terminates itself. Blender is downloaded once and cached on the volume.

One-time setup:

1. RunPod console -> Storage -> New Network Volume (e.g. 200 GB, about $14/month)
   in a data center that has RTX 4090s and supports the S3 API (for example
   `US-IL-1` or `EU-RO-1`).
2. Settings -> S3 API Keys -> create a key. Note the secret (`rps_...`) and your
   user id (`user_...`, shown in the key's description).
3. `pip install -e ".[cloud]"` and set these environment variables
   (PowerShell: `setx NAME value`, then open a new terminal):
   `RUNPOD_API_KEY`, `RUNPOD_VOLUME_ID`, `RUNPOD_DATACENTER`,
   `RUNPOD_S3_ACCESS_KEY` (the user id), `RUNPOD_S3_SECRET_KEY`.

Per shot (pack textures first: File -> External Data -> Pack Resources):

```sh
orrunfx-render submit shot010.blend --frames 1-240 --pods 4   # prints the job name
orrunfx-render status shot010-20261211-101500
orrunfx-render fetch  shot010-20261211-101500 --out renders/shot010
orrunfx-render cancel shot010-20261211-101500                 # stop early
```

`--blender 5.2` picks the newest 5.2.x; pass a full version to pin one.
Each pod has a hard deadline (`--minutes`, default 240). Render logs are on the
volume under `jobs/<job>/logs/`.

## Manual use

```sh
export RUNPOD_API_KEY=...
python -m orrunfx.cloud.runpod terminate POD_ID
```
