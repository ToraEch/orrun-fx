# Cloud GPU (RunPod)

Character GPU jobs launch from GitHub Actions onto RunPod pods through Orrun FX's own launcher (`src/orrunfx/cloud/runpod.py`, see [../CLOUD_GPU.md](../CLOUD_GPU.md)); the workflows are `.github/workflows/char-gpu-*.yml`. Each run starts its own one-job pod. **Character workflows never run on the self-hosted runner on Tora's PC**: the pod job's `runs-on` names that run's own pod label, and fork pull requests never start a pod.

## Tiers

| Tier | Card | Use |
| --- | --- | --- |
| light (default) | RTX 4090, 24 GB | GPU tests, small splat fits, previews and turntables |
| heavy | L40S, 48 GB (`HEAVY_GPU`) | Appearance fitting, multi-view generation, long simulation sweeps |
| by hand | H100 or bigger, via the `gpu` input | Only when a heavy job will not fit in 48 GB |

A light job estimated at over an hour on a 4090 moves to a faster card (`FAST_GPU`); if that would still run over 30 minutes it needs Tora's go-ahead (`approved` input) and otherwise stays on a 4090.

## Secrets

| Secret | Status | What |
| --- | --- | --- |
| `RUNPOD_API_KEY` | orrun-fx's own (shared with Orrun FX GPU CI) | RunPod API key with pods: write |
| `GH_RUNNER_PAT` | orrun-fx's own (shared with Orrun FX GPU CI) | Fine-grained GitHub token for orrun-fx only, permission "Administration: Read and write". It registers each pod as a one-job runner |

Without `GH_RUNNER_PAT` the workflow skips GPU jobs with a notice instead of failing.

## Running

- Pushes to `main` that change `packages/splatchar/`, and pull requests from orrun-fx branches labelled `char-gpu`.
- By hand: Actions, char-gpu-tests, Run workflow, pick the tier.

## Spike job

`char-gpu-spike` (`.github/workflows/char-gpu-spike.yml`) runs the phase 1 spike on a pod: it installs torch, gsplat and Meta's `mhr` package on the CUDA devel image (gsplat compiles its kernels on first use), downloads MHR's LOD 1 assets, checks the loader against Meta's model, then runs `splatchar run-stretch-spike --render yes`. Results are the `spike-results` artifact. It runs on pull requests labelled `char-gpu-spike` and by hand.

## Safety rails

- Each pod runs one job as an ephemeral runner, then terminates itself.
- Each pod has a hard `stopAt` deadline (default 60 minutes, `minutes` input).
- A cleanup job terminates the pod whatever happened.
- The runner registration token travels only as a masked environment variable and is unset before the runner starts.

## Prebuilt pod image (fast boot)

A plain CUDA pod spends many paid minutes installing system packages, the GitHub runner, PyTorch,
gsplat and the rest before a job starts. The prebuilt image
`ghcr.io/toraech/splatchar-gpu-runner:latest` (target `splatchar` of Orrun FX's shared recipe
`docker/gpu-runner/Dockerfile`, see [../CLOUD_GPU.md](../CLOUD_GPU.md#prebuilt-pod-image-fast-boot))
is the Orrun FX pod image plus:

- PyTorch for CUDA 12.8 and gsplat with its CUDA kernels compiled ahead of time for 8.0 to 12.0 cards
  (compiled in a separate devel stage, so the image has no nvcc), plus every extra in
  `packages/splatchar/pyproject.toml`, all in `/opt/venv` beside Warp, OpenUSD and Orrun FX's own
  dependencies;
- Meta's MHR package and its LOD 1 assets in `/opt/mhr-assets/assets` (`MHR_ASSETS=/opt/mhr-assets`);
- from the shared base: the GitHub Actions runner and Blender 5.3.

A job then only checks out the code and installs splatchar itself, which takes seconds.

- **Shutdown:** unchanged. The pod runs one ephemeral runner job, terminates itself when the
  runner exits, has a hard `stopAt` deadline, and the workflow's `cleanup` job terminates it again
  in any case.
- **Builds:** the `gpu-image` workflow builds both pod images in one job. It pushes them on main
  whenever `pyproject.toml`, `packages/splatchar/pyproject.toml` or `docker/gpu-runner/` changes,
  plus weekly (GitHub rejects runners that fall too far behind). A pull request that touches the
  recipe pushes `:pr-<number>` tags; run `char-gpu-tests` by hand with that `image` to try it on a pod.
- **Use:** pods use it automatically when it can be pulled without a login
  (`python -m orrunfx.cloud.runpod pick-image --image ghcr.io/toraech/splatchar-gpu-runner:latest`); otherwise they fall back to the plain CUDA image
  and install at boot, so nothing breaks. Workflows detect it by `/opt/venv/bin/python`.
- **Pushing from orrun-fx:** the package was first published from the old repo, so orrun-fx's
  workflow token can push to it only after the package grants orrun-fx write access (Package
  settings, Manage Actions access, add orrun-fx with Write). Until then the push step fails and pods
  keep using the last image.
- **One-time step (done if pods already use it):** the package started private and RunPod can't pull it.
  Make it public once: GitHub, your profile, Packages, `splatchar-gpu-runner`, Package settings,
  Change visibility, Public. It only holds open-source third-party software and MHR's Apache-2.0
  assets, no splatchar code.

## Appearance benchmark

`char-gpu-appearance` (PRs labelled `char-gpu-appearance`, or by hand) starts an L40S pod (the prebuilt image once it is public, else the CUDA devel image), runs `tests/gpu/test_gsplat_appearance.py` and `scripts/appearance_gpu_bench.py` (gsplat against the numpy reference, gsplat material fitting speed and accuracy, 1080p render time), posts the numbers as notices and uploads `appearance-results`.

## Windows GPU check for gsplat (Tora's PC)

`char-gsplat-windows` is the one character job allowed on the self-hosted runner on Tora's PC (Tora's OK,
12 December 2026, on the condition that it never blocks things for long). It installs gsplat from its
prebuilt Windows wheel in a Python environment kept on the PC and rasterizes 200k splats at 1080p.
**Finding (12 December 2026):** gsplat's Windows wheels exist only for CPython 3.10 with PyTorch 2.4 and
CUDA 12.4 (gsplat 1.5.3), while splatchar needs Python 3.11+ and the other Orrun FX tools use PyTorch
for CUDA 12.8. So the check tests gsplat on its own, and phase S3 decides between building our own
Windows wheel in CI, an older-Python fitting environment, or keeping fitting on RunPod (the plan's fallback). It runs only when the renderer or appearance code changes (or by
hand), only for same-repo pull requests, only when the PC's GPU runner is idle with nothing queued
(otherwise it skips with a notice), with a 15-minute limit, and it is not a required check. The PC's
job guard (see [../CLOUD_GPU.md](../CLOUD_GPU.md)) refuses fork pull requests whatever a workflow says.
