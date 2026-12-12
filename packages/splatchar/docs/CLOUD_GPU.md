# Cloud GPU (RunPod)

GPU jobs launch from GitHub Actions onto RunPod pods. The code and workflow are ported from Orrun FX (`src/splatchar/cloud/runpod.py`, `.github/workflows/gpu-tests.yml`), so both projects run GPU work the same way.

## Tiers

| Tier | Card | Use |
| --- | --- | --- |
| light (default) | RTX 4090, 24 GB | GPU tests, small splat fits, previews and turntables |
| heavy | L40S, 48 GB (`HEAVY_GPU`) | Appearance fitting, multi-view generation, long simulation sweeps |
| by hand | H100 or bigger, via the `gpu` input | Only when a heavy job will not fit in 48 GB |

A light job estimated at over an hour on a 4090 moves to a faster card (`FAST_GPU`); if that would still run over 30 minutes it needs Tora's go-ahead (`approved` input) and otherwise stays on a 4090. If a self-hosted runner labelled `local-gpu` is registered on this repository and idle, it is used first for free.

## Secrets

| Secret | Status | What |
| --- | --- | --- |
| `RUNPOD_API_KEY` | Added 11 December 2026 | RunPod API key with pods: write |
| `GH_RUNNER_PAT` | Added 11 December 2026 | Fine-grained GitHub token for this repository only, permission "Administration: Read and write". It registers each pod as a one-job runner and checks whether a local runner is free |

Without `GH_RUNNER_PAT` the workflow skips GPU jobs with a notice instead of failing.

## Running

- Every push to `main`, and pull requests labelled `gpu`.
- By hand: Actions, gpu-tests, Run workflow, pick the tier.

## Spike job

`gpu-spike` (`.github/workflows/gpu-spike.yml`) runs the phase 1 spike on a pod: it installs torch, gsplat and Meta's `mhr` package on the CUDA devel image (gsplat compiles its kernels on first use), downloads MHR's LOD 1 assets, checks the loader against Meta's model, then runs `splatchar run-stretch-spike --render yes`. Results are the `spike-results` artifact. It runs on pull requests labelled `gpu-spike` and by hand.

## Safety rails

- Each pod runs one job as an ephemeral runner, then terminates itself.
- Each pod has a hard `stopAt` deadline (default 60 minutes, `minutes` input).
- A cleanup job terminates the pod whatever happened.
- The runner registration token travels only as a masked environment variable and is unset before the runner starts.

## Not yet

A prebuilt pod image (Orrun FX has one that cuts pod start-up from about 14 minutes to 1 or 2). Until then pods start from the plain CUDA image and install dependencies at boot.
