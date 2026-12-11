# Cloud GPU (RunPod)

Orrun FX uses short-lived RunPod pods for work that needs a GPU outside Tora's
local RTX 4090: GPU CI, long sim caches, and overflow Blender renders.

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

Until both secrets exist the `gpu-tests` workflow skips with a notice.

## When GPU tests run

- every push to `main`
- pull requests with the `gpu` label
- by hand: Actions -> gpu-tests -> Run workflow (GPU type and deadline are inputs)

## Safety rails

- The runner is **ephemeral**: it takes exactly one job, then the pod terminates
  itself (`restarts.terminateOnExit`).
- Every pod has a hard `stopAt` deadline (default 60 minutes).
- A cleanup job terminates the pod again whatever happened.
- The runner registration token is passed as an environment variable, masked in
  logs and unset before the runner starts.

## Manual use

```sh
export RUNPOD_API_KEY=...
python -m orrunfx.cloud.runpod terminate POD_ID
```
