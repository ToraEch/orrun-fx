# SPDX-License-Identifier: GPL-3.0-or-later
# Prebuilt RunPod image for splatchar GPU jobs: GitHub runner and every Python dependency baked
# in, so a pod goes from "started" to "running the job" in a minute or two instead of installing
# everything at boot. Same pattern as Orrun FX's docker/gpu-runner.
# Holds only third-party, open-source software (and MHR's Apache-2.0 body assets);
# splatchar itself is checked out by each job.
# Built and pushed by .github/workflows/gpu-image.yml as ghcr.io/toraech/splatchar-gpu-runner.
#
# CUDA devel base (nvcc included) because gsplat compiles its CUDA kernels for the pod's GPU.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    RUNNER_ALLOW_RUNASROOT=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH=/opt/venv/bin:$PATH

# System packages: runner, headless GL for viewers and renders.
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      curl ca-certificates git tar xz-utils jq python3 python3-venv python3-pip python3-dev build-essential \
      libegl1 libgl1 libopengl0 libglib2.0-0t64 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# GitHub Actions runner (latest at build time; the image is rebuilt weekly to stay current).
WORKDIR /actions-runner
RUN ver=$(curl -fsSL https://api.github.com/repos/actions/runner/releases/latest | jq -r .tag_name | sed 's/^v//') \
    && curl -fsSL "https://github.com/actions/runner/releases/download/v${ver}/actions-runner-linux-x64-${ver}.tar.gz" | tar xz \
    && ./bin/installdependencies.sh >/dev/null \
    && rm -rf /var/lib/apt/lists/*

# PyTorch for CUDA 12.8 first, so nothing later pulls a CPU or other-CUDA build.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install -q -U pip setuptools wheel ninja \
    && /opt/venv/bin/pip install -q --no-cache-dir torch torchvision --index-url "$TORCH_INDEX"

# gsplat with its CUDA kernels compiled now, for the cards pods use (A100 8.0, 30xx 8.6,
# 4090/L40S 8.9, H100 9.0, 5090 12.0), so the first fit on a pod does not wait for nvcc.
# If the ahead-of-time build fails, fall back to the JIT wheel (nvcc and ninja stay in the image).
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0+PTX"
ARG GSPLAT_VERSION=1.5.3
RUN TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" MAX_JOBS=4 \
      /opt/venv/bin/pip install -q --no-cache-dir --no-build-isolation --no-binary gsplat "gsplat==$GSPLAT_VERSION" \
    || /opt/venv/bin/pip install -q --no-cache-dir "gsplat==$GSPLAT_VERSION"

# Body model: Meta's MHR (Apache-2.0) and its LOD 1 assets (about 700 MB), read via MHR_ASSETS.
ENV MHR_ASSETS=/opt/mhr-assets
RUN /opt/venv/bin/pip install -q --no-cache-dir mhr scipy \
    && mkdir -p "$MHR_ASSETS" && cd "$MHR_ASSETS" && /opt/venv/bin/mhr-download-assets --lod 1 --dest "$MHR_ASSETS"

# The rest of pyproject.toml: runtime plus every optional extra (dev, gpu, mcp and any a phase
# adds), in /opt/venv. This layer is rebuilt when pyproject changes; the heavy ones above are not.
COPY pyproject.toml /tmp/pyproject.toml
RUN /opt/venv/bin/python -c "import tomllib; p=tomllib.load(open('/tmp/pyproject.toml','rb'))['project']; print('\n'.join(sorted(set(p['dependencies']+[d for ds in p.get('optional-dependencies',{}).values() for d in ds]))))" > /tmp/req.txt \
    && cat /tmp/req.txt \
    && /opt/venv/bin/pip install -q --no-cache-dir -r /tmp/req.txt --extra-index-url "$TORCH_INDEX" \
    && rm /tmp/req.txt \
    && /opt/venv/bin/python -c "import torch, warp, gsplat, mhr, pxr; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

WORKDIR /
