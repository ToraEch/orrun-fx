# syntax=docker/dockerfile:1
# SPDX-License-Identifier: GPL-3.0-or-later
# Prebuilt RunPod images for Orrun FX GPU jobs: one recipe, a shared base, two images.
#
#   --target orrunfx    ghcr.io/toraech/orrun-fx-gpu-runner   sims, renders, the app's GPU tests
#   --target splatchar  ghcr.io/toraech/splatchar-gpu-runner  the same, plus torch, gsplat and the
#                                                             MHR body assets for character jobs
#
# Two images, not one (Tora, 12 December 2026): Orrun FX jobs never pull the character extras
# (about 5 GB). The character image is built FROM the Orrun FX one, so every layer below
# "splatchar" is byte-identical in both: a pod host that has one image pulls only the difference.
#
# A pod goes from "started" to "running the job" in a minute or two instead of installing
# everything at boot. The images hold only third-party, open-source software (and MHR's
# Apache-2.0 assets); Orrun FX itself is checked out by each job.
# Built and pushed by .github/workflows/gpu-image.yml (both targets, one workflow).

ARG CUDA_VERSION=12.8.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128

# ---- base: CUDA runtime, system packages, GitHub runner, Blender, empty venv (shared)
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04 AS base

ARG BLENDER_SERIES=5.3
ENV DEBIAN_FRONTEND=noninteractive \
    RUNNER_ALLOW_RUNASROOT=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH=/opt/venv/bin:$PATH \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# System packages: runner, Qt (offscreen), Blender runtime libs, headless GL, compilers for the odd
# small extension a job builds.
RUN apt-get -o Acquire::Retries=5 update -qq && apt-get -o Acquire::Retries=5 install -y -qq --no-install-recommends \
      curl ca-certificates git tar xz-utils jq python3 python3-venv python3-pip python3-dev build-essential \
      libegl1 libgl1 libopengl0 libxkbcommon0 libfontconfig1 libfreetype6 libdbus-1-3 \
      libglib2.0-0t64 libxcb-cursor0 libxi6 libxrender1 libxxf86vm1 libxfixes3 libsm6 libice6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# GitHub Actions runner (latest at build time; the images are rebuilt weekly to stay current).
WORKDIR /actions-runner
RUN ver=$(curl -fsSL --retry 5 https://api.github.com/repos/actions/runner/releases/latest | jq -r .tag_name | sed 's/^v//') \
    && curl -fsSL --retry 5 "https://github.com/actions/runner/releases/download/v${ver}/actions-runner-linux-x64-${ver}.tar.gz" | tar xz \
    && ./bin/installdependencies.sh >/dev/null \
    && rm -rf /var/lib/apt/lists/*

# Blender (latest patch of the series) for Cycles renders.
RUN ver=$(curl -fsSL --retry 5 "https://download.blender.org/release/Blender${BLENDER_SERIES}/" \
          | grep -o "blender-${BLENDER_SERIES}\.[0-9]*-linux-x64\.tar\.xz" | sort -uV | tail -n1) \
    && curl -fsSL --retry 5 "https://download.blender.org/release/Blender${BLENDER_SERIES}/${ver}" | tar -xJ -C /opt \
    && ln -s /opt/blender-${BLENDER_SERIES}*/blender /usr/local/bin/blender \
    && blender --version | head -n1

RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install -q -U pip setuptools wheel

WORKDIR /

# ---- orrunfx: Orrun FX's runtime and dev dependencies, plus the character core's (numpy, Warp, USD)
FROM base AS orrunfx
COPY pyproject.toml /tmp/req/orrunfx.toml
COPY packages/splatchar/pyproject.toml /tmp/req/splatchar.toml
RUN /opt/venv/bin/python - <<'PY' > /tmp/req/req.txt
import tomllib
o = tomllib.load(open("/tmp/req/orrunfx.toml", "rb"))["project"]
s = tomllib.load(open("/tmp/req/splatchar.toml", "rb"))["project"]
print("\n".join(sorted(set(o["dependencies"] + o["optional-dependencies"]["dev"] + s["dependencies"]))))
PY
RUN cat /tmp/req/req.txt \
    && /opt/venv/bin/pip install -q --no-cache-dir -r /tmp/req/req.txt \
    && rm -rf /tmp/req \
    && /opt/venv/bin/python -c "import warp, newton, pxr; print('warp', warp.__version__)"

# ---- gsplat-build: compiles gsplat's CUDA kernels once. Only the wheel leaves this stage, so
# nvcc and the CUDA devel layers (about 4 GB) never reach a pod.
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS gsplat-build
ARG TORCH_INDEX
# cards pods use: A100 8.0, 30xx 8.6, 4090/L40S 8.9, H100 9.0, 5090 12.0
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0+PTX"
ARG GSPLAT_VERSION=1.5.3
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get -o Acquire::Retries=5 update -qq && apt-get -o Acquire::Retries=5 install -y -qq --no-install-recommends \
      python3 python3-venv python3-dev build-essential git \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/build \
    && /opt/build/bin/pip install -q -U pip setuptools wheel ninja \
    && /opt/build/bin/pip install -q --no-cache-dir torch --index-url "$TORCH_INDEX" \
    && mkdir /wheels \
    && /opt/build/bin/python -c "import torch; print(torch.__version__)" > /wheels/torch-version.txt \
    && cat /wheels/torch-version.txt
RUN TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" MAX_JOBS=4 \
      /opt/build/bin/pip wheel -q --no-cache-dir --no-deps --no-build-isolation --no-binary gsplat \
        "gsplat==$GSPLAT_VERSION" -w /wheels
# its own layer, so a failed check never throws away the 25-minute kernel build above
RUN /opt/build/bin/pip install -q /wheels/gsplat-*.whl \
    && /opt/build/bin/python -c "from gsplat import csrc; print('gsplat kernels', csrc.__file__)"

# ---- splatchar: the Orrun FX image plus everything the character jobs need
FROM orrunfx AS splatchar
ARG TORCH_INDEX
COPY --from=gsplat-build /wheels /tmp/wheels
# PyTorch first, the exact build gsplat was compiled against, so nothing later pulls another one.
RUN /opt/venv/bin/pip install -q --no-cache-dir "torch==$(cat /tmp/wheels/torch-version.txt)" torchvision \
      --index-url "$TORCH_INDEX" \
    && /opt/venv/bin/pip install -q --no-cache-dir /tmp/wheels/gsplat-*.whl \
    && rm -rf /tmp/wheels

# Body model: Meta's MHR (Apache-2.0) and its LOD 1 assets (about 700 MB), read via MHR_ASSETS.
ENV MHR_ASSETS=/opt/mhr-assets
RUN /opt/venv/bin/pip install -q --no-cache-dir mhr \
    && mkdir -p "$MHR_ASSETS" && cd "$MHR_ASSETS" && /opt/venv/bin/mhr-download-assets --lod 1 --dest "$MHR_ASSETS"

# Every splatchar extra (look, splat, spike, mcp, dev and any a phase adds). Rebuilt when the
# character pyproject changes; the heavy layers above are not.
COPY packages/splatchar/pyproject.toml /tmp/splatchar.toml
RUN /opt/venv/bin/python -c "import tomllib; p=tomllib.load(open('/tmp/splatchar.toml','rb'))['project']; print('\n'.join(sorted(set(p['dependencies']+[d for ds in p.get('optional-dependencies',{}).values() for d in ds]))))" > /tmp/req.txt \
    && cat /tmp/req.txt \
    && /opt/venv/bin/pip install -q --no-cache-dir -r /tmp/req.txt --extra-index-url "$TORCH_INDEX" \
    && rm /tmp/req.txt /tmp/splatchar.toml \
    && /opt/venv/bin/python -c "import torch, warp, gsplat, mhr, pxr; from gsplat import csrc; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
