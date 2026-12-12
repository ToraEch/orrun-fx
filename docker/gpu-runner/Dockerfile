# SPDX-License-Identifier: GPL-3.0-or-later
# Prebuilt RunPod image for Orrun FX GPU jobs: GitHub runner, Python deps and Blender baked in,
# so a pod goes from "started" to "running the job" in a minute or two instead of ~14.
# Holds only third-party, open-source software; Orrun FX itself is checked out by each job.
# Built and pushed by .github/workflows/gpu-image.yml.
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

ARG BLENDER_SERIES=5.3
ENV DEBIAN_FRONTEND=noninteractive \
    RUNNER_ALLOW_RUNASROOT=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH=/opt/venv/bin:$PATH

# System packages: runner, Qt (offscreen), Blender runtime libs.
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      curl ca-certificates git tar xz-utils jq python3 python3-venv python3-pip \
      libegl1 libgl1 libopengl0 libxkbcommon0 libfontconfig1 libfreetype6 libdbus-1-3 \
      libglib2.0-0t64 libxcb-cursor0 libxi6 libxrender1 libxxf86vm1 libxfixes3 libsm6 libice6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# GitHub Actions runner (latest at build time; the image is rebuilt weekly to stay current).
WORKDIR /actions-runner
RUN ver=$(curl -fsSL --retry 5 --retry-all-errors --retry-delay 10 https://api.github.com/repos/actions/runner/releases/latest | jq -r .tag_name | sed 's/^v//') \
    && curl -fsSL --retry 5 --retry-all-errors --retry-delay 10 "https://github.com/actions/runner/releases/download/v${ver}/actions-runner-linux-x64-${ver}.tar.gz" | tar xz \
    && ./bin/installdependencies.sh >/dev/null \
    && rm -rf /var/lib/apt/lists/*

# Python deps from pyproject.toml (runtime + dev extras), in /opt/venv.
COPY pyproject.toml /tmp/pyproject.toml
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install -q -U pip \
    && /opt/venv/bin/python -c "import tomllib; p=tomllib.load(open('/tmp/pyproject.toml','rb'))['project']; print('\n'.join(p['dependencies']+p['optional-dependencies']['dev']))" > /tmp/req.txt \
    && /opt/venv/bin/pip install -q --no-cache-dir -r /tmp/req.txt \
    && rm /tmp/req.txt

# Blender (latest patch of the series) for Cycles renders.
RUN ver=$(curl -fsSL --retry 5 --retry-all-errors --retry-delay 10 "https://download.blender.org/release/Blender${BLENDER_SERIES}/" \
          | grep -o "blender-${BLENDER_SERIES}\.[0-9]*-linux-x64\.tar\.xz" | sort -uV | tail -n1) \
    && curl -fsSL --retry 5 --retry-all-errors --retry-delay 10 "https://download.blender.org/release/Blender${BLENDER_SERIES}/${ver}" | tar -xJ -C /opt \
    && ln -s /opt/blender-${BLENDER_SERIES}*/blender /usr/local/bin/blender \
    && blender --version | head -n1

WORKDIR /
