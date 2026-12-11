# SPDX-License-Identifier: GPL-3.0-or-later
"""Minimal RunPod REST client (standard library only) and a CLI for GPU CI.

The CI flow, driven by .github/workflows/gpu-tests.yml:

1. ``start-runner`` creates a pod that installs the GitHub Actions runner,
   registers it as an *ephemeral* runner with a unique label and runs exactly
   one job. The pod terminates itself when the runner exits, and has a hard
   ``stopAt`` deadline so a stuck pod cannot bill for long.
2. The GPU test job runs on that label.
3. ``terminate`` removes the pod in any case (safe to call twice).

Usage::

    python -m orrunfx.cloud.runpod start-runner --repo OWNER/NAME --label L \
        --token REG_TOKEN [--gpu "NVIDIA GeForce RTX 4090"] [--minutes 60]
    python -m orrunfx.cloud.runpod wait-runner --repo OWNER/NAME --label L
    python -m orrunfx.cloud.runpod terminate POD_ID
    python -m orrunfx.cloud.runpod pick --repo OWNER/NAME [--local-label local-gpu]

Environment: ``RUNPOD_API_KEY`` (scope pods:write), and for ``wait-runner``
``GH_RUNNER_PAT`` (fine-grained token, repository Administration: read/write).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

API_URL = "https://api.runpod.io/v2"
GITHUB_API = "https://api.github.com"
DEFAULT_GPU = "NVIDIA GeForce RTX 4090"
DEFAULT_IMAGE = "nvidia/cuda:12.8.1-runtime-ubuntu24.04"
# Built by .github/workflows/gpu-image.yml; used whenever it can be pulled without a login.
PREBUILT_IMAGE = "ghcr.io/toraech/orrun-fx-gpu-runner:latest"

# Runs inside the pod. Secrets arrive as env vars, never on the command line.
RUNNER_BOOTSTRAP = r"""set -euo pipefail
# The prebuilt image (docker/gpu-runner) already has everything: skip straight to registering.
if [ ! -x /actions-runner/config.sh ]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq curl ca-certificates git tar python3 python3-venv python3-pip \
    libegl1 libgl1 libopengl0 libxkbcommon0 libfontconfig1 libfreetype6 libdbus-1-3 \
    libglib2.0-0t64 libxcb-cursor0 >/dev/null
  mkdir -p /actions-runner && cd /actions-runner
  ver=$(curl -fsSL https://api.github.com/repos/actions/runner/releases/latest \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"].lstrip("v"))')
  curl -fsSL -o runner.tgz \
    "https://github.com/actions/runner/releases/download/v${ver}/actions-runner-linux-x64-${ver}.tar.gz"
  tar xzf runner.tgz && rm runner.tgz
  ./bin/installdependencies.sh >/dev/null
fi
cd /actions-runner
export RUNNER_ALLOW_RUNASROOT=1
./config.sh --unattended --ephemeral --disableupdate \
  --url "https://github.com/${GH_REPO}" --token "${GH_RUNNER_TOKEN}" \
  --name "${GH_RUNNER_LABEL}" --labels "${GH_RUNNER_LABEL}"
unset GH_RUNNER_TOKEN
exec ./run.sh
"""

Transport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, bytes]]


class RunPodError(RuntimeError):
    pass


def _urllib_transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@dataclass
class RunPodClient:
    api_key: str
    base_url: str = API_URL
    transport: Transport = _urllib_transport

    def _call(self, method: str, path: str, payload: dict | None = None, ok=(200, 201, 204)):
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode()
        status, raw = self.transport(method, self.base_url + path, headers, body)
        if status not in ok:
            text = raw.decode(errors="replace")[:500]
            raise RunPodError(f"{method} {path} -> HTTP {status}: {text}")
        return status, (json.loads(raw) if raw else {})

    def create_pod(self, spec: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/pods", spec)[1]

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self._call("GET", f"/pods/{pod_id}")[1]

    def terminate_pod(self, pod_id: str) -> bool:
        """Terminate a pod. Returns False if it was already gone."""
        status, _ = self._call(
            "POST", f"/pods/{pod_id}/action", {"action": "terminate"}, ok=(200, 204, 404, 409)
        )
        return status in (200, 204)


def runner_pod_spec(
    *,
    repo: str,
    label: str,
    token: str,
    gpu: str = DEFAULT_GPU,
    image: str = DEFAULT_IMAGE,
    minutes: int = 60,
    cloud: str = "SECURE",
    disk_gb: int = 40,
    now: _dt.datetime | None = None,
) -> dict[str, Any]:
    """Pod spec for a one-job ephemeral GitHub Actions runner."""
    if minutes < 5 or minutes > 24 * 60:
        raise ValueError("minutes must be between 5 and 1440")
    now = now or _dt.datetime.now(_dt.timezone.utc)
    stop_at = (now + _dt.timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "name": label,
        "image": image,
        "gpu": {"id": gpu, "count": 1},
        "cloud": cloud,
        "disk": disk_gb,
        "env": {"GH_REPO": repo, "GH_RUNNER_LABEL": label, "GH_RUNNER_TOKEN": token},
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [RUNNER_BOOTSTRAP],
        "stopAt": stop_at,
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
    }


def image_public(ref: str, transport: Transport = _urllib_transport) -> bool:
    """True if a ghcr.io image can be pulled anonymously (what RunPod does without registry auth)."""
    if not ref.startswith("ghcr.io/"):
        return False
    name, _, tag = ref[len("ghcr.io/"):].partition(":")
    status, raw = transport("GET", f"https://ghcr.io/token?scope=repository:{name}:pull", {}, None)
    if status != 200:
        return False
    token = json.loads(raw).get("token", "")
    accept = ", ".join([
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ])
    status, _ = transport("HEAD", f"https://ghcr.io/v2/{name}/manifests/{tag or 'latest'}",
                          {"Authorization": f"Bearer {token}", "Accept": accept}, None)
    return status == 200


def pick_image(prebuilt: str = PREBUILT_IMAGE, transport: Transport = _urllib_transport) -> str:
    """The prebuilt image when pods can pull it, else the plain CUDA image (installs at boot)."""
    try:
        return prebuilt if image_public(prebuilt, transport) else DEFAULT_IMAGE
    except (OSError, ValueError):
        return DEFAULT_IMAGE


def _github_runners(repo: str, pat: str, transport: Transport) -> list[dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {pat}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    status, raw = transport("GET", f"{GITHUB_API}/repos/{repo}/actions/runners?per_page=100", headers, None)
    if status != 200:
        raise RunPodError(f"GitHub runners API -> HTTP {status}")
    return json.loads(raw).get("runners", [])


def github_runner_online(
    repo: str, label: str, pat: str, transport: Transport = _urllib_transport
) -> bool:
    return any(r.get("name") == label and r.get("status") == "online"
               for r in _github_runners(repo, pat, transport))


def local_runner_free(
    repo: str, label: str, pat: str, transport: Transport = _urllib_transport
) -> bool:
    """True if a runner carrying ``label`` is online and not running a job."""
    for r in _github_runners(repo, pat, transport):
        labels = {lb.get("name") for lb in r.get("labels", [])}
        if label in labels and r.get("status") == "online" and not r.get("busy"):
            return True
    return False


def pick_target(*, local_free: bool, cloud_ready: bool, gpus_needed: int = 1) -> str:
    """Local 4090 first; RunPod only when it is busy/offline or more GPUs are needed."""
    if gpus_needed <= 1 and local_free:
        return "local"
    return "cloud" if cloud_ready else "none"


def wait_for(predicate: Callable[[], bool], timeout_s: float, interval_s: float = 10.0,
             sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> bool:
    deadline = clock() + timeout_s
    while True:
        if predicate():
            return True
        if clock() >= deadline:
            return False
        sleep(interval_s)


def _env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"{name} is not set")
    return value


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m orrunfx.cloud.runpod")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start-runner", help="create a one-job GitHub runner pod; prints the pod id")
    s.add_argument("--repo", required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--token", default=os.environ.get("GH_RUNNER_TOKEN", ""),
                   help="runner registration token (or env GH_RUNNER_TOKEN)")
    s.add_argument("--gpu", default=DEFAULT_GPU)
    s.add_argument("--image", default=DEFAULT_IMAGE)
    s.add_argument("--minutes", type=int, default=60)
    s.add_argument("--cloud", default="SECURE", choices=["SECURE", "COMMUNITY"])
    w = sub.add_parser("wait-runner", help="wait until the runner shows online on GitHub")
    w.add_argument("--repo", required=True)
    w.add_argument("--label", required=True)
    w.add_argument("--timeout", type=float, default=900)
    k = sub.add_parser("pick", help="print local, cloud or none (local GPU runner first)")
    k.add_argument("--repo", required=True)
    k.add_argument("--local-label", default="local-gpu")
    k.add_argument("--gpus", type=int, default=1)
    m = sub.add_parser("pick-image", help="print the pod image to use (prebuilt if pullable)")
    m.add_argument("--image", default=PREBUILT_IMAGE)
    t = sub.add_parser("terminate", help="terminate a pod (no error if already gone)")
    t.add_argument("pod_id")
    a = p.parse_args(argv)

    if a.cmd == "wait-runner":
        pat = _env("GH_RUNNER_PAT")
        ok = wait_for(lambda: github_runner_online(a.repo, a.label, pat), a.timeout)
        print("runner online" if ok else "runner did not come online in time", file=sys.stderr)
        return 0 if ok else 1

    if a.cmd == "pick":
        pat = os.environ.get("GH_RUNNER_PAT", "")
        free = bool(pat) and local_runner_free(a.repo, a.local_label, pat)
        cloud_ready = bool(pat) and bool(os.environ.get("RUNPOD_API_KEY"))
        print(pick_target(local_free=free, cloud_ready=cloud_ready, gpus_needed=a.gpus))
        return 0

    if a.cmd == "pick-image":
        print(pick_image(a.image))
        return 0

    client = RunPodClient(_env("RUNPOD_API_KEY"))
    if a.cmd == "start-runner":
        if not a.token:
            raise SystemExit("runner registration token missing")
        spec = runner_pod_spec(repo=a.repo, label=a.label, token=a.token, gpu=a.gpu,
                               image=a.image, minutes=a.minutes, cloud=a.cloud)
        pod = client.create_pod(spec)
        print(pod["id"])
        return 0
    if a.cmd == "terminate":
        gone = client.terminate_pod(a.pod_id)
        print("terminated" if gone else "already gone", file=sys.stderr)
        return 0
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
