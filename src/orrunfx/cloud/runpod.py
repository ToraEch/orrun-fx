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
    python -m orrunfx.cloud.runpod pick --repo OWNER/NAME [--local-label local-gpu] [--kind short|long]
    python -m orrunfx.cloud.runpod pick-gpu [--tier light|heavy] [--est-minutes N] [--approved]
    python -m orrunfx.cloud.runpod pick-image [--image ghcr.io/toraech/splatchar-gpu-runner:latest]

Routing (Tora's rules, docs/CLOUD_GPU.md): only big renders, expected to run
longer than 30 minutes, wait for the free local 4090 when it is busy. Every
other job (checks, nightly, soak, big sims, short renders) uses it only when it
is idle with nothing queued; otherwise each starts its own 4090 pod at once,
with no cap on how many run together.
Faster cards only for jobs that would take over an hour on a 4090. Jobs can also name a
``tier``: "light" (the rules above) or "heavy" (an L40S, for big splat fits and long
character sweeps from packages/splatchar).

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
FAST_GPU = "NVIDIA GeForce RTX 5090"  # render-safe and cheapest of the faster cards; H100/B200 only by hand, never for renders
HEAVY_GPU = "NVIDIA L40S"  # tier "heavy": 48 GB for big splat fits; H100 or bigger only by hand (gpu input)
TIERS = ("light", "heavy")
FAST_GPU_SPEEDUP = 1.6  # rough RTX 5090 vs 4090 speed on our kernels, used only for the routing estimate
FAST_GPU_AFTER_MINUTES = 60.0  # a faster card only for jobs longer than this on a 4090
ASK_ABOVE_MINUTES = 30.0  # ask Tora before a faster-card job longer than this
RENDER_WAIT_ABOVE_MINUTES = 30.0  # only renders longer than this wait for the local 4090
# When RunPod has no free 4090 ("There are no longer any instances available..."), try in this order
# (Tora 2026-12-12): the 4090 in the secure cloud, a community-cloud 4090, then an L40S ($1.09/h, about
# 5 cents more per 30-minute run) only when no 4090 is free anywhere. Only for the default 4090 choice:
# a card picked by hand or by pick-gpu for a long job is never swapped.
FALLBACK_GPU = "NVIDIA L40S"
NO_CAPACITY = ("no longer any instances", "no instances available", "not enough free gpus", "out of capacity",
               "could not find any pods with required specifications")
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


def fallback_chain(gpu: str, cloud: str = "SECURE") -> list[tuple[str, str]]:
    """(gpu, cloud) pairs to try in order when RunPod has no capacity."""
    if gpu != DEFAULT_GPU:
        return [(gpu, cloud)]
    chain = [(DEFAULT_GPU, cloud), (DEFAULT_GPU, "COMMUNITY"), (FALLBACK_GPU, "SECURE"), (FALLBACK_GPU, "COMMUNITY")]
    return list(dict.fromkeys(chain))


def no_capacity(err: Exception) -> bool:
    text = str(err).lower()
    return any(k in text for k in NO_CAPACITY) or " -> http 5" in text


def create_with_fallback(client: "RunPodClient", spec_for: Callable[[str, str], dict[str, Any]],
                         gpu: str, cloud: str = "SECURE", log=lambda m: print(m, file=sys.stderr)):
    """Create a pod, moving down fallback_chain while RunPod reports no capacity. Returns (pod, gpu, cloud)."""
    last: Exception | None = None
    for g, c in fallback_chain(gpu, cloud):
        try:
            return client.create_pod(spec_for(g, c)), g, c
        except RunPodError as e:
            if not no_capacity(e):
                raise
            log(f"::warning::RunPod has no {g} ({c.lower()} cloud) free: {str(e)[:160]}; trying the next choice")
            last = e
    raise RunPodError(f"no capacity for any of {fallback_chain(gpu, cloud)}: {last}")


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


def local_runner_online(
    repo: str, label: str, pat: str, transport: Transport = _urllib_transport
) -> bool:
    """True if a runner carrying ``label`` is online, busy or not."""
    return any(label in {lb.get("name") for lb in r.get("labels", [])} and r.get("status") == "online"
               for r in _github_runners(repo, pat, transport))


def local_queue(repo: str, label: str, pat: str, transport: Transport = _urllib_transport) -> int:
    """How many jobs are queued waiting for a runner with ``label``."""
    headers = {
        "Authorization": f"Bearer {pat}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    count = 0
    for status in ("queued", "in_progress"):  # a run in progress can still hold a queued job
        code, raw = transport("GET", f"{GITHUB_API}/repos/{repo}/actions/runs?status={status}&per_page=100",
                              headers, None)
        if code != 200:
            raise RunPodError(f"GitHub runs API -> HTTP {code}")
        for run in json.loads(raw).get("workflow_runs", []):
            code, raw_jobs = transport("GET", f"{GITHUB_API}/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100",
                                       headers, None)
            if code != 200:
                raise RunPodError(f"GitHub jobs API -> HTTP {code}")
            count += sum(1 for j in json.loads(raw_jobs).get("jobs", [])
                         if j.get("status") == "queued" and label in j.get("labels", []))
    return count


def pick_ci_runner(*, free: bool, queued: int, label: str = "pc-ci", fallback: str = "windows-latest") -> str:
    """``runs-on`` (as JSON) for a CPU CI job: the PC's spare runner when it is idle with nothing
    queued for it, otherwise GitHub's hosted runner, so a job never waits on a busy or switched-off PC."""
    if free and queued == 0:
        return json.dumps(["self-hosted", label])
    return json.dumps(fallback)


KINDS = ("short", "long")


def job_kind(render_minutes: float | None = None) -> str:
    """"long" (wait for the local 4090) only for a render expected to run over 30 minutes."""
    if render_minutes is not None and render_minutes > RENDER_WAIT_ABOVE_MINUTES:
        return "long"
    return "short"


def pick_target(
    *,
    local_free: bool,
    cloud_ready: bool,
    gpus_needed: int = 1,
    kind: str = "short",
    local_online: bool | None = None,
    local_queued: int = 0,
) -> str:
    """Where a GPU job runs: "local", "cloud" or "none".

    Long jobs (renders over 30 minutes, see ``job_kind``) wait for the free local 4090 whenever it is
    online. Everything else takes it only when it is idle with nothing queued, and otherwise starts its
    own pod at once instead of waiting.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    online = local_free if local_online is None else (local_online or local_free)
    if gpus_needed <= 1:
        if kind == "long" and online:
            return "local"
        if local_free and local_queued == 0:
            return "local"
    return "cloud" if cloud_ready else "none"


@dataclass(frozen=True)
class GpuChoice:
    gpu: str
    est_minutes: float  # on the chosen card
    needs_approval: bool  # a faster card for longer than ASK_ABOVE_MINUTES, not yet approved


def pick_gpu(est_4090_minutes: float = 0.0, approved: bool = False) -> GpuChoice:
    """The pod card for a job: a 4090 unless it would run over an hour on one.

    A faster-card job longer than ASK_ABOVE_MINUTES needs Tora's go-ahead first; without it the job
    stays on a 4090 (slower, never more expensive than planned).
    """
    if est_4090_minutes <= FAST_GPU_AFTER_MINUTES:
        return GpuChoice(DEFAULT_GPU, est_4090_minutes, False)
    fast = est_4090_minutes / FAST_GPU_SPEEDUP
    if fast > ASK_ABOVE_MINUTES and not approved:
        return GpuChoice(DEFAULT_GPU, est_4090_minutes, True)
    return GpuChoice(FAST_GPU, fast, False)


def pick_gpu_for_tier(tier: str = "light", est_4090_minutes: float = 0.0, approved: bool = False) -> GpuChoice:
    """Light jobs follow ``pick_gpu`` (a 4090 unless very long); heavy jobs get HEAVY_GPU."""
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, not {tier!r}")
    if tier == "heavy":
        return GpuChoice(HEAVY_GPU, est_4090_minutes, False)
    return pick_gpu(est_4090_minutes, approved)


def wait_for(predicate: Callable[[], bool], timeout_s: float, interval_s: float = 10.0,
             sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> bool:
    deadline = clock() + timeout_s
    while True:
        if predicate():
            return True
        if clock() >= deadline:
            return False
        sleep(interval_s)


def launch_runner(
    client: RunPodClient,
    make_spec: Callable[[str], dict[str, Any]],
    online: Callable[[], bool],
    wait_online_s: float,
    retries: int,
    clouds: tuple[str, ...] = ("SECURE", "COMMUNITY"),
    wait: Callable[[Callable[[], bool], float], bool] | None = None,
    log: Callable[[str], None] = lambda m: print(m, file=sys.stderr),
) -> str:
    """Start a runner pod; if its runner is not online within ``wait_online_s``, terminate it and
    try again (alternating secure and community cloud), up to ``retries`` more times. A normal
    start takes about 2.3 minutes with the prebuilt image, so a pod still offline after 5 is
    usually stuck pulling or queued on a busy host (seen 12 December 2026: one took 14 minutes).
    Returns the id of the pod whose runner came online (or of the last one tried).
    Came with packages/splatchar; ``wait_online_s=0`` keeps the old one-pod behaviour."""
    wait = wait or (lambda pred, t: wait_for(pred, t))
    pod_id = ""
    for attempt in range(retries + 1):
        cloud = clouds[attempt % len(clouds)]
        try:
            pod_id = client.create_pod(make_spec(cloud))["id"]
        except RunPodError as exc:  # e.g. HTTP 400 "This machine does not have the resources"
            log(f"::warning::could not create a pod on {cloud}: {str(exc)[:200]}")
            if attempt == retries:
                raise
            continue
        if wait_online_s <= 0:
            return pod_id
        if wait(online, wait_online_s):
            log(f"pod {pod_id} ({cloud}) online on attempt {attempt + 1}")
            return pod_id
        log(f"::warning::pod {pod_id} ({cloud}) not online after {wait_online_s:.0f} s; terminating it")
        client.terminate_pod(pod_id)
    raise RunPodError(f"no runner came online after {retries + 1} pods")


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
    s.add_argument("--wait-online", type=float, default=0.0,
                   help="seconds to wait for the runner (needs GH_RUNNER_PAT); a pod not online by then is replaced")
    s.add_argument("--retries", type=int, default=2, help="replacement pods to try after a stuck one")
    w = sub.add_parser("wait-runner", help="wait until the runner shows online on GitHub")
    w.add_argument("--repo", required=True)
    w.add_argument("--label", required=True)
    w.add_argument("--timeout", type=float, default=900)
    k = sub.add_parser("pick", help="print local, cloud or none (local GPU runner first)")
    k.add_argument("--repo", required=True)
    k.add_argument("--local-label", default="local-gpu")
    k.add_argument("--gpus", type=int, default=1)
    k.add_argument("--kind", default="short", choices=KINDS,
                   help="short: overflow to a pod when the 4090 is busy; long: wait for the 4090")
    k.add_argument("--render-minutes", type=float, default=None,
                   help="a render's expected minutes; over 30 makes it a long job, else short")
    g = sub.add_parser("pick-gpu", help="print the pod GPU type for a job of the given 4090 length")
    g.add_argument("--est-minutes", type=float, default=0.0, help="estimated run time on a 4090")
    g.add_argument("--tier", default="light", choices=TIERS, help="light: RTX 4090 rules; heavy: an L40S")
    g.add_argument("--approved", action="store_true", help="Tora approved a long faster-card run")
    m = sub.add_parser("pick-image", help="print the pod image to use (prebuilt if pullable)")
    m.add_argument("--image", default=PREBUILT_IMAGE)
    c = sub.add_parser("pick-ci", help="print runs-on JSON for a CPU CI job: the PC's spare runner if idle")
    c.add_argument("--repo", required=True)
    c.add_argument("--label", default="pc-ci")
    c.add_argument("--fallback", default="windows-latest")
    t = sub.add_parser("terminate", help="terminate a pod (no error if already gone)")
    t.add_argument("pod_id")
    a = p.parse_args(argv)

    if a.cmd == "wait-runner":
        pat = _env("GH_RUNNER_PAT")
        ok = wait_for(lambda: github_runner_online(a.repo, a.label, pat), a.timeout)
        print("runner online" if ok else "runner did not come online in time", file=sys.stderr)
        return 0 if ok else 1

    if a.cmd == "pick":
        if a.render_minutes is not None:
            a.kind = job_kind(a.render_minutes)
        pat = os.environ.get("GH_RUNNER_PAT", "")
        free = bool(pat) and local_runner_free(a.repo, a.local_label, pat)
        online = free or (bool(pat) and a.kind == "long" and local_runner_online(a.repo, a.local_label, pat))
        queued = 0
        if pat and free and a.kind == "short":
            # listing queued jobs needs Actions read: the workflow's own token has it, the runner PAT may not
            try:
                queued = local_queue(a.repo, a.local_label, os.environ.get("GH_ACTIONS_TOKEN") or pat)
            except (RunPodError, OSError) as exc:
                print(f"::warning::could not read the job queue ({exc}); assuming it is empty", file=sys.stderr)
        cloud_ready = bool(pat) and bool(os.environ.get("RUNPOD_API_KEY"))
        print(pick_target(local_free=free, cloud_ready=cloud_ready, gpus_needed=a.gpus, kind=a.kind,
                          local_online=online, local_queued=queued))
        return 0

    if a.cmd == "pick-ci":
        # No PAT (fork PRs never get secrets) or any API error: GitHub's runner. Never the PC by default.
        pat = os.environ.get("GH_RUNNER_PAT", "")
        free, queued = False, 0
        if pat:
            try:
                free = local_runner_free(a.repo, a.label, pat)
                if free:
                    queued = local_queue(a.repo, a.label, os.environ.get("GH_ACTIONS_TOKEN") or pat)
            except (RunPodError, OSError) as exc:
                print(f"::warning::could not check the PC runner ({exc}); using {a.fallback}", file=sys.stderr)
                free = False
        print(pick_ci_runner(free=free, queued=queued, label=a.label, fallback=a.fallback))
        return 0

    if a.cmd == "pick-gpu":
        choice = pick_gpu_for_tier(a.tier, a.est_minutes, a.approved)
        if choice.needs_approval:
            print(f"::warning::about {a.est_minutes / FAST_GPU_SPEEDUP:.0f} min on a faster card needs Tora's "
                  "go-ahead (rerun with approved): staying on a 4090", file=sys.stderr)
        print(choice.gpu)
        return 0

    if a.cmd == "pick-image":
        print(pick_image(a.image))
        return 0

    client = RunPodClient(_env("RUNPOD_API_KEY"))
    if a.cmd == "start-runner":
        if not a.token:
            raise SystemExit("runner registration token missing")
        def spec_for(g: str, c: str) -> dict[str, Any]:
            return runner_pod_spec(repo=a.repo, label=a.label, token=a.token, gpu=g,
                                   image=a.image, minutes=a.minutes, cloud=c)

        def create(cloud: str) -> dict[str, Any]:
            # capacity fallback (4090 secure, 4090 community, then L40S) for every pod we start
            pod, gpu, c = create_with_fallback(client, spec_for, a.gpu, cloud)
            if (gpu, c) != (a.gpu, cloud):
                print(f"::notice::Pod started on {gpu} ({c.lower()} cloud): no {a.gpu} was free", file=sys.stderr)
            return pod

        class _Pods:  # launch_runner's client: creates with the fallback, terminates as usual
            create_pod = staticmethod(lambda spec: create(spec["cloud"]))
            terminate_pod = staticmethod(client.terminate_pod)

        pat = os.environ.get("GH_RUNNER_PAT", "") if a.wait_online > 0 else ""
        other = "COMMUNITY" if a.cloud == "SECURE" else "SECURE"
        print(launch_runner(_Pods(), lambda cloud: {"cloud": cloud}, lambda: github_runner_online(a.repo, a.label, pat),
                            a.wait_online if pat else 0.0, a.retries, clouds=(a.cloud, other)))
        return 0
    if a.cmd == "terminate":
        gone = client.terminate_pod(a.pod_id)
        print("terminated" if gone else "already gone", file=sys.stderr)
        return 0
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
