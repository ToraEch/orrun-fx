# SPDX-License-Identifier: GPL-3.0-or-later
"""Render Blender frames on RunPod pods, split across several GPUs.

Files travel through a RunPod *network volume* (mounted at /workspace in every
pod) using RunPod's S3-compatible API. Each pod renders one contiguous chunk of
frames with Cycles on OptiX, writes them to the volume, then terminates itself.

Typical use (pack textures into the .blend first: File > External Data > Pack Resources)::

    python -m orrunfx.cloud.render submit shot010.blend --frames 1-240 --pods 4
    python -m orrunfx.cloud.render status shot010-20261211-1015
    python -m orrunfx.cloud.render fetch  shot010-20261211-1015 --out renders/
    python -m orrunfx.cloud.render cancel shot010-20261211-1015

Environment:
    RUNPOD_API_KEY                  pods:write
    RUNPOD_VOLUME_ID                network volume id (the S3 bucket)
    RUNPOD_DATACENTER               the volume's data center, e.g. US-IL-1
    RUNPOD_S3_ACCESS_KEY            your RunPod user id (user_...)
    RUNPOD_S3_SECRET_KEY            S3 API key secret (rps_...)

Uploading and fetching need boto3: ``pip install -e ".[cloud]"``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orrunfx.cloud.runpod import DEFAULT_GPU, RunPodClient

DEFAULT_BLENDER = "5.2"
RENDER_IMAGE = "nvidia/cuda:12.8.1-runtime-ubuntu24.04"
JOBS_DIR = Path.home() / ".orrunfx" / "render-jobs"

# Runs inside each pod. Blender is cached on the volume so only the first pod downloads it.
RENDER_BOOTSTRAP = r"""set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl ca-certificates xz-utils python3 libegl1 libgl1 libxi6 libxrender1 \
  libxkbcommon0 libxxf86vm1 libxfixes3 libsm6 libice6 >/dev/null
mkdir -p /workspace/blender /workspace/jobs/${JOB}/frames /workspace/jobs/${JOB}/logs
BL=/workspace/blender/${BLENDER_VERSION}
if [ ! -x "$BL/blender" ]; then
  exec 9>/workspace/blender/.lock; flock 9
  if [ ! -x "$BL/blender" ]; then
    series=$(echo "$BLENDER_VERSION" | cut -d. -f1,2)
    ver=$(curl -fsSL "https://download.blender.org/release/Blender${series}/" \
      | python3 -c 'import re,sys,os; v=os.environ["BLENDER_VERSION"]; s=sys.stdin.read(); \
names=sorted(set(re.findall(r"blender-([0-9.]+)-linux-x64\.tar\.xz", s)), key=lambda x: [int(p) for p in x.split(".")]); \
names=[n for n in names if n==v or n.startswith(v+".")]; print(names[-1])')
    tmp=$(mktemp -d)
    curl -fsSL "https://download.blender.org/release/Blender${series}/blender-${ver}-linux-x64.tar.xz" \
      | tar xJ -C "$tmp"
    mv "$tmp"/blender-* "$BL"
  fi
  flock -u 9
fi
cd /workspace/jobs/${JOB}
"$BL/blender" -b scene.blend -E CYCLES -o "//frames/${OUTPUT_PATTERN}" \
  -s ${FRAME_START} -e ${FRAME_END} -a -- --cycles-device OPTIX \
  > "logs/chunk-${FRAME_START}-${FRAME_END}.log" 2>&1
"""


@dataclass(frozen=True)
class Chunk:
    start: int
    end: int

    @property
    def frames(self) -> int:
        return self.end - self.start + 1


def parse_frames(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(-?\d+)\s*(?:-\s*(-?\d+))?\s*", text)
    if not m:
        raise ValueError(f"frames must look like 1-240 or 17, got {text!r}")
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) is not None else start
    if end < start:
        raise ValueError("frame range end is before start")
    return start, end


def split_frames(start: int, end: int, pods: int) -> list[Chunk]:
    """Split an inclusive frame range into at most ``pods`` near-equal chunks."""
    if pods < 1:
        raise ValueError("pods must be at least 1")
    total = end - start + 1
    pods = min(pods, total)
    base, extra = divmod(total, pods)
    chunks, s = [], start
    for i in range(pods):
        n = base + (1 if i < extra else 0)
        chunks.append(Chunk(s, s + n - 1))
        s += n
    return chunks


def job_name(blend: Path, now: _dt.datetime | None = None) -> str:
    now = now or _dt.datetime.now()
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", blend.stem).strip("-").lower() or "job"
    return f"{stem}-{now:%Y%m%d-%H%M%S}"


def render_pod_spec(*, job: str, chunk: Chunk, volume_id: str, datacenter: str,
                    gpu: str = DEFAULT_GPU, blender: str = DEFAULT_BLENDER,
                    pattern: str = "frame_####", minutes: int = 240,
                    now: _dt.datetime | None = None) -> dict[str, Any]:
    now = now or _dt.datetime.now(_dt.timezone.utc)
    stop_at = (now + _dt.timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "name": f"render-{job}-{chunk.start}-{chunk.end}"[:60],
        "image": RENDER_IMAGE,
        "gpu": {"id": gpu, "count": 1},
        "cloud": "SECURE",
        "dataCenterIds": [datacenter],
        "disk": 20,
        "mounts": {"network": [{"volumeId": volume_id, "path": "/workspace"}]},
        "env": {
            "JOB": job,
            "FRAME_START": str(chunk.start),
            "FRAME_END": str(chunk.end),
            "BLENDER_VERSION": blender,
            "OUTPUT_PATTERN": pattern,
        },
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [RENDER_BOOTSTRAP],
        "stopAt": stop_at,
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
    }


def frame_numbers(keys: list[str]) -> set[int]:
    """Frame numbers found in rendered file names such as jobs/x/frames/frame_0012.exr."""
    out = set()
    for k in keys:
        m = re.search(r"(\d+)\.[A-Za-z0-9]+$", k.rsplit("/", 1)[-1])
        if m:
            out.add(int(m.group(1)))
    return out


# ---------------------------------------------------------------- S3 / volume

def _s3(datacenter: str):  # pragma: no cover - needs boto3 and network
    try:
        import boto3
    except ImportError as e:
        raise SystemExit('boto3 is required: pip install -e ".[cloud]"') from e
    return boto3.client(
        "s3",
        aws_access_key_id=_env("RUNPOD_S3_ACCESS_KEY"),
        aws_secret_access_key=_env("RUNPOD_S3_SECRET_KEY"),
        region_name=datacenter,
        endpoint_url=f"https://s3api-{datacenter.lower()}.runpod.io/",
    )


def _list_keys(s3, bucket: str, prefix: str) -> list[str]:  # pragma: no cover
    keys, token = [], None
    while True:
        kw = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        resp = s3.list_objects_v2(**kw)
        keys += [o["Key"] for o in resp.get("Contents", [])]
        if not resp.get("IsTruncated"):
            return keys
        token = resp.get("NextContinuationToken")


# ---------------------------------------------------------------- CLI

def _env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"{name} is not set")
    return value


def _manifest_path(job: str) -> Path:
    return JOBS_DIR / f"{job}.json"


def _load(job: str) -> dict:
    p = _manifest_path(job)
    if not p.exists():
        raise SystemExit(f"no such job {job} (looked in {JOBS_DIR})")
    return json.loads(p.read_text())


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin wrapper over tested pieces
    p = argparse.ArgumentParser(prog="python -m orrunfx.cloud.render")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("blend", type=Path)
    s.add_argument("--frames", required=True, help="e.g. 1-240")
    s.add_argument("--pods", type=int, default=4)
    s.add_argument("--gpu", default=DEFAULT_GPU)
    s.add_argument("--blender", default=DEFAULT_BLENDER, help="e.g. 5.2 (latest patch) or 5.2.3")
    s.add_argument("--pattern", default="frame_####")
    s.add_argument("--minutes", type=int, default=240, help="hard deadline per pod")
    for name in ("status", "fetch", "cancel"):
        c = sub.add_parser(name)
        c.add_argument("job")
        if name == "fetch":
            c.add_argument("--out", type=Path, default=Path("renders"))
    a = p.parse_args(argv)

    if a.cmd == "submit":
        start, end = parse_frames(a.frames)
        volume, dc = _env("RUNPOD_VOLUME_ID"), _env("RUNPOD_DATACENTER")
        client = RunPodClient(_env("RUNPOD_API_KEY"))
        job = job_name(a.blend)
        s3 = _s3(dc)
        print(f"uploading {a.blend} -> {volume}:jobs/{job}/scene.blend", file=sys.stderr)
        s3.upload_file(str(a.blend), volume, f"jobs/{job}/scene.blend")
        pods = []
        for chunk in split_frames(start, end, a.pods):
            spec = render_pod_spec(job=job, chunk=chunk, volume_id=volume, datacenter=dc, gpu=a.gpu,
                                   blender=a.blender, pattern=a.pattern, minutes=a.minutes)
            pod = client.create_pod(spec)
            pods.append({"id": pod["id"], "start": chunk.start, "end": chunk.end})
            print(f"pod {pod['id']}: frames {chunk.start}-{chunk.end}", file=sys.stderr)
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        _manifest_path(job).write_text(json.dumps(
            {"job": job, "volume": volume, "datacenter": dc, "start": start, "end": end, "pods": pods}, indent=2))
        print(job)
        return 0

    m = _load(a.job)
    if a.cmd == "cancel":
        client = RunPodClient(_env("RUNPOD_API_KEY"))
        for pod in m["pods"]:
            client.terminate_pod(pod["id"])
        print("cancelled", file=sys.stderr)
        return 0
    s3 = _s3(m["datacenter"])
    keys = _list_keys(s3, m["volume"], f"jobs/{m['job']}/frames/")
    done = frame_numbers(keys)
    wanted = set(range(m["start"], m["end"] + 1))
    if a.cmd == "status":
        print(f"{len(done & wanted)}/{len(wanted)} frames rendered")
        missing = sorted(wanted - done)
        if missing:
            print(f"missing: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
        return 0
    if a.cmd == "fetch":
        a.out.mkdir(parents=True, exist_ok=True)
        for k in keys:
            s3.download_file(m["volume"], k, str(a.out / k.rsplit("/", 1)[-1]))
        print(f"downloaded {len(keys)} files to {a.out}", file=sys.stderr)
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
