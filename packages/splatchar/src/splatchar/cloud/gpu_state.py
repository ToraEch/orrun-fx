# SPDX-License-Identifier: GPL-3.0-or-later
"""Is the GPU quiet? A snapshot of what else is on it, for every benchmark.

Timings are only comparable if nothing else ran on the card: another process, a
throttled clock or a hot GPU all skew them. ``snapshot()`` reads ``nvidia-smi``
(processes, utilisation, clocks, temperature, power, memory, throttle reasons);
``quiet(before, after)`` says whether a timed run had the card to itself.

    python -m splatchar.cloud.gpu_state --label before   # JSON, plus a ::notice:: line in CI
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

FIELDS = (
    "name",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "power.draw",
    "clocks.sm",
    "clocks.max.sm",
    "clocks.mem",
    "clocks_throttle_reasons.active",
    "pstate",
)


def _num(v: str):
    v = v.strip()
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def _query(args: list[str]) -> list[list[str]]:
    out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if out.returncode != 0:
        return []
    return [[c.strip() for c in line.split(",")] for line in out.stdout.strip().splitlines() if line.strip()]


def snapshot(label: str = "") -> dict:
    """The GPU's state now. Without nvidia-smi: ``{"available": False}``."""
    if not shutil.which("nvidia-smi"):
        return {"label": label, "available": False}
    gpus = [dict(zip(FIELDS, map(_num, row), strict=False)) for row in _query([f"--query-gpu={','.join(FIELDS)}"])]
    apps = _query(["--query-compute-apps=pid,process_name,used_memory"])
    procs = [{"pid": _num(a[0]), "name": a[1], "memory_mb": _num(a[2])} for a in apps if len(a) >= 3]
    return {
        "label": label,
        "available": True,
        "gpus": gpus,
        "processes": procs,
        "other_processes": [p for p in procs if not _is_me(p)],
    }


def _is_me(p: dict) -> bool:
    """This process (inside a container nvidia-smi shows the host's pid, so match the
    interpreter's path too)."""
    if p["pid"] == os.getpid():
        return True
    exe = os.path.realpath(sys.executable)
    return bool(p["name"]) and os.path.realpath(p["name"]) in (exe, sys.executable)


def quiet(before: dict, after: dict | None = None, max_util: int = 10, idle_check: bool = True) -> dict:
    """Whether the card was ours alone: no other compute process before or after, not
    throttled, and (``idle_check``, for a snapshot taken before this process used the GPU)
    idle before the run: utilisation at most ``max_util`` % and under 500 MB in use.
    Inside one process, utilisation and memory include its own earlier work, so pass
    ``idle_check=False`` there and rely on the job's own before/after snapshots.
    In a container nvidia-smi may not list other containers' processes, which is why the
    job-level idle check matters."""
    notes = []
    for snap in (before, after):
        if not snap or not snap.get("available"):
            continue
        if snap["other_processes"]:
            names = ", ".join(p["name"] for p in snap["other_processes"])
            notes.append(f"{snap['label']}: other processes on the GPU ({names})")
        for g in snap["gpus"]:
            reasons = g.get("clocks_throttle_reasons.active")
            # 0x1 = idle, 0x4 = applications clocks setting: both harmless
            if isinstance(reasons, str) and reasons.startswith("0x") and int(reasons, 16) & ~0x5:
                notes.append(f"{snap['label']}: clocks throttled ({reasons})")
    if idle_check and before and before.get("available"):
        for g in before["gpus"]:
            u = g.get("utilization.gpu")
            if isinstance(u, int | float) and u > max_util:
                notes.append(f"{before['label']}: GPU already {u}% busy")
            m = g.get("memory.used")
            if isinstance(m, int | float) and m > 500:
                notes.append(f"{before['label']}: {m} MB already in use on the GPU")
    return {"quiet": not notes, "notes": notes}


def summary(snap: dict) -> dict:
    """One line's worth: utilisation, SM clock, temperature, power and other processes."""
    if not snap.get("available"):
        return {"label": snap.get("label", ""), "available": False}
    g = snap["gpus"][0] if snap["gpus"] else {}
    return {
        "label": snap["label"],
        "gpu": g.get("name"),
        "util_%": g.get("utilization.gpu"),
        "sm_mhz": g.get("clocks.sm"),
        "sm_max_mhz": g.get("clocks.max.sm"),
        "temp_c": g.get("temperature.gpu"),
        "power_w": g.get("power.draw"),
        "mem_mb": g.get("memory.used"),
        "throttle": g.get("clocks_throttle_reasons.active"),
        "other_processes": [p["name"] for p in snap["other_processes"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    s = snapshot(a.label)
    print(json.dumps(s))
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::notice title=GPU state {a.label}::" + json.dumps(summary(s)))


if __name__ == "__main__":
    main()
