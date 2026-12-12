# SPDX-License-Identifier: GPL-3.0-or-later
import sys

from splatchar.cloud import gpu_state as G


def test_snapshot_reads_nvidia_smi(monkeypatch):
    rows = {
        "gpu": [
            [
                "NVIDIA GeForce RTX 4090",
                "3",
                "1",
                "1",
                "24564",
                "41",
                "35.2",
                "2520",
                "3120",
                "10501",
                "0x0000000000000001",
                "P2",
            ]
        ],
        "app": [["4242", sys.executable, "800"], ["99", "/usr/bin/other-job", "5000"]],
    }
    monkeypatch.setattr(G.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(G, "_query", lambda args: rows["gpu" if args[0].startswith("--query-gpu") else "app"])
    s = G.snapshot("before")
    assert s["gpus"][0]["clocks.sm"] == 2520 and s["gpus"][0]["temperature.gpu"] == 41
    assert [p["name"] for p in s["other_processes"]] == ["/usr/bin/other-job"]  # ours is not "other"
    q = G.quiet(s)
    assert not q["quiet"] and "other-job" in q["notes"][0]
    rows["app"] = rows["app"][:1]
    assert G.quiet(G.snapshot("before"))["quiet"]
    assert G.summary(s)["sm_mhz"] == 2520


def test_no_nvidia_smi(monkeypatch):
    monkeypatch.setattr(G.shutil, "which", lambda _: None)
    s = G.snapshot("x")
    assert s == {"label": "x", "available": False} and G.quiet(s)["quiet"]
