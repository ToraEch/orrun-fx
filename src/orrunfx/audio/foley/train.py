# SPDX-License-Identifier: GPL-3.0-or-later
"""Fine-tune Stable Audio 3 Small SFX on the foley dataset with a LoRA (Stability AI's ``scripts/train_lora.py``).

Small SFX needs about 2.5 GB of VRAM to train, so the local 4090 is plenty; a pod is used only when it is busy.
``plan`` returns the command and a time and cost estimate; ``run`` executes it where the stable-audio-3
checkout is (``ORRUNFX_SA3_ROOT``).
"""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

POD_RATE_USD_PER_H = 0.89  # RunPod RTX 4090 (docs/CLOUD_GPU.md)
STEPS_PER_SECOND_4090 = 4.0  # small model, batch 4, 3 s clips; measured figure to replace after the first run


@dataclass
class LoraSettings:
    model: str = "small-sfx-base"
    steps: int = 2000
    rank: int = 16
    adapter: str = "dora-rows"
    batch_size: int = 4
    duration: float = 3.0
    lr: float = 1e-4
    exclude: tuple[str, ...] = ("seconds_total",)  # small datasets otherwise hijack the length conditioner
    checkpoint_every: int = 500
    name: str = "orrunfx-foley"

    def check(self) -> None:
        if self.model not in ("small-sfx-base", "small-music-base", "medium-base"):
            raise ValueError("model must be small-sfx-base, small-music-base or medium-base")
        if not 1 <= self.steps <= 50_000 or not 1 <= self.rank <= 256 or not 0.5 <= self.duration <= 120:
            raise ValueError("steps 1..50000, rank 1..256, duration 0.5..120 s")


def command(data_dir: str | Path, save_dir: str | Path, s: LoraSettings | None = None) -> list[str]:
    s = s or LoraSettings()
    s.check()
    cmd = ["python", "scripts/train_lora.py", "--model", s.model, "--data_dir", str(data_dir), "--save_dir",
           str(save_dir), "--name", s.name, "--rank", str(s.rank), "--adapter_type", s.adapter, "--steps",
           str(s.steps), "--batch_size", str(s.batch_size), "--duration", str(s.duration), "--lr", str(s.lr),
           "--checkpoint_every", str(s.checkpoint_every), "--logger", "csv"]
    if s.exclude:
        cmd += ["--exclude", *s.exclude]
    return cmd


def plan(data_dir: str | Path, save_dir: str | Path, s: LoraSettings | None = None) -> dict:
    s = s or LoraSettings()
    data = Path(data_dir)
    clips = len(list(data.glob("*.wav"))) if data.is_dir() else 0
    minutes = s.steps / STEPS_PER_SECOND_4090 / 60.0 * (s.duration / 3.0)
    return {"command": shlex.join(command(data_dir, save_dir, s)), "clips": clips, "settings": asdict(s),
            "estimate_minutes_4090": round(minutes, 1),
            "estimate_pod_usd": round(minutes / 60.0 * POD_RATE_USD_PER_H, 2),
            "gpu": "local RTX 4090 (a 4090 pod if it is busy); no faster card needed",
            "warning": None if clips >= 20 else "fewer than 20 clips: Stability suggests 20 to 50 at least"}


def run(data_dir: str | Path, save_dir: str | Path, s: LoraSettings | None = None, sa3_root: str | None = None,
        timeout: float = 6 * 3600) -> dict:
    root = Path(sa3_root or os.environ.get("ORRUNFX_SA3_ROOT", ""))
    if not (root / "scripts" / "train_lora.py").is_file():
        raise FileNotFoundError("set ORRUNFX_SA3_ROOT to a stable-audio-3 checkout (uv sync --extra lora)")
    cmd = command(Path(data_dir).resolve(), Path(save_dir).resolve(), s)
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout, check=False)
    ckpts = sorted(Path(save_dir).rglob("*.safetensors"), key=lambda p: p.stat().st_mtime)
    return {"exit": r.returncode, "checkpoints": [str(p) for p in ckpts], "log_tail": (r.stdout + r.stderr)[-3000:]}
