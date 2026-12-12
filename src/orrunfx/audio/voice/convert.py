# SPDX-License-Identifier: GPL-3.0-or-later
"""Voice conversion: keep the actor's performance (timing, pitch contour, emotion), change who it sounds like.

``MeanVC`` (ASLP-lab, Apache 2.0) is zero-shot: give it a few seconds of the target voice and it converts any
take to that timbre, in two denoising steps. It runs as a subprocess of a MeanVC checkout (``ORRUNFX_MEANVC_ROOT``,
weights fetched there by its ``download_ckpt.py``), so its PyTorch stack stays out of Orrun FX.
For a creature, the target is usually a short reference made once with Qwen3-TTS VoiceDesign (``tts.design``)
and kept with the character's voice profile, so every line of the character sounds the same.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


class ConvertError(RuntimeError):
    pass


def meanvc_root(root: str | None = None) -> Path:
    r = Path(root or os.environ.get("ORRUNFX_MEANVC_ROOT", ""))
    if not (r / "src" / "infer" / "infer_ref.py").is_file():
        raise ConvertError("MeanVC not found: clone github.com/ASLP-lab/MeanVC, run its download_ckpt.py, "
                           "and set ORRUNFX_MEANVC_ROOT to it")
    return r


def meanvc_command(source: Path, reference: Path, out_dir: Path, root: Path, steps: int = 2,
                   python: str | None = None) -> list[str]:
    return [python or os.environ.get("ORRUNFX_MEANVC_PYTHON", sys.executable), "src/infer/infer_ref.py",
            "--model-config", "src/config/config_200ms.json", "--ckpt-path", "src/ckpt/model_200ms.safetensors",
            "--vocoder-ckpt-path", "src/ckpt/vocos.pt", "--source-path", str(source), "--reference-path",
            str(reference), "--output-dir", str(out_dir), "--chunk-size", "20", "--steps", str(int(steps))]


def convert(source: str | Path, reference: str | Path, out: str | Path, steps: int = 2, root: str | None = None,
            timeout: float = 1800) -> Path:
    """Convert one take (WAV) to the reference voice. Returns the written file."""
    src, ref, out = Path(source), Path(reference), Path(out)
    for p in (src, ref):
        if not p.is_file():
            raise ConvertError(f"no such file: {p}")
    if not 1 <= steps <= 8:
        raise ConvertError("steps must be 1 to 8 (MeanVC is trained for 1 or 2)")
    r = meanvc_root(root)
    with tempfile.TemporaryDirectory() as tmp:
        # MeanVC writes mels to --output-dir and the audio (16 kHz) to a sibling folder "<output-dir>_wav"
        cmd = meanvc_command(src.resolve(), ref.resolve(), Path(tmp) / "out", r, steps)
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(r), os.environ.get("PYTHONPATH", "")])}
        res = subprocess.run(cmd, cwd=r, env=env, capture_output=True, text=True, timeout=timeout, check=False)
        made = sorted(Path(tmp).rglob("*.wav"))
        if res.returncode != 0 or not made:
            raise ConvertError(f"MeanVC failed (exit {res.returncode}): {(res.stderr or res.stdout)[-1500:]}")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(made[0]), out)
    return out
