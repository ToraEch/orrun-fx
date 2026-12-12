# SPDX-License-Identifier: GPL-3.0-or-later
"""Voice conversion: keep the actor's performance (timing, pitch contour, emotion), change who it sounds like.

Two engines, each run as a subprocess in its own Python so its PyTorch stack stays out of Orrun FX:

* ``humaneness`` (default): LAION's Humaneness Voice Converter (Chatterbox S3Gen flow, 0.3B, CC BY 4.0, credit
  "LAION" in the film's credits; bundled Chatterbox parts MIT). Built to keep the emotion of the performance; English
  and German. ``ORRUNFX_HUMANENESS_DIR`` is the downloaded model folder (``hf download
  laion/Humaneness-Voice-Converter``, it holds ``infer.py``), ``ORRUNFX_HUMANENESS_PYTHON`` its environment's python.
  Source takes 1 to 30 s; the reference is cut to its first 10 s (5 to 10 s of one voice works best). 24 kHz out.
  Picked by ear on the film's creature line (2026-12-12), ahead of Seed-VC, MeanVC2 and MeanVC.
* ``meanvc``: MeanVC (ASLP-lab, Apache 2.0) from a checkout (``ORRUNFX_MEANVC_ROOT``). Its content encoder only
  knows Chinese, so English lines come out with an accent: kept for non-English lines only. 16 kHz out.

``ORRUNFX_VC_ENGINE`` or a voice profile's ``converter`` picks the engine. For a creature, the target is usually a
short reference made once with Qwen3-TTS VoiceDesign (``tts.design``) and kept with the character's voice profile, so
every line of the character sounds the same.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


ENGINES = ("humaneness", "meanvc")
HUMANENESS_SEED = 20261011
HUMANENESS_FLOW_STEPS = 10


class ConvertError(RuntimeError):
    pass


def engine(name: str | None = None) -> str:
    e = (name or os.environ.get("ORRUNFX_VC_ENGINE") or "humaneness").strip().lower()
    if e not in ENGINES:
        raise ConvertError(f"unknown voice converter {e!r}: use one of {', '.join(ENGINES)}")
    return e


def humaneness_dir(folder: str | None = None) -> Path:
    d = Path(folder or os.environ.get("ORRUNFX_HUMANENESS_DIR", ""))
    if not (d / "infer.py").is_file() or not (d / "model.safetensors").is_file():
        raise ConvertError("Humaneness Voice Converter not found: hf download laion/Humaneness-Voice-Converter "
                           "--local-dir <folder>, install its requirements in its own Python, and set "
                           "ORRUNFX_HUMANENESS_DIR (and ORRUNFX_HUMANENESS_PYTHON) (see docs/AUDIO.md)")
    return d


def humaneness_command(source: Path, reference: Path, out: Path, model_dir: Path, flow_steps: int = 10,
                       seed: int = HUMANENESS_SEED, python: str | None = None) -> list[str]:
    return [python or os.environ.get("ORRUNFX_HUMANENESS_PYTHON", sys.executable), str(model_dir / "infer.py"),
            "--model-dir", str(model_dir), "--source", str(source), "--target", str(reference), "--output", str(out),
            "--seed", str(int(seed)), "--flow-steps", str(int(flow_steps))]


def _mono_clip(src: Path, dst: Path, lo: float, hi: float, what: str, trim: bool) -> Path:
    """A mono copy of ``src`` for the converter; ``trim`` cuts it to ``hi`` seconds, else too long is an error."""
    from ..acoustics.pipeline import read_wav, write_wav

    x, sr = read_wav(src)
    x = np.atleast_2d(np.asarray(x, np.float64)).mean(0)
    secs = len(x) / sr
    if secs < lo:
        raise ConvertError(f"{what} {src.name} is {secs:.1f} s: Humaneness needs at least {lo:g} s")
    if secs > hi:
        if not trim:
            raise ConvertError(f"{what} {src.name} is {secs:.1f} s: Humaneness converts up to {hi:g} s at a time; "
                               "split the take")
        x = x[: int(hi * sr)]
    if not np.isfinite(x).all():
        raise ConvertError(f"{what} {src.name} has NaN or infinite samples")
    write_wav(dst, x[None, :].astype(np.float32), sr)
    return dst


def _humaneness(src: Path, ref: Path, out: Path, steps: int, model_dir: str | None, timeout: float) -> Path:
    d = humaneness_dir(model_dir)
    if not 1 <= steps <= 50:
        raise ConvertError("steps must be 1 to 50 for Humaneness (10 is its tested setting)")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        s = _mono_clip(src, t / "source.wav", 1.0, 30.0, "take", trim=False)
        r = _mono_clip(ref, t / "target.wav", 1.0, 10.0, "reference", trim=True)
        made = t / "converted.wav"
        res = subprocess.run(humaneness_command(s, r, made, d.resolve(), steps), cwd=d, capture_output=True,
                             text=True, timeout=timeout, check=False)
        if res.returncode != 0 or not made.is_file():
            raise ConvertError(f"Humaneness failed (exit {res.returncode}): {(res.stderr or res.stdout)[-1500:]}")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(made), out)
    return out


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


def convert(source: str | Path, reference: str | Path, out: str | Path, steps: int | None = None,
            root: str | None = None, timeout: float = 1800, engine_name: str | None = None) -> Path:
    """Convert one take (WAV) to the reference voice with the chosen engine. Returns the written file.
    ``root`` is the engine's folder (Humaneness model folder or MeanVC checkout) when not set in the environment."""
    src, ref, out = Path(source), Path(reference), Path(out)
    for p in (src, ref):
        if not p.is_file():
            raise ConvertError(f"no such file: {p}")
    e = engine(engine_name)
    if e == "humaneness":
        return _humaneness(src, ref, out, HUMANENESS_FLOW_STEPS if steps is None else steps, root, timeout)
    steps = 2 if steps is None else steps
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
