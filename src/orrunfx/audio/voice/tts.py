# SPDX-License-Identifier: GPL-3.0-or-later
"""Text to speech for background characters, with Qwen3-TTS (Apache 2.0).

* ``design``: a new voice from a description ("an old man, hoarse, tired, speaks slowly") with the
  VoiceDesign model; also how a creature's conversion reference is made once.
* ``clone``: more lines in a voice from a short reference clip and its transcript (Base model), so a background
  character keeps one voice across the film.

Models load on first use (``qwen-tts`` package, a CUDA GPU; the 1.7B models fit the 4090 easily).

qwen-tts and Stable Audio 3 pin different versions of the same libraries, so they can't share one environment.
Install qwen-tts in its own and set ``ORRUNFX_TTS_PYTHON`` to that environment's python: the models then run there
as a subprocess, and nothing of theirs is imported here.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
CLONE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
_MODELS: dict[str, object] = {}


class TTSError(RuntimeError):
    pass


def _model(name: str):
    if name not in _MODELS:
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as e:
            raise TTSError("Qwen3-TTS is not installed: pip install qwen-tts (needs a CUDA GPU)") from e
        kw = {"device_map": "cuda:0", "dtype": torch.bfloat16} if torch.cuda.is_available() else {"device_map": "cpu"}
        _MODELS[name] = Qwen3TTSModel.from_pretrained(name, **kw)
    return _MODELS[name]


def _first(wavs) -> np.ndarray:
    w = wavs[0] if isinstance(wavs, list | tuple) else wavs
    return np.asarray(w, np.float32).reshape(-1)


_RUNNER = r"""
import json, sys, wave
import numpy as np
from qwen_tts import Qwen3TTSModel
job = json.loads(sys.argv[1])
try:
    import torch
    kw = {"device_map": "cuda:0", "dtype": torch.bfloat16} if torch.cuda.is_available() else {"device_map": "cpu"}
except ImportError:
    kw = {}
m = Qwen3TTSModel.from_pretrained(job["model"], **kw)
wavs, sr = getattr(m, job["method"])(**job["args"])
w = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
pcm = (np.clip(np.asarray(w, np.float32).reshape(-1), -1, 1) * 32767).astype("<i2")
with wave.open(job["out"], "wb") as f:
    f.setnchannels(1); f.setsampwidth(2); f.setframerate(int(sr)); f.writeframes(pcm.tobytes())
"""


def _external(model: str, method: str, args: dict, timeout: float = 1800) -> tuple[np.ndarray, int] | None:
    """Run the model in ``ORRUNFX_TTS_PYTHON`` (its own environment) when that is set."""
    py = os.environ.get("ORRUNFX_TTS_PYTHON")
    if not py:
        return None
    from ..acoustics.pipeline import read_wav

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "line.wav"
        job = {"model": model, "method": method, "args": args, "out": str(out)}
        res = subprocess.run([py, "-c", _RUNNER, json.dumps(job)], capture_output=True, text=True, timeout=timeout,
                             check=False)
        if res.returncode != 0 or not out.is_file():
            raise TTSError(f"Qwen3-TTS failed in {py} (exit {res.returncode}): {(res.stderr or res.stdout)[-1500:]}")
        x, sr = read_wav(out)
    return x.mean(0).astype(np.float32), sr


def design(text: str, instruct: str, language: str = "English") -> tuple[np.ndarray, int]:
    if not text.strip() or not instruct.strip():
        raise TTSError("design needs the line's text and a description of the voice")
    ext = _external(DESIGN_MODEL, "generate_voice_design", {"text": text, "language": language, "instruct": instruct})
    if ext is not None:
        return ext
    wavs, sr = _model(DESIGN_MODEL).generate_voice_design(text=text, language=language, instruct=instruct)
    return _first(wavs), int(sr)


def clone(text: str, ref_audio: str | Path, ref_text: str, language: str = "English") -> tuple[np.ndarray, int]:
    if not Path(ref_audio).is_file():
        raise TTSError(f"no reference clip {ref_audio}")
    ext = _external(CLONE_MODEL, "generate_voice_clone", {"text": text, "language": language,
                                                          "ref_audio": str(Path(ref_audio).resolve()),
                                                          "ref_text": ref_text})
    if ext is not None:
        return ext
    wavs, sr = _model(CLONE_MODEL).generate_voice_clone(text=text, language=language, ref_audio=str(ref_audio),
                                                        ref_text=ref_text)
    return _first(wavs), int(sr)
