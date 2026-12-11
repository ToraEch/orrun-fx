# SPDX-License-Identifier: GPL-3.0-or-later
"""Text to speech for background characters, with Qwen3-TTS (Apache 2.0).

* ``design``: a new voice from a description ("an old man, hoarse, tired, speaks slowly") with the
  VoiceDesign model; also how a creature's conversion reference is made once.
* ``clone``: more lines in a voice from a short reference clip and its transcript (Base model), so a background
  character keeps one voice across the film.

Models load on first use (``qwen-tts`` package, a CUDA GPU; the 1.7B models fit the 4090 easily).
"""

from __future__ import annotations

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


def design(text: str, instruct: str, language: str = "English") -> tuple[np.ndarray, int]:
    if not text.strip() or not instruct.strip():
        raise TTSError("design needs the line's text and a description of the voice")
    wavs, sr = _model(DESIGN_MODEL).generate_voice_design(text=text, language=language, instruct=instruct)
    return _first(wavs), int(sr)


def clone(text: str, ref_audio: str | Path, ref_text: str, language: str = "English") -> tuple[np.ndarray, int]:
    if not Path(ref_audio).is_file():
        raise TTSError(f"no reference clip {ref_audio}")
    wavs, sr = _model(CLONE_MODEL).generate_voice_clone(text=text, language=language, ref_audio=str(ref_audio),
                                                        ref_text=ref_text)
    return _first(wavs), int(sr)
