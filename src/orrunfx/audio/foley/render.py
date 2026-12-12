# SPDX-License-Identifier: GPL-3.0-or-later
"""Render cues to audio: a generator makes each sound, the renderer places it on the exact sample.

Generators (``Generator`` protocol, ``generate(prompt, duration, seed) -> (sample_rate, (channels, n))``):

* ``StableAudioGenerator``: Stable Audio 3 Small SFX (Stability AI Community Licence, free under US$1M revenue),
  optionally with the foley LoRA. Needs ``stable_audio_3`` and, for speed, a GPU.
* ``LibraryGenerator``: picks a recording from a folder of one-shots whose names or ``.txt`` captions share
  the most words with the prompt. No AI; good for temp tracks and for tests.

Placement does not trust the generator's timing: each clip's onset is found and put on
``round(cue.start * sample_rate)``, so a hit lands on its frame whatever the model does.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .spotting import CONTINUOUS, Cue

SAMPLE_RATE = 48_000


class Generator(Protocol):
    name: str

    def generate(self, prompt: str, duration: float, seed: int) -> tuple[int, np.ndarray]: ...


class RenderError(RuntimeError):
    pass


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g, axis=-1)


def onset(x: np.ndarray, sr: int, threshold_db: float = -30.0) -> int:
    """First sample whose short-time energy is within ``threshold_db`` of the clip's peak energy."""
    mono = np.abs(x).max(axis=0) if x.ndim == 2 else np.abs(x)
    if not mono.any():
        return 0
    hop = max(1, sr // 2000)  # 0.5 ms
    n = len(mono) // hop
    if n == 0:
        return 0
    env = mono[: n * hop].reshape(n, hop).max(1)
    thr = env.max() * 10 ** (threshold_db / 20.0)
    k = int(np.argmax(env >= thr))
    seg = mono[k * hop:(k + 1) * hop]
    return k * hop + int(np.argmax(seg >= thr)) if seg.size and (seg >= thr).any() else k * hop


def fit(x: np.ndarray, sr: int, cue: Cue, fade_ms: float = 10.0) -> np.ndarray:
    """Trim the clip to its onset, cut it to length (continuous cues fill exactly their duration, looping the
    middle if the clip is short) and fade the end. Returns (channels, n)."""
    x = np.atleast_2d(x)
    x = x[:, onset(x, sr):]
    n = int(round(cue.duration * sr))
    if cue.kind in CONTINUOUS and x.shape[1] < n and x.shape[1] > sr // 10:
        x = _crossfade_loop(x, n, int(0.02 * sr))
    x = x[:, :n]
    f = min(int(fade_ms * sr / 1000), x.shape[1])
    if f > 0:
        x = x.copy()
        x[:, -f:] *= np.linspace(1.0, 0.0, f)
    return x


def _crossfade_loop(x: np.ndarray, n: int, xf: int) -> np.ndarray:
    """Repeat a clip with short crossfades until it is at least n samples long."""
    out = x.copy()
    ramp = np.linspace(0.0, 1.0, xf)
    while out.shape[1] < n:
        head = x[:, :xf] * ramp + out[:, -xf:] * (1 - ramp)
        out = np.concatenate([out[:, :-xf], head, x[:, xf:]], axis=1)
    return out


@dataclass
class RenderResult:
    sample_rate: int
    stems: dict[str, np.ndarray]  # track -> (2, n)
    placed: list[dict]  # per cue: start sample, gain, and "file" (the clip at gain) when clip_dir was given

    @property
    def mix(self) -> np.ndarray:
        return sum(self.stems.values()) if self.stems else np.zeros((2, 0))


def render(cues: list[Cue], generator: Generator, length: float | None = None, sample_rate: int = SAMPLE_RATE,
           clip_dir: str | Path | None = None, cache_dir: str | Path | None = None) -> RenderResult:
    """Generate every cue and place it. ``length`` (seconds) defaults to the end of the last cue."""
    end = max((c.start + c.duration for c in cues), default=0.0)
    total = int(math.ceil((length if length is not None else end) * sample_rate))
    stems: dict[str, np.ndarray] = {}
    placed = []
    clip_dir = Path(clip_dir) if clip_dir else None
    if clip_dir:
        clip_dir.mkdir(parents=True, exist_ok=True)
    for c in cues:
        sr, x = _cached(generator, c, cache_dir)
        x = _stereo(_resample(np.asarray(x, np.float64), sr, sample_rate))
        if not np.all(np.isfinite(x)):
            raise RenderError(f"{generator.name} returned NaN for cue {c.id} ({c.prompt!r})")
        x = fit(x, sample_rate, c) * 10 ** (c.gain_db / 20.0)
        start = int(round(c.start * sample_rate))
        stem = stems.setdefault(c.track, np.zeros((2, total)))
        if start < total:
            n = min(x.shape[1], total - start)
            stem[:, start:start + n] += x[:, :n]
        rec = {"id": c.id, "track": c.track, "start_sample": start, "start": start / sample_rate,
               "length": x.shape[1] / sample_rate, "gain_db": c.gain_db, "prompt": c.prompt}
        if clip_dir:
            from ..acoustics.pipeline import write_wav

            f = clip_dir / f"{c.id}.wav"
            write_wav(f, x.astype(np.float32), sample_rate)
            rec["file"] = str(f)
        placed.append(rec)
    return RenderResult(sample_rate, stems, placed)


def _stereo(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(x)
    if x.shape[0] == 1:
        return np.repeat(x, 2, axis=0)
    return x[:2]


CACHE_VERSION = 2  # bump whenever a generator's output for the same request changes (2: SA3 whole-second fix)


def _cached(gen: Generator, c: Cue, cache_dir) -> tuple[int, np.ndarray]:
    if not cache_dir:
        return gen.generate(c.prompt, max(c.duration, 0.1) + 0.25, c.seed)
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    gv = getattr(gen, "version", "")
    key = hashlib.sha1(f"v{CACHE_VERSION}|{gen.name}|{gv}|{c.prompt}|{c.duration:.4f}|{c.seed}".encode()).hexdigest()[:16]
    f = d / f"{key}.npz"
    if f.is_file():
        with np.load(f) as z:
            return int(z["sr"]), z["x"]
    sr, x = gen.generate(c.prompt, max(c.duration, 0.1) + 0.25, c.seed)
    np.savez(f, sr=sr, x=np.asarray(x, np.float32))
    return sr, x


# --- generators ---------------------------------------------------------------------------------------------------
_WORDS = re.compile(r"[a-z]+")


class LibraryGenerator:
    """Pick the recording whose name or caption best matches the prompt (ties broken by the seed)."""

    name = "library"

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.items = []
        for f in sorted(self.folder.rglob("*.wav")):
            txt = f.with_suffix(".txt")
            words = set(_WORDS.findall((txt.read_text(encoding="utf-8") if txt.is_file() else f.stem.replace("_", " ")).lower()))
            self.items.append((f, words))
        if not self.items:
            raise RenderError(f"no .wav files in {self.folder}")

    def generate(self, prompt: str, duration: float, seed: int) -> tuple[int, np.ndarray]:
        from ..acoustics.pipeline import read_wav

        want = set(_WORDS.findall(prompt.lower())) - {"close", "perspective", "dry", "studio", "foley", "single", "sound", "on"}
        scored = sorted(self.items, key=lambda it: (-len(want & it[1]), hashlib.sha1(f"{seed}{it[0]}".encode()).hexdigest()))
        x, sr = read_wav(scored[0][0])
        return sr, x


MIN_SECONDS = 3


_SA3_WORKER = r"""
import json, sys, wave
import numpy as np
from stable_audio_3 import StableAudioModel
cfg = json.loads(sys.argv[1])
m = StableAudioModel.from_pretrained(cfg["model"], device=cfg.get("device"))
if cfg.get("lora"):
    m.load_lora(list(cfg["lora"]))
sr = int(m.model.sample_rate)
print(json.dumps({"ready": True, "sample_rate": sr}), flush=True)
for line in sys.stdin:
    job = json.loads(line)
    try:
        a = m.generate(**job["args"])
        x = a.detach().float().cpu().numpy() if hasattr(a, "detach") else np.asarray(a, float)
        x = x[0] if x.ndim == 3 else x
        x = np.atleast_2d(x)
        pcm = (np.clip(x.T, -1, 1) * 32767).astype("<i2")
        with wave.open(job["out"], "wb") as f:
            f.setnchannels(x.shape[0]); f.setsampwidth(2); f.setframerate(sr); f.writeframes(pcm.tobytes())
        print(json.dumps({"ok": True}), flush=True)
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)
"""


class _SA3Worker:
    """Stable Audio 3 in its own Python (``ORRUNFX_SA3_PYTHON``), loaded once and fed one job per line."""

    def __init__(self, python: str, cfg: dict):
        self.python = python
        self.tmp = tempfile.TemporaryDirectory()
        self.n = 0
        # stderr goes to a file: progress bars would fill a pipe and stall the worker
        self.log = open(Path(self.tmp.name) / "stderr.txt", "w+", encoding="utf-8", errors="replace")
        self.p = subprocess.Popen([python, "-c", _SA3_WORKER, json.dumps(cfg)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        try:
            hello = self._reply()
        except BaseException:
            self.close()
            raise
        self.sample_rate = int(hello["sample_rate"])

    def _reply(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            self.p.wait(timeout=30)
            self.log.seek(0)
            err = self.log.read()
            raise RenderError(f"Stable Audio 3 failed in {self.python} (exit {self.p.poll()}): {err[-1500:]}")
        try:
            return json.loads(line)
        except json.JSONDecodeError as e:
            raise RenderError(f"Stable Audio 3 worker printed {line[:200]!r}") from e

    def generate(self, args: dict) -> np.ndarray:
        from ..acoustics.pipeline import read_wav

        self.n += 1
        out = Path(self.tmp.name) / f"g{self.n}.wav"
        self.p.stdin.write(json.dumps({"args": args, "out": str(out)}) + "\n")
        self.p.stdin.flush()
        r = self._reply()
        if not r.get("ok") or not out.is_file():
            raise RenderError(f"Stable Audio 3 failed: {r.get('error', 'no audio written')}")
        x, _ = read_wav(out)
        out.unlink()
        return x

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.close()
                self.p.wait(timeout=30)
            except Exception:
                self.p.kill()
        self.log.close()
        self.tmp.cleanup()


class StableAudioGenerator:
    """Stable Audio 3 (default ``small-sfx``), optionally with LoRA adapters. Loaded on first use.

    With ``ORRUNFX_SA3_PYTHON`` set (the installed app sets it), the model runs in that Python, kept alive for the
    whole render, so the app itself never imports torch."""

    def __init__(self, model: str = "small-sfx", lora: list[str] | None = None, steps: int | None = None,
                 cfg_scale: float | None = None, device: str | None = None):
        self.model_name, self.lora, self.steps, self.cfg, self.device = model, lora or [], steps, cfg_scale, device
        self.name = f"sa3:{model}" + (f"+{'+'.join(Path(p).stem for p in self.lora)}" if self.lora else "")
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from stable_audio_3 import StableAudioModel
            except ImportError as e:
                raise RenderError("Stable Audio 3 is not installed: pip install "
                                  "git+https://github.com/stability-ai/stable-audio-3 (see docs/AUDIO.md)") from e
            m = StableAudioModel.from_pretrained(self.model_name, device=self.device)
            if self.lora:
                m.load_lora(list(self.lora))
            self._model = m
        return self._model

    def close(self):
        w = getattr(self, "_worker", None)
        if w is not None:
            w.close()
            self._worker = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def generate(self, prompt: str, duration: float, seed: int) -> tuple[int, np.ndarray]:
        # The model only makes whole seconds, and very short requests come out as noise (found on the 4090): ask
        # for at least MIN_SECONDS whole seconds; placement trims the clip to the cue.
        secs = float(max(MIN_SECONDS, math.ceil(float(duration) - 1e-9)))
        kw = {"prompt": prompt, "duration": secs, "seed": int(seed) % (2**31 - 1)}
        if self.steps:
            kw["steps"] = self.steps
        if self.cfg:
            kw["cfg_scale"] = self.cfg
        py = os.environ.get("ORRUNFX_SA3_PYTHON")
        if py:
            if getattr(self, "_worker", None) is None:
                self._worker = _SA3Worker(py, {"model": self.model_name, "device": self.device,
                                               "lora": [str(Path(p).resolve()) for p in self.lora]})
            return self._worker.sample_rate, self._worker.generate(kw)
        m = self._load()
        audio = m.generate(**kw)  # (batch, channels, samples) float tensor in -1..1
        x = audio.detach().float().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, float)
        x = x[0] if x.ndim == 3 else x
        return int(m.model.sample_rate), x


def write_outputs(result: RenderResult, cues: list[Cue], out_dir: str | Path, fps: float = 24.0,
                  generator: str = "") -> dict:
    """Stems, a mix, the cue sheet and an OpenTimelineIO timeline (for DaVinci Resolve) into ``out_dir``."""
    from ..acoustics.pipeline import write_wav
    from .spotting import cue_sheet
    from .timeline import write_otio

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for track, x in result.stems.items():
        f = out / f"stem_{re.sub(r'[^A-Za-z0-9+_-]+', '_', track)}.wav"
        write_wav(f, x.astype(np.float32), result.sample_rate)
        files[track] = f.name
    mix = result.mix
    peak = float(np.abs(mix).max()) if mix.size else 0.0
    write_wav(out / "foley_mix.wav", mix.astype(np.float32), result.sample_rate)
    sheet = cue_sheet(cues, fps)
    (out / "cues.json").write_text(json.dumps({"fps": fps, "generator": generator, "cues": sheet,
                                               "placed": result.placed}, indent=2), encoding="utf-8")
    seconds = mix.shape[1] / result.sample_rate if mix.size else 0.0
    tl = write_otio(out / "foley.otio", result.placed, result.sample_rate, fps, stems=files, stem_seconds=seconds)
    return {"stems": files, "mix": "foley_mix.wav", "peak": peak, "clipped": peak > 1.0, "cues": len(cues),
            "timeline": tl.name, "cue_sheet": "cues.json"}
