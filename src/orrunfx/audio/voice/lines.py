# SPDX-License-Identifier: GPL-3.0-or-later
"""Dialogue lines through the voice kit, then onto the timeline.

A **voice profile** (JSON, one per character, kept in the film folder) says what happens to that character's
lines::

    {"name": "Guard 2", "kind": "background", "tts": {"instruct": "a gruff middle-aged man, bored"}}
    {"name": "Mara",    "kind": "actor", "cleanup": true}                  # the take, cleaned up
    {"name": "Creature", "kind": "creature", "reference": "creature_ref.wav", "fx": "large_creature"}

* actor: the recorded take, levelled. ``cleanup`` (``true`` or settings, see ``cleanup.py``) first removes rumble,
  steady room noise and harsh esses from takes recorded at home; it runs before conversion for creatures too.
* creature (or any profile with a ``reference``): the take converted to the reference voice (Humaneness by
  default; ``converter`` picks another engine, see ``convert.py``), then the
  effects chain (``fx``: a preset name, a dict or a JSON file).
* creature with ``tts`` instead of ``reference``: Qwen3-TTS speaks the line's text straight in the creature's
  voice (``tts.ref_audio`` + ``tts.ref_text``, a designed voice clip you liked), then ``fx``. Measured on the 4090,
  this matches the target voice far better than converting a take to a designed creature (speaker similarity 0.77
  against 0.39), but the model performs the line, not the actor. A take, if given, is ignored.
* background: no take needed; Qwen3-TTS speaks the line's text, cloning ``tts.ref_audio`` when given (one voice for
  the whole film) or designing a voice from ``tts.instruct``.

A **line sheet** (JSON list or CSV) has ``id``, ``character``, ``start`` (seconds), and ``take`` (a WAV) or
``text``. Every line is levelled to the dialogue target (-27 LUFS by default), written to ``lines/``, and placed on
an OpenTimelineIO timeline (one track per character) for DaVinci Resolve, next to per-character stems.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import cleanup as CL
from . import fx as FX
from .loudness import DIALOGUE_LUFS, normalise

SAMPLE_RATE = 48_000
KINDS = ("actor", "creature", "background")


class LineError(ValueError):
    pass


@dataclass
class VoiceProfile:
    name: str
    kind: str = "actor"
    reference: str | None = None
    fx: str | dict | None = None
    tts: dict = field(default_factory=dict)
    loudness: float = DIALOGUE_LUFS
    cleanup: bool | dict | None = None
    converter: str | None = None
    folder: Path = Path(".")

    @classmethod
    def load(cls, path: str | Path) -> VoiceProfile:
        p = Path(path)
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise LineError(f"cannot read voice profile {p}: {e}") from None
        unknown = set(d) - {"name", "kind", "reference", "fx", "tts", "loudness", "cleanup", "converter"}
        if unknown:
            raise LineError(f"{p.name}: unknown keys {sorted(unknown)}")
        v = cls(**d, folder=p.parent)
        v.check()
        return v

    def check(self) -> None:
        if self.kind not in KINDS:
            raise LineError(f"{self.name}: kind must be one of {KINDS}")
        if self.kind == "creature" and not (self.reference or self.tts.get("ref_audio")):
            raise LineError(f"{self.name}: a creature voice needs a reference clip to convert to, or tts.ref_audio "
                            "to speak its lines in")
        if self.kind == "creature" and self.reference and self.tts:
            raise LineError(f"{self.name}: give a creature either reference (convert the take) or tts (speak the "
                            "text), not both")
        if self.kind == "background" and not (self.tts.get("instruct") or self.tts.get("ref_audio")):
            raise LineError(f"{self.name}: a background voice needs tts.instruct or tts.ref_audio")
        if self.fx is not None:
            FX.load_chain(self._path_or(self.fx))
        if self.converter is not None:
            from .convert import ConvertError, engine

            try:
                engine(str(self.converter))
            except ConvertError as e:
                raise LineError(f"{self.name}: {e}") from None
        try:
            CL.settings(self.cleanup)
        except CL.CleanupError as e:
            raise LineError(f"{self.name}: {e}") from None
        if not -40 <= self.loudness <= -10:
            raise LineError(f"{self.name}: loudness target {self.loudness} LUFS is out of range")

    def _path_or(self, v):
        if isinstance(v, str) and v not in FX.PRESETS:
            return self.folder / v
        return v

    def resolve(self, v: str | None) -> Path | None:
        return (self.folder / v) if v else None


@dataclass
class Line:
    id: str
    character: str
    start: float
    take: str | None = None
    text: str = ""

    @classmethod
    def from_dict(cls, d: dict, base: Path) -> Line:
        try:
            start = float(d.get("start", 0) or 0)
        except ValueError:
            raise LineError(f"line {d.get('id')}: start must be seconds") from None
        if not math.isfinite(start) or start < 0:
            raise LineError(f"line {d.get('id')}: start must be a time >= 0")
        lid = str(d.get("id") or "").strip()
        if not lid or not re.fullmatch(r"[A-Za-z0-9._-]+", lid):
            raise LineError(f"line id {lid!r} must be letters, digits, dot, dash or underscore")
        take = d.get("take") or None
        return cls(lid, str(d.get("character", "")).strip(), start, str(base / take) if take else None,
                   str(d.get("text", "") or ""))


def load_lines(path: str | Path) -> list[Line]:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        rows = list(csv.DictReader(p.read_text(encoding="utf-8").splitlines()))
    else:
        rows = json.loads(p.read_text(encoding="utf-8"))
        rows = rows.get("lines", rows) if isinstance(rows, dict) else rows
    lines = [Line.from_dict(r, p.parent) for r in rows]
    ids = [ln.id for ln in lines]
    if len(set(ids)) != len(ids):
        raise LineError("line ids must be unique")
    return lines


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    from ..foley.render import _resample as rs

    return rs(np.atleast_2d(x), sr, SAMPLE_RATE)


def process_line(line: Line, voice: VoiceProfile, work: Path, converter=None, tts=None) -> np.ndarray:
    """One line through its voice. ``converter(src, ref, out) -> Path`` and ``tts`` (module with design/clone)
    default to MeanVC and Qwen3-TTS; tests pass stand-ins."""
    from ..acoustics.pipeline import read_wav, write_wav
    from . import convert as CV
    from . import tts as T

    if converter is None:
        def converter(src, ref, out):
            return CV.convert(src, ref, out, engine_name=voice.converter)
    tts = tts or T
    spoken = voice.kind == "creature" and not voice.reference
    if (voice.kind == "background" and not line.take) or spoken:
        if not line.text.strip():
            raise LineError(f"line {line.id}: a {voice.kind} line spoken by TTS needs text")
        if voice.tts.get("ref_audio"):
            x, sr = tts.clone(line.text, voice.resolve(voice.tts["ref_audio"]), voice.tts.get("ref_text", ""),
                              voice.tts.get("language", "English"))
        else:
            x, sr = tts.design(line.text, voice.tts["instruct"], voice.tts.get("language", "English"))
        x = _resample(np.asarray(x, np.float64), sr)
    else:
        if not line.take or not Path(line.take).is_file():
            raise LineError(f"line {line.id}: take {line.take!r} not found")
        src = Path(line.take)
        if CL.settings(voice.cleanup):
            raw, rsr = read_wav(src)
            src = work / f"{line.id}.clean.wav"
            write_wav(src, CL.clean(raw, rsr, voice.cleanup, voice.folder).astype(np.float32), rsr)
        if voice.reference:
            src = converter(src, voice.resolve(voice.reference), work / f"{line.id}.converted.wav")
        x, sr = read_wav(src)
        x = _resample(x, sr)
    x = x[:1] if x.shape[0] > 1 and voice.kind != "actor" else x
    if voice.fx is not None:
        x = FX.apply(x, SAMPLE_RATE, voice._path_or(voice.fx))
    y, _ = normalise(x, SAMPLE_RATE, voice.loudness)
    write_wav(work / f"{line.id}.wav", y, SAMPLE_RATE)
    return y


def run(lines_path: str | Path, voices: dict[str, VoiceProfile] | str | Path, out_dir: str | Path,
        fps: float = 24.0, converter=None, tts=None) -> dict:
    """Process a line sheet and write lines/, per-character stems, dialogue_mix.wav and dialogue.otio."""
    from ..acoustics.pipeline import write_wav
    from ..foley.timeline import write_otio
    from .loudness import integrated

    if not isinstance(voices, dict):
        voices = {v.name: v for v in (VoiceProfile.load(p) for p in sorted(Path(voices).glob("*.json")))}
    lines = load_lines(lines_path)
    missing = sorted({ln.character for ln in lines} - set(voices))
    if missing:
        raise LineError(f"no voice profile for {missing}; have {sorted(voices)}")
    out = Path(out_dir)
    work = out / "lines"
    work.mkdir(parents=True, exist_ok=True)
    placed, audio = [], {}
    for ln in lines:
        y = process_line(ln, voices[ln.character], work, converter, tts)
        audio[ln.id] = y
        start = int(round(ln.start * SAMPLE_RATE))
        placed.append({"id": ln.id, "track": ln.character, "start": start / SAMPLE_RATE, "start_sample": start,
                       "length": y.shape[1] / SAMPLE_RATE, "gain_db": 0.0, "prompt": ln.text or ln.id,
                       "file": str(work / f"{ln.id}.wav"), "lufs": integrated(y, SAMPLE_RATE)})
    total = max((p["start_sample"] + audio[p["id"]].shape[1] for p in placed), default=0)
    stems = {}
    for p in placed:
        s = stems.setdefault(p["track"], np.zeros((2, total)))
        y = audio[p["id"]]
        y = np.repeat(y, 2, 0) if y.shape[0] == 1 else y[:2]
        s[:, p["start_sample"]:p["start_sample"] + y.shape[1]] += y
    files = {}
    for ch, s in stems.items():
        f = f"dialogue_{re.sub(r'[^A-Za-z0-9_-]+', '_', ch)}.wav"
        write_wav(out / f, s.astype(np.float32), SAMPLE_RATE)
        files[ch] = f
    mix = sum(stems.values()) if stems else np.zeros((2, 0))
    write_wav(out / "dialogue_mix.wav", np.asarray(mix, np.float32), SAMPLE_RATE)
    write_otio(out / "dialogue.otio", placed, SAMPLE_RATE, fps, stems=files, stem_seconds=total / SAMPLE_RATE,
               name="dialogue")
    return {"lines": [{k: p[k] for k in ("id", "track", "start", "length", "lufs")} for p in placed],
            "stems": files, "mix": "dialogue_mix.wav", "timeline": "dialogue.otio",
            "peak": float(np.abs(mix).max()) if np.size(mix) else 0.0}
