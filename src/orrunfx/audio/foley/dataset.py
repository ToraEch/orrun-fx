# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a foley LoRA dataset in Stable Audio 3's format (``clip.wav`` + ``clip.txt`` caption pairs).

Sources are folders of recordings. Each folder must hold a ``licence.json`` saying the sounds may be used
commercially *and* for AI training, for example::

    {"name": "Our foley sessions 2026", "commercial": true, "ai_training": true, "url": "", "notes": "recorded by us"}

Folders without one, or with either flag false, are refused (most sound-library licences forbid AI training).
Recordings are sliced at their onsets into one-shots, captioned in the same vocabulary the spotting step writes
(``hard metal impact on stone, close perspective, dry studio foley, single sound``) and resampled to 44.1 kHz.
Captions come from a sidecar ``.txt`` when there is one, else from the file name (UCS names such as
``IMPTMetl_Steel pipe hit concrete hard_TS_ProjA.wav`` work well). ``manifest.json`` records where every clip
came from and under which licence.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spotting import FAMILY, KIND_WORDS, family

TARGET_SR = 44_100
KIND_HINTS = {
    "impact": ("impact", "hit", "thud", "knock", "bang", "slam", "drop", "punch", "clank", "clang", "tap", "impt"),
    "scrape": ("scrape", "scratch", "grind", "drag"),
    "slide": ("slide", "slip", "skid"),
    "roll": ("roll", "rolling", "tumble"),
    "splash": ("splash", "water", "drip", "plop", "wave"),
    "cloth": ("cloth", "fabric", "rustle", "clothing", "whoosh", "movement"),
    "break": ("break", "smash", "shatter", "crack", "crash", "debris", "destruction"),
}
SOFT = ("soft", "light", "gentle", "small", "quiet", "tiny")
HARD = ("hard", "heavy", "big", "loud", "massive", "violent", "large")


class DatasetError(ValueError):
    pass


@dataclass
class Licence:
    name: str
    commercial: bool
    ai_training: bool
    url: str = ""
    notes: str = ""


def read_licence(folder: Path) -> Licence:
    f = folder / "licence.json"
    if not f.is_file():
        f = folder / "license.json"
    if not f.is_file():
        raise DatasetError(f"{folder}: no licence.json; say whether these sounds may be used commercially and "
                           "for AI training before they go into a dataset")
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        lic = Licence(str(d["name"]), bool(d["commercial"]), bool(d["ai_training"]), str(d.get("url", "")),
                      str(d.get("notes", "")))
    except (KeyError, ValueError, TypeError) as e:
        raise DatasetError(f"{f}: needs name, commercial and ai_training ({e})") from None
    if not lic.commercial or not lic.ai_training:
        raise DatasetError(f"{folder}: licence {lic.name!r} does not allow "
                           + ("commercial use" if not lic.commercial else "AI training"))
    return lic


def caption_from_name(text: str) -> str:
    """Our caption vocabulary from a file name or free description."""
    words = re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())
    kind = next((k for k, hints in KIND_HINTS.items() if any(w in hints or any(w.startswith(h) for h in hints
                                                                               if len(h) > 4) for w in words)),
                "impact")
    fams = []
    for w in words:
        f = "metal" if w in ("metl", "metls") else "wood" if w == "wood" else family(w)
        if f != "object" and f not in fams:
            fams.append(f)
    level = "soft" if any(w in SOFT for w in words) else "hard" if any(w in HARD for w in words) else "medium"
    if kind == "splash":
        return f"{level}, water splash, close perspective, dry studio foley, single sound"
    a = fams[0] if fams else "object"
    b = fams[1] if len(fams) > 1 else ("" if kind == "cloth" else "object")
    if kind != "cloth" and a != "object" and b != "object":
        a, b = sorted((a, b))
    body = f"{a} {KIND_WORDS[kind]}" + (f" on {b}" if b else "")
    return f"{level}, {body}, close perspective, dry studio foley, single sound"


def slice_onsets(x: np.ndarray, sr: int, min_gap: float = 0.25, max_len: float = 3.0, floor_db: float = -45.0,
                 threshold_db: float = -24.0) -> list[tuple[int, int]]:
    """(start, end) sample ranges of separate sounds in a recording."""
    mono = np.abs(np.atleast_2d(x)).max(0)
    if not mono.any():
        return []
    hop = max(1, sr // 1000)
    n = len(mono) // hop
    if n == 0:
        return []
    env = mono[: n * hop].reshape(n, hop).max(1)
    peak = env.max()
    on = env >= peak * 10 ** (threshold_db / 20)
    floor = peak * 10 ** (floor_db / 20)
    starts = []
    k = 0
    gap = int(min_gap * 1000)
    while k < n:
        if on[k] and (not starts or k - starts[-1] >= gap) and (k == 0 or env[max(0, k - 5):k].max() < env[k] * 0.5
                                                                  or not starts):
            starts.append(k)
            k += gap
            continue
        k += 1
    out = []
    for i, s in enumerate(starts):
        lim = starts[i + 1] if i + 1 < len(starts) else n
        lim = min(lim, s + int(max_len * 1000))
        tail = np.nonzero(env[s:lim] > floor)[0]
        e = s + (tail[-1] + 1 if len(tail) else 1)
        pre = max(0, s - 5)  # keep 5 ms before the onset
        out.append((pre * hop, min(len(mono), e * hop)))
    return out


def build(sources: list[str | Path], out_dir: str | Path, max_len: float = 3.0, min_len: float = 0.05,
          slice_files: bool = True) -> dict:
    from ..acoustics.pipeline import read_wav, write_wav
    from .render import _resample

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest, refused, captions = [], [], {}
    for src in sources:
        folder = Path(src)
        try:
            lic = read_licence(folder)
        except DatasetError as e:
            refused.append(str(e))
            continue
        for f in sorted(folder.rglob("*.wav"), key=lambda q: q.relative_to(folder).as_posix()):  # same order on every OS
            txt = f.with_suffix(".txt")
            cap = txt.read_text(encoding="utf-8").strip() if txt.is_file() else caption_from_name(f.stem)
            try:
                x, sr = read_wav(f)
            except (ValueError, OSError) as e:
                refused.append(f"{f.name}: unreadable ({e})")
                continue
            ranges = slice_onsets(x, sr, max_len=max_len) if slice_files else [(0, min(x.shape[1], int(max_len * sr)))]
            for k, (a, b) in enumerate(ranges):
                if (b - a) / sr < min_len:
                    continue
                clip = _resample(x[:, a:b], sr, TARGET_SR)
                clip = np.repeat(clip, 2, 0) if clip.shape[0] == 1 else clip[:2]
                peak = np.abs(clip).max()
                if peak <= 0:
                    continue
                clip = clip * (0.89 / peak)
                name = f"{len(manifest):06d}"
                write_wav(out / f"{name}.wav", clip.astype(np.float32), TARGET_SR)
                (out / f"{name}.txt").write_text(cap, encoding="utf-8")
                captions[cap] = captions.get(cap, 0) + 1
                manifest.append({"clip": name, "caption": cap, "source": str(f), "range": [a / sr, b / sr],
                                 "licence": lic.name, "licence_url": lic.url})
    summary = {"clips": len(manifest), "captions": captions, "refused": refused, "out": str(out)}
    (out / "manifest.json").write_text(json.dumps({**summary, "items": manifest}, indent=2), encoding="utf-8")
    return summary


__all__ = ["FAMILY", "build", "caption_from_name", "read_licence", "slice_onsets"]
