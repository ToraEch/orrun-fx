# SPDX-License-Identifier: GPL-3.0-or-later
"""Spotting: turn simulation sound events into foley cues.

A sound event comes from ``orrunfx.audio.events`` (the sim's contacts, fracture, splashes). This module reads
events as plain dicts so it works with that module's JSON export, a CSV from another tool, or hand-made
lists. Fields used (missing ones get safe defaults):

* ``time``             seconds from the start of the shot (required)
* ``kind``             impact, scrape, slide, roll, splash, cloth, break (default impact)
* ``materials``        [a, b]: preset names of the two things touching (or ``material_a`` / ``material_b``)
* ``objects``          [a, b]: object names (or ``object_a`` / ``object_b``)
* ``impulse``          N*s of the contact (default 1)
* ``normal_speed``     m/s closing speed; ``tangential_speed`` m/s sliding speed
* ``duration``         seconds, for continuous events (or ``end`` time)
* ``position``         [x, y, z] metres, Z up

Every cue carries a text prompt in a fixed vocabulary (the same one the foley LoRA is trained on), its exact
start time, a duration and a gain from the impulse, so frame sync never depends on the generator.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

KINDS = ("impact", "scrape", "slide", "roll", "splash", "cloth", "break")
CONTINUOUS = ("scrape", "slide", "roll", "cloth")
# what each kind is called in prompts
KIND_WORDS = {"impact": "impact", "scrape": "scrape", "slide": "slide", "roll": "rolling", "splash": "splash",
              "cloth": "cloth movement", "break": "breaking"}
# material families, the words the model hears (physical preset -> sound word)
FAMILY = {
    "metal": ("steel", "sheet_steel", "structural_steel", "steel_plate", "cast_iron", "iron", "brass", "aluminium",
              "aluminum", "aluminium_sheet", "titanium", "metal", "metal_thin"),
    "wood": ("wood", "timber", "oak", "pine", "plywood", "wood_floor"),
    "stone": ("concrete", "brick", "rock", "stone", "granite", "marble", "cobblestone", "tile", "ceramic", "asphalt"),
    "glass": ("glass", "ice"),
    "plastic": ("plastic", "vinyl", "linoleum"),
    "rubber": ("rubber",),
    "leather": ("leather",),
    "fabric": ("silk", "cotton", "linen", "wool", "canvas", "denim", "spandex", "cryosuit_shell", "nylon_webbing",
               "fabric", "upholstery", "carpet", "curtain_heavy", "curtain_light"),
    "dirt": ("soil", "dirt", "mud", "earth", "sand", "gravel", "grass", "snow"),
    "water": ("water", "fluid", "liquid"),
    "flesh": ("flesh", "body", "skin", "people"),
}  # fmt: skip
_WORD = {name: fam for fam, names in FAMILY.items() for name in names}


class SpottingError(ValueError):
    pass


def family(material: str | None) -> str:
    if not material:
        return "object"
    k = material.lower().replace("-", "_").replace(" ", "_")
    if k in _WORD:
        return _WORD[k]
    for name, fam in sorted(_WORD.items(), key=lambda kv: -len(kv[0])):
        if len(name) >= 4 and name in k:
            return fam
    return "object"


def intensity(impulse: float) -> str:
    """Loudness word from the contact impulse (N*s): a dropped spoon ~0.01, a slammed door ~10."""
    if impulse < 0.02:
        return "very soft"
    if impulse < 0.2:
        return "soft"
    if impulse < 2.0:
        return "medium"
    if impulse < 20.0:
        return "hard"
    return "very hard"


def gain_db(impulse: float, reference: float = 2.0) -> float:
    """Level relative to a medium hit: 20 dB per decade of impulse, capped to a usable range."""
    return float(max(-40.0, min(12.0, 20.0 * math.log10(max(impulse, 1e-6) / reference))))


@dataclass
class Event:
    time: float
    kind: str = "impact"
    materials: tuple[str, str] = ("", "")
    objects: tuple[str, str] = ("", "")
    impulse: float = 1.0
    normal_speed: float = 0.0
    tangential_speed: float = 0.0
    duration: float = 0.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def from_dict(cls, d: dict) -> Event:
        if "time" not in d and "t" not in d:
            raise SpottingError(f"event without a time: {d}")
        t = float(d.get("time", d.get("t")))
        kind = str(d.get("kind", "impact")).lower()
        if kind not in KINDS:
            kind = {"hit": "impact", "contact": "impact", "fracture": "break", "slip": "slide"}.get(kind, "impact")
        mats = d.get("materials") or (d.get("material_a", ""), d.get("material_b", ""))
        objs = d.get("objects") or (d.get("object_a", d.get("a", "")), d.get("object_b", d.get("b", "")))
        mats = tuple((list(mats) + ["", ""])[:2])
        objs = tuple((list(objs) + ["", ""])[:2])
        dur = float(d.get("duration", 0.0) or 0.0)
        if not dur and "end" in d:
            dur = float(d["end"]) - t
        pos = tuple(float(x) for x in (d.get("position") or (0, 0, 0)))[:3]
        e = cls(t, kind, mats, objs, float(d.get("impulse", 1.0) or 0.0), float(d.get("normal_speed", 0.0) or 0.0),
                float(d.get("tangential_speed", 0.0) or 0.0), max(0.0, dur), pos)
        for v in (e.time, e.impulse, e.duration, e.normal_speed, e.tangential_speed, *e.position):
            if not math.isfinite(v):
                raise SpottingError(f"event at {t} has a non-finite value")
        if e.time < 0:
            raise SpottingError(f"event time {t} is before the shot starts")
        return e


def caption(kind: str, mat_a: str, mat_b: str, impulse: float, speed: float = 0.0) -> str:
    """The prompt for one cue, in the training vocabulary. Same inputs, same words."""
    fa, fb = family(mat_a), family(mat_b)
    # a hit sounds the same either way round, so the pair is sorted (one caption per pair); for a slide, roll or
    # scrape the first material is the one that moves, as in orrunfx.audio.events
    a, b = sorted((fa, fb)) if fa != "object" and fb != "object" and kind not in CONTINUOUS else (fa, fb)
    if kind == "cloth":
        body = f"{next((f for f in (fa, fb) if f == 'fabric'), fa if fa != 'object' else fb)} cloth movement"
    else:
        body = f"{a} {KIND_WORDS[kind]} on {b}"
    words = [intensity(impulse), body]
    if kind in CONTINUOUS and speed > 0:
        words.append("fast" if speed > 1.5 else "slow")
    if kind == "splash":
        words = [intensity(impulse), "water splash"]
    words += ["close perspective", "dry studio foley", "single sound"]
    return ", ".join(words)


@dataclass
class Cue:
    id: str
    start: float
    duration: float
    kind: str
    prompt: str
    gain_db: float
    seed: int
    materials: tuple[str, str]
    objects: tuple[str, str]
    position: tuple[float, float, float]
    events: int = 1
    track: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SpotSettings:
    min_impulse: float = 0.005  # below this a contact is inaudible (resting contacts, jitter)
    merge_window: float = 0.03  # seconds: hits of the same pair closer than this become one cue
    max_cues_per_second: float = 40.0  # more is mush; the loudest win
    impact_length: float = 1.5  # seconds of audio generated for a one-shot
    min_continuous: float = 0.15
    seed: int = 0
    tracks: str = "family"  # how cues are grouped into tracks: family, kind, object or one

    def check(self) -> None:
        if self.merge_window < 0 or self.min_impulse < 0 or self.max_cues_per_second <= 0:
            raise SpottingError("spotting settings must be positive")
        if self.tracks not in ("family", "kind", "object", "one"):
            raise SpottingError("tracks must be family, kind, object or one")


def load_events(path: str | Path) -> list[dict]:
    """Events from a JSON list, a JSON object with an "events" list, JSON lines, or CSV with a header."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise
    except (OSError, UnicodeDecodeError) as e:  # a folder, no permission, a name Windows refuses (":"), not text
        raise SpottingError(f"can't read the events file {str(path)!r}: {e}") from None
    if p.suffix.lower() == ".csv":
        import csv
        import io

        rows = list(csv.DictReader(io.StringIO(text)))
        for r in rows:
            for k in ("materials", "objects", "position"):
                if k in r and isinstance(r[k], str):
                    r[k] = [x for x in r[k].replace(";", "|").split("|")]
        return rows
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data.get("events", [])
    if not isinstance(data, list):
        raise SpottingError(f"{p.name}: expected a list of events")
    return data


def spot(events, settings: SpotSettings | None = None) -> list[Cue]:
    """Cues for a list of event dicts (or Event objects), sorted by time."""
    st = settings or SpotSettings()
    st.check()
    evs = sorted((e if isinstance(e, Event) else Event.from_dict(e) for e in events), key=lambda e: e.time)
    evs = [e for e in evs if e.impulse >= st.min_impulse or e.kind in CONTINUOUS + ("splash", "break")]
    groups: list[list[Event]] = []
    last: dict[tuple, list[Event]] = {}
    for e in evs:
        key = (e.kind, tuple(sorted(e.objects)), tuple(sorted(e.materials)))
        g = last.get(key)
        end = (g[-1].time + max(g[-1].duration, 0.0)) if g else -1.0
        if g is not None and e.time - end <= st.merge_window:
            g.append(e)
        else:
            g = [e]
            groups.append(g)
            last[key] = g
    cues = []
    for g in groups:
        first = g[0]
        imp = max(e.impulse for e in g) if first.kind not in CONTINUOUS else sum(e.impulse for e in g)
        speed = max(max(e.tangential_speed, e.normal_speed) for e in g)
        if first.kind in CONTINUOUS:
            end = max(e.time + e.duration for e in g)
            dur = max(st.min_continuous, end - first.time)
        else:
            dur = st.impact_length
        prompt = caption(first.kind, *first.materials, imp, speed)
        h = hashlib.sha1(f"{st.seed}|{first.time:.6f}|{prompt}|{first.objects}".encode()).hexdigest()
        cues.append(Cue(id=f"c{len(cues):05d}", start=first.time, duration=round(dur, 4), kind=first.kind,
                        prompt=prompt, gain_db=gain_db(imp), seed=int(h[:8], 16), materials=first.materials,
                        objects=first.objects, position=first.position, events=len(g)))
    cues = _thin(cues, st.max_cues_per_second)
    for c in cues:
        c.track = _track(c, st.tracks)
    for k, c in enumerate(cues):
        c.id = f"c{k:05d}"
    return cues


def _thin(cues: list[Cue], per_second: float) -> list[Cue]:
    """Keep at most ``per_second`` cues in any one-second window, loudest first."""
    cues = sorted(cues, key=lambda c: c.start)
    if not cues:
        return cues
    keep = []
    window = []
    for c in sorted(cues, key=lambda c: -c.gain_db):
        near = [k for k in window if abs(k.start - c.start) < 0.5]
        if len(near) < per_second:
            window.append(c)
            keep.append(c)
    return sorted(keep, key=lambda c: (c.start, c.id))


def _track(c: Cue, how: str) -> str:
    if how == "one":
        return "foley"
    if how == "kind":
        return c.kind
    if how == "object":
        return next((o for o in c.objects if o), "object")
    fams = sorted({family(m) for m in c.materials} - {"object"}) or ["object"]
    return "water" if c.kind == "splash" else "+".join(fams)


def cue_sheet(cues: list[Cue], fps: float = 24.0) -> list[dict]:
    """A human-readable cue sheet with timecode, for the edit and the mixer."""
    out = []
    for c in cues:
        f = c.start * fps
        tc = f"{int(c.start // 3600):02d}:{int(c.start // 60) % 60:02d}:{int(c.start) % 60:02d}:{int(f % fps):02d}"
        out.append({"id": c.id, "timecode": tc, "frame": round(f, 2), "track": c.track, "prompt": c.prompt,
                    "gain_db": round(c.gain_db, 1), "duration": c.duration, "events": c.events})
    return out


__all__ = ["Cue", "Event", "SpotSettings", "caption", "cue_sheet", "family", "load_events", "spot"]
