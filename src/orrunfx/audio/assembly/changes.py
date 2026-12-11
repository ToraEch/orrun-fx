# SPDX-License-Identifier: GPL-3.0-or-later
"""Mix changes in plain language, saved as edits so a re-run gives the same mix.

``parse("make the crash louder", elements)`` -> an edit such as
``{"text": ..., "target": {"match": ["crash"]}, "add": {"gain_db": 3}}``. The rules cover the usual asks:

* louder / quieter / up / down, by "N dB", "a bit" (2 dB), "a lot" (6 dB), else 3 dB;
* mute / unmute; more or less reverb (room); fade in / out over N seconds;
* duck the music more / less (under the dialogue); the whole mix louder or quieter;
* targets: dialogue / music / effects (or foley, sfx), a character, any word in an element's name, track or
  prompt ("crash" also finds impacts and smashes), narrowed by a time ("at 41 s", "around 1:12").

Anything the rules cannot place raises an error naming close matches; an agent can always send a structured edit
(``assembly_edit``) instead. Edits apply in order; ``undo`` drops the last one.
"""

from __future__ import annotations

import difflib
import re

from .project import BUSES, Assembly, AssemblyError, Element

BUS_WORDS = {"dialogue": "D", "dialog": "D", "voices": "D", "voice": "D", "lines": "D", "speech": "D",
             "music": "M", "score": "M", "song": "M", "songs": "M", "cue": "M", "cues": "M",
             "effects": "E", "effect": "E", "sfx": "E", "fx": "E", "foley": "E", "sounds": "E"}
SYNONYMS = {"crash": ("crash", "impact", "smash", "hit", "fracture", "break"),
            "hit": ("hit", "impact", "crash"), "bang": ("bang", "impact", "hit"),
            "smash": ("smash", "impact", "fracture", "glass"), "thud": ("thud", "impact"),
            "footsteps": ("footstep", "step", "foot"), "steps": ("step", "foot"), "splash": ("splash", "water"),
            "cloth": ("cloth", "fabric"), "clothes": ("cloth", "fabric"), "scrape": ("scrape", "slide"),
            "glass": ("glass",), "metal": ("metal",), "wood": ("wood",), "stone": ("stone",), "door": ("door",)}
UP = r"louder|up|boost|raise|increase|bring up|turn up|more prominent|hotter|push"
DOWN = r"quieter|softer|down|lower|reduce|bring down|turn down|less prominent|back off|pull back|tame"
STOP = set("make the a an it its is be please bit little lot much more less slightly touch by db louder quieter softer "
           "up down raise lower reduce boost increase turn bring and of on in at to around about near seconds second "
           "sec s mute unmute kill remove drop cut restore back reverb room echo space wet dry fade over everything "
           "whole mix overall all level volume this that one sound so too way very can you could just".split())


def _amount(text: str) -> float:
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:db|decibels?)\b", text)
    if m:
        return abs(float(m.group(1)))
    if re.search(r"\b(a lot|much|way|very|loads)\b", text):
        return 6.0
    if re.search(r"\b(a bit|a little|slightly|a touch|a hair|tiny)\b", text):
        return 2.0
    return 3.0


def _time(text: str) -> float | None:
    m = re.search(r"\b(?:at|around|about|near)\s+(\d+):(\d{1,2}(?:\.\d+)?)", text)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    m = re.search(r"\b(?:at|around|about|near)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?\b", text)
    return float(m.group(1)) if m else None


def _target(text: str, els: list[Element]) -> dict:
    words = re.findall(r"[a-z0-9_']+", text)
    t = _time(text)
    tgt: dict = {}
    if t is not None:
        tgt["near"] = t
    buses = sorted({BUS_WORDS[w] for w in words if w in BUS_WORDS})
    names = {w for e in els for w in re.findall(r"[a-z0-9_']+", e.words.lower() + " " + e.track.lower())}
    nouns = [w for w in words if w not in STOP and w not in BUS_WORDS and not re.fullmatch(r"[\d.:]+", w)]
    match = [w for w in nouns if w in names or w in SYNONYMS or w.rstrip("s") in names]
    if match:
        tgt["match"] = match
    if buses:
        tgt["bus"] = buses
    if re.search(r"\b(everything|whole mix|overall|the mix|all of it)\b", text) and not (match or buses):
        tgt["all"] = True
    if not tgt or set(tgt) == {"near"}:
        if nouns:
            close = sorted({c for w in nouns for c in difflib.get_close_matches(w, sorted(names), n=3, cutoff=0.6)})
            hint = f"; close names: {close}" if close else ""
            raise AssemblyError(f"no element matches {nouns}{hint}")
        if "near" not in tgt:
            raise AssemblyError("say what to change: dialogue, music, effects, a character, or a sound's name")
    return tgt


def parse(text: str, els: list[Element]) -> dict:
    s = " " + text.lower().strip().rstrip(".!") + " "
    if not s.strip():
        raise AssemblyError("empty change")
    if re.search(r"\bduck", s) or re.search(r"music .*under (the )?(dialogue|dialog|voices|lines)", s):
        more = re.search(r"\b(more|deeper|harder|lower|down|quieter)\b", s)
        less = re.search(r"\b(less|shallower|lighter|softer|not as much|up|louder)\b", s)
        if not (more or less):
            raise AssemblyError("duck the music more or less?")
        step = _amount(s)
        return {"text": text, "target": {"mix": "duck.depth_db"},
                "add": {"value": -step if (more and not less) or (more and less and more.start() < less.start()) else step}}
    if re.search(r"\b(whole mix|everything|overall|the mix)\b", s) and not re.search(r"\b(reverb|room|echo)\b", s):
        up, down = re.search(rf"\b({UP})\b", s), re.search(rf"\b({DOWN})\b", s)
        if up or down:
            sign = 1 if up and not down else -1
            return {"text": text, "target": {"all": True}, "add": {"gain_db": sign * _amount(s)}}
    tgt = _target(s, els)
    m = re.search(r"\bfade\b.*?\b(in|out)\b.*?(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b", s)
    if m:
        return {"text": text, "target": tgt, "set": {f"fade_{m.group(1)}": float(m.group(2))}}
    if re.search(r"\b(unmute|bring back|restore|put back)\b", s):
        return {"text": text, "target": tgt, "set": {"mute": False}}
    if re.search(r"\b(mute|kill|remove|drop|silence|get rid of|lose)\b", s):
        return {"text": text, "target": tgt, "set": {"mute": True}}
    if re.search(r"\b(reverb|room|echo|space|wet|roomier|drier|dry)\b", s):
        less = re.search(r"\b(less|drier|dry|reduce|lower|down|tighter|closer)\b", s)
        step = {2.0: 0.05, 3.0: 0.1, 6.0: 0.2}.get(_amount(s), 0.1)
        return {"text": text, "target": tgt, "add": {"wet": -step if less else step}}
    up, down = re.search(rf"\b({UP})\b", s), re.search(rf"\b({DOWN})\b", s)
    if not (up or down):
        if re.search(r"\bmore\b", s):
            up = True
        elif re.search(r"\bless\b", s):
            down = True
        else:
            raise AssemblyError("louder, quieter, mute, more or less reverb, fade, or duck?")
    sign = 1 if up and not down else -1
    return {"text": text, "target": tgt, "add": {"gain_db": sign * _amount(s)}}


def select(tgt: dict, els: list[Element]) -> list[Element]:
    if tgt.get("all"):
        return list(els)
    out = list(els)
    if "ids" in tgt:
        want = set(tgt["ids"])
        out = [e for e in out if e.id in want]
    if "bus" in tgt:
        bs = tgt["bus"] if isinstance(tgt["bus"], list) else [tgt["bus"]]
        for b in bs:
            if b not in BUSES:
                raise AssemblyError(f"bus must be one of {BUSES}")
        out = [e for e in out if e.bus in bs]
    if "match" in tgt:
        def hit(e: Element) -> bool:
            hay = f"{e.id} {e.name} {e.track} {e.words}".lower()
            for w in tgt["match"]:
                alts = SYNONYMS.get(w, (w, w.rstrip("s")))
                if any(re.search(rf"\b{re.escape(a)}", hay) for a in alts):
                    return True
            return False

        out = [e for e in out if hit(e)]
    if "near" in tgt:
        t = float(tgt["near"])
        win = float(tgt.get("window", 2.0))
        out = [e for e in out if abs(e.start - t) <= win] or sorted(out, key=lambda e: abs(e.start - t))[:1]
    return out


def apply_edit(a: Assembly, els: list[Element], ed: dict) -> dict:
    tgt = ed.get("target") or {}
    if "mix" in tgt:
        key = tgt["mix"]
        path = key.split(".")
        node = a.mix
        for k in path[:-1]:
            node = node[k]
        if path[-1] not in node:
            raise AssemblyError(f"no mix setting {key}")
        if "set" in ed:
            node[path[-1]] = ed["set"]["value"]
        else:
            node[path[-1]] = (node[path[-1]] or 0) + ed["add"]["value"]
        if key == "duck.depth_db":
            node[path[-1]] = max(-40.0, min(0.0, node[path[-1]]))
        return {"text": ed.get("text", ""), "mix": key, "value": node[path[-1]]}
    hit = select(tgt, els)
    if not hit:
        raise AssemblyError(f"edit {ed.get('text') or tgt} matches no element")
    for e in hit:
        for k, v in (ed.get("set") or {}).items():
            if k not in ("mute", "gain_db", "wet", "fade_in", "fade_out", "room"):
                raise AssemblyError(f"cannot set {k}")
            setattr(e, k, v)
        for k, v in (ed.get("add") or {}).items():
            if k not in ("gain_db", "wet"):
                raise AssemblyError(f"cannot add to {k}")
            setattr(e, k, getattr(e, k) + float(v))
        e.wet = max(0.0 if e.room else -1.0, min(1.0, e.wet))  # without its own room, wet offsets the bus's
        e.gain_db = max(-60.0, min(24.0, e.gain_db))
        if e.wet > 0 and not e.room and e.bus not in a.rooms:
            raise AssemblyError(f"{e.id} has no room: add rooms.{e.bus} or the input's room IR first")
    return {"text": ed.get("text", ""), "elements": [e.id for e in hit][:20], "count": len(hit),
            **{k: v for k, v in ed.items() if k in ("set", "add")}}
