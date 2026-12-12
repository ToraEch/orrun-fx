# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a shot's assembly file from what is in its folder, so a shot goes from sim to first mix in two commands.

    orrunfx-audio assembly-new sh010/            # writes sh010/sh010.json from what it finds
    orrunfx-audio assembly-render sh010/sh010.json

What it looks for (anywhere under the folder, skipping its own outputs):

* ``events.json`` / ``*_events.json`` from a simulation -> foley for those events (``generator``: sa3, or the
  ``library`` folder if one is given); an events file next to a sound engine report is foley for the same shot;
* sound engine reports (``report.json`` / ``*_report.json`` with a ``files`` list) -> their stems on effects;
* a line sheet (``lines.csv`` / ``lines.json``) plus a ``voices/`` folder -> dialogue through the voice kit;
* ``*.otio`` that another tool wrote (``foley.otio``, ``dialogue.otio``) -> placed as they are, unless the
  sheet or events that made them are already listed;
* music: ``cues.csv`` or WAVs in a ``music/`` folder (each from 0 unless a cue sheet says otherwise);
* set acoustics: baked IRs (``*.stereo.wav`` from ``acoustics_bake``) -> the room for dialogue and effects.

Everything found is listed in the result, and nothing is guessed silently: the file can be edited before render.
"""

from __future__ import annotations

import json
from pathlib import Path

from .project import AssemblyError

SKIP_DIRS = ("_work", "_mix", "otio_clips", "clips", ".cache", "lines", "stems")


def _skip(p: Path, root: Path) -> bool:
    rel = p.relative_to(root).parts[:-1]
    return any(part.endswith(SKIP_DIRS) or part in SKIP_DIRS for part in rel)


def _is_sound_report(p: Path) -> bool:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and isinstance(d.get("files"), list) and all(str(f).endswith(".wav") for f in d["files"])


def scan(folder: str | Path, fps: float = 24.0, generator: str = "sa3", library: str | None = None,
         room_wet: float = 0.2) -> dict:
    """The assembly dict for a shot folder (not written)."""
    root = Path(folder)
    if not root.is_dir():
        raise AssemblyError(f"no such folder {root}")
    files = sorted((p for p in root.rglob("*") if p.is_file() and not _skip(p, root)), key=lambda p: p.as_posix())
    rel = lambda p: p.relative_to(root).as_posix()  # noqa: E731
    inputs, found = [], {"events": [], "sound": [], "lines": [], "otio": [], "music": [], "rooms": []}
    for p in files:
        if p.suffix == ".json" and (p.name == "events.json" or p.name.endswith("_events.json")):
            inp = {"events": rel(p), "bus": "E", "generator": "library" if library else generator}
            if library:
                inp["library"] = library
            inputs.append(inp)
            found["events"].append(rel(p))
        elif p.suffix == ".json" and (p.name == "report.json" or p.name.endswith("_report.json")) and _is_sound_report(p):
            inputs.append({"sound": rel(p), "bus": "E"})
            found["sound"].append(rel(p))
    for p in files:
        if p.name in ("lines.csv", "lines.json"):
            voices = next((q for q in (p.parent / "voices", root / "voices") if q.is_dir()), None)
            if voices is None:
                raise AssemblyError(f"{rel(p)} has no voices/ folder of voice profiles next to it")
            inputs.append({"lines": rel(p), "voices": voices.relative_to(root).as_posix(), "bus": "D"})
            found["lines"].append(rel(p))
    made = {"foley.otio": bool(found["events"]), "dialogue.otio": bool(found["lines"])}
    for p in files:
        if p.suffix == ".otio" and not made.get(p.name, False) and p.name != f"{root.name}.otio":
            bus = "D" if "dialogue" in p.stem else "E"
            inputs.append({"otio": rel(p), "bus": bus})
            found["otio"].append(rel(p))
    cue_sheets = [p for p in files if p.name == "music_cues.csv"
                  or (p.name == "cues.csv" and "music" in [q.lower() for q in p.relative_to(root).parts[:-1]])]
    for p in cue_sheets:
        inputs.append({"music": rel(p)})
        found["music"].append(rel(p))
    if not cue_sheets:
        for p in files:
            if p.suffix.lower() == ".wav" and "music" in [q.lower() for q in p.relative_to(root).parts[:-1]]:
                inputs.append({"music": rel(p), "start": 0})
                found["music"].append(rel(p))
    irs = [p for p in files if p.name.endswith(".stereo.wav")]
    rooms = {}
    if irs:
        ir = rel(irs[0])
        rooms = {"D": {"ir": ir, "wet": room_wet}, "E": {"ir": ir, "wet": room_wet}}
        found["rooms"].append(ir)
    if not inputs:
        raise AssemblyError(f"nothing to assemble in {root}: no events, sound reports, line sheets, timelines or music")
    return {"assembly": {"name": root.name, "fps": fps, "inputs": inputs, "rooms": rooms, "edits": []},
            "found": found}


def new(folder: str | Path, out: str | Path | None = None, overwrite: bool = False, **kw) -> dict:
    """Write ``<folder>/<folder name>.json``; an existing one (with its edits) is kept unless ``overwrite``."""
    root = Path(folder)
    res = scan(root, **kw)
    path = Path(out) if out else root / f"{root.name}.json"
    if path.exists() and not overwrite:
        raise AssemblyError(f"{path} exists (it may hold mix changes); pass overwrite to replace it")
    path.write_text(json.dumps(res["assembly"], indent=2), encoding="utf-8")
    from .project import Assembly

    Assembly.load(path)  # what was written must load
    return {"assembly": str(path), "inputs": len(res["assembly"]["inputs"]), "found": res["found"]}
