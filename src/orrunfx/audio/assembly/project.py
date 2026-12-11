# SPDX-License-Identifier: GPL-3.0-or-later
"""The assembly file (JSON) and the elements it gathers.

    {
      "name": "sc12", "fps": 24, "length": 95.0,
      "inputs": [
        {"otio": "sc12_dialogue/dialogue.otio", "bus": "D"},
        {"otio": "sh010_foley/foley.otio", "bus": "E", "room": "irs/Speaker__Camera.stereo.wav", "wet": 0.3},
        {"lines": "sc12_lines.csv", "voices": "voices/", "bus": "D"},
        {"events": "sh020_events.json", "generator": "library", "library": "foley_lib/", "bus": "E"},
        {"file": "sim/crash_modal.wav", "start": 41.5, "bus": "E", "name": "sim crash"},
        {"music": "cues.csv"},
        {"sound": "sh030_sound/report.json", "bus": "E", "start": 0},     # physical sound engine stems
        {"file": "music/theme.wav", "start": 12.0, "bus": "M", "fade_in": 2, "fade_out": 4}
      ],
      "rooms": {"D": {"ir": "irs/actor__Camera.stereo.wav", "wet": 0.2}},
      "mix": {"dialogue_lufs": -27, "music_lufs": -30, "effects_lufs": -28, "integrated_lufs": null,
              "true_peak_db": -2,
              "duck": {"depth_db": -10, "threshold_db": -45, "attack": 0.08, "release": 0.6, "hold": 0.25}},
      "edits": []
    }

Paths are relative to the assembly file. ``lines`` and ``events`` inputs are spotted and rendered by the voice kit
and foley tools into ``<assembly>_work/`` (re-used while their inputs are unchanged).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

BUSES = ("D", "M", "E")
BUS_NAMES = {"D": "dialogue", "M": "music", "E": "effects"}
DEFAULT_MIX = {"dialogue_lufs": -27.0, "music_lufs": -30.0, "effects_lufs": -28.0, "integrated_lufs": None,
               "true_peak_db": -2.0,
               "duck": {"depth_db": -10.0, "threshold_db": -45.0, "attack": 0.08, "release": 0.6, "hold": 0.25}}
INPUT_KEYS = {"sound", "stems", "otio", "lines", "voices", "events", "generator", "library", "lora", "file", "music", "start", "bus",
              "name", "gain_db", "fade_in", "fade_out", "room", "wet", "fps"}


class AssemblyError(ValueError):
    pass


@dataclass
class Element:
    id: str
    name: str
    bus: str
    file: str
    start: float
    gain_db: float = 0.0
    mute: bool = False
    fade_in: float = 0.0
    fade_out: float = 0.0
    room: str | None = None
    wet: float = 0.0
    track: str = ""
    words: str = ""  # what a plain-language change can match: name, track, prompt
    source: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Assembly:
    path: Path
    name: str = "assembly"
    fps: float = 24.0
    sample_rate: int = 48_000
    length: float | None = None
    inputs: list[dict] = field(default_factory=list)
    rooms: dict = field(default_factory=dict)
    mix: dict = field(default_factory=lambda: json.loads(json.dumps(DEFAULT_MIX)))
    edits: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> Assembly:
        p = Path(path)
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise AssemblyError(f"cannot read {p}: {e}") from None
        unknown = set(d) - {"name", "fps", "sample_rate", "length", "inputs", "rooms", "mix", "edits"}
        if unknown:
            raise AssemblyError(f"unknown keys {sorted(unknown)}")
        mix = json.loads(json.dumps(DEFAULT_MIX))
        for k, v in (d.get("mix") or {}).items():
            if k not in mix:
                raise AssemblyError(f"unknown mix setting {k!r}; use {sorted(mix)}")
            if k == "duck":
                bad = set(v) - set(mix["duck"])
                if bad:
                    raise AssemblyError(f"unknown duck settings {sorted(bad)}")
                mix["duck"].update(v)
            else:
                mix[k] = v
        a = cls(p, d.get("name") or p.stem, float(d.get("fps", 24.0)), int(d.get("sample_rate", 48_000)),
                d.get("length"), list(d.get("inputs") or []), dict(d.get("rooms") or {}), mix,
                list(d.get("edits") or []))
        a.check()
        return a

    def check(self) -> None:
        if not (1 <= self.fps <= 240 and math.isfinite(self.fps)):
            raise AssemblyError("fps must be 1 to 240")
        if self.sample_rate not in (44_100, 48_000, 96_000):
            raise AssemblyError("sample_rate must be 44100, 48000 or 96000")
        if self.length is not None and not (0 < float(self.length) <= 4 * 3600):
            raise AssemblyError("length must be seconds, up to 4 hours")
        for i, inp in enumerate(self.inputs):
            bad = set(inp) - INPUT_KEYS
            if bad:
                raise AssemblyError(f"input {i}: unknown keys {sorted(bad)}")
            kinds = [k for k in ("otio", "lines", "events", "file", "music", "sound") if k in inp]
            if len(kinds) != 1:
                raise AssemblyError(f"input {i}: needs exactly one of otio, lines, events, file, music, sound")
            bus = inp.get("bus", "M" if kinds[0] == "music" else None)
            if bus not in BUSES:
                raise AssemblyError(f"input {i}: bus must be D (dialogue), M (music) or E (effects)")
            if not 0 <= float(inp.get("wet", 0)) <= 1:
                raise AssemblyError(f"input {i}: wet must be 0 to 1")
        for bus, r in self.rooms.items():
            if bus not in BUSES or not isinstance(r, dict) or "ir" not in r:
                raise AssemblyError('rooms: {"D": {"ir": "x.wav", "wet": 0.2}} per bus')
        m = self.mix
        if not -40 <= m["dialogue_lufs"] <= -10:
            raise AssemblyError("dialogue_lufs must be -40 to -10")
        for k in ("music_lufs", "effects_lufs"):
            if m[k] is not None and not -60 <= m[k] <= -5:
                raise AssemblyError(f"{k} must be -60 to -5 (or null to keep the bus as it comes)")
        if m["integrated_lufs"] is not None and not -40 <= m["integrated_lufs"] <= -5:
            raise AssemblyError("integrated_lufs must be -40 to -5 (or null)")
        if not -12 <= m["true_peak_db"] <= 0:
            raise AssemblyError("true_peak_db must be -12 to 0")
        dk = m["duck"]
        if not -40 <= dk["depth_db"] <= 0:
            raise AssemblyError("duck depth_db must be -40 to 0")
        for k in ("attack", "release", "hold"):
            if not 0 <= dk[k] <= 5:
                raise AssemblyError(f"duck {k} must be 0 to 5 seconds")

    def resolve(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else self.path.parent / q

    @property
    def work(self) -> Path:
        return self.path.parent / f"{self.path.stem}_work"

    def save(self) -> None:
        d = {"name": self.name, "fps": self.fps, "sample_rate": self.sample_rate, "length": self.length,
             "inputs": self.inputs, "rooms": self.rooms, "mix": self.mix, "edits": self.edits}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
        tmp.replace(self.path)


def _fresh(out: Path, inputs: list[Path]) -> bool:
    if not out.is_file():
        return False
    t = out.stat().st_mtime
    for p in inputs:
        if p.is_dir():
            if any(q.stat().st_mtime > t for q in p.rglob("*") if q.is_file()):
                return False
        elif p.exists() and p.stat().st_mtime > t:
            return False
    return True


def _render_input(a: Assembly, i: int, inp: dict) -> Path:
    """Spot and render a ``lines`` or ``events`` input with the voice kit or foley tools; returns its .otio."""
    from ...core.commands import CommandError, Engine

    e = Engine()
    try:
        if "lines" in inp:
            out = a.work / f"{i:02d}_dialogue"
            sheet, voices = a.resolve(inp["lines"]), a.resolve(inp.get("voices", "voices"))
            if not _fresh(out / "dialogue.otio", [sheet, voices]):
                e.voice_lines(str(sheet), str(voices), str(out), inp.get("fps", a.fps))
            return out / "dialogue.otio"
        out = a.work / f"{i:02d}_foley"
        ev = a.resolve(inp["events"])
        deps = [ev] + ([a.resolve(inp["library"])] if inp.get("library") else [])
        if not _fresh(out / "foley.otio", deps):
            e.foley_render(str(ev), str(out), inp.get("generator", "sa3"),
                           str(a.resolve(inp["library"])) if inp.get("library") else None, inp.get("lora"),
                           a.length, inp.get("fps", a.fps))
        return out / "foley.otio"
    except CommandError as err:
        raise AssemblyError(str(err)) from None


def _from_otio(path: Path, inp: dict, prefix: str) -> list[Element]:
    import opentimelineio as otio

    if not path.is_file():
        raise AssemblyError(f"no timeline {path}")
    tl = otio.adapters.read_from_file(str(path))
    out = []
    for tr in tl.tracks:
        if not tr.enabled or tr.kind != otio.schema.TrackKind.Audio:
            continue
        for c in tr.find_clips():
            ref = c.media_reference
            url = getattr(ref, "target_url", None)
            if not url:
                continue
            f = Path(url.removeprefix("file://"))
            f = f if f.is_absolute() else path.parent / f
            rng = tr.range_of_child(c)
            meta = c.metadata.get("orrunfx", {}) if hasattr(c.metadata, "get") else {}
            skip = c.source_range.start_time.to_seconds() if c.source_range else 0.0
            out.append(Element(
                id=f"{prefix}{c.name}", name=c.name, bus=inp["bus"], file=str(f),
                start=rng.start_time.to_seconds() - skip, gain_db=float(inp.get("gain_db", 0.0)),
                room=inp.get("room"), wet=float(inp.get("wet", 0.0)), track=tr.name,
                words=" ".join(str(x) for x in (c.name, tr.name, meta.get("prompt", ""))), source=path.name))
    return out


MIX_FILES = {"mix.wav", "mix_room.wav"}


def _sound_report(path: Path, inp: dict, prefix: str) -> list[Element]:
    """Stems from the physical sound engine (``render_sound`` / ``simulate_and_render``): a report.json whose
    ``files`` are WAVs beside it, all starting at scene time 0. Its own mixes are skipped (the stems are mixed
    here); ``stems`` picks some by name."""
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise AssemblyError(f"cannot read sound report {path}: {e}") from None
    files = rep.get("files")
    if not isinstance(files, list) or not files:
        raise AssemblyError(f"{path.name}: no 'files' list of stems")
    want = set(inp.get("stems") or [])
    names = [f for f in files if (Path(f).name in want or Path(f).stem in want) or (not want and Path(f).name not in MIX_FILES)]
    if want and len(names) != len(want):
        raise AssemblyError(f"{path.name}: stems {sorted(want)} not all in {files}")
    if not names:  # only mixes were written: take the dry one
        names = [f for f in files if Path(f).name == "mix.wav"] or files[:1]
    out = []
    for f in names:
        stem = Path(f).stem
        out.append(Element(f"{prefix}{stem}", inp.get("name", stem) if len(names) == 1 else stem, inp["bus"],
                           str(path.parent / f), float(inp.get("start", 0)), float(inp.get("gain_db", 0)),
                           room=inp.get("room"), wet=float(inp.get("wet", 0)), track="sound engine",
                           words=f"{stem} {stem.replace('_', ' ')} physical sim sound", source=path.name))
    return out


def _music_sheet(a: Assembly, path: Path, inp: dict) -> list[Element]:
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    out = []
    for k, r in enumerate(rows):
        f = a.resolve(r["file"]) if not Path(r["file"]).is_absolute() else Path(r["file"])
        name = r.get("name") or Path(r["file"]).stem
        try:
            out.append(Element(f"music_{k:03d}", name, inp.get("bus", "M"), str(f), float(r.get("start") or 0),
                               float(r.get("gain_db") or 0) + float(inp.get("gain_db", 0)),
                               fade_in=float(r.get("fade_in") or 0), fade_out=float(r.get("fade_out") or 0),
                               track="music", words=f"{name} music score cue", source=path.name))
        except (KeyError, ValueError) as e:
            raise AssemblyError(f"{path.name} row {k + 2}: {e}") from None
    return out


def gather(a: Assembly) -> list[Element]:
    """Every element of the assembly, spotted at its start time (seconds)."""
    els: list[Element] = []
    for i, inp in enumerate(a.inputs):
        bus = inp.get("bus", "M" if "music" in inp else None)
        inp = {**inp, "bus": bus}
        if "otio" in inp or "lines" in inp or "events" in inp:
            path = a.resolve(inp["otio"]) if "otio" in inp else _render_input(a, i, inp)
            els += _from_otio(path, inp, f"{i:02d}_")
        elif "sound" in inp:
            els += _sound_report(a.resolve(inp["sound"]), inp, f"{i:02d}_")
        elif "music" in inp:
            p = a.resolve(inp["music"])
            if p.suffix.lower() == ".csv":
                els += _music_sheet(a, p, inp)
            else:
                els.append(Element(f"{i:02d}_{p.stem}", inp.get("name") or p.stem, bus, str(p),
                                   float(inp.get("start", 0)), float(inp.get("gain_db", 0)),
                                   fade_in=float(inp.get("fade_in", 0)), fade_out=float(inp.get("fade_out", 0)),
                                   track="music", words=f"{inp.get('name') or p.stem} music score cue",
                                   source=p.name))
        else:
            p = a.resolve(inp["file"])
            name = inp.get("name") or p.stem
            els.append(Element(f"{i:02d}_{p.stem}", name, bus, str(p), float(inp.get("start", 0)),
                               float(inp.get("gain_db", 0)), fade_in=float(inp.get("fade_in", 0)),
                               fade_out=float(inp.get("fade_out", 0)), room=inp.get("room"),
                               wet=float(inp.get("wet", 0)), track=BUS_NAMES[bus], words=f"{name} {p.stem}",
                               source=p.name))
    for e in els:
        if not Path(e.file).is_file():
            raise AssemblyError(f"{e.id}: missing audio file {e.file}")
        if not math.isfinite(e.start) or e.start < 0:
            raise AssemblyError(f"{e.id}: start must be >= 0")
    ids = [e.id for e in els]
    if len(set(ids)) != len(ids):
        dup = sorted({x for x in ids if ids.count(x) > 1})
        raise AssemblyError(f"duplicate element ids {dup[:5]}")
    return els
