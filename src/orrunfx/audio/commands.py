# SPDX-License-Identifier: GPL-3.0-or-later
"""Audio commands of the command API (MCP group ``acoustics``).

The Engine inherits these, so the app, scripts and MCP agents share them. The acoustic scene is separate
from the simulation scene and is not part of undo: load or build one, tag materials, place sources and
listeners, then estimate or bake.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any


_VECTORS = ("lo", "hi", "position", "ahead", "up")
_PATHS = ("path", "blend", "out", "out_dir", "dry", "ir")
_TEXT = ("kind", "name", "label", "listener")
_INTS = {"frame": (0, 10**7), "rays": (1, 10**7), "bounces": (1, 10**5), "order": (0, 3),
         "sample_rate": (8000, 192000)}
_NUMBERS = ("duration", "wet", "dry_mix")
_NAME_LISTS = ("sources", "listeners", "formats")


def _check_args(fn, a, kw) -> None:
    """Refuse malformed arguments with a reason before the acoustics code sees them (the fuzzer's contract)."""
    import inspect

    from ..core import validate as V

    sig = inspect.signature(fn)
    try:
        bound = sig.bind(None, *a, **kw)
    except TypeError as e:
        raise ValueError(f"bad arguments: {e}") from None
    for k, v in list(bound.arguments.items())[1:]:
        if v is None and sig.parameters[k].default is None:  # an optional argument left out
            continue
        if sig.parameters[k].annotation in ("str", str) and not isinstance(v, str):
            raise ValueError(f"{k} must be text")  # e.g. a missing file or folder path
        if k in _VECTORS:
            V.check_vec(v, k, 3)
        elif k in _PATHS:
            if not isinstance(v, str) or not v.strip() or "\x00" in v:
                raise ValueError(f"{k} must be a file path")
        elif k in _TEXT:
            if not isinstance(v, str):
                raise ValueError(f"{k} must be text")
        elif k in _INTS:
            V.check_int(v, k, *_INTS[k])
        elif k in _NUMBERS:
            if not V.is_number(v):
                raise ValueError(f"{k} must be a finite number")
        elif k in _NAME_LISTS:
            if not isinstance(v, list | tuple) or not all(isinstance(x, str) for x in v):
                raise ValueError(f"{k} must be a list of names")
        elif k == "material":
            if not isinstance(v, str | dict) or (isinstance(v, dict) and not all(
                    isinstance(x, str) and isinstance(y, str) for x, y in v.items())):
                raise ValueError("material is a material name, or a dict of surface -> material name")
        elif k in ("load", "normalise") and not isinstance(v, bool):
            raise ValueError(f"{k} is true or false")


def _guard(fn):
    """Turn the audio package's own errors into CommandError, the one error agents see."""

    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        from ..core.commands import CommandError
        from .acoustics.geometry import SceneError
        from .acoustics.steam import SteamAudioError
        from .assembly.project import AssemblyError
        from .foley.dataset import DatasetError
        from .foley.render import RenderError
        from .foley.spotting import SpottingError
        from .voice.convert import ConvertError
        from .voice.fx import FxError
        from .voice.lines import LineError
        from .voice.tts import TTSError

        try:
            _check_args(fn, a, kw)
        except ValueError as e:
            raise CommandError(str(e)) from None
        try:
            return fn(self, *a, **kw)
        except (SceneError, SteamAudioError, SpottingError, RenderError, DatasetError, ConvertError, FxError,
                LineError, TTSError, AssemblyError, ValueError, KeyError) as e:
            raise CommandError(str(e).strip("'\"")) from None
        except OSError as e:  # a path that is missing, a folder, unreadable or not a valid name on this system
            raise CommandError(f"{e.strerror or e}: {e.filename}" if e.filename else str(e)) from None

    return wrapper


class AudioCommands:
    _acoustic_scene = None

    def _ascene(self):
        from ..core.commands import CommandError

        if self._acoustic_scene is None:
            raise CommandError("no acoustic scene: acoustics_load a Blender export or USD, or acoustics_box")
        return self._acoustic_scene

    @_guard
    def acoustics_status(self) -> dict:
        """Whether Steam Audio is installed (needed for acoustics_bake), and the loaded acoustic scene."""
        from .acoustics import steam

        lib = steam.library_path() if steam.available() else None
        return {"steam_audio": steam.VERSION_STR, "installed": lib is not None, "library": str(lib) if lib else None,
                "scene": self._acoustic_scene.summary() if self._acoustic_scene is not None else None}

    @_guard
    def acoustics_fetch_steam_audio(self) -> dict:
        """Download the pinned Steam Audio release (Apache 2.0, about 180 MB) into ~/.orrunfx/steamaudio."""
        from .acoustics import steam

        return {"library": str(steam.fetch()), "version": steam.VERSION_STR}

    @_guard
    def acoustics_load(self, path: str) -> dict:
        """Load an acoustic scene: a Blender export (.npz from acoustics_export_blend) or a USD stage."""
        from .acoustics.geometry import AcousticScene

        s = AcousticScene.load(path)
        removed = s.clean()
        self._acoustic_scene = s
        return {**s.summary(), "removed": removed}

    @_guard
    def acoustics_export_blend(self, blend: str, out: str, frame: int | None = None, load: bool = True) -> dict:
        """Export a .blend's meshes, cameras (listeners) and speakers (sources) with Blender in the background,
        then load the result (set load=False to only write the file)."""
        from .acoustics.pipeline import export_blend

        r = export_blend(blend, out, frame)
        return {"export": r, **({"scene": self.acoustics_load(out)} if load else {})}

    @_guard
    def acoustics_box(self, lo: list[float], hi: list[float], material: Any = "concrete") -> dict:
        """Start an acoustic scene from a closed shoebox room (metres, Z up). material is one name, or a dict
        with floor, ceiling and walls (or -x, +x, -y, +y)."""
        from .acoustics.geometry import AcousticScene

        self._acoustic_scene = AcousticScene.box(lo, hi, material)
        return self._acoustic_scene.summary()

    @_guard
    def acoustics_add_box(self, lo: list[float], hi: list[float], material: Any = "generic") -> dict:
        """Add a closed box (a prop, a pillar, a wall) to the acoustic scene."""
        s = self._ascene()
        s.add_box(lo, hi, material)
        return {"triangles": int(len(s.triangles)), "labels": s.labels}

    @_guard
    def acoustics_place(self, kind: str, name: str, position: list[float], ahead: list[float] | None = None,
                        up: list[float] | None = None) -> dict:
        """Add or move a sound source (kind="source") or listener (kind="listener", a camera or mic)."""
        from ..core.commands import CommandError
        from .acoustics.geometry import Endpoint

        s = self._ascene()
        if kind not in ("source", "listener"):
            raise CommandError('kind must be "source" or "listener"')
        ep = Endpoint(name, tuple(position), tuple(ahead or (0, 1, 0)), tuple(up or (0, 0, 1)))
        other = s.listeners if kind == "source" else s.sources
        if any(e.name == name for e in other):
            raise CommandError(f"{name!r} is already a {'listener' if kind == 'source' else 'source'}")
        group = s.sources if kind == "source" else s.listeners
        group[:] = [e for e in group if e.name != name] + [ep]
        return {"sources": [e.to_dict() for e in s.sources], "listeners": [e.to_dict() for e in s.listeners]}

    @_guard
    def acoustics_remove(self, name: str) -> dict:
        """Remove a source or listener by name."""
        s = self._ascene()
        s.endpoint(name)
        s.sources[:] = [e for e in s.sources if e.name != name]
        s.listeners[:] = [e for e in s.listeners if e.name != name]
        return {"sources": [e.name for e in s.sources], "listeners": [e.name for e in s.listeners]}

    @_guard
    def acoustics_set_material(self, label: str, material: str) -> list[dict]:
        """Say what a surface label (a Blender material or object name) sounds like, e.g. "Floor_01" -> "carpet".
        Returns how every label now resolves."""
        from .acoustics import materials

        s = self._ascene()
        if label not in s.labels:
            raise KeyError(f"no label {label!r}; labels: {s.labels}")
        materials.get(material)
        s.overrides[label] = material
        return s.resolve()[1]

    @_guard
    def acoustics_materials(self) -> dict:
        """Every acoustic material (absorption, scattering, transmission per band) and the preset aliases."""
        from .acoustics import materials

        return materials.library()

    @_guard
    def acoustics_estimate(self, listener: str | None = None) -> dict:
        """Instant Sabine and Eyring reverb times per band for the room around a listener (no ray tracing)."""
        from .acoustics import estimate
        from .acoustics.pipeline import _jsonable

        r = estimate.room(self._ascene(), listener=listener)
        r.pop("area_by_label", None)
        return _jsonable(r)

    @_guard
    def acoustics_bake(self, out_dir: str, sources: list[str] | None = None, listeners: list[str] | None = None,
                       formats: list[str] | None = None, duration: float | None = None, rays: int = 16384,
                       bounces: int = 1024, order: int = 1, sample_rate: int = 48000) -> dict:
        """Ray-trace impulse responses with Steam Audio for every source x listener and write WAVs (mono, stereo,
        binaural, ambix) plus report.json with T20/T30/EDT/C50/C80 per IR. duration None = from the estimate."""
        from .acoustics.bake import BakeSettings
        from .acoustics.pipeline import bake_to_folder

        st = BakeSettings(sample_rate=sample_rate, duration=duration, order=order, rays=rays, bounces=bounces)
        return bake_to_folder(self._ascene(), out_dir, st, sources, listeners,
                              tuple(formats) if formats else ("mono", "stereo", "binaural", "ambix"))

    @_guard
    def acoustics_convolve(self, dry: str, ir: str, out: str, wet: float = 1.0, dry_mix: float = 0.0,
                           normalise: bool = False) -> dict:
        """Place a dry recording (dialogue, foley) in the set: convolve a WAV with a baked IR WAV."""
        from .acoustics.pipeline import place

        for p in (dry, ir):
            if not Path(p).is_file():
                raise FileNotFoundError(f"no such file: {p}")
        return place(dry, ir, out, wet, dry_mix, normalise)

    # -- foley ------------------------------------------------------------------------------------------------
    @_guard
    def foley_spot(self, events: str, fps: float = 24.0, min_impulse: float = 0.005, merge_window: float = 0.03,
                   tracks: str = "family") -> dict:
        """Read sim sound events (JSON or CSV from the events export) and return the foley cue sheet: one cue per
        audible hit or continuous contact, with timecode, track, prompt and level."""
        from .foley.spotting import SpotSettings, cue_sheet, load_events, spot

        cues = spot(load_events(events), SpotSettings(min_impulse=min_impulse, merge_window=merge_window,
                                                      tracks=tracks))
        return {"cues": cue_sheet(cues, fps), "count": len(cues), "tracks": sorted({c.track for c in cues})}

    @_guard
    def foley_render(self, events: str, out_dir: str, generator: str = "sa3", library: str | None = None,
                     lora: list[str] | None = None, length: float | None = None, fps: float = 24.0,
                     room_ir: str | None = None) -> dict:
        """Make the foley for a shot: spot the events, generate each sound (generator "sa3" = Stable Audio 3 Small
        SFX with optional LoRA files, or "library" = best match from a folder of recordings), place every sound
        on its exact sample, and write stems, a mix, cues.json and foley.otio (import into DaVinci Resolve). room_ir: a baked
        IR WAV from acoustics_bake to put the foley in the set."""
        from .foley.render import LibraryGenerator, StableAudioGenerator, render, write_outputs
        from .foley.spotting import SpotSettings, load_events, spot

        if generator == "library":
            if not library:
                raise FileNotFoundError("generator library needs library= a folder of .wav one-shots")
            gen = LibraryGenerator(library)
        elif generator == "sa3":
            gen = StableAudioGenerator(lora=lora)
        else:
            raise KeyError('generator must be "sa3" or "library"')
        cues = spot(load_events(events), SpotSettings())
        out = Path(out_dir)
        res = render(cues, gen, length, clip_dir=out / "clips", cache_dir=out / ".cache")
        if room_ir:
            from .acoustics.bake import convolve
            from .acoustics.pipeline import read_wav

            ir, sr = read_wav(room_ir)
            if sr != res.sample_rate:
                raise FileNotFoundError(f"room_ir is {sr} Hz; foley is {res.sample_rate} Hz")
            n = next(iter(res.stems.values())).shape[1] if res.stems else 0
            res.stems = {k: convolve(v, ir if ir.shape[0] == 2 else ir[:1])[:, :n] for k, v in res.stems.items()}
        return write_outputs(res, cues, out, fps, gen.name)

    @_guard
    def foley_build_dataset(self, sources: list[str], out_dir: str, max_len: float = 3.0) -> dict:
        """Slice and caption recordings into a Stable Audio 3 LoRA dataset. Every source folder needs a licence.json
        allowing commercial use and AI training; others are refused and listed."""
        from .foley.dataset import build

        return build(sources, out_dir, max_len=max_len)

    @_guard
    def foley_train_plan(self, data_dir: str, save_dir: str, steps: int = 2000, rank: int = 16) -> dict:
        """The LoRA training command for Stable Audio 3 Small SFX on a foley dataset, with time and cost estimates."""
        from .foley.train import LoraSettings, plan

        return plan(data_dir, save_dir, LoraSettings(steps=steps, rank=rank))

    # -- voice ------------------------------------------------------------------------------------------------
    @_guard
    def voice_fx(self, take: str, out: str, chain: Any = "large_creature") -> dict:
        """Run a WAV through a voice effects chain: a preset (neutral, large_creature, small_creature, growl, hollow,
        radio), a dict, or a JSON file. Pitch and formants are shifted separately (WORLD when pyworld is installed, else
        Rubber Band plus a cepstral envelope warp), then pedalboard effects."""
        from .acoustics.pipeline import read_wav, write_wav
        from .voice import fx

        if not Path(take).is_file():
            raise FileNotFoundError(f"no such file: {take}")
        x, sr = read_wav(take)
        y = fx.apply(x, sr, chain)
        write_wav(Path(out), y, sr)
        return {"out": out, "seconds": y.shape[1] / sr, "presets": sorted(fx.PRESETS)}

    @_guard
    def voice_clean(self, take: str, out: str, highpass: float = 70.0, denoise_db: float = 12.0, deess: float = 0.4,
                    room_tone: str | None = None) -> dict:
        """Clean a home-recorded dialogue take: high-pass for rumble (0 = off), steady noise lowered by up to
        ``denoise_db`` (measured from the take's quiet parts or a ``room_tone`` recording), and harsh esses tamed
        (``deess`` 0 to 1). Timing never changes. Returns the noise floor and signal-to-noise before and after."""
        from .acoustics.pipeline import read_wav, write_wav
        from .voice import cleanup

        if not Path(take).is_file():
            raise FileNotFoundError(f"no such file: {take}")
        x, sr = read_wav(take)
        y = cleanup.clean(x, sr, {"highpass": highpass, "denoise_db": denoise_db, "deess": deess,
                                  "room_tone": room_tone})
        write_wav(Path(out), y.astype("float32"), sr)
        return {"out": out, "before": cleanup.measure(x, sr), "after": cleanup.measure(y, sr)}

    @_guard
    def voice_profiles(self, folder: str) -> list[dict]:
        """Check every voice profile (*.json) in a folder and list them (name, kind, reference, fx)."""
        from .voice.lines import VoiceProfile

        out = []
        for p in sorted(Path(folder).glob("*.json")):
            v = VoiceProfile.load(p)
            out.append({"file": p.name, "name": v.name, "kind": v.kind, "reference": v.reference,
                        "fx": v.fx if isinstance(v.fx, str | type(None)) else "custom"})
        return out

    @_guard
    def voice_lines(self, lines: str, voices: str, out_dir: str, fps: float = 24.0) -> dict:
        """Process a line sheet: actors' takes levelled, creature takes converted to their reference voice (Humaneness)
        plus effects, background lines spoken by Qwen3-TTS; writes per-character stems, a mix and dialogue.otio."""
        from .voice.lines import run

        return run(lines, voices, out_dir, fps)

    @_guard
    def voice_design_reference(self, text: str, instruct: str, out: str, language: str = "English") -> dict:
        """Make a voice from a description with Qwen3-TTS VoiceDesign and save it as a reference clip (what a
        creature's takes are converted to, or a background character's voice to clone)."""
        from .acoustics.pipeline import write_wav
        from .voice import tts

        x, sr = tts.design(text, instruct, language)
        write_wav(Path(out), x[None, :], sr)
        return {"out": out, "seconds": len(x) / sr, "sample_rate": sr}

    @_guard
    def voice_a2f_importer(self) -> dict:
        """Where the Blender Audio2Face importer is and the ARKit shape-key names it animates."""
        from .voice.blender import a2f_import

        return {"script": str(Path(a2f_import.__file__).resolve()), "names": list(a2f_import.ARKIT)}

    # -- film sound assembly ------------------------------------------------------------------------------------------
    @_guard
    def assembly_new(self, folder: str, generator: str = "sa3", library: str | None = None, fps: float = 24.0,
                     overwrite: bool = False) -> dict:
        """Start a shot's assembly from what is in its folder: sim events (foley), sound engine reports (stems), a
        line sheet + voices/ (dialogue), timelines, music, and a baked room IR. Writes <folder>/<name>.json and
        lists what it found; then assembly_render."""
        from .assembly.autospot import new

        return new(folder, generator=generator, library=library, fps=fps, overwrite=overwrite)

    @_guard
    def assembly_elements(self, assembly: str) -> dict:
        """Gather an assembly's elements (dialogue lines, foley cues, sim sounds, music cues) with their bus, start,
        gain and what a change can match; renders lines/events inputs that are out of date."""
        from .assembly.changes import apply_edit
        from .assembly.project import Assembly, gather

        a = Assembly.load(assembly)
        els = gather(a)
        for ed in a.edits:
            apply_edit(a, els, ed)
        return {"count": len(els), "edits": len(a.edits), "elements": [
            {k: v for k, v in e.as_dict().items() if k in ("id", "name", "bus", "start", "gain_db", "mute", "track")}
            for e in els]}

    @_guard
    def assembly_render(self, assembly: str, out_dir: str | None = None) -> dict:
        """Mix the assembly: room reverb, music ducked under dialogue, dialogue at its loudness target, a true-peak
        limit. Writes D/M/E stems, the mix, report.json and <name>.otio for DaVinci Resolve (File > Import >
        Timeline)."""
        from .assembly.mix import render, write
        from .assembly.project import Assembly

        a = Assembly.load(assembly)
        out = Path(out_dir) if out_dir else a.path.parent / f"{a.path.stem}_mix"
        res = write(render(a), a, out)
        res["out_dir"] = str(out)
        return res

    @_guard
    def assembly_change(self, assembly: str, change: str, render: bool = True, out_dir: str | None = None) -> dict:
        """A mix change in plain language ("make the crash louder", "duck the music more", "less reverb on the
        dialogue", "mute the footsteps at 41 s"). Saved as an edit in the assembly file, then re-rendered."""
        from .assembly.changes import apply_edit, parse
        from .assembly.project import Assembly, gather

        a = Assembly.load(assembly)
        els = gather(a)
        for ed in a.edits:
            apply_edit(a, els, ed)
        ed = parse(change, els)
        done = apply_edit(a, els, ed)
        a = Assembly.load(assembly)
        a.edits.append(ed)
        a.save()
        out = {"edit": ed, "applied": done}
        if render:
            out["render"] = self.assembly_render(assembly, out_dir)
        return out

    @_guard
    def assembly_edit(self, assembly: str, target: dict, set: dict | None = None, add: dict | None = None,
                      render: bool = False, out_dir: str | None = None) -> dict:
        """A structured mix edit. target: {"ids": [...]} | {"bus": "D"|"M"|"E"} | {"match": ["crash"]} |
        {"near": seconds} (combinable) | {"all": true} | {"mix": "duck.depth_db"|"dialogue_lufs"|"integrated_lufs"|
        "true_peak_db"}. set/add: {"gain_db": 3}, {"mute": true}, {"wet": 0.1}, {"fade_in": 2}; for mix targets
        {"value": x}."""
        from .assembly.changes import apply_edit
        from .assembly.project import Assembly, gather

        if not (set or add):
            raise ValueError("give set or add")
        ed = {"text": "", "target": dict(target)}
        if set:
            ed["set"] = dict(set)
        if add:
            ed["add"] = dict(add)
        a = Assembly.load(assembly)
        els = gather(a)
        for prev in a.edits:
            apply_edit(a, els, prev)
        done = apply_edit(a, els, ed)
        a = Assembly.load(assembly)
        a.edits.append(ed)
        a.save()
        out = {"edit": ed, "applied": done}
        if render:
            out["render"] = self.assembly_render(assembly, out_dir)
        return out

    @_guard
    def assembly_undo(self, assembly: str, count: int = 1) -> dict:
        """Drop the last ``count`` mix edits from the assembly file (re-render to hear it)."""
        from .assembly.project import Assembly

        a = Assembly.load(assembly)
        if count < 1:
            raise ValueError("count must be at least 1")
        dropped = a.edits[-count:]
        a.edits = a.edits[:-count]
        a.save()
        return {"dropped": dropped, "left": len(a.edits)}


ACOUSTICS_COMMANDS = (
    "acoustics_status", "acoustics_fetch_steam_audio", "acoustics_load", "acoustics_export_blend", "acoustics_box",
    "acoustics_add_box", "acoustics_place", "acoustics_remove", "acoustics_set_material", "acoustics_materials",
    "acoustics_estimate", "acoustics_bake", "acoustics_convolve",
)  # fmt: skip
FOLEY_COMMANDS = ("foley_spot", "foley_render", "foley_build_dataset", "foley_train_plan")
VOICE_COMMANDS = ("voice_fx", "voice_clean", "voice_profiles", "voice_lines", "voice_design_reference", "voice_a2f_importer")
ASSEMBLY_COMMANDS = ("assembly_new", "assembly_elements", "assembly_render", "assembly_change", "assembly_edit", "assembly_undo")
