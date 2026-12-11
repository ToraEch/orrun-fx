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

        try:
            _check_args(fn, a, kw)
        except ValueError as e:
            raise CommandError(str(e)) from None
        try:
            return fn(self, *a, **kw)
        except (SceneError, SteamAudioError, KeyError, FileNotFoundError) as e:
            raise CommandError(str(e).strip("'\"")) from None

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


ACOUSTICS_COMMANDS = (
    "acoustics_status", "acoustics_fetch_steam_audio", "acoustics_load", "acoustics_export_blend", "acoustics_box",
    "acoustics_add_box", "acoustics_place", "acoustics_remove", "acoustics_set_material", "acoustics_materials",
    "acoustics_estimate", "acoustics_bake", "acoustics_convolve",
)  # fmt: skip
