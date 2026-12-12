# SPDX-License-Identifier: GPL-3.0-or-later
"""Hand foley to the editor as an OpenTimelineIO timeline (.otio), which DaVinci Resolve (free edition) imports
with File > Import > Timeline, as do most other editors.

Editors place clips on whole frames, but a hit must land on its sample. So every cue gets its own WAV that starts
on the frame at or before the hit, with silence up to the hit: snapped to the frame, the sound is still exactly
on time. Each cue is its own clip (so it can be nudged, swapped or re-levelled), each track is one group of
sounds, the full-length stems come along on disabled tracks for reference, and every cue is a marker.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def _otio():
    try:
        import opentimelineio as otio
    except ImportError as e:  # pragma: no cover - a core dependency
        raise RuntimeError("pip install opentimelineio") from e
    return otio


def media_url(path: str | Path) -> str:
    """An absolute file:// URL. DaVinci Resolve and other editors resolve relative media paths differently (or not
    at all), so timelines always point at the files absolutely; move the folder and Resolve's relink finds them."""
    return Path(path).resolve().as_uri()


def url_to_path(url: str, base: str | Path) -> Path:
    """The file a clip's target_url names: a file:// URL, an absolute path, or a path relative to ``base``."""
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    if url.startswith("file:"):
        u = urlparse(url)
        # url2pathname decodes %xx itself. Decoding first breaks names with '#' or '?' (Python 3.14's url2pathname
        # cuts a decoded '#' off as a fragment) and decodes a literal '%41' in a name twice.
        p = url2pathname(u.path)
        if u.netloc and u.netloc != "localhost":  # file://server/share/...
            p = f"//{u.netloc}{p}"
        return Path(p)
    q = Path(url)
    return q if q.is_absolute() else Path(base) / q


def frame_align(x: np.ndarray, sample_rate: int, start: float, fps: float) -> tuple[np.ndarray, int, int]:
    """Pad a clip so it starts on the frame at or before ``start`` and lasts whole frames.
    Returns (padded clip, first frame, length in frames)."""
    f0 = int(math.floor(start * fps + 1e-9))
    pre = int(round(start * sample_rate)) - int(round(f0 / fps * sample_rate))
    x = np.concatenate([np.zeros((x.shape[0], max(0, pre))), x], axis=1)
    frames = max(1, int(math.ceil(x.shape[1] / sample_rate * fps - 1e-9)))
    n = int(round(frames / fps * sample_rate))
    if x.shape[1] < n:
        x = np.concatenate([x, np.zeros((x.shape[0], n - x.shape[1]))], axis=1)
    return x[:, :n], f0, frames


def write_otio(path: str | Path, placed: list[dict], sample_rate: int, fps: float,
               stems: dict[str, str] | None = None, stem_seconds: float = 0.0, name: str = "foley") -> Path:
    """``placed``: the renderer's per-cue records, each with the ``file`` of its clip at gain."""
    from ..acoustics.pipeline import read_wav, write_wav

    otio = _otio()
    path = Path(path)
    cdir = path.parent / "otio_clips"
    cdir.mkdir(parents=True, exist_ok=True)
    tl = otio.schema.Timeline(name=name)
    tl.global_start_time = otio.opentime.RationalTime(0, fps)
    by_track: dict[str, list[dict]] = {}
    for p in sorted(placed, key=lambda p: p["start"]):
        by_track.setdefault(p["track"], []).append(p)
    for track, items in by_track.items():
        lanes: list[list] = []  # [otio track, next free frame]; overlapping cues spill onto extra lanes
        for p in items:
            if "file" not in p:
                raise ValueError("render with clip_dir to write a timeline")
            clip, sr = read_wav(p["file"])
            if sr != sample_rate:
                raise ValueError(f"{p['file']} is {sr} Hz, expected {sample_rate}")
            x, f0, frames = frame_align(clip, sample_rate, p["start"], fps)
            wav = cdir / f"{p['id']}.wav"
            write_wav(wav, x.astype(np.float32), sample_rate)
            lane = next((ln for ln in lanes if ln[1] <= f0), None)
            if lane is None:
                label = f"{name} {track}" + (f" {len(lanes) + 1}" if lanes else "")
                lane = [otio.schema.Track(name=label, kind=otio.schema.TrackKind.Audio), 0]
                lanes.append(lane)
            if f0 > lane[1]:
                lane[0].append(otio.schema.Gap(source_range=otio.opentime.TimeRange(
                    otio.opentime.RationalTime(0, fps), otio.opentime.RationalTime(f0 - lane[1], fps))))
            lane[0].append(_clip(otio, p, wav, f0, frames, fps, path))
            lane[1] = f0 + frames
        for tr, _ in lanes:
            tl.tracks.append(tr)
    for track, f in (stems or {}).items():
        tr = otio.schema.Track(name=f"stem {track}", kind=otio.schema.TrackKind.Audio)
        tr.enabled = False
        tr.append(otio.schema.Clip(name=f, media_reference=otio.schema.ExternalReference(target_url=media_url(path.parent / f)), source_range=
                  otio.opentime.TimeRange(otio.opentime.RationalTime(0, fps),
                                          otio.opentime.RationalTime(int(math.ceil(stem_seconds * fps)), fps))))
        tl.tracks.append(tr)
    for p in placed:
        tl.tracks.markers.append(otio.schema.Marker(
            name=f"{p['id']} {p['prompt'][:48]}", marked_range=otio.opentime.TimeRange(
                otio.opentime.RationalTime(p["start"] * fps, fps), otio.opentime.RationalTime(0, fps))))
    otio.adapters.write_to_file(tl, str(path))
    return path


def _clip(otio, p, wav: Path, f0: int, frames: int, fps: float, otio_path: Path):
    rel = media_url(wav)
    rng = otio.opentime.TimeRange(otio.opentime.RationalTime(0, fps), otio.opentime.RationalTime(frames, fps))
    ref = otio.schema.ExternalReference(target_url=rel, available_range=rng)
    c = otio.schema.Clip(name=p["id"], media_reference=ref, source_range=rng)
    c.metadata["orrunfx"] = {"start": p["start"], "start_sample": p["start_sample"], "first_frame": f0,
                             "gain_db": p["gain_db"], "prompt": p["prompt"]}
    return c


def read_otio(path: str | Path) -> dict:
    """Clip positions (seconds, frame-snapped start + the sound's offset inside) per track, for checks."""
    otio = _otio()
    tl = otio.adapters.read_from_file(str(path))
    out = {"tracks": {}, "markers": [m.marked_range.start_time.to_seconds() for m in tl.tracks.markers]}
    for tr in tl.tracks:
        rows = []
        for c in tr.find_clips():
            rng = tr.range_of_child(c)
            rows.append({"name": c.name, "position": rng.start_time.to_seconds(),
                         "url": c.media_reference.target_url,
                         "path": str(url_to_path(c.media_reference.target_url, Path(path).parent)), "meta": dict(c.metadata.get("orrunfx", {}))})
        out["tracks"][tr.name] = {"enabled": tr.enabled, "clips": rows}
    return out

