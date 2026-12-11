# SPDX-License-Identifier: GPL-3.0-or-later
"""The assembly as an OpenTimelineIO timeline for DaVinci Resolve (free): File > Import > Timeline.

Three enabled tracks carry the mixed dialogue, music and effects stems (D/M/E, all from 0), so the import plays the
first mix as is. Below them, disabled tracks hold every element on its own (dry, at its mix gain in the clip
metadata) for hand changes, and every element is a marker. Any DAW, Ardour included, can simply take the three
stems: they start at 0 and sum to the mix.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from .project import BUS_NAMES, BUSES


def write_assembly_otio(path: Path, res, a, stem_files: dict[str, str]) -> Path:
    import opentimelineio as otio

    fps = a.fps
    tl = otio.schema.Timeline(name=a.name)
    tl.global_start_time = otio.opentime.RationalTime(0, fps)
    frames = int(math.ceil(res.mix.shape[1] / res.sample_rate * fps))

    def rng(start, dur):
        return otio.opentime.TimeRange(otio.opentime.RationalTime(start, fps), otio.opentime.RationalTime(dur, fps))

    for b in BUSES:
        tr = otio.schema.Track(name=f"{BUS_NAMES[b]} stem", kind=otio.schema.TrackKind.Audio)
        f = stem_files[BUS_NAMES[b]]
        tr.append(otio.schema.Clip(name=Path(f).name, media_reference=otio.schema.ExternalReference(
            target_url=f, available_range=rng(0, frames)), source_range=rng(0, frames)))
        tl.tracks.append(tr)
    for b in BUSES:
        lanes: list[list] = []
        for e in sorted((e for e in res.elements if e.bus == b), key=lambda e: e.start):
            f0 = int(math.floor(e.start * fps + 1e-9))
            dur = max(1, int(math.ceil(_seconds(e) * fps)))
            lane = next((ln for ln in lanes if ln[1] <= f0), None)
            if lane is None:
                tr = otio.schema.Track(name=f"{BUS_NAMES[b]} elements" + (f" {len(lanes) + 1}" if lanes else ""),
                                       kind=otio.schema.TrackKind.Audio)
                tr.enabled = False
                lane = [tr, 0]
                lanes.append(lane)
            if f0 > lane[1]:
                lane[0].append(otio.schema.Gap(source_range=rng(0, f0 - lane[1])))
            try:
                url = Path(os.path.relpath(e.file, path.parent)).as_posix()
            except ValueError:  # another drive on Windows
                url = Path(e.file).as_posix()
            c = otio.schema.Clip(name=e.name, media_reference=otio.schema.ExternalReference(
                target_url=url, available_range=rng(0, dur)), source_range=rng(0, dur))
            c.metadata["orrunfx"] = {"id": e.id, "start": e.start, "gain_db": e.gain_db, "mute": e.mute,
                                     "frame_offset_seconds": e.start - f0 / fps}
            lane[0].append(c)
            lane[1] = f0 + dur
        for tr, _ in lanes:
            tl.tracks.append(tr)
    for e in res.elements:
        tl.tracks.markers.append(otio.schema.Marker(name=f"{BUS_NAMES[e.bus][0].upper()} {e.name}"[:60],
                                                    marked_range=rng(e.start * fps, 0)))
    otio.adapters.write_to_file(tl, str(path))
    return path


def _seconds(e) -> float:
    from scipy.io import wavfile

    try:
        sr, x = wavfile.read(e.file, mmap=True)
        return len(x) / sr
    except (OSError, ValueError):
        return 1.0
