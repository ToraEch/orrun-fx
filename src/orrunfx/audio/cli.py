# SPDX-License-Identifier: GPL-3.0-or-later
"""``orrunfx-audio``: film audio tools from the command line.

    orrunfx-audio fetch-steam-audio
    orrunfx-audio export-blend set.blend set.npz [--frame 101]
    orrunfx-audio estimate set.npz [--listener Camera]
    orrunfx-audio bake set.npz out/ [--sources actor] [--listeners Camera] [--formats mono,stereo] [--rays 16384]
    orrunfx-audio place dry_line.wav out/actor__Camera.stereo.wav placed.wav [--normalise]
    orrunfx-audio materials
"""

from __future__ import annotations

import argparse
import json
import sys


def _csv(s: str | None):
    return [x for x in s.split(",") if x] if s else None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="orrunfx-audio", description="Orrun FX film audio tools")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-steam-audio", help="download Steam Audio (needed for bake)")
    e = sub.add_parser("export-blend", help="export a .blend's acoustic scene with Blender")
    e.add_argument("blend")
    e.add_argument("out")
    e.add_argument("--frame", type=int)
    s = sub.add_parser("estimate", help="instant Sabine / Eyring reverb times")
    s.add_argument("scene")
    s.add_argument("--listener")
    b = sub.add_parser("bake", help="ray-trace impulse responses with Steam Audio")
    b.add_argument("scene")
    b.add_argument("out_dir")
    b.add_argument("--sources")
    b.add_argument("--listeners")
    b.add_argument("--formats", default="mono,stereo,binaural,ambix")
    b.add_argument("--duration", type=float)
    b.add_argument("--rays", type=int, default=16384)
    b.add_argument("--bounces", type=int, default=1024)
    b.add_argument("--order", type=int, default=1)
    b.add_argument("--sample-rate", type=int, default=48000)
    b.add_argument("--material", action="append", default=[], metavar="LABEL=MATERIAL",
                   help="override what a label sounds like (repeatable)")
    pl = sub.add_parser("place", help="convolve a dry WAV with a baked IR")
    pl.add_argument("dry")
    pl.add_argument("ir")
    pl.add_argument("out")
    pl.add_argument("--wet", type=float, default=1.0)
    pl.add_argument("--dry-mix", type=float, default=0.0)
    pl.add_argument("--normalise", action="store_true")
    sub.add_parser("materials", help="list acoustic materials")
    a = p.parse_args(argv)

    from .acoustics.geometry import SceneError
    from .acoustics.steam import SteamAudioError

    try:
        out = _run(a)
    except (SceneError, SteamAudioError, KeyError, FileNotFoundError, ValueError) as err:
        print(f"orrunfx-audio: {err}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2))
    return 0


def _run(a):
    from .acoustics import estimate, materials, pipeline, steam
    from .acoustics.bake import BakeSettings
    from .acoustics.geometry import AcousticScene

    if a.cmd == "fetch-steam-audio":
        return {"library": str(steam.fetch())}
    if a.cmd == "export-blend":
        return pipeline.export_blend(a.blend, a.out, a.frame)
    if a.cmd == "materials":
        return materials.library()
    if a.cmd == "place":
        return pipeline.place(a.dry, a.ir, a.out, a.wet, a.dry_mix, a.normalise)
    scene = AcousticScene.load(a.scene)
    if a.cmd == "estimate":
        r = estimate.room(scene, listener=a.listener)
        r.pop("area_by_label", None)
        return pipeline._jsonable(r)
    for kv in a.material:
        label, _, mat = kv.partition("=")
        materials.get(mat)
        scene.overrides[label] = mat
    st = BakeSettings(sample_rate=a.sample_rate, duration=a.duration, order=a.order, rays=a.rays, bounces=a.bounces)
    return pipeline.bake_to_folder(scene, a.out_dir, st, _csv(a.sources), _csv(a.listeners), _csv(a.formats))


if __name__ == "__main__":
    raise SystemExit(main())
