# SPDX-License-Identifier: GPL-3.0-or-later
"""``orrunfx-audio``: film audio tools from the command line.

    orrunfx-audio fetch-steam-audio
    orrunfx-audio export-blend set.blend set.npz [--frame 101]
    orrunfx-audio estimate set.npz [--listener Camera]
    orrunfx-audio bake set.npz out/ [--sources actor] [--listeners Camera] [--formats mono,stereo] [--rays 16384]
    orrunfx-audio place dry_line.wav out/actor__Camera.stereo.wav placed.wav [--normalise]
    orrunfx-audio materials
    orrunfx-audio foley-spot events.json [--fps 24]
    orrunfx-audio foley-render events.json out/ [--generator sa3|library] [--library dir] [--lora foley.safetensors]
    orrunfx-audio foley-dataset ours/ licensed/ --out ds/
    orrunfx-audio foley-train-plan ds/ lora_out/ [--steps 2000]
    orrunfx-audio voice-fx take.wav out.wav [--chain large_creature|chain.json]
    orrunfx-audio voice-clean take.wav clean.wav [--denoise-db 12] [--deess 0.4] [--highpass 70] [--room-tone rt.wav]
    orrunfx-audio voice-profiles voices/
    orrunfx-audio voice-lines lines.csv voices/ out/ [--fps 24]
    orrunfx-audio voice-design "a line of text" "a description of the voice" ref.wav
    orrunfx-audio voice-a2f
    orrunfx-audio assembly-new sh010/ [--library foley_lib/]
    orrunfx-audio assembly-render sc12.json [--out sc12_mix/]
    orrunfx-audio assembly-change sc12.json "make the crash louder"
    orrunfx-audio assembly-elements sc12.json
    orrunfx-audio assembly-undo sc12.json [--count 1]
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
    fs = sub.add_parser("foley-spot", help="cue sheet from sim sound events")
    fs.add_argument("events")
    fs.add_argument("--fps", type=float, default=24.0)
    fr = sub.add_parser("foley-render", help="generate, place and write foley stems + a Resolve timeline")
    fr.add_argument("events")
    fr.add_argument("out_dir")
    fr.add_argument("--generator", default="sa3", choices=["sa3", "library"])
    fr.add_argument("--library")
    fr.add_argument("--lora", action="append")
    fr.add_argument("--length", type=float)
    fr.add_argument("--fps", type=float, default=24.0)
    fr.add_argument("--room-ir")
    fd = sub.add_parser("foley-dataset", help="build a LoRA dataset from licensed recordings")
    fd.add_argument("sources", nargs="+")
    fd.add_argument("--out", required=True)
    fd.add_argument("--max-len", type=float, default=3.0)
    ft = sub.add_parser("foley-train-plan", help="the LoRA training command and estimate")
    ft.add_argument("data_dir")
    ft.add_argument("save_dir")
    ft.add_argument("--steps", type=int, default=2000)
    ft.add_argument("--rank", type=int, default=16)
    vf = sub.add_parser("voice-fx", help="run a take through a creature voice chain")
    vf.add_argument("take")
    vf.add_argument("out")
    vf.add_argument("--chain", default="large_creature")
    vc = sub.add_parser("voice-clean", help="clean a home-recorded take: rumble, steady noise, harsh esses")
    vc.add_argument("take")
    vc.add_argument("out")
    vc.add_argument("--highpass", type=float, default=70.0)
    vc.add_argument("--denoise-db", type=float, default=12.0)
    vc.add_argument("--deess", type=float, default=0.4)
    vc.add_argument("--room-tone")
    vp = sub.add_parser("voice-profiles", help="check and list voice profiles")
    vp.add_argument("folder")
    vl = sub.add_parser("voice-lines", help="process a dialogue line sheet into stems and a Resolve timeline")
    vl.add_argument("lines")
    vl.add_argument("voices")
    vl.add_argument("out_dir")
    vl.add_argument("--fps", type=float, default=24.0)
    vd = sub.add_parser("voice-design", help="make a reference voice from a description (Qwen3-TTS)")
    vd.add_argument("text")
    vd.add_argument("instruct")
    vd.add_argument("out")
    vd.add_argument("--language", default="English")
    sub.add_parser("voice-a2f", help="where the Blender Audio2Face importer is")
    an = sub.add_parser("assembly-new", help="start a shot's assembly from what is in its folder")
    an.add_argument("folder")
    an.add_argument("--generator", default="sa3", choices=["sa3", "library"])
    an.add_argument("--library")
    an.add_argument("--fps", type=float, default=24.0)
    an.add_argument("--overwrite", action="store_true")
    ar = sub.add_parser("assembly-render", help="first mix: D/M/E stems, mix and a Resolve timeline")
    ar.add_argument("assembly")
    ar.add_argument("--out")
    ac = sub.add_parser("assembly-change", help="a mix change in plain language, then re-render")
    ac.add_argument("assembly")
    ac.add_argument("change")
    ac.add_argument("--no-render", action="store_true")
    ac.add_argument("--out")
    ae = sub.add_parser("assembly-elements", help="list what the assembly gathers")
    ae.add_argument("assembly")
    au = sub.add_parser("assembly-undo", help="drop the last mix change(s)")
    au.add_argument("assembly")
    au.add_argument("--count", type=int, default=1)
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
    if a.cmd.startswith(("foley", "voice", "assembly")):
        from ..core.commands import CommandError, Engine

        e = Engine()
        try:
            if a.cmd == "foley-spot":
                return e.foley_spot(a.events, fps=a.fps)
            if a.cmd == "foley-render":
                return e.foley_render(a.events, a.out_dir, a.generator, a.library, a.lora, a.length, a.fps, a.room_ir)
            if a.cmd == "foley-dataset":
                return e.foley_build_dataset(a.sources, a.out, a.max_len)
            if a.cmd == "voice-fx":
                return e.voice_fx(a.take, a.out, a.chain)
            if a.cmd == "voice-clean":
                return e.voice_clean(a.take, a.out, a.highpass, a.denoise_db, a.deess, a.room_tone)
            if a.cmd == "voice-profiles":
                return e.voice_profiles(a.folder)
            if a.cmd == "voice-lines":
                return e.voice_lines(a.lines, a.voices, a.out_dir, a.fps)
            if a.cmd == "voice-design":
                return e.voice_design_reference(a.text, a.instruct, a.out, a.language)
            if a.cmd == "voice-a2f":
                return e.voice_a2f_importer()
            if a.cmd == "assembly-new":
                return e.assembly_new(a.folder, a.generator, a.library, a.fps, a.overwrite)
            if a.cmd == "assembly-render":
                return e.assembly_render(a.assembly, a.out)
            if a.cmd == "assembly-change":
                return e.assembly_change(a.assembly, a.change, not a.no_render, a.out)
            if a.cmd == "assembly-elements":
                return e.assembly_elements(a.assembly)
            if a.cmd == "assembly-undo":
                return e.assembly_undo(a.assembly, a.count)
            return e.foley_train_plan(a.data_dir, a.save_dir, a.steps, a.rank)
        except CommandError as err:
            raise ValueError(str(err)) from None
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
