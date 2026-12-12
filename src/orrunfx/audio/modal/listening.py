"""Blind A/B/C listening pack for the ear-tuning phase (phase 5).

Some numbers in the sound engine are guesses that no paper or recording settles: how much of the
work of crumpling ends up as sound, how wide the spread of snap energies is, how many bubbles
folding water traps. For each guess this renders the same scene with a low, the current and a high
value, names the clips A, B and C in a shuffled order, and keeps the answer in ``key.json``. You
listen, say which letter sounds most real, and ``apply`` turns the picks into the new numbers.

All clips of one guess share one gain, so a louder clip really is louder; different guesses are
levelled separately.

    python -m orrunfx.audio.modal.listening pack OUT [--quick]
    python -m orrunfx.audio.modal.listening answer OUT crumple_loudness=B snap_range=A ...
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .. import wav
from . import crumple, shell
from .model import SAMPLE_RATE
from .room import add_room

LETTERS = "ABCDE"


@dataclass
class Guess:
    name: str
    setting: str  # where the number lives, as module.Class.field
    values: tuple  # the middle one is the current default
    listen_for: str
    render: Callable[[object, bool, str], np.ndarray]  # (value, quick, device) -> pressure (Pa)


# -- scenes ---------------------------------------------------------------------------------------


def _foil(cfg: crumple.CrumpleSettings, quick: bool, device: str) -> np.ndarray:
    from .materials import acoustic
    from .metal import MAX_VERTICES, TARGET_HZ

    foil = shell.panel(0.4, 0.3, 12 if quick else 28)
    frames = crumple.crush_frames(foil, 2.0, 24, folds=16, angle=0.9, seed=2)
    mat = acoustic("aluminium")
    t = 0.00002
    events = crumple.crumple_events(frames, foil.faces, 24, mat, t, cfg)
    mesh = shell.ShellMesh(frames[0], foil.faces)
    while not quick and shell.mesh_limit_hz(mesh, mat, t) < TARGET_HZ and 4 * len(mesh.vertices) <= MAX_VERTICES:
        mesh = shell.refine(mesh)
    model = shell.compute_cached(mesh, mat, t, 32 if quick else 96, 0.45 * SAMPLE_RATE, spread=True)
    n = int(round(((len(frames) - 1) / 24 + 0.5) * SAMPLE_RATE))
    return crumple.render_crumple(model, events, n, SAMPLE_RATE, 1.0, cfg, device)


def _crumple(field: str):
    return lambda v, quick, device: _foil(replace(crumple.CrumpleSettings(), **{field: v}), quick, device)


def _loose_sheet(two_sided: bool, quick: bool, device: str) -> np.ndarray:
    from .metal import Panel, Strike, strike_hit
    from .synth import ring

    panel = Panel(0.6, 0.4, 0.0008, "aluminium", edges="free", max_modes=32 if quick else 96, cells=20 if quick else 0)
    model = replace(panel.model(), two_sided=bool(two_sided))
    hits = [strike_hit(model, panel, Strike(0.0, (0.12, 0.05), 2.0, 0.05)), strike_hit(model, panel, Strike(0.8, (-0.2, -0.1), 3.0, 0.05))]
    return ring(model, hits, int(2.5 * SAMPLE_RATE), SAMPLE_RATE, 1.0, device)


def folding_pool(frames: int = 36, fold: tuple[int, int] = (8, 20), spacing: float = 0.02, seed: int = 0):
    """A 0.4 x 0.4 x 0.2 m pool whose top folds over itself during ``fold`` frames (24 fps)."""
    from .bridge import BakedScene, LiquidBake

    g = np.mgrid[0:20, 0:20, 0:10].reshape(3, -1).T * spacing + spacing / 2
    rng = np.random.default_rng(seed)
    xs, vs = [], []
    for k in range(frames):
        x, v = g.copy(), np.zeros_like(g)
        if fold[0] <= k < fold[1]:
            top = x[:, 2] > 0.12
            v[top, 0] = np.where(x[top, 0] < 0.2, 4.0, -4.0)
            v[top, 2] = -3.0
            x[top] += rng.normal(0, 0.004, (top.sum(), 3))
        xs.append(x)
        vs.append(v)
    q = LiquidBake("water", [len(x) for x in xs], np.concatenate(xs), np.concatenate(vs))
    return BakedScene([], 24.0, liquid=q)


def _bubbles(rate: float = 4000.0, chirp: float = 0.1):
    def render(_v, quick: bool, device: str) -> np.ndarray:
        from .bridge import liquid_sound
        from .bubbles import EntrainmentSettings, render_bubbles

        scene = folding_pool()
        water, _ = liquid_sound(scene, 0, device, settings=EntrainmentSettings(rate=rate))
        return render_bubbles(water, int(2.0 * SAMPLE_RATE), SAMPLE_RATE, 1.0, chirp=chirp, device=device)

    return render


GUESSES = [
    Guess("crumple_loudness", "crumple.CrumpleSettings.acoustic_fraction", (0.003, 0.01, 0.03),
          "How loud the foil is next to its crackle: real foil in the hand is a lively crackle, not a hiss.",
          _crumple("acoustic_fraction")),
    Guess("snap_range", "crumple.CrumpleSettings.energy_range", (10.0, 100.0, 1000.0),
          "Spread between the faint ticks and the big pops: too narrow sounds even like rain, too wide is a few pops in silence.",
          _crumple("energy_range")),
    Guess("snap_bursts", "crumple.CrumpleSettings.burst_size", (4.0, 20.0, 60.0),
          "Snaps grouped into bursts: small groups run together like static, big groups are pops with gaps.",
          _crumple("burst_size")),
    Guess("snap_exponent", "crumple.CrumpleSettings.exponent", (1.1, 1.3, 1.6),
          "How many small ticks for each loud pop: higher means mostly fine crackle.",
          _crumple("exponent")),
    Guess("loose_sheet_two_sided", "model.ModalModel.two_sided (shell.compute: free sheets)", (False, True),
          "A loose thin sheet struck twice: real loose sheet sounds thin and bright, with little low boom.",
          _loose_sheet),
    Guess("bubble_rate", "bubbles.EntrainmentSettings.rate", (1000.0, 4000.0, 16000.0),
          "Water folding over: a few clear blips, or a dense fizzy rush? Pick the one that sounds like a real slosh.",
          lambda v, quick, device: _bubbles(rate=v)(v, quick, device)),
    Guess("bubble_chirp", "bubbles.render_bubbles chirp", (0.0, 0.1, 0.3),
          "The pitch of each bubble 'bloop' rising as it dies away: none, slight, or a clear upward chirp.",
          lambda v, quick, device: _bubbles(chirp=v)(v, quick, device)),
]  # fmt: skip

# Guesses that are an absolute level: the A/B/C test cannot settle them, so they are listed for a
# side-by-side with a real sound at a known distance.
LEVEL_GUESSES = {
    "hull_strike_level": "metal gate: a 4 mm steel hull panel hit by a 0.5 kg hammer at 4 m/s peaks at 48 Pa (128 dB) at 1 m",
    "rolling_ball_level": "Blender gate: a ball rolling down a ramp peaks at 4e-6 Pa at 1 m (nearly silent)",
    "water_to_air": "bubbles.render_bubbles water_to_air 0.03: share of underwater bubble pressure heard above the surface",
}  # fmt: skip


def pack(out: str | Path, quick: bool = False, device: str = "cpu", room: str | None = "room", seed: int = 5,
         only: list[str] | None = None) -> dict:  # fmt: skip
    """Render every guess's clips into ``out/<guess>/A.wav ...``; returns the key (also in ``out/key.json``)."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    key: dict = {}
    lines = ["# Ear-tuning listening pack", "",
             "For each folder, play the clips and say which letter sounds most like the real thing",
             "(or 'none'). The letters are shuffled: they don't say which is the current setting.", ""]  # fmt: skip
    for g in GUESSES:
        if only and g.name not in only:
            continue
        clips = [np.asarray(g.render(v, quick, device), dtype=np.float32) for v in g.values]
        if room:
            clips = [add_room(c, room, SAMPLE_RATE) for c in clips]
        peak = max(float(np.abs(c).max(initial=0.0)) for c in clips)
        gain = 10 ** (-1 / 20) / peak if peak > 0 else 1.0
        order = rng.permutation(len(g.values))
        d = out / g.name
        d.mkdir(parents=True, exist_ok=True)
        letters = {}
        for slot, i in enumerate(order):
            wav.write(d / f"{LETTERS[slot]}.wav", clips[i] * gain, SAMPLE_RATE, 24)
            letters[LETTERS[slot]] = g.values[i]
        key[g.name] = {"setting": g.setting, "current": g.values[len(g.values) // 2] if len(g.values) % 2 else g.values[-1],
                       "letters": letters, "peaks_pa": [float(np.abs(c).max(initial=0.0)) for c in clips]}  # fmt: skip
        lines += [f"## {g.name}", "", g.listen_for, "", ", ".join(f"{L}.wav" for L in letters), ""]
    lines += ["## Levels to check against a real sound", ""] + [f"- {k}: {v}" for k, v in LEVEL_GUESSES.items()]
    (out / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return key


def answer(key: dict, picks: dict[str, str]) -> dict:
    """Turn letter picks into values: ``{guess: {"setting", "value", "changed"}}`` (``none`` keeps the current one)."""
    result = {}
    for name, letter in picks.items():
        if name not in key:
            raise KeyError(f"no guess called {name!r} in this pack")
        k = key[name]
        letter = letter.strip().upper()
        if letter == "NONE":
            result[name] = {"setting": k["setting"], "value": k["current"], "changed": False}
            continue
        if letter not in k["letters"]:
            raise ValueError(f"{name}: pick one of {', '.join(k['letters'])} or none")
        v = k["letters"][letter]
        result[name] = {"setting": k["setting"], "value": v, "changed": v != k["current"]}
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.audio.modal.listening", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="render the blind A/B/C clips")
    p.add_argument("out")
    p.add_argument("--quick", action="store_true", help="coarse meshes (seconds, for tests)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--only", nargs="*", help="only these guesses")
    a = sub.add_parser("answer", help="turn picks like crumple_loudness=B into values")
    a.add_argument("out")
    a.add_argument("picks", nargs="+")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "pack":
            key = pack(args.out, args.quick, args.device, only=args.only)
            print(json.dumps({"guesses": sorted(key), "out": str(args.out)}))
        else:
            key = json.loads((Path(args.out) / "key.json").read_text(encoding="utf-8"))
            picks = dict(p.split("=", 1) for p in args.picks)
            print(json.dumps(answer(key, picks), indent=1))
    except (OSError, KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
