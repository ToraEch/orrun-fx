# SPDX-License-Identifier: GPL-3.0-or-later
"""Tune the material library against RealImpact (Stanford, CVPR 2023): real impact recordings, one download per object.

RealImpact struck 50 of the ObjectFolder objects with a measured hammer at 5 points each and recorded every
blow with 15 microphones at 40 positions (150,000 recordings, 48 kHz). Its preprocessed data comes as one zip
per object (``<name>.zip`` holding ``preprocessed/deconvolved_0db.npy``: each recording divided by the measured
hammer force, which is what a damping fit wants, plus ``vertexID.npy`` and ``listenerXYZ.npy``).

Unlike ObjectFolder Real's 36 GB blocks of ten objects, a few objects per material are enough: this module
checks every zip's size first (``sizes``), picks the smallest per material within a budget (``choose``),
downloads each once into a kept dataset folder (resumable), unpacks the arrays it needs, and turns the
nearest microphones' recordings into the same (material, pitch, decay) rows as :mod:`.objectfolder`, so the
same ``fit`` applies.

    python -m orrunfx.audio.modal.realimpact sizes
    python -m orrunfx.audio.modal.realimpact run --keep C:/Datasets/RealImpact --per-material 2 --max-gb 60 --out rows.json

The code of RealImpact is MIT; the data's licence is not stated, so it is used for private tuning only and
never committed or redistributed.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import reference
from .objectfolder import download, fit

BASE = "http://downloads.cs.stanford.edu/viscam/RealImpact"
RATE = 48_000
# dataset/object_names.txt of github.com/samuel-clarke/RealImpact. Its numbers are NOT ObjectFolder Real's
# (91_MetalSpoon is not ObjectFolder Real's object 91, a green glass), so materials come from the names below.
OBJECTS = (
    "100_Frisbee 10_bowl 17_IronSkillet 19_Pan 22_Cup 23_PurpleScoop 27_WoodPlate 28_WoodPlateSquare 31_WoodSlab "
    "32_WoodChalice 33_WoodWineGlass 34_WoodMug 35_MeasuringCup 36_SmallMeasuringCup 37_PiePan 3_CeramicKoiBowl "
    "43_IronMortar 48_PlasticBowl 49_PlasticBowl 4_CeramicBowlFish 50_PlasticBowl 51_ShellPlate 59_stand 60_SkullCup "
    "61_PlanterCeramic 62_Pot_Hexagonal 63_SmallPlanterCeramic 64_CeramicMug 65_PitcherCeramic 67_IronPlate "
    "68_WoodBoard 6_Bowl 73_PlasticBin 74_FlowerPotLargeCeramic 75_FlowerpotSmallCeramic 78_CeramicCup "
    "79_LargeSwanCeramic 80_SmallSwanCeramic 81_WoodPad 83_WoodVase 86_MetalHoledSpoon 89_MetalSpatula "
    "90_MetalLadle 91_MetalSpoon 92_MetalSpatula 93_GreenGoblet 94_GlassGoblet 96_Bowl 97_PlasticScoop 9_BowlCeramic"
).split()
# Materials of the objects whose names say what they are made of; the rest are left out rather than guessed.
MATERIAL_WORDS = {"ceramic": "ceramic", "wood": "wood", "plastic": "plastic", "iron": "iron", "metal": "steel",
                  "glass": "glass"}  # fmt: skip
NEEDED = ("deconvolved_0db.npy", "vertexID.npy", "listenerXYZ.npy")


def object_id(name: str) -> int:
    return int(name.split("_", 1)[0])


def material(name: str) -> str:
    """The object's material from its name ("" when the name does not say)."""
    low = name.lower()
    return next((m for w, m in MATERIAL_WORDS.items() if w in low), "")


def url(name: str) -> str:
    return f"{BASE}/{name}.zip"


def sizes(names=OBJECTS, opener=urllib.request.urlopen) -> dict[str, int]:
    """Bytes of each object's zip, from a HEAD request (nothing is downloaded); -1 if the server does not say."""
    out = {}
    for n in names:
        try:
            with opener(urllib.request.Request(url(n), method="HEAD"), timeout=60) as r:
                out[n] = int(r.headers.get("Content-Length", -1) or -1)
        except OSError:
            out[n] = -1
    return out


def choose(size: dict[str, int], per_material: int = 2, max_bytes: float = 60e9) -> list[str]:
    """The smallest objects of each material, ``per_material`` each, taking materials in turn until the budget is spent."""
    by_mat: dict[str, list] = defaultdict(list)
    for n, b in size.items():
        if b > 0 and material(n):
            by_mat[material(n)].append((b, n))
    for v in by_mat.values():
        v.sort()
    picked, total = [], 0
    for rank in range(per_material):  # first one of every material, then the second ...
        for mat in sorted(by_mat):
            if rank < len(by_mat[mat]):
                b, n = by_mat[mat][rank]
                if total + b <= max_bytes:
                    picked.append(n)
                    total += b
    return picked


def unpack(zip_path: str | Path, dest: str | Path) -> dict[str, Path]:
    """Pull the arrays the fit needs out of an object's zip (once) into ``dest``."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for want in NEEDED:
            target = dest / want
            if not target.is_file():
                member = next((m for m in z.namelist() if m.endswith("preprocessed/" + want)), None)
                if member is None:
                    if want == "deconvolved_0db.npy":
                        member = next((m for m in z.namelist() if m.endswith("preprocessed/deconvolved.npy")), None)
                    if member is None:
                        raise ValueError(f"{zip_path}: no preprocessed/{want}")
                tmp = target.with_name(target.name + ".part")
                with z.open(member) as src, open(tmp, "wb") as f:
                    while buf := src.read(1 << 22):
                        f.write(buf)
                tmp.replace(target)
            out[want] = target
    return out


def rows_from_arrays(obj: int, mat: str, ir: np.ndarray, vertex: np.ndarray, listener: np.ndarray,
                     mics_per_vertex: int = 6, rate: int = RATE) -> list[dict]:  # fmt: skip
    """Rows from the force-normalised recordings of the ``mics_per_vertex`` microphones nearest each struck point
    (closest, so the room adds least). ``ir`` is (recordings, samples), ``vertex`` and ``listener`` per recording."""
    dist = np.linalg.norm(np.asarray(listener, dtype=np.float64), axis=1)
    rows = []
    for v in np.unique(vertex):
        idx = np.flatnonzero(vertex == v)
        for i in idx[np.argsort(dist[idx])][:mics_per_vertex]:
            x = np.asarray(ir[i], dtype=np.float64)
            if not np.isfinite(x).all() or not np.abs(x).max() > 0:
                continue
            for p in reference.partials(x / np.abs(x).max(), rate, max_partials=10, window=0.2):
                rows.append({"material": mat, "object": obj, "point": int(v) * 1000 + int(i), "hz": p.hz,
                             "decay": p.decay, "level_db": p.level_db})  # fmt: skip
    return rows


def object_rows(name: str, keep: str | Path, mics_per_vertex: int = 6, log=None) -> list[dict]:
    keep = Path(keep)
    z = download(url(name), keep / f"{name}.zip", log)
    files = unpack(z, keep / name)
    ir = np.load(files["deconvolved_0db.npy"], mmap_mode="r")
    vertex = np.load(files["vertexID.npy"])
    listener = np.load(files["listenerXYZ.npy"])
    # object numbers offset by 1000 so rows never mix with ObjectFolder Real's objects in a joint fit
    rows = rows_from_arrays(1000 + object_id(name), material(name), ir, vertex, listener, mics_per_vertex)
    if log:
        log(f"{name} ({material(name)}): {ir.shape[0]} recordings, {len(rows)} partials")
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sizes", help="print each object's download size (HEAD requests only)")
    r = sub.add_parser("run", help="pick, download (once), measure and fit")
    r.add_argument("--keep", required=True, help="dataset folder that keeps the downloads (local disk)")
    r.add_argument("--out", required=True, help="rows JSON")
    r.add_argument("--per-material", type=int, default=2)
    r.add_argument("--max-gb", type=float, default=60.0, help="download budget, GB")
    r.add_argument("--mics", type=int, default=6, help="nearest microphones per struck point")
    r.add_argument("--objects", nargs="*", default=None, help="these objects instead of picking")
    r.add_argument("--notices", action="store_true")
    a = p.parse_args(argv)
    log = lambda s: print(s, flush=True)  # noqa: E731
    if a.cmd == "sizes":
        for n, b in sorted(sizes().items(), key=lambda kv: kv[1]):
            print(f"{n:28s} {material(n):14s} {b / 1e9:8.2f} GB")
        return 0
    size = sizes(a.objects or OBJECTS)
    names = a.objects or choose(size, a.per_material, a.max_gb * 1e9)
    if not names:
        print("error: no object fits the budget (or the server gave no sizes)", file=sys.stderr)
        return 2
    log(f"objects: {', '.join(names)} ({sum(max(size.get(n, 0), 0) for n in names) / 1e9:.1f} GB)")
    rows = []
    for n in names:
        rows += object_rows(n, a.keep, a.mics, log)
        Path(a.out).write_text(json.dumps(rows), encoding="utf-8")  # keep what is done if a later one fails
    result = fit(rows)
    print(json.dumps(result, indent=1))
    if a.notices:
        for mat, r_ in result.items():
            if "alpha" in r_:
                print(f"::notice title=RealImpact {mat}::eta={r_['eta']:.4g} alpha={r_['alpha']:.4g} beta={r_['beta']:.4g} "
                      f"library_decay_ratio={r_.get('library_decay_ratio', float('nan')):.3g} "
                      f"recordings={r_['recordings']} partials={r_['partials']}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
