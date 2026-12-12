# SPDX-License-Identifier: GPL-3.0-or-later
"""Tune the material library against real impact recordings (Stanford ObjectFolder Real).

ObjectFolder Real has 100 household objects, each struck at 30 to 50 points with a
microphone recording (``<object>/audio/<point>/mic.wav``, 48 kHz, 6 s) and the measured
force. The archives also hold camera frames, so they are huge (36 GB per ten objects):
this module either streams an archive (nothing written to disk) or, with ``--keep DIR``,
downloads it once into a local dataset folder (resumable, checked against the server's size)
and reads it from there on every later run, so it is never downloaded twice. Either way it
turns the microphone recordings into (material, pitch, decay) rows.

    python -m orrunfx.audio.modal.objectfolder extract --batch 1_10 --out rows_1_10.json
    python -m orrunfx.audio.modal.objectfolder extract --batch 1_10 --keep D:/Datasets/ObjectFolderReal --out rows.json
    python -m orrunfx.audio.modal.objectfolder fit rows_*.json

``fit`` prints, per material, the damping (alpha, beta, eta) that explains the recordings
and how far the library's current numbers are from them. The recordings are used for
private tuning only; they are never committed or redistributed.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import time
import urllib.request
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import reference
from .materials import MATERIALS

BASE = "https://download.cs.stanford.edu/viscam/ObjectFolder_Real"

# object index -> material, from the dataset's object list (objectfolder.stanford.edu, objectfolder-real-download)
_LIST = """1 Ceramic;2 Ceramic;3 Ceramic;4 Ceramic;5 Wood;6 Glass;7 Glass;8 Ceramic;9 Ceramic;10 Ceramic;11 Wood;12 Wood;
13 Wood;14 Wood;15 Wood;16 Wood;17 Iron;18 Iron;19 Iron;20 Iron;21 Iron;22 Glass;23 Plastic;24 Plastic;25 Plastic;
26 Polycarbonate;27 Wood;28 Wood;29 Wood;30 Wood;31 Wood;32 Wood;33 Wood;34 Wood;35 Polycarbonate;36 Polycarbonate;
37 Steel;38 Steel;39 Steel;40 Steel;41 Steel;42 Iron;43 Iron;44 Iron;45 Iron;46 Iron;47 Iron;48 Plastic;49 Plastic;
50 Plastic;51 Glass;52 Steel;53 Steel;54 Steel;55 Steel;56 Plastic;57 Plastic;58 Plastic;59 Glass;60 Glass;
61 Ceramic;62 Ceramic;63 Ceramic;64 Ceramic;65 Ceramic;66 Iron;67 Iron;68 Wood;69 Iron;70 Polycarbonate;
71 Polycarbonate;72 Polycarbonate;73 Ceramic;74 Ceramic;75 Ceramic;76 Ceramic;77 Ceramic;78 Ceramic;79 Ceramic;
80 Wood;81 Wood;82 Glass;83 Steel;84 Steel;85 Steel;86 Steel;87 Steel;88 Steel;89 Steel;90 Steel;91 Glass;92 Glass;
93 Glass;94 Glass;95 Polycarbonate;96 Polycarbonate;97 Plastic;98 Iron;99 Plastic;100 Plastic"""
OBJECT_MATERIAL = {
    int(a): b.lower()
    for a, b in (x.split() for x in _LIST.replace("\n", "").split(";"))
}
BATCHES = [f"{x + 1}_{x + 10}" for x in range(0, 100, 10)]
_MIC = re.compile(r"(?:^|/)(\d+)/audio/(\d+)/mic\.wav$")


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
        rate, width, ch, n = (
            w.getframerate(),
            w.getsampwidth(),
            w.getnchannels(),
            w.getnframes(),
        )
        raw = w.readframes(n)
    if width != 2:
        raise ValueError(f"expected 16-bit audio, got {8 * width}-bit")
    x = np.frombuffer(raw, "<i2").astype(np.float64).reshape(-1, ch)[:, 0] / 32768.0
    return x, rate


def rows_from_recording(obj: int, point: int, x: np.ndarray, rate: int) -> list[dict]:
    """(material, object, point, hz, decay, level) rows for the partials in one recording."""
    mat = OBJECT_MATERIAL.get(obj, "")
    x = x - np.mean(
        x[: max(1, rate // 100)]
    )  # remove DC offset using the quiet lead-in
    return [{"material": mat, "object": obj, "point": point, "hz": p.hz, "decay": p.decay, "level_db": p.level_db}
            for p in reference.partials(x, rate, max_partials=10, window=0.2)]  # fmt: skip


def archive_url(batch: str) -> str:
    return f"{BASE}/audio/audio_data_{batch}.tar.gz"


def download(url: str, dest: str | Path, log=None, chunk: int = 1 << 22, opener=urllib.request.urlopen,
             margin: int = 2 << 30) -> Path:  # fmt: skip
    """Fetch ``url`` to ``dest`` once: resumes a partial ``.part`` file, checks the size against the server's,
    refuses to start without room for the rest plus ``margin`` bytes, and returns at once if already complete."""
    import shutil

    dest = Path(dest)
    done = dest.with_name(dest.name + ".complete")
    if dest.is_file() and done.is_file() and done.read_text().strip() == str(dest.stat().st_size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with opener(req, timeout=120) as resp:
        status = getattr(resp, "status", 200)
        if have and status != 206:  # the server ignored the range: start again
            have = 0
        left = int(resp.headers.get("Content-Length", 0) or 0)
        total = have + left
        free = shutil.disk_usage(dest.parent).free
        if left and free < left + margin:
            raise OSError(f"not enough disk space in {dest.parent}: need {(left + margin) / 1e9:.1f} GB, "
                          f"have {free / 1e9:.1f} GB")  # fmt: skip
        mode = "ab" if have else "wb"
        got, last = have, time.monotonic()
        with open(part, mode) as f:
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                f.write(buf)
                got += len(buf)
                if log and time.monotonic() - last > 60:
                    last = time.monotonic()
                    log(f"{dest.name}: {got / 1e9:.1f} of {total / 1e9:.1f} GB")
    if total and got != total:
        raise OSError(f"{dest.name}: download stopped at {got} of {total} bytes; run again to resume")
    part.replace(dest)
    done.write_text(str(dest.stat().st_size))
    if log:
        log(f"{dest.name}: complete, {dest.stat().st_size / 1e9:.1f} GB")
    return dest


def extract(stream, per_object: int = 12, log=None, max_seconds: float = 0.0, clock=time.monotonic) -> list[dict]:
    """Rows from a (streamed) ObjectFolder Real audio archive, at most ``per_object`` points per object (0: all).

    With ``max_seconds`` the read stops after that long and returns what it has: the archives are tens of
    gigabytes and a time-limited job should report a partial result, not none.
    """
    rows: list[dict] = []
    taken: dict[int, int] = defaultdict(int)
    start = clock()
    with tarfile.open(fileobj=stream, mode="r|*") as tar:
        for m in tar:
            if max_seconds > 0 and clock() - start > max_seconds:
                if log:
                    log(f"stopping after {max_seconds:.0f} s with {len(rows)} partials")
                break
            hit = _MIC.search(m.name)
            if not (m.isfile() and hit):
                continue
            obj, point = int(hit.group(1)), int(hit.group(2))
            if per_object > 0 and taken[obj] >= per_object:
                continue
            taken[obj] += 1
            x, rate = read_wav(tar.extractfile(m).read())
            new = rows_from_recording(obj, point, x, rate)
            rows += new
            if log:
                log(f"object {obj} ({OBJECT_MATERIAL.get(obj, '?')}) point {point}: {len(new)} partials")
    return rows


def fit(rows: list[dict], min_level_db: float = -30.0) -> dict:
    """Per material: fitted damping, how many recordings and partials, and the library's error."""
    by_mat: dict[str, list] = defaultdict(list)
    for r in rows:
        by_mat[r["material"]].append(r)
    out = {}
    for mat, rs in sorted(by_mat.items()):
        lists = defaultdict(list)
        for r in rs:
            lists[(r["object"], r["point"])].append(
                reference.Partial(r["hz"], r["decay"], r["level_db"])
            )
        pairs = reference.robust_pairs(lists.values(), min_level_db)
        entry = {
            "recordings": len(lists),
            "objects": len({r["object"] for r in rs}),
            "partials": len(pairs),
        }
        if len(pairs) >= 3:
            alpha, beta, eta = reference.fit_damping(pairs)
            w = 2 * np.pi * pairs[:, 0]
            measured = pairs[:, 1]
            entry.update(alpha=alpha, beta=beta, eta=eta,
                         median_hz=float(np.median(pairs[:, 0])), median_decay=float(np.median(measured)))  # fmt: skip
            lib = MATERIALS.get(mat)
            if lib is not None:
                ours = lib.damping_ratio(w) * w
                entry["library_decay_ratio"] = float(
                    np.exp(np.median(np.log(ours / measured)))
                )  # >1: ours dies too fast
        out[mat] = entry
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser(
        "extract", help="stream one archive and write (material, pitch, decay) rows"
    )
    e.add_argument("--batch", required=True, choices=BATCHES)
    e.add_argument("--out", required=True)
    e.add_argument("--per-object", type=int, default=12, help="struck points per object (0: every one)")
    e.add_argument("--keep", default=None, help="dataset folder: download the archive there once and read it locally")
    e.add_argument("--url", default=None, help="archive URL (default: the dataset's)")
    e.add_argument("--max-seconds", type=float, default=0.0, help="stop reading after this long and keep what was read")
    f = sub.add_parser("fit", help="fit damping per material from row files")
    f.add_argument("rows", nargs="+")
    f.add_argument(
        "--notices", action="store_true", help="also print GitHub Actions notices"
    )
    a = p.parse_args(argv)
    if a.cmd == "extract":
        url = a.url or archive_url(a.batch)
        log = lambda s: print(s, flush=True)  # noqa: E731
        if a.keep:
            local = download(url, Path(a.keep) / url.rsplit("/", 1)[-1], log)
            with open(local, "rb") as f:
                rows = extract(f, a.per_object, log=log, max_seconds=a.max_seconds)
        else:
            with urllib.request.urlopen(url, timeout=120) as resp:
                rows = extract(resp, a.per_object, log=log, max_seconds=a.max_seconds)
        Path(a.out).write_text(json.dumps(rows), encoding="utf-8")
        print(f"{len(rows)} partials from batch {a.batch}")
        return 0
    rows = [
        r for path in a.rows for r in json.loads(Path(path).read_text(encoding="utf-8"))
    ]
    result = fit(rows)
    print(json.dumps(result, indent=1))
    if a.notices:
        for mat, r in result.items():
            if "alpha" in r:
                print(f"::notice title=fit {mat}::alpha={r['alpha']:.4g} beta={r['beta']:.4g} eta={r['eta']:.4g} "
                      f"library_decay_ratio={r.get('library_decay_ratio', float('nan')):.3g} recordings={r['recordings']} "
                      f"partials={r['partials']} median_hz={r['median_hz']:.0f} median_decay={r['median_decay']:.3g}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
