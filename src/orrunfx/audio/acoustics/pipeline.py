# SPDX-License-Identifier: GPL-3.0-or-later
"""One call from a set to files: bake every source x listener, write WAVs and a report.

Output folder layout (names are ``<source>__<listener>``)::

    out/
      report.json                 materials used, estimates, per-IR metrics and direct-path numbers
      Speaker__Camera.mono.wav    48 kHz float32, physical level (not normalised)
      Speaker__Camera.stereo.wav
      ...
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import estimate, metrics
from . import steam as S
from .bake import FORMATS, Baker, BakeSettings, convolve
from .geometry import AcousticScene, SceneError

BLENDER_CANDIDATES = (
    r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe",
    "/Applications/Blender.app/Contents/MacOS/Blender",
)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "x"


def write_wav(path: Path, data: np.ndarray, sample_rate: int) -> None:
    from scipy.io import wavfile

    x = np.asarray(data, np.float32)
    if not np.all(np.isfinite(x)):
        raise SceneError(f"{path.name}: the response has NaN or infinity")
    wavfile.write(str(path), sample_rate, x.T if x.ndim == 2 else x)


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """(channels, samples) float64 in -1..1, and the sample rate."""
    from scipy.io import wavfile

    sr, x = wavfile.read(str(path))
    x = np.asarray(x)
    if x.dtype.kind == "i":
        x = x / float(np.iinfo(x.dtype).max)
    elif x.dtype.kind == "u":
        x = (x.astype(float) - 128.0) / 128.0
    x = np.atleast_2d(np.asarray(x, float).T) if x.ndim == 2 else np.asarray(x, float)[None, :]
    return x, int(sr)


def bake_to_folder(scene: AcousticScene, out_dir: str | Path, settings: BakeSettings | None = None,
                   sources=None, listeners=None, formats=("mono", "stereo", "binaural", "ambix")) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scene.clean()
    t0 = time.time()
    room = estimate.room(scene)
    with Baker(scene, settings) as b:
        irs = b.bake(sources, listeners, tuple(formats))
        st = b.settings
        engine = {"steam_audio": S.VERSION_STR, "ray_tracer": "embree" if b.scene_type == S.SCENE_EMBREE else "default"}
        materials = b.material_report
    pairs = []
    for ir in irs:
        stem = f"{_safe(ir.source)}__{_safe(ir.listener)}"
        files = {}
        for fmt, data in ir.decodes.items():
            p = out / f"{stem}.{fmt}.wav"
            write_wav(p, data, ir.sample_rate)
            files[fmt] = p.name
        mono = ir.mono
        pairs.append({"source": ir.source, "listener": ir.listener, "files": files,
                      "peak": float(np.abs(mono).max()), "direct": ir.direct,
                      "metrics": metrics.report(mono, ir.sample_rate)})
    rep = {"scene": scene.meta, "settings": {k: v for k, v in asdict(st).items() if k != "seed_note"},
           "engine": engine, "note": st.seed_note, "materials": materials,
           "estimate": {k: v for k, v in room.items() if k != "area_by_label"},
           "pairs": pairs, "seconds": round(time.time() - t0, 3)}
    (out / "report.json").write_text(json.dumps(_jsonable(rep), indent=2), encoding="utf-8")
    return _jsonable(rep)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def place(dry_path: str | Path, ir_path: str | Path, out_path: str | Path, wet: float = 1.0, dry: float = 0.0,
          normalise: bool = False) -> dict:
    """Convolve a dry recording with a baked IR and write the result (the sample rates must match)."""
    x, sr = read_wav(dry_path)
    h, sr2 = read_wav(ir_path)
    if sr != sr2:
        raise SceneError(f"the dry file is {sr} Hz but the IR is {sr2} Hz; resample one of them")
    y = convolve(x, h, wet, dry)
    peak = float(np.abs(y).max()) if y.size else 0.0
    if normalise and peak > 0:
        y = y * (0.89 / peak)  # -1 dBFS
    write_wav(Path(out_path), y, sr)
    return {"path": str(out_path), "channels": int(y.shape[0]), "seconds": y.shape[1] / sr, "peak": peak,
            "clipped": bool(not normalise and peak > 1.0)}


def find_blender() -> str:
    import os

    for c in (os.environ.get("BLENDER_PATH"), shutil.which("blender"), *BLENDER_CANDIDATES):
        if c and Path(c).is_file():
            return c
    raise SceneError("Blender not found: set BLENDER_PATH to blender.exe")


def export_blend(blend: str | Path, out: str | Path, frame: int | None = None, blender: str | None = None,
                 timeout: float = 1800) -> dict:
    """Run Blender in the background on a .blend and export its acoustic scene to ``out`` (.npz)."""
    blend = Path(blend)
    if not blend.is_file():
        raise SceneError(f"no such .blend: {blend}")
    script = Path(__file__).resolve().parent.parent / "blender" / "export_acoustics.py"
    cmd = [blender or find_blender(), "-b", str(blend), "--factory-startup", "--python", str(script), "--",
           "--out", str(Path(out).resolve())]
    if frame is not None:
        cmd += ["--frame", str(int(frame))]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    for line in r.stdout.splitlines():
        if line.startswith("ORRUNFX_ACOUSTICS "):
            return json.loads(line.split(" ", 1)[1])
    raise SceneError(f"Blender export failed (exit {r.returncode}): {(r.stderr or r.stdout)[-2000:]}")


__all__ = ["FORMATS", "bake_to_folder", "place", "export_blend", "read_wav", "write_wav"]
