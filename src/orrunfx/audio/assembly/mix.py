# SPDX-License-Identifier: GPL-3.0-or-later
"""The first mix: elements onto D/M/E buses, set reverb, music ducked under dialogue, loudness, true-peak limit.

Order: each element at its gain and fades -> its bus (dry) and its room send -> sends convolved once per IR ->
dialogue bus gained to its loudness target (dialogue-anchored, as film mixes are) -> music ducked by the dialogue
-> optional whole-mix integrated target -> one linked true-peak limiter whose gain is applied to every stem, so
D + M + E always sums to the mix exactly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..voice.loudness import integrated
from .project import BUS_NAMES, BUSES, Assembly, AssemblyError, Element, gather


@dataclass
class MixResult:
    sample_rate: int
    stems: dict[str, np.ndarray]
    mix: np.ndarray
    elements: list[Element]
    report: dict = field(default_factory=dict)


def _db(x):
    return 10 ** (x / 20.0)


def _stereo(x: np.ndarray) -> np.ndarray:
    return np.repeat(x, 2, 0) if x.shape[0] == 1 else x[:2]


def _load(e: Element, sr: int, cache: dict) -> np.ndarray:
    from ..acoustics.pipeline import read_wav
    from ..foley.render import _resample

    if e.file not in cache:
        x, fsr = read_wav(e.file)
        if not np.isfinite(x).all():
            raise AssemblyError(f"{e.id}: {Path(e.file).name} has NaN or infinity")
        cache[e.file] = _stereo(_resample(x, fsr, sr))
    return cache[e.file]


def _fades(x: np.ndarray, sr: int, fin: float, fout: float) -> np.ndarray:
    n = x.shape[1]
    a, b = min(n, int(fin * sr)), min(n, int(fout * sr))
    if not (a or b):
        return x
    x = x.copy()
    if a:
        x[:, :a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    if b:
        x[:, n - b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return x


def _ir(path: Path, sr: int, cache: dict) -> np.ndarray:
    from ..acoustics.pipeline import read_wav
    from ..foley.render import _resample

    key = ("ir", str(path))
    if key not in cache:
        if not path.is_file():
            raise AssemblyError(f"no room IR {path}")
        h, hsr = read_wav(path)
        h = _stereo(_resample(h, hsr, sr))
        energy = float((h**2).sum(axis=1).mean())
        if energy <= 0:
            raise AssemblyError(f"room IR {path.name} is silent")
        cache[key] = h / np.sqrt(energy)  # unit energy: the reverb is as loud as the dry sound on average
    return cache[key]


def duck_gain(key: np.ndarray, sr: int, depth_db: float, threshold_db: float, attack: float, release: float,
              hold: float) -> np.ndarray:
    """Gain curve (linear, per sample) for the music: down by ``depth_db`` while the key (dialogue) is above the
    threshold, eased in over ``attack`` (starting that much *before* the line, so the music is already down) and out
    over ``release``, with ``hold`` bridging the gaps between words."""
    n = key.shape[-1]
    if n == 0 or depth_db >= 0:
        return np.ones(n)
    from scipy.ndimage import uniform_filter1d

    win = max(1, int(0.05 * sr))
    mono = np.asarray(key, float).mean(0) if np.ndim(key) == 2 else np.asarray(key, float)
    rms = np.sqrt(np.maximum(uniform_filter1d(mono**2, win), 0))
    on = 20 * np.log10(rms + 1e-12) > threshold_db
    before, after = int(attack * sr), int(hold * sr)
    if before or after:  # on at i if the key is on anywhere in [i - after, i + before]
        c = np.concatenate([[0], np.cumsum(on)])
        lo = np.clip(np.arange(n) - after, 0, n)
        hi = np.clip(np.arange(n) + before + 1, 0, n)
        on = (c[hi] - c[lo]) > 0
    on = on.astype(float)
    target = on * depth_db
    hop = max(1, sr // 1000)  # smooth at 1 kHz, then back to samples
    t = target[::hop]
    g = np.empty_like(t)
    a_c = np.exp(-1.0 / max(1e-4, attack * 1000 / 4))
    r_c = np.exp(-1.0 / max(1e-4, release * 1000 / 4))
    cur = 0.0
    for i, v in enumerate(t):
        c = a_c if v < cur else r_c
        cur = c * cur + (1 - c) * v
        g[i] = cur
    g = np.interp(np.arange(n), np.arange(len(g)) * hop, g)
    return _db(g)


def true_peak(x: np.ndarray, sr: int) -> float:
    """dBTP: the peak of a 4x oversampled signal (BS.1770 annex 2), so inter-sample overs count."""
    from scipy.signal import resample_poly

    if x.size == 0:
        return float("-inf")
    up = resample_poly(np.atleast_2d(x), 4, 1, axis=-1)
    p = float(np.abs(up).max())
    return 20 * np.log10(p) if p > 0 else float("-inf")


def limiter_gain(x: np.ndarray, sr: int, ceiling_db: float, lookahead: float = 0.005, release: float = 0.1) -> np.ndarray:
    """A linked look-ahead peak limiter's gain curve for ``x`` (channels, n), against 4x oversampled peaks."""
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import resample_poly

    n = x.shape[1]
    if n == 0:
        return np.ones(0)
    ceil = _db(ceiling_db) * 0.995
    up = np.abs(resample_poly(x, 4, 1, axis=-1)).max(0)
    peak = up[: 4 * n].reshape(n, 4).max(1) if len(up) >= 4 * n else np.pad(up, (0, 4 * n - len(up)))[: 4 * n].reshape(n, 4).max(1)
    need = np.minimum(1.0, ceil / np.maximum(peak, 1e-12))
    la = max(1, int(lookahead * sr))
    need = -maximum_filter1d(-need, size=2 * la + 1)  # the lowest gain needed within +-lookahead
    # work in 1 ms blocks: each block takes the lowest need of itself and its neighbours, so a straight line between
    # two block values never rises above what any sample under it needs
    hop = max(1, sr // 1000)
    nb = -(-n // hop)
    blk = np.pad(need, (0, nb * hop - n), constant_values=1.0).reshape(nb, hop).min(1)
    blk = -maximum_filter1d(-blk, size=3)
    g = blk.copy()
    r = np.exp(-1.0 / max(1.0, release * 1000))
    for i in range(1, nb):  # instant attack (already looked ahead), smooth release
        g[i] = min(blk[i], r * g[i - 1] + (1 - r))
    centres = np.arange(nb) * hop + hop / 2
    return np.minimum(np.interp(np.arange(n), centres, g), 1.0)


def apply_edits(a: Assembly, els: list[Element]) -> dict:
    from .changes import apply_edit

    log = []
    for ed in a.edits:
        log.append(apply_edit(a, els, ed))
    return {"applied": log}


def render(a: Assembly, elements: list[Element] | None = None) -> MixResult:
    sr = a.sample_rate
    els = elements if elements is not None else gather(a)
    edit_log = apply_edits(a, els)
    cache: dict = {}
    end = 0
    for e in els:
        x = _load(e, sr, cache)
        end = max(end, int(round(e.start * sr)) + x.shape[1])
    n = int(round(a.length * sr)) if a.length else end
    buses = {b: np.zeros((2, n)) for b in BUSES}
    sends: dict[tuple[str, str], np.ndarray] = {}
    for b, r in a.rooms.items():
        sends.setdefault((b, str(a.resolve(r["ir"]))), np.zeros((2, n)))
    for e in els:
        if e.mute:
            continue
        x = _fades(_load(e, sr, cache), sr, e.fade_in, e.fade_out) * _db(e.gain_db)
        s0 = int(round(e.start * sr))
        if s0 >= n:
            continue
        x = x[:, : n - s0]
        room = (str(a.resolve(e.room)), e.wet) if e.room else None
        if room is None and e.bus in a.rooms:  # the bus's room; the element's wet is an offset from the bus's
            bw = float(a.rooms[e.bus].get("wet", 0.2)) + e.wet
            room = (str(a.resolve(a.rooms[e.bus]["ir"])), min(1.0, max(0.0, bw)))
        wet = room[1] if room else 0.0
        buses[e.bus][:, s0:s0 + x.shape[1]] += x * (1 - wet) if wet else x
        if wet:
            sends.setdefault((e.bus, room[0]), np.zeros((2, n)))[:, s0:s0 + x.shape[1]] += x * wet
    from scipy.signal import fftconvolve

    for (b, ir_path), s in sends.items():
        if not s.any():
            continue
        h = _ir(Path(ir_path), sr, cache)
        for c in range(2):
            buses[b][c] += fftconvolve(s[c], h[c])[:n]
    m = a.mix
    report: dict = {"edits": edit_log["applied"]}
    report["bus_gain_db"] = {}
    for b, key in (("D", "dialogue_lufs"), ("M", "music_lufs"), ("E", "effects_lufs")):
        lu = integrated(buses[b], sr)
        if m[key] is not None and np.isfinite(lu):  # one gain per bus: the bus's own dynamics are kept
            g = m[key] - lu
            buses[b] *= _db(g)
            report["bus_gain_db"][BUS_NAMES[b]] = round(g, 2)
    report["dialogue_gain_db"] = report["bus_gain_db"].get("dialogue", 0.0)
    dk = m["duck"]
    dg = duck_gain(buses["D"], sr, dk["depth_db"], dk["threshold_db"], dk["attack"], dk["release"], dk["hold"])
    buses["M"] *= dg
    report["music_ducked_seconds"] = round(float((dg < _db(dk["depth_db"] / 2)).sum()) / sr, 2)
    mix = sum(buses.values())
    if m["integrated_lufs"] is not None:
        lu = integrated(mix, sr)
        if np.isfinite(lu):
            g = _db(m["integrated_lufs"] - lu)
            for b in BUSES:
                buses[b] *= g
            mix = mix * g
            report["integrated_gain_db"] = round(m["integrated_lufs"] - lu, 2)
    lg = limiter_gain(mix, sr, m["true_peak_db"])
    report["limiter_max_reduction_db"] = round(float(-20 * np.log10(lg.min())) if lg.size else 0.0, 2)
    for b in BUSES:
        buses[b] *= lg
    mix = buses["D"] + buses["M"] + buses["E"]
    report["loudness"] = {BUS_NAMES[b]: _r(integrated(buses[b], sr)) for b in BUSES}
    report["loudness"]["mix"] = _r(integrated(mix, sr))
    report["true_peak_db"] = _r(true_peak(mix, sr))
    report["seconds"] = round(n / sr, 3)
    report["warnings"] = _warnings(buses, sr, a, els)
    return MixResult(sr, buses, mix, els, report)


def _r(v: float):
    return round(v, 2) if np.isfinite(v) else None


def _warnings(buses, sr, a: Assembly, els) -> list[str]:
    """Where music comes within 3 dB of the dialogue it plays under, or effects go over it (3 s windows with
    dialogue), and elements that start after the end."""
    out = []
    win = 3 * sr
    for k in range(0, buses["D"].shape[1] - win + 1, win):
        d = integrated(buses["D"][:, k:k + win], sr)
        if not np.isfinite(d) or d < a.mix["dialogue_lufs"] - 8:  # no real dialogue in this window
            continue
        for b, margin in (("M", -3.0), ("E", 0.0)):
            o = integrated(buses[b][:, k:k + win], sr)
            if np.isfinite(o) and o > d + margin:
                out.append(f"{k / sr:.0f}-{(k + win) / sr:.0f} s: {BUS_NAMES[b]} ({o:.1f} LUFS) is close to or over "
                           f"the dialogue ({d:.1f} LUFS)")
    if a.length:
        late = [e.id for e in els if e.start >= a.length]
        if late:
            out.append(f"{len(late)} element(s) start after the end ({a.length} s): {late[:5]}")
    return out[:50]


def write(res: MixResult, a: Assembly, out_dir: str | Path) -> dict:
    """Stems, the mix, report.json, elements.json and assembly.otio for DaVinci Resolve."""
    from ..acoustics.pipeline import write_wav
    from .timeline import write_assembly_otio

    out = Path(out_dir)
    (out / "stems").mkdir(parents=True, exist_ok=True)
    files = {}
    for b in BUSES:
        f = f"stems/{a.name}_{BUS_NAMES[b]}.wav"
        write_wav(out / f, res.stems[b].astype(np.float32), res.sample_rate)
        files[BUS_NAMES[b]] = f
    write_wav(out / f"{a.name}_mix.wav", res.mix.astype(np.float32), res.sample_rate)
    (out / "elements.json").write_text(json.dumps([e.as_dict() for e in res.elements], indent=1), encoding="utf-8")
    tl = write_assembly_otio(out / f"{a.name}.otio", res, a, files)
    (out / "report.json").write_text(json.dumps(res.report, indent=2), encoding="utf-8")
    return {"stems": files, "mix": f"{a.name}_mix.wav", "timeline": tl.name, "elements": len(res.elements),
            **{k: res.report[k] for k in ("loudness", "true_peak_db", "warnings", "dialogue_gain_db",
                                          "music_ducked_seconds")}}
