# SPDX-License-Identifier: GPL-3.0-or-later
"""From a scene to sound files: record contacts, compute modes, ring them, write stems.

One stem per sounding object (32-bit float WAV, 48 kHz, pascals at the
reference distance) plus a mix, an event list (JSON, CSV, REAPER markers) and
a small report. Slides and rolls are exported as events for the foley tools;
their friction sound is phase 2 of the sound engine.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .. import wav
from ..events import EventList, EventSettings, SoundEvent
from . import materials as M
from . import tetmesh
from .model import ModalModel, compute_cached
from .synth import SAMPLE_RATE, Hit, excitation, hertz_contact_time, ring, ring_time


@dataclass
class SoundSettings:
    rate: int = SAMPLE_RATE
    cells: int = 4  # tet cells across the thinnest side of each box (quadratic tets: 2 already bend well)
    max_cells: int = 24  # cap on the longest side; thin sides then get fewer (at least 2)
    max_modes: int = 64
    contact_radius: float = 0.01  # m, rounding of edges and corners for the Hertz contact time
    distance: float = 1.0  # m, stems are pressure at this distance
    listener: tuple[float, float, float] | None = None  # world position: 1/r level and r/c delay per hit
    tail: float = 3.0  # s, longest ring-out kept after the last hit
    static_material: str = "concrete"
    bits: int | str = "float"  # "float": pascals as they are; 24 or 16: all stems share one gain so the loudest peaks at -1 dBFS
    events: EventSettings = field(default_factory=EventSettings)


def guess_material(density: float) -> str:
    """The library material whose density is closest (in ratio) to ``density``."""
    return min(M.MATERIALS.values(), key=lambda m: abs(np.log(m.density / max(density, 1e-9)))).name


def box_mesh(half_extents, s: SoundSettings) -> tetmesh.TetMesh:
    he = np.asarray(half_extents, dtype=np.float64)
    h = max(2 * he.min() / s.cells, 2 * he.max() / s.max_cells)
    n = np.clip(np.round(2 * he / h).astype(int), 2, s.max_cells)
    return tetmesh.box(he, cells=tuple(int(v) for v in n))


def box_models(boxes, materials: dict[str, str], s: SoundSettings, device: str = "cpu") -> dict[str, ModalModel]:
    """Modal models for the scene's rigid boxes (cached on disk)."""
    out = {}
    for b in boxes:
        mat = M.acoustic(materials[b.name])
        out[b.name] = compute_cached(box_mesh(b.half_extents, s), mat, s.max_modes, 0.45 * s.rate, device)
    return out


def hits_for(events: EventList, models: dict[str, ModalModel], masses: dict[str, float], s: SoundSettings) -> dict[str, list[Hit]]:  # noqa: E501
    hits: dict[str, list[Hit]] = {n: [] for n in models}
    static_mat = M.acoustic(s.static_material)
    for e in events:
        if e.kind != "impact":
            continue
        ma, mb = masses.get(e.a, 0.0), masses.get(e.b, 0.0)
        m_eff = ma * mb / (ma + mb) if ma > 0 and mb > 0 else max(ma, mb)
        mat_a = models[e.a].material if e.a in models else static_mat
        mat_b = models[e.b].material if e.b in models else static_mat
        tau = hertz_contact_time(m_eff, e.normal_speed, mat_a, mat_b, s.contact_radius, s.rate)
        sides = [(e.a, e.local_a, e.normal_local_a), (e.b, e.local_b, e.normal_local_b)]
        for name, p, n in sides:
            if name not in models or p is None:
                continue
            # the impulse pushes into each body along its own normal
            amp = excitation(models[name], p, n, e.impulse, tau)
            t, gain = e.time, 1.0
            if s.listener is not None:
                r = max(float(np.linalg.norm(np.subtract(e.position, s.listener))), 0.1)
                t += r / 343.0
                gain = s.distance / r
            hits[name].append(Hit(t, amp, gain))
    return hits


def render(events: EventList, models: dict[str, ModalModel], masses: dict[str, float], s: SoundSettings | None = None,
           duration: float | None = None, device: str = "cpu") -> dict[str, np.ndarray]:  # fmt: skip
    """Pressure stems (Pa at ``s.distance``) per object, all the same length."""
    s = s or SoundSettings()
    hits = hits_for(events, models, masses, s)
    if duration is None:
        last = max((h.time for hs in hits.values() for h in hs), default=0.0)
        tail = max((min(ring_time(m), s.tail) for n, m in models.items() if hits[n]), default=0.0)
        duration = last + tail + 0.05
    n = int(np.ceil(duration * s.rate))
    return {name: ring(models[name], hits[name], n, s.rate, s.distance, device) for name in models}


def write_stems(stems: dict[str, np.ndarray], directory: str | Path, rate: int = SAMPLE_RATE,
                bits: int | str = "float") -> tuple[dict[str, str], float]:  # fmt: skip
    """Write ``<name>.wav`` per stem and ``mix.wav`` (their sum). Returns (paths, gain).

    Float files hold pascals (gain 1). PCM files share one gain, chosen so the
    loudest of all stems and the mix peaks at -1 dBFS, so levels between
    stems stay true; divide by the gain to get pascals back.
    """
    d = Path(directory)
    out = {}
    mix = np.sum(list(stems.values()), axis=0) if stems else None
    gain = 1.0
    if bits != "float":
        peak = max([float(np.abs(x).max(initial=0.0)) for x in stems.values()] + [float(np.abs(mix).max(initial=0.0)) if mix is not None else 0.0])  # noqa: E501
        gain = 10 ** (-1 / 20) / peak if peak > 0 else 1.0
    for name, x in stems.items():
        out[name] = str(wav.write(d / f"{_safe(name)}.wav", x * gain, rate, bits))
    if mix is not None:
        out["mix"] = str(wav.write(d / "mix.wav", mix * gain, rate, bits))
    return out, gain


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name) or "object"


def simulate_and_render(scene, seconds: float, out_dir: str | Path, materials: dict[str, str] | None = None,
                        s: SoundSettings | None = None, substeps: int = 48) -> dict:  # fmt: skip
    """Run ``scene``'s rigid bodies for ``seconds``, record contacts, and write stems and events to ``out_dir``.

    ``materials`` maps rigid box names to acoustic materials; unnamed boxes get
    the library material nearest their density.
    """
    from ..events import ContactRecorder, events_from_records
    from ...core.simulation import Simulation

    s = s or SoundSettings()
    t0 = time.perf_counter()
    mats = {b.name: (materials or {}).get(b.name) or guess_material(b.density) for b in scene.rigid_boxes}
    for name, m in mats.items():
        M.acoustic(m)  # unknown names fail before the sim runs
    sim = Simulation(scene, substeps=substeps)
    rigid = sim.solvers.get("rigid")
    if rigid is None:
        raise ValueError("the scene has no rigid bodies to make sound")
    rec = ContactRecorder(rigid).attach()
    frames = int(round(seconds * scene.settings.fps))
    for _ in range(frames):
        sim.step(1)
        rec.drain()
    sim.close()
    t_sim = time.perf_counter() - t0
    events = events_from_records(rec.records, rigid.names, mats, "tank" if scene.tank else "ground",
                                 s.static_material, s.events, scene.settings.fps)  # fmt: skip
    t1 = time.perf_counter()
    models = box_models(scene.rigid_boxes, mats, s, sim.device)
    masses = {b.name: b.density * 8 * float(np.prod(b.half_extents)) for b in scene.rigid_boxes}
    t2 = time.perf_counter()
    stems = render(events, models, masses, s, device=sim.device)
    t3 = time.perf_counter()
    out = Path(out_dir)
    files, gain = write_stems(stems, out, s.rate, s.bits)
    events.to_json(out / "events.json")
    events.to_csv(out / "events.csv")
    events.to_reaper_markers(out / "markers.csv")
    report = {
        "files": files, "gain": gain, "events": len(events), "impacts": len(events.of_kind("impact")),
        "dropped_records": rec.dropped, "materials": mats, "device": sim.device,
        "seconds": {"simulate": round(t_sim, 3), "modes": round(t2 - t1, 3), "synthesize": round(t3 - t2, 3)},
        "modes": {n: {"count": m.count, "lowest_hz": float(m.frequencies[0]) if m.count else None} for n, m in models.items()},
        "peak_pa": {n: float(np.abs(x).max(initial=0.0)) for n, x in stems.items()},
        "settings": {k: v for k, v in asdict(s).items() if k != "events"},
    }  # fmt: skip
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


__all__ = ["SoundSettings", "SoundEvent", "box_models", "render", "simulate_and_render", "write_stems", "guess_material"]
