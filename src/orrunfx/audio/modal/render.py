# SPDX-License-Identifier: GPL-3.0-or-later
"""From a scene to sound files: record contacts, compute modes, ring them, write stems.

One stem per sounding object (32-bit float WAV, 48 kHz, pascals at the
reference distance) plus a mix, an event list (JSON, CSV, REAPER markers) and
a small report. Impacts ring the objects and the floor and add a contact
click; slides and rolls drive the same modes with friction noise.

"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .. import wav
from ..events import EventList, EventSettings, SoundEvent  # noqa: F401
from . import materials as M
from . import tetmesh
from .model import ModalModel, compute_cached
from .synth import (
    C_AIR, SAMPLE_RATE, Drive, Hit, click, contact_decay, excitation, friction_force, hertz_contact_time, ring,
    ring_time, surface_profile,
)  # fmt: skip


FLOOR_THICKNESS = {"concrete": 0.25, "stone": 0.25, "wood": 0.022, "steel": 0.006, "iron": 0.01, "aluminium": 0.006,
                   "glass": 0.01, "ceramic": 0.012, "plastic": 0.01}  # fmt: skip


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
    static_material: str = "concrete"  # what the ground or tank is made of
    bits: int | str = "float"  # "float": pascals as they are; 24 or 16: all stems share one gain so the loudest peaks at -1 dBFS
    # phase 2
    contact_damping: float = 80.0  # 1/s extra decay while an object touches something (0 = ring as if floating)
    click: bool = True  # the short pulse of the body itself being knocked (acceleration noise)
    click_gain: float = 1.0
    floor: bool = True  # the ground rings too: a patch of floor under the action, as its own stem
    floor_size: float = 2.0  # m, side of that square patch
    floor_thickness: float | None = None  # m; default by material (concrete slab 0.25, wood boards 0.022, ...)
    floor_modes: int = 96
    floor_cells: int = 14  # quadratic tet cells along each side of the patch
    floor_damping: float = 60.0  # 1/s extra decay: a floor is bedded on the ground or fixed to a building
    friction: bool = True  # slides and rolls make sound
    roughness: float = 0.1  # how hard a sliding contact is shaken, as a fraction of its normal force
    roll_roughness: float = 0.03
    roll_patch: float = 0.004  # m, contact patch that smooths the surface under a rolling body
    room: str | None = None  # None (dry) or a preset from audio.modal.room: adds mix_room.wav
    # phase 3
    liquid: bool = True  # fluids make bubble sound (their own stem, named after the fluid)
    water_to_air: float = 0.03  # share of the underwater pressure heard above the surface
    events: EventSettings = field(default_factory=EventSettings)


def material_of(box) -> str:
    """A box's acoustic material: its own tag, or the one nearest its density when the tag is auto."""
    tag = getattr(box, "sound_material", "auto") or "auto"
    return guess_material(box.density) if tag == "auto" else tag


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


@dataclass
class Floor:
    """A square patch of floor that rings when hit: its modal model and where its top centre is in the world."""

    name: str
    model: ModalModel
    centre: np.ndarray  # world position of the centre of its top face
    half: float
    thickness: float

    def local(self, world) -> np.ndarray:
        p = np.asarray(world, dtype=np.float64) - self.centre
        p[:2] = np.clip(p[:2], -self.half, self.half)
        p[2] = self.thickness / 2.0
        return p


def floor_model(name: str, centre, s: SoundSettings, device: str = "cpu") -> Floor:
    mat = M.acoustic(s.static_material)
    th = s.floor_thickness or FLOOR_THICKNESS.get(mat.name, 0.05)
    half = s.floor_size / 2.0
    mesh = tetmesh.box((half, half, th / 2.0), cells=(s.floor_cells, s.floor_cells, 1), min_cells=1)
    model = compute_cached(mesh, mat, s.floor_modes, 0.45 * s.rate, device)
    return Floor(name, model, np.asarray(centre, dtype=np.float64), half, th)


@dataclass
class Excitation:
    hits: list = field(default_factory=list)
    drives: list = field(default_factory=list)  # (event, gains) pairs turned into Drive once the length is known
    clicks: list = field(default_factory=list)  # (time, impulse, tau, gain)


def _listener(s: SoundSettings, position, t: float) -> tuple[float, float]:
    if s.listener is None:
        return t, 1.0
    r = max(float(np.linalg.norm(np.subtract(position, s.listener))), 0.1)
    return t + r / C_AIR, s.distance / r


def excite(events: EventList, models: dict[str, ModalModel], masses: dict[str, float], s: SoundSettings,
           floor: Floor | None = None) -> dict[str, Excitation]:  # fmt: skip
    """What each sounding thing is hit and rubbed with, from the event list."""
    out = {n: Excitation() for n in models}
    if floor is not None:
        out[floor.name] = Excitation()
    static_mat = M.acoustic(s.static_material)

    def sides(e):
        yield e.a, e.local_a, e.normal_local_a
        if e.b in models:
            yield e.b, e.local_b, e.normal_local_b
        elif floor is not None and e.b == floor.name:
            yield e.b, floor.local(e.position), (0.0, 0.0, -1.0)

    def model_of(name):
        return floor.model if floor is not None and name == floor.name else models.get(name)

    for e in events:
        ma, mb = masses.get(e.a, 0.0), masses.get(e.b, 0.0)
        m_eff = ma * mb / (ma + mb) if ma > 0 and mb > 0 else max(ma, mb)
        mat_a = models[e.a].material if e.a in models else static_mat
        mat_b = models[e.b].material if e.b in models else static_mat
        if e.kind == "impact":
            tau = hertz_contact_time(m_eff, e.normal_speed, mat_a, mat_b, s.contact_radius, s.rate)
            t, gain = _listener(s, e.position, e.time)
            for name, p, n in sides(e):
                m = model_of(name)
                if m is None or p is None:
                    continue
                out[name].hits.append(Hit(t, excitation(m, p, n, e.impulse, tau), gain))
                if s.click and name in masses:
                    out[name].clicks.append((t, e.impulse, tau, gain * s.click_gain))
        elif e.kind in ("slide", "roll") and s.friction and e.track:
            for name, p, n in sides(e):
                m = model_of(name)
                if m is None or p is None:
                    continue
                out[name].drives.append((e, excitation(m, p, n, 1.0)))
    return out


def render(events: EventList, models: dict[str, ModalModel], masses: dict[str, float], s: SoundSettings | None = None,
           duration: float | None = None, device: str = "cpu", floor: Floor | None = None) -> dict[str, np.ndarray]:  # fmt: skip
    """Pressure stems (Pa at ``s.distance``) per object (and the floor, when given), all the same length."""
    s = s or SoundSettings()
    ex = excite(events, models, masses, s, floor)
    all_models = dict(models)
    if floor is not None:
        all_models[floor.name] = floor.model
    if duration is None:
        last = max([h.time for x in ex.values() for h in x.hits] + [e.end for x in ex.values() for e, _ in x.drives],
                   default=0.0)  # fmt: skip
        tail = max((min(ring_time(all_models[n]), s.tail) for n, x in ex.items() if x.hits or x.drives), default=0.0)
        duration = last + tail + 0.05
    n = int(np.ceil(duration * s.rate))
    profiles = {"slide": surface_profile(0), "roll": surface_profile(1, smooth=s.roll_patch)}
    stems = {}
    for name, m in all_models.items():
        x = ex[name]
        decay = None
        if name in models and s.contact_damping > 0:
            decay = contact_decay(events.contacts.get(name, []), n, s.rate, s.contact_damping)
        elif name not in models and s.floor_damping > 0:
            decay = contact_decay([(0.0, duration)], n, s.rate, s.floor_damping)
        drives = []
        for e, gains in x.drives:
            tr = np.asarray(e.track, dtype=np.float64)
            t0, gain = _listener(s, e.position, 0.0)
            rough = s.roughness if e.kind == "slide" else s.roll_roughness
            force = friction_force(tr[:, 0] + t0, tr[:, 1], tr[:, 2], n, s.rate, rough, profiles[e.kind])
            drives.append(Drive(force, gains, gain))
        out = ring(m, x.hits, n, s.rate, s.distance, device, decay, drives)
        if x.clicks and name in masses:
            radius = (3.0 * masses[name] / m.material.density / (4.0 * np.pi)) ** (1.0 / 3.0)
            out = out.copy()
            for t, impulse, tau, gain in x.clicks:
                lowest = float(m.frequencies[0]) if m.count else None  # no audible modes: stiff, a pure click
                i0, p = click(impulse, masses[name], radius, tau, n, t, s.rate, s.distance, lowest_hz=lowest)
                out[i0 : i0 + len(p)] += gain * p[: max(0, n - i0)]
        stems[name] = out
    return stems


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


def spectral_centroid(x: np.ndarray, rate: int = SAMPLE_RATE) -> float:
    """Where the sound's energy sits on average (Hz): a one-number measure of dull against tinny."""
    if len(x) == 0 or not np.any(x):
        return 0.0
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / rate)
    return float((p * f).sum() / p.sum())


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
    mats = {b.name: (materials or {}).get(b.name) or material_of(b) for b in scene.rigid_boxes}
    for name, m in mats.items():
        M.acoustic(m)  # unknown names fail before the sim runs
    sim = Simulation(scene, substeps=substeps)
    rigid = sim.solvers.get("rigid")
    fluid = sim.solvers.get("fluid")
    if rigid is None and fluid is None:
        raise ValueError("the scene has no rigid bodies or fluid to make sound")
    rec = ContactRecorder(rigid).attach() if rigid is not None else None
    bub = None
    if fluid is not None and s.liquid:
        from .bubbles import BubbleRecorder, EntrainmentSettings

        bub = BubbleRecorder(fluid, EntrainmentSettings(seed=scene.settings.seed))
    entries = []  # (time, body index, position, speed) of bodies plunging into the fluid
    frames = int(round(seconds * scene.settings.fps))
    dt_frame = 1.0 / scene.settings.fps
    prev_q = rigid.body_transforms().copy() if (rigid is not None and bub is not None) else None
    inside = np.zeros(len(scene.rigid_boxes), dtype=bool)
    for f in range(frames):
        sim.step(1)
        if rec is not None:
            rec.drain()
        if bub is not None:
            t_now = (f + 1) * dt_frame
            bub.record(t_now, dt_frame)
            if prev_q is not None:
                q = rigid.body_transforms()
                surf = fluid.stats()["surface_height"]
                for i, b in enumerate(scene.rigid_boxes):
                    bottom = q[i, 2] - b.half_extents[2]
                    was = inside[i]
                    inside[i] = bottom < surf
                    vz = (q[i, 2] - prev_q[i, 2]) / dt_frame
                    if inside[i] and not was and vz < -0.2:
                        entries.append((t_now - dt_frame / 2, i, (q[i, 0], q[i, 1], surf), -vz))
                prev_q = q.copy()
    sim.close()
    t_sim = time.perf_counter() - t0
    static_name = "tank" if scene.tank else "ground"
    names = rigid.names if rigid is not None else []
    if rec is not None:
        events = events_from_records(rec.records, names, mats, static_name, s.static_material, s.events,
                                     scene.settings.fps)  # fmt: skip
    else:
        events = EventList([], scene.settings.fps)
    water = None
    if bub is not None:
        from .bubbles import entry_bubbles

        water = bub.bubbles
        rng = np.random.default_rng(scene.settings.seed + 1)
        fluid_name = scene.fluids[0].name
        for t, i, pos, speed in entries:
            b = scene.rigid_boxes[i]
            mass = b.density * 8 * float(np.prod(b.half_extents))
            water = water.extend(entry_bubbles(t, pos, speed, mass, 2 * min(b.half_extents), rng))
            events.events.append(SoundEvent(float(t), "splash", b.name, fluid_name, mats[b.name], "water",
                                            tuple(float(v) for v in pos), (0.0, 0.0, 1.0), float(mass * speed),
                                            float(speed), 0.0))  # fmt: skip
        events.events.sort(key=lambda e: (e.time, e.a, e.b, e.kind))
    t1 = time.perf_counter()
    models = box_models(scene.rigid_boxes, mats, s, sim.device)
    masses = {b.name: b.density * 8 * float(np.prod(b.half_extents)) for b in scene.rigid_boxes}
    t2 = time.perf_counter()
    floor = None
    if s.floor and scene.rigid_boxes and not scene.fluids:
        xy = np.mean([b.position[:2] for b in scene.rigid_boxes], axis=0)
        z = scene.tank.lo[2] if scene.tank else 0.0
        floor = floor_model(static_name, (xy[0], xy[1], z), s, sim.device)
    stems = render(events, models, masses, s, device=sim.device, floor=floor) if models else {}
    if water is not None:
        from .bubbles import render_bubbles

        n = max([len(x) for x in stems.values()] + [int(np.ceil((water.time.max(initial=0.0) + 0.5) * s.rate))])
        stems = {k: np.pad(v, (0, n - len(v))) for k, v in stems.items()}
        stems[scene.fluids[0].name] = render_bubbles(water, n, s.rate, s.distance, s.water_to_air, device=sim.device)
        (Path(out_dir) / "bubbles.json").parent.mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "bubbles.json").write_text(json.dumps(water.to_dict()), encoding="utf-8")
    t3 = time.perf_counter()
    out = Path(out_dir)
    files, gain = write_stems(stems, out, s.rate, s.bits)
    if s.room:
        from .room import add_room

        mix = np.sum(list(stems.values()), axis=0)
        wet = add_room(mix, s.room, s.rate)
        files["mix_room"] = str(wav.write(out / "mix_room.wav", wet * gain, s.rate, s.bits))
    events.to_json(out / "events.json")
    events.to_csv(out / "events.csv")
    events.to_reaper_markers(out / "markers.csv")
    report = {
        "files": files, "gain": gain, "events": len(events), "impacts": len(events.of_kind("impact")),
        "slides": len(events.of_kind("slide")), "rolls": len(events.of_kind("roll")),
        "splashes": len(events.of_kind("splash")), "bubbles": len(water) if water is not None else 0,
        "dropped_records": rec.dropped if rec is not None else 0, "materials": mats, "device": sim.device,
        "seconds": {"simulate": round(t_sim, 3), "modes": round(t2 - t1, 3), "synthesize": round(t3 - t2, 3)},
        "modes": {n: {"count": m.count, "lowest_hz": float(m.frequencies[0]) if m.count else None}
                  for n, m in {**models, **({floor.name: floor.model} if floor else {})}.items()},
        "brightness_hz": {n: spectral_centroid(x, s.rate) for n, x in stems.items()},
        "peak_pa": {n: float(np.abs(x).max(initial=0.0)) for n, x in stems.items()},
        "settings": {k: v for k, v in asdict(s).items() if k != "events"},
    }  # fmt: skip
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


__all__ = ["SoundSettings", "SoundEvent", "box_models", "render", "simulate_and_render", "write_stems", "guess_material",
           "material_of",
           "floor_model", "excite", "spectral_centroid"]
