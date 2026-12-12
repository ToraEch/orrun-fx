# SPDX-License-Identifier: GPL-3.0-or-later
"""Sheet-metal sound, ready to use: struck panels and crumpling sheets, rendered to WAV.

This is the front door to :mod:`.shell` (thin-shell modes) and :mod:`.crumple` (snaps from a
deforming mesh). It needs no scene: a panel is described by its size, thickness, material and how
its edges are held, a crumple by an animation of its vertices.

``python -m orrunfx.audio.modal.metal --out DIR`` renders the metal listening gate: a hull panel
struck three times, a loose sheet struck, kitchen foil crumpled and a steel sheet crushed, laid end
to end in ``DIR/sequence.wav``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .. import wav
from . import crumple, shell
from .materials import AcousticMaterial, acoustic
from .model import SAMPLE_RATE, ModalModel
from .room import add_room
from .synth import Hit, excitation, hertz_contact_time, ring, ring_time

MAX_CELLS = 96  # along the longer side
MAX_VERTICES = 9000  # for the refined mesh of a crumpling sheet
TARGET_HZ = 4000.0  # mesh fine enough for bending waves up to here, when MAX_CELLS allows


@dataclass
class Panel:
    """A rectangular sheet-metal panel."""

    width: float  # m, along x
    height: float  # m, along y
    thickness: float  # m
    material: str = "steel"
    radius: float = 0.0  # m: curved like part of a cylinder of this radius (0 = flat)
    edges: str = "clamped"  # "clamped" (welded to a frame), "pinned" or "free" (a loose sheet)
    max_modes: int = 96
    cells: int = 0  # along the longer side; 0 picks it from the thickness

    def validate(self) -> AcousticMaterial:
        mat = acoustic(self.material)
        if not (self.width > 0 and self.height > 0 and self.thickness > 0):
            raise ValueError("a panel needs a positive width, height and thickness")
        if self.thickness > 0.2 * min(self.width, self.height):
            raise ValueError("too thick for a shell (over a fifth of its shorter side): use a rigid box instead")
        if not (1 <= self.max_modes <= 512):
            raise ValueError("max_modes must be between 1 and 512")
        if self.cells < 0 or self.cells > 256:
            raise ValueError("cells must be between 0 (automatic) and 256")
        if self.edges not in shell.EDGE_SUPPORTS:
            raise ValueError(f"edges must be one of {shell.EDGE_SUPPORTS}")
        return mat

    def mesh(self) -> shell.ShellMesh:
        mat = self.validate()
        longer, shorter = max(self.width, self.height), min(self.width, self.height)
        cells = self.cells
        if not cells:
            # edge length whose mesh limit is TARGET_HZ: four edges per bending wavelength
            D = mat.youngs * self.thickness**3 / (12.0 * (1.0 - mat.poisson**2))
            k = np.sqrt(2 * np.pi * TARGET_HZ * np.sqrt(mat.density * self.thickness / D))
            cells = int(np.clip(np.ceil(longer / (2 * np.pi / k / 4.0)), 8, MAX_CELLS))
        other = max(2, round(cells * shorter / longer))
        nx, ny = (cells, other) if self.width >= self.height else (other, cells)
        return shell.panel(self.width, self.height, nx, ny, self.radius)

    def model(self) -> ModalModel:
        mat = self.validate()
        return shell.compute_cached(self.mesh(), mat, self.thickness, self.max_modes, 0.45 * SAMPLE_RATE, self.edges,
                                    spread=True)  # fmt: skip


@dataclass
class Strike:
    """Something hard hitting a panel."""

    time: float = 0.0  # s
    at: tuple[float, float] = (0.0, 0.0)  # m from the panel's centre, along its width and height
    speed: float = 3.0  # m/s
    mass: float = 0.5  # kg of the thing that hits
    material: str = "steel"  # of the thing that hits
    radius: float = 0.02  # m: how blunt it is (larger = softer, duller hit)
    restitution: float = 0.5


def strike_hit(model: ModalModel, panel: Panel, s: Strike) -> Hit:
    if not (s.speed >= 0 and s.mass > 0 and s.radius > 0 and s.time >= 0 and 0 <= s.restitution <= 1):
        raise ValueError("a strike needs time >= 0, speed >= 0, mass > 0, radius > 0 and restitution in [0, 1]")
    x, y = float(s.at[0]), float(s.at[1])
    if abs(x) > panel.width / 2 or abs(y) > panel.height / 2:
        raise ValueError(f"the strike at {tuple(s.at)} is off the panel")
    # nearest vertex in the panel's flat coordinates (a curved panel keeps arc length along its width)
    pts = model.surface_points
    flat_x = panel.radius * np.arctan2(pts[:, 0], pts[:, 2] + panel.radius) if panel.radius > 0 else pts[:, 0]
    v = int(np.argmin((flat_x - x) ** 2 + (pts[:, 1] - y) ** 2))
    normal = model.surface_normals[v] / max(np.linalg.norm(model.surface_normals[v]), 1e-300)
    tau = hertz_contact_time(s.mass, s.speed, acoustic(s.material), model.material, s.radius)
    # The sheet gives way under the blow: it stops the striker in about mass / impedance seconds, which
    # smooths the push like a first-order low-pass and keeps the energy taken in below the striker's.
    stop = s.mass / shell.point_impedance(model.material, panel.thickness)
    bounce = s.restitution * tau / (tau + stop)  # it only bounces off a stiff panel
    impulse = s.mass * s.speed * (1.0 + bounce)
    amp = excitation(model, pts[v], -normal, impulse, tau) / np.sqrt(1.0 + (model.omega * stop) ** 2)
    # the panel cannot take in more than the striker loses (a few modes can add up to more by chance)
    given, lost = 0.5 * float(amp @ amp), 0.5 * s.mass * s.speed**2 * (1.0 - bounce**2)
    if given > lost > 0:
        amp = amp * np.sqrt(lost / given)
    return Hit(float(s.time), amp)


def render_strikes(panel: Panel, strikes: list[Strike], seconds: float = 0.0, distance: float = 1.0,
                   device: str = "cpu") -> tuple[np.ndarray, ModalModel]:  # fmt: skip
    """Pressure (Pa at ``distance``) of the panel struck by ``strikes``; ``seconds`` 0 lets the last one ring out."""
    model = panel.model()
    hits = [strike_hit(model, panel, s) for s in strikes]
    if seconds <= 0:
        seconds = max((h.time for h in hits), default=0.0) + min(max(ring_time(model), 0.5), 8.0)
    return ring(model, hits, int(round(seconds * SAMPLE_RATE)), SAMPLE_RATE, distance, device), model


def _describe(x: np.ndarray, model: ModalModel) -> dict:
    spec, freq = np.abs(np.fft.rfft(x)), np.fft.rfftfreq(max(len(x), 1), 1.0 / SAMPLE_RATE)
    return {"seconds": len(x) / SAMPLE_RATE, "peak_pa": float(np.abs(x).max(initial=0.0)),
            "brightness_hz": float((spec * freq).sum() / spec.sum()) if spec.sum() > 0 else 0.0, "modes": model.count,
            "lowest_hz": float(model.frequencies[0]) if model.count else 0.0,
            "highest_hz": float(model.frequencies[-1]) if model.count else 0.0, "mass_kg": model.mass}  # fmt: skip


def _write(x: np.ndarray, out_dir: Path, name: str, room: str | None, bits) -> tuple[list[str], float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {f"{name}.wav": x}
    if room:
        files[f"{name}_room.wav"] = add_room(x, room, SAMPLE_RATE)
    peak = max(float(np.abs(v).max(initial=0.0)) for v in files.values())
    gain = 1.0 if bits == "float" or peak <= 0 else 10 ** (-1 / 20) / peak
    for fname, v in files.items():
        wav.write(out_dir / fname, v * gain, SAMPLE_RATE, bits)
    return sorted(files), gain


def strike_panel(panel: Panel, strikes: list[Strike], out_dir: str | Path, seconds: float = 0.0, room: str | None = None,
                 distance: float = 1.0, bits: int | str = "float", device: str = "cpu") -> dict:  # fmt: skip
    """Render a struck panel to ``out_dir/panel.wav`` (and ``panel_room.wav``); returns a report."""
    x, model = render_strikes(panel, strikes, seconds, distance, device)
    files, gain = _write(x, Path(out_dir), "panel", room, bits)
    report = {"files": files, "gain": gain, "panel": asdict(panel), "strikes": [asdict(s) for s in strikes],
              "device": device, **_describe(x, model)}  # fmt: skip
    (Path(out_dir) / "panel_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def crumple_sheet(frames: np.ndarray, faces: np.ndarray, fps: float, material: str, thickness: float,
                  out_dir: str | Path, tail: float = 1.0, max_modes: int = 96, room: str | None = None,
                  distance: float = 1.0, settings: crumple.CrumpleSettings | None = None, bits: int | str = "float",
                  device: str = "cpu", rest: np.ndarray | None = None) -> dict:  # fmt: skip
    """Render the sound of a sheet crumpling through ``frames`` (frames, vertices, 3) to ``out_dir/crumple.wav``.

    Also writes ``crumple_events.json`` (every snap: time, place, energy) for foley and a report.
    """
    mat = acoustic(material)
    frames = np.asarray(frames, dtype=np.float64)
    cfg = settings or crumple.CrumpleSettings()
    events = crumple.crumple_events(frames, faces, fps, mat, thickness, cfg, rest)
    mesh = shell.ShellMesh(frames[0] if rest is None else rest, faces)
    # animation meshes are coarse; the ringing needs short bending waves, so the mode mesh is refined
    # (snaps keep their places: refining keeps the original vertex numbers)
    while shell.mesh_limit_hz(mesh, mat, thickness) < TARGET_HZ and 4 * len(mesh.vertices) <= MAX_VERTICES:
        mesh = shell.refine(mesh)
    model = shell.compute_cached(mesh, mat, thickness, max_modes, 0.45 * SAMPLE_RATE, spread=True)
    n = int(round(((len(frames) - 1) / fps + max(tail, 0.0)) * SAMPLE_RATE))
    x = crumple.render_crumple(model, events, n, SAMPLE_RATE, distance, cfg, device)
    out = Path(out_dir)
    files, gain = _write(x, out, "crumple", room, bits)
    (out / "crumple_events.json").write_text(json.dumps(events.to_dict()), encoding="utf-8")
    report = {"files": [*files, "crumple_events.json"], "gain": gain, "material": mat.name, "thickness": thickness,
              "snaps": len(events), "plastic_work_j": float(events.work.sum()),
              "vibration_j": float(events.energy.sum()), "fold_rad": float(events.fold[-1]) if len(events.fold) else 0.0,
              "device": device, **_describe(x, model)}  # fmt: skip
    (out / "crumple_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def load_frames(path: str | Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Read a mesh animation: an ``.npz`` with ``frames`` (frames, vertices, 3), ``faces`` (triangles, 3) and ``fps``."""
    with np.load(path, allow_pickle=False) as d:
        missing = {"frames", "faces"} - set(d.files)
        if missing:
            raise ValueError(f"{path} lacks {sorted(missing)}; it needs frames, faces and (optionally) fps")
        return np.asarray(d["frames"], float), np.asarray(d["faces"], np.int64), float(d["fps"]) if "fps" in d.files else 24.0


# -- the metal gate ---------------------------------------------------------------------------

GAP = 1.0  # s of silence between clips (Tora: sounds must not run together)


def gate(out: str | Path, device: str = "cpu", room: str | None = "workshop", bits: int | str = 24,
         quick: bool = False) -> dict:  # fmt: skip
    """Four clips of sheet metal, one after another, for listening. ``quick`` uses coarse meshes (for tests)."""
    out = Path(out)
    modes, cells = (32, 20) if quick else (96, 0)
    hull = Panel(1.2, 0.8, 0.004, "steel", radius=3.0, edges="clamped", max_modes=modes, cells=cells)
    loose = Panel(0.6, 0.4, 0.0008, "aluminium", edges="free", max_modes=modes, cells=cells)
    foil = shell.panel(0.4, 0.3, 12 if quick else 28)
    plate = shell.panel(1.0, 0.7, 14 if quick else 36)
    clips = {
        "hull_panel_struck": lambda d: strike_panel(
            hull, [Strike(0.0, (0.1, 0.05), 4.0, 0.5), Strike(0.9, (-0.35, 0.2), 2.0, 0.5),
                   Strike(1.6, (0.0, -0.3), 6.0, 1.5, radius=0.04)], d, 3.6, room, device=device),  # fmt: skip
        "loose_sheet_struck": lambda d: strike_panel(loose, [Strike(0.0, (0.12, 0.05), 2.0, 0.05)], d, 2.0, room, device=device),
        "foil_crumpled": lambda d: crumple_sheet(crumple.crush_frames(foil, 4.0, 24, folds=36, angle=0.6, seed=2), foil.faces,
                                                 24, "aluminium", 0.00002, d, 0.5, modes, room, device=device),  # fmt: skip
        "steel_sheet_crushed": lambda d: crumple_sheet(crumple.crush_frames(plate, 4.0, 24, folds=36, angle=0.6, seed=4),
                                                       plate.faces, 24, "steel", 0.001, d, 1.5, modes, room, device=device),  # fmt: skip
    }
    report: dict = {"clips": {}, "device": device}
    parts, rows, t = [], [], 0.0
    for name, make in clips.items():
        r = make(out / name)
        stem = "panel" if "struck" in name else "crumple"
        x, _ = wav.read(out / name / (f"{stem}_room.wav" if room else f"{stem}.wav"))
        x = x[:, 0] / r["gain"]
        report["clips"][name] = {k: v for k, v in r.items() if k not in ("files", "panel", "strikes")}
        rows.append((f"{t:.3f}", name))
        parts += [x, np.zeros(int(GAP * SAMPLE_RATE))]
        t += len(x) / SAMPLE_RATE + GAP
    seq = np.concatenate(parts)
    # clips differ hugely in level (a struck hull is far louder than foil): each is levelled for listening
    levelled = []
    for p in parts:
        peak = float(np.abs(p).max(initial=0.0))
        levelled.append(p * (10 ** (-1 / 20) / peak) if peak > 0 else p)
    wav.write(out / "sequence.wav", np.concatenate(levelled), SAMPLE_RATE, bits)
    report["sequence_peak_pa"] = float(np.abs(seq).max())
    with open(out / "sequence.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "clip"])
        w.writerows(rows)
    (out / "gate_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render the sheet-metal listening gate.")
    p.add_argument("--out", default="metal_gate")
    p.add_argument("--device", default="cpu", help="cpu or cuda:0")
    p.add_argument("--dry", action="store_true", help="no room")
    a = p.parse_args(argv)
    json.dump(gate(a.out, a.device, None if a.dry else "workshop"), sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
