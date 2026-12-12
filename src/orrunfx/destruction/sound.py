# SPDX-License-Identifier: GPL-3.0-or-later
"""Sound of things breaking (D3): every piece and rigid box of a simulated shot becomes a sounding object of
the physical sound engine, through the same bake the Blender bridge uses (audio/modal/bridge.py).

Pieces ring with their own shapes (each broken chunk has its own pitch), in the acoustic material of their
structural material (concrete, stone, glass, iron, wood...) or their ``sound_material``. Impacts, slides and
rolls are found from how the pieces move, so a crack that sends pieces flying, debris landing and chunks
grinding to a stop all sound. The ground is a static slab that rings too."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..audio.modal.bridge import BakedObject, BakedScene, BridgeSettings, MotionSettings, render_bake
from .build import break_up, floor_height, material_of
from .fracture import box_mesh, mass_properties


def _matrix(xf) -> np.ndarray:
    x, y, z, w = (float(v) for v in xf[3:7])
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = xf[:3]
    return m


def bake(scene, bodies: list[np.ndarray], fps: float, floor: bool = True, floor_material: str = "concrete",
         materials: dict | None = None) -> BakedScene:
    """A sound bake from per-frame rigid body transforms (``bodies[frame]`` is (B, 7), in the rigid solver's
    order: rigid boxes, then each breakable's pieces)."""
    materials = materials or {}
    mats = np.array([[_matrix(xf) for xf in frame] for frame in bodies])  # (frames, B, 4, 4)
    objects: list[BakedObject] = []
    k = 0
    for b in [o for o in scene.rigid_boxes if o.solver == "rigid"]:
        v, f = box_mesh(b.half_extents)
        mat = materials.get(b.name, b.sound_material)
        objects.append(BakedObject(b.name, v, f, mats[:, k], mass=float(np.prod(b.half_extents) * 8 * b.density),
                                   material=mat))
        k += 1
    for br in [o for o in scene.breakables if o.solver == "rigid"]:
        fr = break_up(br)
        sm = material_of(br)
        mat = materials.get(br.name, br.sound_material if br.sound_material != "auto" else sm.sound)
        for p in fr.pieces:
            vol, _ = mass_properties(p.vertices, p.faces)
            objects.append(BakedObject(f"{br.name}/{p.index}", p.vertices, p.faces, mats[:, k + p.index],
                                       mass=max(float(vol) * sm.density, 1e-6), material=mat))
        k += len(fr.pieces)
    if floor:
        # a slab under where things land (big enough to be hit, small enough to mesh quickly)
        z = floor_height(scene)
        pts = mats[:, :, :3, 3].reshape(-1, 3)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        half = np.clip(0.5 * (hi - lo)[:2] + 0.5, 0.5, 3.0)
        v, f = box_mesh((float(half[0]), float(half[1]), 0.075))
        m = np.eye(4)
        m[:3, 3] = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), z - 0.075)
        objects.append(BakedObject("ground", v, f, np.repeat(m[None], len(bodies), axis=0), dynamic=False,
                                   material=floor_material))
    return BakedScene(objects, fps=fps, frame_start=0, gravity=tuple(scene.settings.gravity))


def destruction_sound(scene, seconds: float, out_dir: str | Path, sound_settings=None, max_modes: int = 24,
                      floor: bool = True, floor_material: str = "concrete", materials: dict | None = None) -> dict:
    """Simulate ``scene`` (a private copy) for ``seconds`` and render the sound of everything that breaks,
    falls and hits: stems per sounding piece, mix, events and report (see audio/modal/render.py)."""
    from ..core.simulation import Simulation

    sim = Simulation(scene)
    r = sim.solvers.get("rigid")
    m = sim.solvers.get("metal")
    if r is None and m is None:
        raise ValueError("the scene has no rigid boxes, breakables or metal sheets to make sound")
    frames = [r.body_transforms().copy()] if r is not None else []
    sheets = {sh.name: [m.positions(sh.name)] for sh in m.sheets} if m is not None else {}
    n = max(1, int(round(seconds * scene.settings.fps)))
    for _ in range(n):
        sim.step()
        if r is not None:
            frames.append(r.body_transforms().copy())
        for name in sheets:
            sheets[name].append(m.positions(name))
    report: dict = {"files": []}
    if r is not None:
        baked = bake(scene, frames, scene.settings.fps, floor, floor_material, materials)
        report = render_bake(baked, out_dir, sound_settings, BridgeSettings(motion=MotionSettings(surface_samples=600), max_modes=max_modes, voxels=8, max_voxels=256))
        stats = r.stats()
        report["breakables"] = stats.get("breakables", {})
        if r.glue is not None:
            report["breaks"] = len(r.glue.break_events())
    if sheets:
        report["sheets"] = metal_sound(scene, m, sheets, out_dir, max_modes=max(max_modes, 48))
    return report


SHEET_SOUND = {"sheet_steel": "steel", "aluminium": "aluminium", "titanium": "titanium"}


def metal_sound(scene, solver, frames: dict, out_dir: str | Path, max_modes: int = 48) -> dict:
    """The crumple of each metal sheet: its snapping folds ringing its own modes (audio/modal/metal.py),
    one folder per sheet under ``out_dir``. Sheets that stayed flat make no file."""
    from ..audio.modal.metal import crumple_sheet

    out = {}
    for sh in solver.sheets:
        dent = solver.core.dent(sh.name)
        if dent["total_fold"] <= 1e-3:
            out[sh.name] = {"files": [], "silent": True}
            continue
        mat = sh.sound_material if sh.sound_material != "auto" else SHEET_SOUND.get(sh.material, "steel")
        rep = crumple_sheet(np.stack(frames[sh.name]), solver.triangles(sh.name), scene.settings.fps, mat,
                            sh.thickness, Path(out_dir) / f"sheet_{sh.name}", max_modes=max_modes)
        out[sh.name] = rep
    return out
