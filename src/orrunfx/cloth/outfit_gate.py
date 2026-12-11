# SPDX-License-Identifier: GPL-3.0-or-later
"""Outfit gate: an outfit described in one sentence, drafted, sewn and worn, through MCP calls only.

    python -m orrunfx.cloth.outfit_gate [--seconds 3.5] [--resolution 0.035] [--motion sway] [--backend zozo]

The description asks for a knee-length tunic with long sleeves, a belt with a
brass buckle carrying a pouch, a knife and a canteen, and a cloak. Prints each
check and exits non-zero if any fails.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

import numpy as np

from ..gate import _call, _rotate_inv
from .gate import _stretch_percentile

DESCRIPTION = ("a knee-length linen tunic with long sleeves, a leather belt with a brass buckle, a pouch, a knife "
               "and a canteen, and a wool cloak")  # fmt: skip
NAME = "kestrel"


async def run_gate(seconds: float = 3.5, resolution: float = 0.035, motion: str = "sway", backend: str | None = None,
                   device: str | None = None, description: str = DESCRIPTION):  # fmt: skip
    from ..mcp.server import create_server

    server = create_server()
    t0 = time.time()
    await _call(server, "new_scene", {"params": {"device": device}} if device else {})
    if backend:
        await _call(server, "set_settings", {"cloth_backend": backend})
    dressed = await _call(server, "dress", {"description": description, "name": NAME, "motion": motion, "resolution": resolution})
    frames = int(round(seconds * 24))
    track, stats = [], None
    for _ in range(frames):
        stats = await _call(server, "step", {"frames": 1})
        c = stats["cloth"]
        track.append((stats["anim"]["bodies"][f"{NAME}_torso"]["position"][0], c["objects"][f"{NAME}_top"]["centroid"][0]))
    return server.engine, dressed, stats, np.array(track), time.time() - t0


def _box_local(engine, name: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sim = engine.sim
    anim = sim.solvers["anim"]
    i = [b.name for b in anim.boxes].index(name) if hasattr(anim, "boxes") else None
    tq = anim.body_transforms()[i] if i is not None else None
    box = next(b for b in engine.scene.animated_boxes if b.name == name)
    return _rotate_inv(tq[3:], x - tq[:3]), np.asarray(box.half_extents)


def check(engine, dressed, stats, track) -> list[tuple[str, bool, str]]:
    from ..cloth.pattern import build_garment

    scene = engine.scene
    cloth = engine.sim.solvers["cloth"]
    objs = stats["cloth"]["objects"]
    hw = stats["cloth"]["hardware"]
    x = cloth.positions()
    out = [("simulation stays finite", bool(np.isfinite(x).all()), f"{x.shape[0]} points")]
    garments = dressed["garments"]
    out.append(("the sentence became a tunic, a belt and a cloak",
                garments == [f"{NAME}_top", f"{NAME}_belt", f"{NAME}_cape"] and len(dressed["hardware"]) == 5,
                f"garments {garments}, hardware {dressed['hardware']}, ignored {dressed['ignored']}"))  # fmt: skip

    gaps = {g: cloth.seam_gap(g) for g in garments if len(next(x for x in scene.garments if x.name == g).seams)}
    worst = max(gaps.values())
    out.append(("seams sewn shut (widest gap < 12 mm)", worst < 0.012,
                ", ".join(f"{k.split('_', 1)[1]} {v * 1000:.1f} mm" for k, v in gaps.items())))  # fmt: skip

    inside = 0
    for box in scene.animated_boxes:
        local, he = _box_local(engine, box.name, x)
        inside += int(np.all(np.abs(local) < he - 0.005, axis=1).sum())
    out.append(("no cloth inside the body", inside == 0, f"{inside} points deeper than 5 mm"))

    p99 = {g: _stretch_percentile(cloth, g, 99) for g in garments}
    # the cinched leather belt takes its load where it is tied to the buckle, so it gets a wider limit
    limit = {g: (0.10 if g.endswith("_belt") else 0.05) for g in garments}
    out.append(("stretch, 99th percentile: fabric < 5 %, cinched belt < 10 %", all(p99[g] < limit[g] for g in garments),
                ", ".join(f"{k.split('_', 1)[1]} {v * 100:.2f} %" for k, v in p99.items())))  # fmt: skip

    # the belt cinches the tunic at the waist and stays up on the hips
    belt = next(g for g in scene.garments if g.name == f"{NAME}_belt")
    gm = build_garment(belt.panels, belt.seams, belt.resolution)
    edge = gm.panel_edges[0][0]
    bx = cloth.positions(belt.name)
    length = float(np.linalg.norm(np.diff(bx[edge], axis=0), axis=1).sum())
    start = float(np.linalg.norm(np.diff(gm.positions[edge], axis=0), axis=1).sum())
    hip = next(b for b in scene.animated_boxes if b.name == f"{NAME}_pelvis")
    hip_top = hip.keys[0].position[2] + hip.half_extents[2]
    # the height of the belt's lower edge along its length: the lowest single point is where an item
    # hangs from it and pulls it down locally, which is not the belt slipping
    zb = float(np.median(bx[edge, 2]))
    out.append(("belt cinches in (> 20 % shorter) and rests on the hips", length < 0.8 * start and hip_top - 0.025 < zb < hip_top + 0.03,
                f"belt {start:.2f} m cut, {length:.2f} m worn; lower edge {zb:.3f} m, hips at {hip_top:.3f} m"))  # fmt: skip

    # belt items hang from the belt, below its top edge, and the buckle stays at the front
    top_z = float(bx[:, 2].max())
    items = [h for h in dressed["hardware"] if not h.endswith("_ring")]
    hang = {h: hw[h]["position"][2] for h in items}
    torso = stats["anim"]["bodies"][f"{NAME}_torso"]["position"]
    buckle_front = hw[f"{NAME}_buckle"]["position"][1] < torso[1] - 0.05
    out.append(("buckle at the front, items hang from the belt", buckle_front and all(0.4 < z < top_z for z in hang.values()),
                ", ".join(f"{k.split('_', 1)[1]} {v:.2f} m" for k, v in hang.items()) + f"; belt top {top_z:.2f} m"))  # fmt: skip

    # the tunic reaches the knee and the cloak hangs behind
    tunic = cloth.positions(f"{NAME}_top")
    knee = next(b for b in scene.animated_boxes if b.name == f"{NAME}_shin_l")
    knee_z = knee.keys[0].position[2] + knee.half_extents[2]
    hem = float(tunic[:, 2].min())
    out.append(("knee-length tunic ends near the knee (within 8 cm)", abs(hem - knee_z) < 0.08,
                f"hem {hem:.3f} m, knee {knee_z:.3f} m"))  # fmt: skip
    cape = cloth.positions(f"{NAME}_cape")
    behind = float(cape[:, 1].mean() - torso[1])
    out.append(("cloak hangs behind and stays pinned (< 3 mm)", behind > 0.05 and cloth.attachment_error() < 0.003,
                f"cloak {behind * 100:.0f} cm behind the body; largest pin error {cloth.attachment_error() * 1000:.2f} mm"))  # fmt: skip

    moving = np.abs(np.gradient(track[:, 0])) > 1e-4
    if moving.any():
        lag = float(np.abs(track[:, 1] - track[:, 0])[moving].max())
        out.append(("tunic follows the moving body (< 6 cm lag)", lag < 0.06, f"largest lag {lag * 100:.1f} cm"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=3.5)
    ap.add_argument("--resolution", type=float, default=0.035)
    ap.add_argument("--motion", default="sway", choices=("still", "sway"))
    ap.add_argument("--backend", default=None, help="cloth backend: auto (default), zozo or vbd")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    engine, dressed, stats, track, elapsed = asyncio.run(run_gate(a.seconds, a.resolution, a.motion, a.backend, a.device))
    n = len(engine.sim.solvers["cloth"].positions())
    print(f"device {stats['device']}, cloth backend {stats['cloth']['backend']}, {n} points, {a.seconds:g} s simulated in {elapsed:.1f} s")
    print(f"described: {DESCRIPTION!r}")
    ok = True
    for name, passed, detail in check(engine, dressed, stats, track):
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    print("OUTFIT GATE PASSED" if ok else "OUTFIT GATE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
