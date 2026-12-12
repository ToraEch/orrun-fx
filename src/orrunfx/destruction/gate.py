# SPDX-License-Identifier: GPL-3.0-or-later
"""Destruction gate (docs/DESTRUCTION.md, D5), built and run through MCP calls only.

    python -m orrunfx.destruction.gate [--seconds 1.5] [--device cuda:0] [--resolution 0.05]

A section of a ship's hull is hit: a steel slug punches through a glass partition and its shards fly into a
hanging cloth curtain (rigid pieces against cloth through the coupler, with their real shapes), while a heavier
block dents a hull plate welded into its frame. Prints each check and exits non-zero if any fails.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

import numpy as np

from ..gate import _call


async def run_gate(seconds: float = 1.5, device: str | None = None, resolution: float = 0.05):
    from ..mcp.server import create_server

    server = create_server()
    t0 = time.time()
    await _call(server, "new_scene", {"preset": "destruction_gate",
                                      "params": {"resolution": resolution, "device": device}})
    engine = server.engine
    sim_start = None
    track = []  # per frame: rigid kinetic + potential energy, curtain's furthest push, slug y
    stats = None
    for _ in range(int(round(seconds * 24))):
        stats = await _call(server, "step", {"frames": 1})
        sim = engine.sim
        if sim_start is None:
            sim_start = time.time()
        track.append((_rigid_energy(sim), float(sim.solvers["cloth"].positions("curtain")[:, 1].max()),
                      float(sim.solvers["rigid"].body_transforms()[0, 1])))
    elapsed = time.time() - t0
    return engine, stats, np.array(track), elapsed


def _rigid_energy(sim) -> float:
    r = sim.solvers["rigid"]
    m = r.model.body_mass.numpy()
    inertia = r.model.body_inertia.numpy()
    q = r.state_0.body_q.numpy()
    qd = r.state_0.body_qd.numpy()
    g = -sim.scene.settings.gravity[2]
    e = 0.0
    for i in range(len(m)):
        rot = _rot(q[i, 3:])
        w = rot.T @ qd[i, 3:]
        e += 0.5 * m[i] * float(qd[i, :3] @ qd[i, :3]) + 0.5 * float(w @ inertia[i] @ w) + m[i] * g * q[i, 2]
    return e


def _rot(xyzw) -> np.ndarray:
    x, y, z, w = xyzw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def check(engine, stats, track) -> list[tuple[str, bool, str]]:
    sim = engine.sim
    rigid = sim.solvers["rigid"]
    out = []
    glass = stats["rigid"]["breakables"]["partition"]
    q = rigid.body_transforms()
    first = len(engine.scene.rigid_boxes)
    pieces = q[first:]
    flew = int((pieces[:, 1] > 0.1).sum())
    stayed = int((np.abs(pieces[:, 1]) < 0.05).sum())
    out.append(("the glass shatters round the hit, not knocked out whole",
                glass["broken"] >= 0.2 * glass["bonds"] and stayed >= 5,
                f"{glass['broken']} of {glass['bonds']} bonds broken, {stayed} pieces still standing"))
    out.append(("shards fly through toward the curtain", flew >= 3, f"{flew} pieces past the glass"))
    rest = 0.45
    push = float(track[:, 1].max()) - rest
    out.append(("the curtain is hit and pushed back", push > 0.02, f"pushed {push * 100:.1f} cm"))
    cloth = sim.solvers["cloth"].positions("curtain")
    # the curtain may swing up past its pins after the hit, but no point may get further from the pinned top edge
    # (y 0.45, z 0.85) than the 0.6 m cloth hangs below it, plus 10 % stretch
    reach = float(np.hypot(cloth[:, 1] - rest, cloth[:, 2] - 0.85).max())
    out.append(("the curtain stays whole and pinned", bool(np.isfinite(cloth).all()) and reach < 0.66,
                f"furthest point {reach:.2f} m from the pinned edge (cloth 0.60 m long)"))
    dent = stats["metal"]["sheets"]["hull_plate"]
    out.append(("the hull plate dents for good", dent["out_of_plane"] > 0.02 and dent["max_fold"] > 0.05,
                f"{dent['out_of_plane'] * 100:.1f} cm out of plane, sharpest fold {dent['max_fold']:.2f} rad"))
    block = q[[b.name for b in engine.scene.rigid_boxes].index("block")]
    plate_y = engine.scene.metal_sheets[0].position[1]
    out.append(("the block does not pass through the plate", block[1] < plate_y + 0.05,
                f"block at y {block[1]:+.2f} m (plate at {plate_y:+.2f})"))
    e0, e1 = float(track[0, 0]), float(track[:, 0].max())
    out.append(("the rigid bodies gain no energy", e1 <= e0 * 1.05 + 1.0,
                f"start {e0:.0f} J, highest {e1:.0f} J"))
    finite = all(bool(np.isfinite(a.numpy()).all()) for s in sim.solvers.values()
                 for a in (s.state_arrays() if hasattr(s, "state_arrays") else []))
    out.append(("no NaN anywhere", finite, "all solver state finite"))
    deb = stats["rigid"].get("debris", {})
    out.append(("breaks throw out debris", deb.get("chunks", 0) + deb.get("dust", 0) > 0, f"{deb}"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=1.5)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resolution", type=float, default=0.05)
    a = ap.parse_args(argv)
    engine, stats, track, elapsed = asyncio.run(run_gate(a.seconds, a.device, a.resolution))
    print(f"device {stats['device']}, {a.seconds:g} s simulated in {elapsed:.1f} s "
          f"({elapsed / (a.seconds * 24):.2f} s a frame)")
    ok = True
    for name, passed, detail in check(engine, stats, track):
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    print("GATE PASSED" if ok else "GATE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
