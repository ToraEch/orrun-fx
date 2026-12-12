# SPDX-License-Identifier: GPL-3.0-or-later
"""Is the simulation healthy? Plain checks an agent (or the artist) can act on.

``sim_health`` looks at the running simulation and returns a verdict (ok, warning, problem), one line per
issue saying which object, what is wrong, the measured value against its limit, and what usually fixes it,
plus the raw numbers per solver. The limits are deliberately simple and stated in LIMITS, so an issue is
easy to explain and to check against a picture (contact_sheet returns both).
"""

from __future__ import annotations

import numpy as np

HEALTH_COMMANDS = ("sim_health",)

LIMITS = {
    "fluid_compression_warn": 0.05,  # mean density more than 5 % above rest: the fluid is squashing
    "fluid_compression_bad": 0.15,
    "fluid_speed_bad": 25.0,  # m/s: an exploding fluid, not a splash
    "escaped_fraction_bad": 0.01,  # share of particles outside the tank
    "body_speed_bad": 30.0,  # m/s for a rigid body
    "below_floor": 0.02,  # m under z = 0
    "stretch_warn": 0.10,  # cloth edge 10 % longer than its rest length
    "stretch_bad": 0.25,
    "seam_gap_warn": 0.01,  # m between the two sides of a seam, after sewing time
    "overlap": 0.5,  # rigid boxes whose centres are closer than this share of their sizes
}


def _issue(severity: str, obj: str, what: str, value=None, limit=None, hint: str = "") -> dict:
    d = {"severity": severity, "object": obj, "what": what}
    if value is not None:
        d["value"] = round(float(value), 4)
    if limit is not None:
        d["limit"] = limit
    if hint:
        d["hint"] = hint
    return d


def assess(engine) -> dict:
    sim, scene = engine.sim, engine.scene
    if sim is None:
        return {"verdict": "not built", "frame": 0, "issues": [], "solvers": {},
                "hint": "call build or step first"}  # fmt: skip
    issues: list[dict] = []
    metrics: dict = {}
    L = LIMITS
    for name in sim.unstable_solvers():
        issues.append(_issue("problem", name, "the simulation holds NaN or infinity", hint="check for overlapping "
                             "objects or extreme settings, then reset"))  # fmt: skip
    tank = scene.tank
    lo = np.array(tank.lo) if tank is not None else None
    hi = np.array(tank.hi) if tank is not None else None

    fluid = sim.solvers.get("fluid")
    if fluid is not None and getattr(fluid, "n", 0):
        x = fluid.positions()
        v = np.linalg.norm(fluid.v.numpy(), axis=1)
        rho = float(fluid.rho.numpy().mean())
        rho0 = float(scene.fluids[0].density) if scene.fluids else 1000.0
        comp = rho / rho0 - 1.0
        m = {"particles": int(len(x)), "mean_density": round(rho, 2), "compression": round(comp, 4),
             "max_speed": round(float(v.max()), 3), "mean_speed": round(float(v.mean()), 3)}  # fmt: skip
        name = scene.fluids[0].name if scene.fluids else "fluid"
        if sim.frame > 0 and comp > L["fluid_compression_warn"]:
            issues.append(_issue("problem" if comp > L["fluid_compression_bad"] else "warning", name,
                                 "the fluid is compressing (denser than water at rest)", comp,
                                 L["fluid_compression_warn"], "raise fluid substeps or make spacing finer"))  # fmt: skip
        if v.max() > L["fluid_speed_bad"]:
            issues.append(_issue("problem", name, "fluid particles are moving impossibly fast (exploding)", v.max(),
                                 L["fluid_speed_bad"], "something overlaps the fluid at the start; reset and move it"))
        if lo is not None:
            out = ((x < lo - 0.02) | (x > hi + 0.02)).any(1)
            m["escaped"] = int(out.sum())
            if out.mean() > L["escaped_fraction_bad"]:
                issues.append(_issue("problem", name, "fluid has leaked out of the tank", out.mean(),
                                     L["escaped_fraction_bad"], "the tank is too small or a body pushed through a wall"))
        metrics["fluid"] = m

    rigid = sim.solvers.get("rigid")
    if rigid is not None and scene.rigid_boxes:
        q = rigid.body_transforms()
        qd = rigid.state_0.body_qd.numpy() if getattr(rigid, "state_0", None) is not None else np.zeros((len(q), 6))
        speeds = np.maximum(np.linalg.norm(qd[:, :3], axis=1), np.linalg.norm(qd[:, 3:6], axis=1))
        bodies = {}
        for i, b in enumerate(scene.rigid_boxes[: len(q)]):
            p, half = q[i, :3], np.array(b.half_extents)
            bodies[b.name] = {"position": [round(float(c), 4) for c in p], "speed": round(float(speeds[i]), 3)}
            if p[2] + half.min() < -L["below_floor"]:
                issues.append(_issue("problem", b.name, "fell through the floor", p[2], 0.0,
                                     "more rigid substeps, or a thicker floor collider"))  # fmt: skip
            if lo is not None and ((p < lo - half - 0.05) | (p > hi + half + 0.05)).any():
                issues.append(_issue("warning", b.name, "left the tank", hint="check its start position and velocity"))
            if speeds[i] > L["body_speed_bad"]:
                issues.append(_issue("problem", b.name, "is moving impossibly fast", speeds[i], L["body_speed_bad"],
                                     "it probably started inside another object"))  # fmt: skip
        names = list(bodies)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                hi_ = np.array(scene.rigid_boxes[i].half_extents)
                hj = np.array(scene.rigid_boxes[j].half_extents)
                if np.linalg.norm(q[i, :3] - q[j, :3]) < L["overlap"] * (hi_.min() + hj.min()):
                    issues.append(_issue("warning", f"{names[i]}+{names[j]}", "are inside each other",
                                         hint="move one so they start apart"))  # fmt: skip
        boxes = scene.rigid_boxes
        for i in range(len(boxes)):  # where they start: overlapping starts make bodies shoot apart on frame 1
            for j in range(i + 1, len(boxes)):
                gap = np.abs(np.array(boxes[i].position) - np.array(boxes[j].position)) - (
                    np.array(boxes[i].half_extents) + np.array(boxes[j].half_extents))
                if (gap < -0.002).all():
                    issues.append(_issue("problem", f"{boxes[i].name}+{boxes[j].name}", "start inside each other",
                                         float(gap.max()), 0.0, "move one so their boxes do not overlap at frame 0; "
                                         "they are pushed apart violently on the first frame"))  # fmt: skip
        metrics["rigid"] = {"bodies": bodies}

    cloth = sim.solvers.get("cloth")
    if cloth is not None:
        try:
            st = cloth.stats()
        except Exception as e:  # noqa: BLE001
            st = {"objects": {}}
            issues.append(_issue("warning", "cloth", f"could not read cloth state: {type(e).__name__}"))
        sew = {g.name: g.sew_time for g in scene.garments}
        for name, o in st.get("objects", {}).items():
            s = o.get("max_stretch", 0.0)
            if s > L["stretch_warn"]:
                issues.append(_issue("problem" if s > L["stretch_bad"] else "warning", name,
                                     "the cloth is overstretched", s, L["stretch_warn"],
                                     "lower the pull on it (pins, weight) or use a stiffer material"))  # fmt: skip
            gap = o.get("seam_gap")
            if gap is not None and sim.time > sew.get(name, 0.5) + 0.25 and gap > L["seam_gap_warn"]:
                issues.append(_issue("warning", name, "seams are still open", gap, L["seam_gap_warn"],
                                     "check the seam pairs match in length, or give sewing more time"))  # fmt: skip
            if o.get("min_z", 0.0) < -L["below_floor"]:
                issues.append(_issue("problem", name, "cloth went through the floor", o["min_z"], 0.0,
                                     "more cloth substeps or a thicker floor"))  # fmt: skip
        metrics["cloth"] = st.get("objects", {})

    order = {"problem": 2, "warning": 1}
    worst = max((order.get(i["severity"], 0) for i in issues), default=0)
    return {"verdict": ("ok", "warning", "problem")[worst], "frame": sim.frame, "time": round(float(sim.time), 4),
            "issues": issues, "solvers": metrics}  # fmt: skip


class HealthCommands:
    """Mixed into Engine."""

    def sim_health(self) -> dict:
        """Is the simulation healthy right now? Returns verdict (ok, warning, problem or not built), a list of issues
        (object, what is wrong, measured value, limit, and a hint for the fix) and per-solver numbers: fluid
        compression, speeds and leaks; rigid bodies through the floor, out of the tank, inside each other or too
        fast; cloth overstretched, open seams or through the floor; NaN in any solver. Cheap: call it after step."""
        return assess(self)
